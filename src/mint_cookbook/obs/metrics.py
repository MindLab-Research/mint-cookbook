"""Metrics: mergeable scalar reductions, and pure functions that name a step's numbers the way verl does.

Every metric has exactly one name, with a slash-separated namespace (``critic/rewards/mean``,
``rollout_corr/kl``, ``val/pass_at_1``); there are no short-key aliases. The functions take trajectories,
datums and trainer logprobs and return a flat ``dict[str, float]`` for ``RunWriter.log_metrics``. Nothing
here feeds back into training.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from copy import copy
from enum import StrEnum
from typing import Any

from ..rl.algo.offpolicy import LOG_RATIO_CLAMP, RatioStats
from ..rl.types import OutcomeStatus, Trajectory

# ===== Mergeable reductions =====


class AggregationType(StrEnum):
    MEAN = "mean"
    WEIGHTED_MEAN = "weighted_mean"
    SUM = "sum"
    MIN = "min"
    MAX = "max"
    LAST = "last"


class Metric:
    """Mergeable scalar reduction. An empty metric reports zero and contributes nothing to a merge.

    For a weighted mean, pass the size of the population behind each observation. For example,
    to combine token means from unequal batches, weight each mean by its active token count.
    """

    def __init__(self, aggregation: str | AggregationType, value: float | None = None, *,
                 weight: float | None = None):
        self.aggregation = AggregationType(aggregation)
        self._value = self._weight = 0.0
        if value is not None:
            self.append(value, weight=weight)
        elif weight is not None:
            raise ValueError("weight requires a value")

    def append(self, value: float, *, weight: float | None = None) -> None:
        if not isinstance(value, int | float) or not math.isfinite(value):
            raise ValueError("metric values must be finite numbers")
        if weight is None:
            weight = 1.0
        elif self.aggregation != AggregationType.WEIGHTED_MEAN:
            raise ValueError("only weighted_mean accepts weights")
        elif not isinstance(weight, int | float) or not math.isfinite(weight) or weight < 0:
            raise ValueError("weight must be finite and nonnegative")
        if weight:
            self._combine(value * weight, weight)

    def merge(self, other: Metric) -> None:
        """Append another partial result, preserving its denominator and observation order."""
        if self.aggregation != other.aggregation:
            raise ValueError(f"incompatible aggregations: {self.aggregation} and {other.aggregation}")
        if other._weight:
            self._combine(other._value, other._weight)

    def _combine(self, value: float, weight: float) -> None:
        if not self._weight or self.aggregation == AggregationType.LAST:
            combined = value
        elif self.aggregation == AggregationType.MIN:
            combined = min(self._value, value)
        elif self.aggregation == AggregationType.MAX:
            combined = max(self._value, value)
        else:
            combined = self._value + value
        if not math.isfinite(combined) or not math.isfinite(self._weight + weight):
            raise ValueError("metric accumulator overflow")
        self._value = combined
        self._weight += weight

    def aggregate(self) -> float:
        if self._weight and self.aggregation in (AggregationType.MEAN, AggregationType.WEIGHTED_MEAN):
            return self._value / self._weight
        return self._value


def _items(metrics: Mapping[str, Metric]) -> Iterator[tuple[str, Metric]]:
    for name, metric in metrics.items():
        if not isinstance(name, str) or not name:
            raise TypeError("metric names must be nonempty strings")
        if not isinstance(metric, Metric):
            raise TypeError(f"{name}: expected a Metric with an explicit aggregation rule")
        yield name, metric


def reduce_metrics(metrics: Mapping[str, Metric]) -> dict[str, float]:
    """Return a numeric snapshot without consuming the accumulators."""
    return {name: metric.aggregate() for name, metric in _items(metrics)}


class MetricsAggregator:
    """Collect partial results in order. Use a fresh instance per reporting window or call reset()."""

    def __init__(self) -> None:
        self._metrics: dict[str, Metric] = {}

    def add(self, metrics: Mapping[str, Metric]) -> None:
        for name, metric in _items(metrics):
            if name in self._metrics:
                self._metrics[name].merge(metric)
            else:
                self._metrics[name] = copy(metric)

    def merge(self, other: MetricsAggregator) -> None:
        self.add(other._metrics)

    def aggregate(self) -> dict[str, float]:
        return reduce_metrics(self._metrics)

    def reset(self) -> None:
        self._metrics.clear()


# ===== Off-policy drift: rollout_corr/* =====

DEFAULT_IS_THRESHOLD = 2.0  # verl's default rollout_is_threshold; the lower one is its reciprocal
CATASTROPHIC_HIGH, CATASTROPHIC_LOW = 10.0, 0.1
ROLLOUT_CORR_KEYS = (
    "kl", "k3_kl", "training_ppl", "training_log_ppl", "rollout_ppl", "rollout_log_ppl", "log_ppl_diff",
    "log_ppl_abs_diff", "log_ppl_diff_max", "log_ppl_diff_min", "ppl_ratio", "chi2_token", "chi2_seq",
    "rollout_is_mean", "rollout_is_std", "rollout_is_max", "rollout_is_min", "rollout_is_eff_sample_size",
    "rollout_is_ratio_fraction_high", "rollout_is_ratio_fraction_low", "rollout_is_catastrophic_token_fraction",
    "rollout_rs_masked_fraction", "rollout_rs_seq_masked_fraction", "abs_logprob_diff_max",
)


def _safe_exp(value: float) -> float:
    return math.exp(max(-LOG_RATIO_CLAMP, min(LOG_RATIO_CLAMP, value)))


class OffPolicyMetrics:
    """One pass over the supervised tokens of a step: raw and TIS-adjusted ratio moments, and per-sequence
    perplexities. Feed it every datum's ``(sampler logprobs, trainer logprobs, weights)``; ``aggregate``
    returns ``rollout_corr/*``.

    With ``delta = log pi_train - log pi_rollout`` and ``rho = exp(clip(delta, -20, 20))``:

    - ``kl`` = mean(-delta), ``k3_kl`` = mean(rho - delta - 1) (never negative), ``chi2_token`` =
      mean(rho^2) - 1, ``chi2_seq`` = mean over sequences of exp(2 * clip(sum delta)) - 1;
    - ``training_log_ppl`` / ``rollout_log_ppl``: per-sequence mean of ``-logprob``, averaged over
      sequences; ``training_ppl`` / ``rollout_ppl``: the mean over sequences of ``exp(min(that, 20))``;
    - ``log_ppl_diff`` (and ``_abs_diff``, ``_max``, ``_min``): per sequence, training minus rollout
      log-perplexity; ``ppl_ratio`` = mean over sequences of its exponential;
    - ``rollout_is_*``: the applied importance weight, ``rho`` capped at ``truncate_at`` when TIS is on.
      ``eff_sample_size`` is Kish's, normalised to ``(0, 1]``. ``ratio_fraction_high`` / ``_low`` count raw
      ratios above ``truncate_at`` (else ``mask_high``, else 2) and below ``mask_low`` (else the reciprocal
      of the upper bound);
    - ``rollout_rs_masked_fraction``: share of tokens MIS masks (``rho`` outside ``[mask_low, mask_high]``);
      ``rollout_rs_seq_masked_fraction``: share of sequences with at least one such token or a
      stale-masked turn.

    A sequence without a supervised token is ignored. With no supervised token at all every value is 0.0.
    """

    def __init__(self, mask_low: float | None = None, mask_high: float | None = None,
                 truncate_at: float | None = None):
        self.raw = RatioStats(mask_low, mask_high)
        self.upper = truncate_at or mask_high or DEFAULT_IS_THRESHOLD
        self.lower = mask_low if mask_low is not None else 1.0 / self.upper
        self.cap = truncate_at or math.inf
        self.k3 = self.weight_sum = self.weight_sq = 0.0
        self.weight_min, self.weight_max = math.inf, -math.inf
        self.above = self.below = self.catastrophic = 0
        self.sequences = self.masked_sequences = 0
        self.means = {key: Metric("mean") for key in (
            "training_log_ppl", "rollout_log_ppl", "training_ppl", "rollout_ppl",
            "log_ppl_diff", "log_ppl_abs_diff", "ppl_ratio", "chi2_seq",
        )}
        self.diff_min, self.diff_max = Metric("min"), Metric("max")

    def add_sequence(self, rollout: Sequence[float], training: Sequence[float], weights: Sequence[float], *,
                     stale: bool = False) -> None:
        """One datum: sampler logprobs, trainer logprobs and weights, aligned token by token. Only
        positions with ``weight > 0`` count. ``stale``: the sequence holds a stale-masked turn."""
        if not (len(rollout) == len(training) == len(weights)):
            raise ValueError("rollout, training and weights lengths must match")
        count = masked = 0
        q_sum = p_sum = delta_sum = 0.0
        for q, p, weight in zip(rollout, training, weights, strict=True):
            if weight <= 0:
                continue
            delta = p - q
            ratio, rejected = self.raw.observe(delta)
            applied = min(ratio, self.cap)
            self.k3 += ratio - delta - 1.0
            self.weight_sum += applied
            self.weight_sq += applied * applied
            self.weight_min = min(self.weight_min, applied)
            self.weight_max = max(self.weight_max, applied)
            self.above += ratio > self.upper
            self.below += ratio < self.lower
            self.catastrophic += ratio > CATASTROPHIC_HIGH or ratio < CATASTROPHIC_LOW
            count += 1
            masked += rejected
            q_sum, p_sum, delta_sum = q_sum + q, p_sum + p, delta_sum + delta
        if not count:
            return
        self.sequences += 1
        self.masked_sequences += stale or masked > 0
        train, sample = -p_sum / count, -q_sum / count
        diff = train - sample
        self.means["training_log_ppl"].append(train)
        self.means["rollout_log_ppl"].append(sample)
        self.means["training_ppl"].append(math.exp(min(train, LOG_RATIO_CLAMP)))
        self.means["rollout_ppl"].append(math.exp(min(sample, LOG_RATIO_CLAMP)))
        self.means["log_ppl_diff"].append(diff)
        self.means["log_ppl_abs_diff"].append(abs(diff))
        self.means["ppl_ratio"].append(_safe_exp(diff))
        self.means["chi2_seq"].append(_safe_exp(delta_sum) ** 2)
        self.diff_min.append(diff)
        self.diff_max.append(diff)

    def aggregate(self, fully_masked_sequences: int = 0) -> dict[str, float]:
        """``rollout_corr/*``. ``fully_masked_sequences`` adds sequences that were masked whole and
        therefore sent no datum at all."""
        n = self.raw.count
        if not n:
            return {f"rollout_corr/{key}": 0.0 for key in ROLLOUT_CORR_KEYS}
        mean, second = self.weight_sum / n, self.weight_sq / n
        values = {key: metric.aggregate() for key, metric in self.means.items()}
        values["chi2_seq"] -= 1.0
        values.update({
            "kl": self.raw.kl_sum / n,
            "k3_kl": self.k3 / n,
            "chi2_token": self.raw.ratio_sq / n - 1.0,
            "log_ppl_diff_max": self.diff_max.aggregate(),
            "log_ppl_diff_min": self.diff_min.aggregate(),
            "rollout_is_mean": mean,
            "rollout_is_std": math.sqrt(max(second - mean * mean, 0.0)) if n > 1 else 0.0,
            "rollout_is_max": self.weight_max,
            "rollout_is_min": self.weight_min,
            "rollout_is_eff_sample_size": min((mean + 1e-8) ** 2 / second, 1.0),
            "rollout_is_ratio_fraction_high": self.above / n,
            "rollout_is_ratio_fraction_low": self.below / n,
            "rollout_is_catastrophic_token_fraction": self.catastrophic / n,
            "rollout_rs_masked_fraction": self.raw.masked / n,
            "rollout_rs_seq_masked_fraction": (self.masked_sequences + fully_masked_sequences)
            / (self.sequences + fully_masked_sequences),
            "abs_logprob_diff_max": self.raw.abs_max,
        })
        return {f"rollout_corr/{key}": float(values[key]) for key in ROLLOUT_CORR_KEYS}


def compute_offpolicy_metrics(datums: Iterable[Any], trainer_logprobs: Iterable[Sequence[float]], *,
                              mask_low: float | None = None, mask_high: float | None = None,
                              truncate_at: float | None = None) -> dict[str, float]:
    """``rollout_corr/*`` for the datums of a step and what the trainer answered for them
    (``TrainStepOutput.logprobs``, in the same order): how far the training policy has moved from the
    policy that sampled the data. See ``OffPolicyMetrics`` for every key."""
    stats = OffPolicyMetrics(mask_low, mask_high, truncate_at)
    for datum, training in zip(datums, trainer_logprobs, strict=True):
        stats.add_sequence(datum.loss_fn_inputs["logprobs"], training, datum.loss_fn_inputs["weights"])
    return stats.aggregate()


# ===== The same weights, served twice: train_infer_mismatch/* =====

TRAIN_INFER_MISMATCH_KEYS = ("kl", "k3_kl", "abs_logp_diff", "p95_abs_logp_diff", "max_abs_logp_diff", "ppl_ratio",
                             "mis_masked_fraction", "tokens")


def compute_train_infer_mismatch(datums: Iterable[Any], trainer_logprobs: Iterable[Sequence[float]], *,
                                 mask_low: float | None = None, mask_high: float | None = None) -> dict[str, float]:
    """``train_infer_mismatch/*``: how far the trainer's logprobs are from the sampler's on tokens both
    computed with the *same* weights. There the two should agree, so what is left is the gap between the
    two serving stacks (precision, kernels, a template or a model that is not the same on both sides), and
    none of it is policy drift. ``rollout_corr/*`` cannot say that: it pools every mini-batch of a step,
    most of them answered after an ``optim_step``, and in an async run samples of an older policy too.

    The caller selects: pass only datums sampled by the policy the trainer holds, and the trainer logprobs
    answered before any update moved it (``TrainStepOutput.logprobs``, in the same order). Over their
    supervised tokens (``weight > 0``), with ``delta = log pi_train - log pi_rollout``:

    - ``kl``, ``k3_kl``, ``ppl_ratio``: as in ``OffPolicyMetrics``, which computes them here too;
    - ``abs_logp_diff``, ``max_abs_logp_diff``: the mean and the largest ``|delta|``;
    - ``p95_abs_logp_diff``: the exact sample quantile, by nearest rank (the smallest ``|delta|`` that at
      least 95% of the tokens do not exceed), so it is one of the observed values and never interpolated;
    - ``mis_masked_fraction``: the share of these tokens MIS would mask (``mask_low`` / ``mask_high``);
    - ``tokens``: how many tokens all of this was measured on.

    Without any such token the result is ``{}``: no key at all, never a zero that would read as agreement.
    """
    stats = OffPolicyMetrics(mask_low, mask_high)
    diffs: list[float] = []
    for datum, training in zip(datums, trainer_logprobs, strict=True):
        rollout, weights = datum.loss_fn_inputs["logprobs"], datum.loss_fn_inputs["weights"]
        stats.add_sequence(rollout, training, weights)
        diffs += [abs(p - q) for q, p, weight in zip(rollout, training, weights, strict=True) if weight > 0]
    if not diffs:
        return {}
    diffs.sort()
    corr, raw = stats.aggregate(), stats.raw.aggregate()
    values = {
        "kl": corr["rollout_corr/kl"], "k3_kl": corr["rollout_corr/k3_kl"],
        "abs_logp_diff": raw["abs_logprob_diff_mean"],
        "p95_abs_logp_diff": diffs[-(-95 * len(diffs) // 100) - 1],  # ceil(0.95 n) in integers: the rank is exact
        "max_abs_logp_diff": diffs[-1], "ppl_ratio": corr["rollout_corr/ppl_ratio"],
        "mis_masked_fraction": raw["mis_masked_frac"], "tokens": len(diffs),
    }
    return {f"train_infer_mismatch/{key}": float(values[key]) for key in TRAIN_INFER_MISMATCH_KEYS}


# ===== Rollout data: critic/*, response_length/*, prompt_length/*, num_turns/*, perf/* =====


def compute_data_metrics(trajectories: Sequence[Trajectory], datums: Iterable[Any] = ()) -> dict[str, float]:
    """Reward, advantage and length statistics of the rollouts a step looked at.

    ``trajectories`` are all of them, trained on or not (``GroupResult.observed``). A rollout is *aborted*
    when it produced no token or failed in the infrastructure: it counts in ``response_length/*`` (as 0,
    like ``verl``) and in ``response/aborted_ratio``, and is left out of ``response_length_non_aborted/*``.
    ``critic/rewards/*`` covers graded rollouts only: a failure is never a reward of 0.

    ``datums`` are the training examples built from them: ``critic/advantages/*`` is taken over their
    supervised tokens (non-zero weight), exactly the tokens ``verl`` selects with ``response_mask``.

    Also returns ``perf/total_num_tokens`` (prompt plus sampled tokens) and ``perf/prompt_cache_hit_ratio``.
    """
    metrics = {f"{name}/{rule}": Metric(rule)
               for name in ("critic/rewards", "response_length", "response_length_non_aborted",
                            "prompt_length", "num_turns")
               for rule in ("mean", "max", "min")}
    for name in ("response_length/clip_ratio", "response_length_non_aborted/clip_ratio", "response/aborted_ratio"):
        metrics[name] = Metric("mean")

    def observe(name: str, value: float) -> None:
        for rule in ("mean", "max", "min"):
            metrics[f"{name}/{rule}"].append(value)

    prompt_tokens = response_tokens = cache_hits = 0
    for trajectory in trajectories:
        length = trajectory.num_action_tokens
        clipped = any(turn.stop_reason == "length" for turn in trajectory.turns)
        aborted = length == 0 or trajectory.outcome.status is OutcomeStatus.INFRA_FAILURE
        response_tokens += length
        observe("response_length", length)
        metrics["response_length/clip_ratio"].append(clipped)
        metrics["response/aborted_ratio"].append(aborted)
        if trajectory.turns:
            prompt_tokens += trajectory.num_prompt_tokens
            cache_hits += sum(turn.prompt_cache_hit_tokens for turn in trajectory.turns)
            observe("prompt_length", trajectory.num_prompt_tokens)
            observe("num_turns", len(trajectory.turns))
        if not aborted:
            observe("response_length_non_aborted", length)
            metrics["response_length_non_aborted/clip_ratio"].append(clipped)
        if trajectory.is_verdict:
            observe("critic/rewards", trajectory.reward)  # type: ignore[arg-type]

    count, total, high, low = 0, 0.0, -math.inf, math.inf
    for datum in datums:
        inputs = datum.loss_fn_inputs
        for advantage, weight in zip(inputs["advantages"], inputs["weights"], strict=True):
            if weight != 0.0:
                count, total = count + 1, total + advantage
                high, low = max(high, advantage), min(low, advantage)

    row = reduce_metrics(metrics)
    row.update({
        "critic/advantages/mean": total / count if count else 0.0,
        "critic/advantages/max": high if count else 0.0,
        "critic/advantages/min": low if count else 0.0,
        "perf/total_num_tokens": float(prompt_tokens + response_tokens),
        "perf/prompt_cache_hit_ratio": cache_hits / prompt_tokens if prompt_tokens else 0.0,
    })
    return row


# ===== Evaluation: val/* =====

_VAL_KEYS = {"mean_reward": "val/reward/mean", "pass_at_1": "val/pass_at_1",
             "avg_output_tokens": "val/response_length/mean", "length_hit_rate": "val/response_length/clip_ratio",
             "thinking_closed_rate": "val/thinking_closed_rate", "num_total": "val/num_total",
             "num_graded": "val/num_graded", "num_no_verdict": "val/num_no_verdict",
             "num_infra_failures": "val/num_infra_failures"}


def compute_val_metrics(summary: Mapping[str, Any]) -> dict[str, float]:
    """``val/*`` from an evaluation summary (``EvalSummary.to_dict()``). A rate whose denominator was
    empty (``None``) is left out rather than reported as 0."""
    return {name: float(summary[key]) for key, name in _VAL_KEYS.items() if summary.get(key) is not None}
