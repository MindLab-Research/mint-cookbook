"""Off-policy corrections: build ratio-loss datums (MIS / TIS / clipping / score centering).

Everything here encodes what was measured on MinT (DeepSeek ``:512K``, megatron trainer):

- ``weights`` are always sent explicitly: ``score_centering=1`` requires them, and they are what marks
  prompt / observation tokens (0.0) apart from policy tokens in multi-turn trajectories.
- Top-k pads cannot be ``-inf`` (the wire refuses non-finite floats) and cannot be the SDK's own
  ``(0, -99999.0)`` (a repeated id is refused): each pad needs a token id unique in its row plus a
  finite ``pad_logprob`` (``sanitize_topk_head``).
- Sampled logprobs include temperature but not top-k / top-p, so a ratio loss is only correct for raw
  sampling (``check_raw_sampling``).
- The service returns no ``mis_*`` / ``sc_*`` metrics: ``RatioStats`` (and ``obs.metrics``) fill the gap
  from the per-token trainer logprobs.
"""

from __future__ import annotations

import math
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ...runtime._packed import PackedRows
from ...runtime.client import PlainDatum
from ..types import TokenArrays, Trajectory

LOSS_FNS = ("importance_sampling", "ppo", "cispo")
LOG_RATIO_CLAMP = 20.0  # MinT clamps log p - log q to +-20 in every ratio loss
LOGPROB_ROUNDING_EPS = 1e-5  # a top-k logprob this far above 0 is float rounding; anything larger is a bug


@dataclass(frozen=True)
class OffPolicyConfig:
    loss_fn: str = "importance_sampling"
    mask_low: float | None = None  # MIS: tokens with ratio below this are masked out
    mask_high: float | None = None  # MIS: tokens with ratio above this are masked out
    truncate_at: float | None = None  # TIS: ratios are capped here
    score_centering: bool = False  # SC: needs the sampler's top-k head and explicit weights
    topk_sample_logprobs: int | None = None  # head width requested from the sampler
    pad_logprob: float = -99999.0
    enforce_raw_sampling_for_ratio: bool = True
    clip_low_threshold: float = 0.8  # ppo / cispo only
    clip_high_threshold: float = 1.2  # ppo / cispo only

    def __post_init__(self) -> None:
        if self.loss_fn not in LOSS_FNS:
            raise ValueError(f"loss_fn must be one of {LOSS_FNS}, got {self.loss_fn!r}")
        shaping = [name for name in ("mask_low", "mask_high", "truncate_at") if getattr(self, name) is not None]
        if self.loss_fn != "importance_sampling" and (shaping or self.score_centering):
            raise ValueError("mask_low / mask_high / truncate_at / score_centering apply to "
                             f"importance_sampling only, not {self.loss_fn}")
        # The ranges MinT accepts. A value outside them is refused on the first step, which costs the trainer.
        if self.mask_low is not None and not 0.0 <= self.mask_low < 1.0:
            raise ValueError(f"mask_low must be in [0, 1), got {self.mask_low}")
        # An upper bound of `inf` passes a `> 1` comparison, but the MinT wire refuses non-finite floats.
        if self.mask_high is not None and not (math.isfinite(self.mask_high) and self.mask_high > 1.0):
            raise ValueError(f"mask_high must be finite and above 1, got {self.mask_high}")
        if self.truncate_at is not None and not (math.isfinite(self.truncate_at) and self.truncate_at > 1.0):
            raise ValueError(f"truncate_at must be finite and above 1, got {self.truncate_at}")
        if not (0.0 <= self.clip_low_threshold <= 1.0 <= self.clip_high_threshold
                and math.isfinite(self.clip_high_threshold)):
            raise ValueError("clip thresholds must satisfy 0 <= clip_low_threshold <= 1 <= clip_high_threshold "
                             f"(finite), got {self.clip_low_threshold} and {self.clip_high_threshold}")
        if self.topk_sample_logprobs is not None and self.topk_sample_logprobs <= 0:
            raise ValueError(f"topk_sample_logprobs must be positive, got {self.topk_sample_logprobs}")
        if self.score_centering and not self.topk_sample_logprobs:
            raise ValueError("score_centering needs topk_sample_logprobs > 0 (the sampler's top-k head)")
        if not math.isfinite(self.pad_logprob):
            raise ValueError("pad_logprob must be finite: the MinT wire refuses -inf")


@dataclass
class RLDatum(PlainDatum):
    """One TITO segment as a training example. ``(rollout_id, segment_idx)`` say where it came from; they
    are not sent to MinT and exist to line the trainer's reply up with the rollout."""

    rollout_id: str = ""
    segment_idx: int = 0


def check_raw_sampling(config: OffPolicyConfig, sampling_params: Mapping[str, Any] | None) -> None:
    """Refuse ratio losses on filtered samples, or on samples of unknown origin, unless opted out.

    ``sampling_params`` is what the sampler was asked for (``Trajectory.sampling_params``). A missing or
    ``None`` entry is the SDK default (temperature 1, top_p 1, no top-k); ``top_k <= 0`` also means off.
    ``sampling_params=None`` (the rollout did not record them) is refused: the check is explicit, not
    skipped when the information is absent.
    """
    if not config.enforce_raw_sampling_for_ratio:
        return
    if sampling_params is None:
        raise ValueError(
            f"ratio loss {config.loss_fn!r}: the trajectory does not record its sampling_params, so raw "
            "sampling cannot be verified. Set Trajectory.sampling_params in the runner, or set "
            "enforce_raw_sampling_for_ratio=False to accept the risk.")
    temperature, top_p, top_k = (sampling_params.get(name) for name in ("temperature", "top_p", "top_k"))
    raw = ((temperature is None or float(temperature) == 1.0) and (top_p is None or float(top_p) == 1.0)
           and (top_k is None or int(top_k) <= 0))
    if not raw:
        raise ValueError(
            f"ratio loss {config.loss_fn!r} needs raw sampling (temperature=1.0, top_p=1.0, no top_k) but got "
            f"temperature={temperature}, top_p={top_p}, top_k={top_k}. MinT's sampled logprobs do not include "
            "top-k / top-p filtering, so the importance ratio would be wrong. Sample raw, or set "
            "enforce_raw_sampling_for_ratio=False to accept the bias.")


def _sanitize_row(id_row: Sequence[Any], lp_row: Sequence[Any], width: int,
                  pad_logprob: float) -> tuple[list[int], list[float]]:
    if len(id_row) != len(lp_row) or len(id_row) > width:
        raise ValueError(f"malformed top-k row: {len(id_row)} ids, {len(lp_row)} logprobs, width {width}")
    live: dict[int, float] = {}
    for token, logprob in zip(id_row, lp_row, strict=True):
        value = float(logprob)
        if not math.isfinite(value) or value <= pad_logprob or token < 0 or int(token) != token:
            continue
        if value > LOGPROB_ROUNDING_EPS:
            raise ValueError(f"top-k logprob {value} for token {int(token)} is positive: not a log-probability")
        live.setdefault(int(token), min(value, 0.0))  # a repeated id keeps its first slot only
    need = width - len(live)
    if not need:
        return list(live), list(live.values())
    free = (token for token in range(width) if token not in live)
    return list(live) + [next(free) for _ in range(need)], list(live.values()) + [pad_logprob] * need


def _sanitize_packed(ids: PackedRows, lps: PackedRows, width: int, pad_logprob: float) -> tuple[PackedRows, PackedRows]:
    import numpy as np

    rows = len(ids)
    id_code = ids.typecode if ids.typecode in ("i", "q") else "i"
    lp_code = lps.typecode if lps.typecode in ("f", "d") else "f"
    if rows == 0 or width == 0:
        return PackedRows(id_code, rows, width), PackedRows(lp_code, rows, width)
    id_np_dtype = np.int32 if id_code == "i" else np.int64
    lp_np_dtype = np.float32 if lp_code == "f" else np.float64
    ids_np, lps_np = ids.to_numpy(id_np_dtype), lps.to_numpy(lp_np_dtype)
    live = np.isfinite(lps_np) & (lps_np > pad_logprob) & (ids_np >= 0)
    bad = live & (lps_np > LOGPROB_ROUNDING_EPS)
    if np.any(bad):
        r, c = np.argwhere(bad)[0]
        raise ValueError(f"top-k logprob {float(lps_np[r, c])} for token {int(ids_np[r, c])} is positive: "
                         "not a log-probability")
    if ids.width == width:  # the common case: rows that are already clean pass through vectorised
        distinct = np.all(np.diff(np.sort(ids_np, axis=1), axis=1) != 0, axis=1) if width > 1 else True
        dirty = np.flatnonzero(~(np.all(live, axis=1) & distinct))
        if len(dirty) == 0 and ids._dense and lps._dense and not np.any(lps_np > 0.0):
            return ids, lps
        ids_out = ids_np
        lps_out = np.minimum(lps_np, lp_np_dtype(0.0), out=lps_np)
    else:
        ids_out = np.empty((rows, width), dtype=id_np_dtype)
        lps_out = np.empty((rows, width), dtype=lp_np_dtype)
        dirty = range(rows)
    for index in dirty:
        ids_out[index], lps_out[index] = _sanitize_row(ids_np[index].tolist(), lps_np[index].tolist(), width,
                                                       pad_logprob)
    return PackedRows.from_numpy(ids_out, id_code), PackedRows.from_numpy(lps_out, lp_code)


def sanitize_topk_head(token_ids: Sequence[Sequence[int]], logprobs: Sequence[Sequence[float]], vocab_size: int,
                       pad_logprob: float = -99999.0, k: int | None = None) -> tuple[PackedRows, PackedRows]:
    """Top-k rows in the only encoding MinT accepts: ``[rows, k]``, all finite, no id repeated in a row.

    A slot is a pad when its logprob is not finite, is at or below ``pad_logprob`` (the SDK's sentinel),
    its id is negative or not an integer, or it repeats an id already seen in its row. Each pad becomes
    an unused token id below ``vocab_size`` (smallest first) with ``pad_logprob``: probability
    ``exp(-99999) = 0``, so the row's mass is unchanged. Rows shorter than ``k`` (including empty rows)
    are filled the same way.

    ``vocab_size`` only bounds the pad ids. A live candidate at or above it is kept: a model's vocabulary
    can be larger than ``len(tokenizer)``, and dropping such an id would silently change the head. A
    logprob up to ``LOGPROB_ROUNDING_EPS`` above 0 is float rounding and becomes 0.0; a larger one raises.
    """
    if not math.isfinite(pad_logprob):
        raise ValueError("pad_logprob must be finite: the MinT wire refuses -inf")
    if len(token_ids) != len(logprobs):
        raise ValueError(f"malformed top-k head: {len(token_ids)} id rows, {len(logprobs)} logprob rows")
    packed = isinstance(token_ids, PackedRows) and isinstance(logprobs, PackedRows)
    widest = token_ids.width if packed else max((len(row) for row in token_ids), default=0)
    width = k if k is not None else widest
    if width > vocab_size:
        raise ValueError(f"top-k width {width} exceeds vocab_size {vocab_size}: cannot pad with distinct ids")
    if packed:
        if token_ids.width != logprobs.width or widest > width:
            raise ValueError(f"malformed top-k head: {token_ids.width} ids, {logprobs.width} logprobs, width {width}")
        return _sanitize_packed(token_ids, logprobs, width, pad_logprob)
    id_buf, lp_buf = array("q"), array("d")
    for id_row, lp_row in zip(token_ids, logprobs, strict=True):
        row_ids, row_lps = _sanitize_row(id_row, lp_row, width, pad_logprob)
        id_buf.extend(row_ids)
        lp_buf.extend(row_lps)
    return PackedRows("q", len(token_ids), width, id_buf), PackedRows("d", len(token_ids), width, lp_buf)


def build_loss_fn_config(config: OffPolicyConfig) -> dict[str, float]:
    """The ``loss_fn_config`` for ``forward_backward``: only keys the chosen loss consumes, all numbers
    (the SDK writes numbers to both the legacy and the v2 config map; strings exist on v2 only)."""
    if config.loss_fn != "importance_sampling":
        return {"clip_low_threshold": float(config.clip_low_threshold),
                "clip_high_threshold": float(config.clip_high_threshold)}
    out: dict[str, float] = {}
    for name in ("mask_low", "mask_high", "truncate_at"):
        if getattr(config, name) is not None:
            out[name] = float(getattr(config, name))
    if config.score_centering:
        out["score_centering"] = 1.0
    return out


def resolve_loss_config(
    *,
    loss_fn: str = "importance_sampling",
    weighting: str | None = None,
    mask_low: float | None = None,
    mask_high: float | None = None,
    truncate_at: float | None = None,
    score_centering: bool = False,
    sc_k: int = 20,
    clip_low: float = 0.8,
    clip_high: float = 1.2,
) -> tuple[OffPolicyConfig, str]:
    """Build ``OffPolicyConfig`` using Fireworks defaults for MIS / TIS / SC and PPO / CISPO."""
    if loss_fn != "importance_sampling":
        if score_centering or weighting is not None or any(
            v is not None for v in (mask_low, mask_high, truncate_at)
        ):
            raise ValueError(
                f"--score-centering / --weighting / --mask-low / --mask-high / --truncate-at "
                f"apply to --loss-fn importance_sampling only, not {loss_fn!r}"
            )
        return OffPolicyConfig(
            loss_fn=loss_fn,
            clip_low_threshold=clip_low,
            clip_high_threshold=clip_high,
        ), "none"

    if weighting is None:
        if mask_low is not None or mask_high is not None:
            weighting = "mis"
        elif truncate_at is not None:
            weighting = "tis"
        elif score_centering:
            # Fireworks rl-custom-loss.md: score centering defaults to weighting="none".
            weighting = "none"
        else:
            weighting = "mis"

    if weighting == "none":
        if any(v is not None for v in (mask_low, mask_high, truncate_at)):
            raise ValueError("--weighting none cannot be combined with --mask-low / --mask-high / --truncate-at")
    elif weighting == "mis":
        if mask_low is None:
            mask_low = 0.5
        if mask_high is None:
            mask_high = 5.0
    elif weighting == "tis":
        if truncate_at is None:
            truncate_at = 2.0
    else:
        raise ValueError(f"unsupported weighting: {weighting!r}")

    topk = sc_k if score_centering else None
    return OffPolicyConfig(
        loss_fn="importance_sampling",
        mask_low=mask_low,
        mask_high=mask_high,
        truncate_at=truncate_at,
        score_centering=score_centering,
        topk_sample_logprobs=topk,
    ), weighting


def _segment_heads(trajectory: Trajectory, arrays: TokenArrays, config: OffPolicyConfig,
                   vocab_size: int | None) -> tuple[PackedRows, PackedRows]:
    """``sampler_topk_*`` for one segment: sanitised rows at supervised positions, pad rows elsewhere."""
    if vocab_size is None:
        raise ValueError("score_centering needs vocab_size to pad top-k rows with distinct token ids")
    width = int(config.topk_sample_logprobs or 0)
    if width > vocab_size:
        raise ValueError(f"top-k width {width} exceeds vocab_size {vocab_size}: cannot pad with distinct ids")
    id_buf: array | None = None
    lp_buf: array | None = None
    spans: list[tuple[int, int, int]] = []
    stored = 0
    for span in arrays.spans:
        if span.stale_masked or span.end == span.start:
            continue  # weight 0 or no token: the pad row is never read
        head = trajectory.turns[span.turn].topk_head
        if head is None:
            raise ValueError(f"{trajectory.rollout_id} turn {span.turn}: score_centering needs a top-k head "
                             "(sample with topk_sample_logprobs)")
        if len(head) != span.end - span.start:
            raise ValueError(f"{trajectory.rollout_id} turn {span.turn}: top-k head rows do not match response tokens")
        ids, lps = sanitize_topk_head(head.token_ids, head.logprobs, vocab_size, config.pad_logprob, k=width)
        if id_buf is None:
            id_buf = array(ids.typecode)
            lp_buf = array(lps.typecode)
        assert lp_buf is not None
        if ids.typecode != id_buf.typecode:
            id_buf = array("q", id_buf)
        if lps.typecode != lp_buf.typecode:
            lp_buf = array("d", lp_buf)
        id_buf.extend(ids.flat())
        lp_buf.extend(lps.flat())
        spans.append((span.start - 1, span.end - 1, stored))
        stored += span.end - span.start
    if id_buf is None or lp_buf is None:
        id_buf, lp_buf = array("i"), array("f")
    rows = len(arrays.full_tokens) - 1
    pad_ids = array(id_buf.typecode, range(width))
    pad_lps = array(lp_buf.typecode, [float(config.pad_logprob)]) * width
    return (PackedRows(id_buf.typecode, rows, width, id_buf, pad_ids, tuple(spans)),
            PackedRows(lp_buf.typecode, rows, width, lp_buf, pad_lps, tuple(spans)))


def build_rl_datums(trajectory: Trajectory, advantage: float, config: OffPolicyConfig, *,
                    token_weight: float = 1.0, vocab_size: int | None = None) -> list[RLDatum]:
    """One episode as next-token datums: one ``RLDatum`` per TITO segment, all sharing ``advantage``.

    For each segment ``model_input = full[:-1]`` and ``target_tokens = full[1:]``; ``weights`` are
    ``token_weight`` on policy tokens and 0.0 on prompt / observation tokens; ``advantages`` and
    ``logprobs`` (the behaviour logprobs) follow the same mask. A turn with ``stale_masked=True`` trains
    with weight 0. A segment without any supervised token yields no datum (an all-zero ``weights`` row has
    no gradient and is refused under score centering), so the result may be shorter than the number of
    segments, or empty.

    Raw sampling is checked first (``check_raw_sampling`` on ``trajectory.sampling_params``).
    """
    check_raw_sampling(config, trajectory.sampling_params)
    adv, weight = float(advantage), float(token_weight)
    if not (math.isfinite(adv) and math.isfinite(weight)):
        raise ValueError(f"{trajectory.rollout_id}: advantage and token_weight must be finite")
    datums: list[RLDatum] = []
    for segment_idx, arrays in enumerate(trajectory.iter_segments()):
        full = arrays.full_tokens
        if len(full) < 2 or arrays.action_mask[0] != 0:
            raise ValueError(f"{trajectory.rollout_id} segment {segment_idx}: a segment must start with at least "
                             "one prompt token")
        if not all(map(math.isfinite, arrays.behavior_logprobs)):
            raise ValueError(f"{trajectory.rollout_id}: non-finite behaviour logprob (the MinT wire would refuse it)")
        advantages, weights = [0.0] * (len(full) - 1), [0.0] * (len(full) - 1)
        for span in arrays.spans:
            if not span.stale_masked:  # target position i predicts full[i + 1]
                advantages[span.start - 1:span.end - 1] = [adv] * (span.end - span.start)
                weights[span.start - 1:span.end - 1] = [weight] * (span.end - span.start)
        if not any(weights):
            continue
        inputs: dict[str, Any] = {"target_tokens": full[1:], "logprobs": arrays.behavior_logprobs[1:],
                                  "advantages": advantages, "weights": weights}
        if config.score_centering:
            inputs["sampler_topk_token_ids"], inputs["sampler_topk_logprobs"] = _segment_heads(
                trajectory, arrays, config, vocab_size)
        datums.append(RLDatum(model_input=full[:-1], loss_fn_inputs=inputs, rollout_id=trajectory.rollout_id,
                              segment_idx=segment_idx))
    return datums


@dataclass(frozen=True)
class PreOptimGateResult:
    """Result of pre-optimizer safety checks on a ``forward_backward`` pass."""

    ok: bool
    reason: str | None
    kl: float
    unmasked_tokens: int
    total_tokens: int
    non_finite_count: int


def check_pre_optim_gate(
    datums: Sequence[Any],
    trainer_logprobs: Sequence[Sequence[float]],
    *,
    mask_low: float | None = None,
    mask_high: float | None = None,
    max_kl: float | None = None,
    check_kl: bool = True,
) -> PreOptimGateResult:
    """Verify finite logprobs, surviving MIS tokens, and (for lag=0) bounded KL before ``optim_step``."""
    low = -math.inf if mask_low is None else float(mask_low)
    high = math.inf if mask_high is None else float(mask_high)
    total = unmasked = non_finite = 0
    kl_sum = 0.0
    for datum, tr_lps in zip(datums, trainer_logprobs, strict=True):
        samp_lps = datum.loss_fn_inputs["logprobs"]
        weights = datum.loss_fn_inputs["weights"]
        for q, p, w in zip(samp_lps, tr_lps, weights, strict=True):
            if w <= 0:
                continue
            total += 1
            pf, qf = float(p), float(q)
            if not (math.isfinite(pf) and math.isfinite(qf)):
                non_finite += 1
                continue
            delta = pf - qf
            kl_sum -= delta
            ratio = math.exp(max(-LOG_RATIO_CLAMP, min(LOG_RATIO_CLAMP, delta)))
            if low <= ratio <= high:
                unmasked += 1
    if non_finite > 0:
        return PreOptimGateResult(
            False, f"non-finite trainer/sampler logprobs ({non_finite} tokens) before optim_step",
            math.nan, unmasked, total, non_finite,
        )
    if total == 0 or unmasked == 0:
        return PreOptimGateResult(
            False, f"zero unmasked MIS tokens ({unmasked}/{total}) before optim_step",
            0.0, unmasked, total, 0,
        )
    kl = kl_sum / total
    if check_kl and max_kl is not None and max_kl > 0 and kl > max_kl:
        return PreOptimGateResult(
            False, f"lag=0 train-infer KL {kl:.5f} exceeds circuit breaker {max_kl:.5f} before optim_step",
            kl, unmasked, total, 0,
        )
    return PreOptimGateResult(True, None, kl, unmasked, total, 0)


class RatioStats:
    """Running statistics of raw importance ratios (before TIS truncation) over supervised tokens."""

    def __init__(self, mask_low: float | None = None, mask_high: float | None = None):
        self.low = -math.inf if mask_low is None else mask_low
        self.high = math.inf if mask_high is None else mask_high
        self.count = self.masked = 0
        self.kl_sum = self.abs_sum = self.abs_max = 0.0
        self.ratio_sum = self.ratio_sq = self.ratio_max = 0.0

    def observe(self, delta: float) -> tuple[float, bool]:
        """Add one token with ``delta = log p_train - log q_sample``; return its ratio and MIS decision."""
        ratio = math.exp(max(-LOG_RATIO_CLAMP, min(LOG_RATIO_CLAMP, delta)))
        masked = ratio < self.low or ratio > self.high
        self.count += 1
        self.masked += masked
        self.kl_sum -= delta
        self.abs_sum += abs(delta)
        self.abs_max = max(self.abs_max, abs(delta))
        self.ratio_sum += ratio
        self.ratio_sq += ratio * ratio
        self.ratio_max = max(self.ratio_max, ratio)
        return ratio, masked

    def aggregate(self) -> dict[str, float]:
        n = self.count or 1
        ess = self.ratio_sum ** 2 / self.ratio_sq if self.count else 0.0
        return {
            "n_tokens": float(self.count), "kl_sample_train": self.kl_sum / n,
            "abs_logprob_diff_mean": self.abs_sum / n, "abs_logprob_diff_max": self.abs_max,
            "ess": ess, "ess_frac": ess / n, "ratio_mean": self.ratio_sum / n, "ratio_max": self.ratio_max,
            "mis_masked_frac": self.masked / n,
        }
