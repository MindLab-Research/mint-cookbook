"""obs.metrics: mergeable reductions and the single-name, slash-keyed step metrics."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

import mint_cookbook.obs as obs_package
from mint_cookbook.obs import metrics as metrics_module
from mint_cookbook.obs.metrics import (
    ROLLOUT_CORR_KEYS,
    TRAIN_INFER_MISMATCH_KEYS,
    AggregationType,
    Metric,
    MetricsAggregator,
    OffPolicyMetrics,
    compute_data_metrics,
    compute_offpolicy_metrics,
    compute_train_infer_mismatch,
    compute_val_metrics,
    reduce_metrics,
)
from mint_cookbook.rl.algo import OffPolicyConfig, build_rl_datums
from mint_cookbook.rl.types import ModelCall, Outcome, Trajectory
from mint_cookbook.runtime.client import PlainDatum

RAW = {"temperature": 1.0, "top_p": 1.0}

# ===== Metric / MetricsAggregator =====


@pytest.mark.parametrize(("rule", "expected"), [("mean", 2.0), ("sum", 6.0), ("min", 1.0), ("max", 3.0),
                                                ("last", 2.0)])
def test_each_aggregation_rule(rule, expected):
    metric = Metric(rule)
    for value in (1.0, 3.0, 2.0):
        metric.append(value)
    assert metric.aggregate() == expected and metric.aggregation is AggregationType(rule)


def test_a_weighted_mean_weighs_each_observation_by_its_population():
    metric = Metric("weighted_mean", 1.0, weight=10)
    metric.append(4.0, weight=30)
    metric.append(100.0, weight=0)  # an empty population contributes nothing
    assert metric.aggregate() == pytest.approx(3.25)


def test_merging_preserves_denominators_and_refuses_mixed_rules():
    left, right = Metric("mean", 1.0), Metric("mean")
    for value in (3.0, 5.0):
        right.append(value)
    left.merge(right)
    assert left.aggregate() == 3.0  # (1 + 3 + 5) / 3, not the mean of the two means
    left.merge(Metric("mean"))  # an empty metric changes nothing
    assert left.aggregate() == 3.0 and Metric("max").aggregate() == 0.0
    with pytest.raises(ValueError, match="incompatible aggregations"):
        left.merge(Metric("sum", 1.0))


@pytest.mark.parametrize(("build", "message"), [
    (lambda: Metric("mean", float("nan")), "finite numbers"),
    (lambda: Metric("mean", "1"), "finite numbers"),
    (lambda: Metric("mean", 1.0, weight=2.0), "only weighted_mean accepts weights"),
    (lambda: Metric("weighted_mean", 1.0, weight=-1.0), "finite and nonnegative"),
    (lambda: Metric("weighted_mean", weight=1.0), "weight requires a value"),
    (lambda: Metric("median"), "median"),
])
def test_bad_metric_input_is_refused(build, message):
    with pytest.raises(ValueError, match=message):
        build()


def test_the_aggregator_merges_windows_without_consuming_its_inputs():
    window = {"loss": Metric("weighted_mean", 2.0, weight=10), "tokens": Metric("sum", 10.0)}
    total = MetricsAggregator()
    total.add(window)
    total.add({"loss": Metric("weighted_mean", 4.0, weight=30), "tokens": Metric("sum", 30.0)})
    assert total.aggregate() == {"loss": pytest.approx(3.5), "tokens": 40.0}
    assert reduce_metrics(window) == {"loss": 2.0, "tokens": 10.0}  # the caller's metrics were copied, not shared
    other = MetricsAggregator()
    other.add({"tokens": Metric("sum", 2.0)})
    total.merge(other)
    assert total.aggregate()["tokens"] == 42.0
    total.reset()
    assert total.aggregate() == {}
    with pytest.raises(TypeError, match="expected a Metric"):
        total.add({"loss": 1.0})
    with pytest.raises(TypeError, match="nonempty strings"):
        reduce_metrics({"": Metric("sum", 1.0)})


# ===== rollout_corr/* =====


def test_on_policy_data_shows_no_drift():
    stats = OffPolicyMetrics(mask_low=0.5, mask_high=2.0)
    stats.add_sequence([0.0, -1.0, -2.0], [-9.0, -1.0, -2.0], [0.0, 1.0, 1.0])  # the prompt position is ignored
    out = stats.aggregate()
    assert sorted(out) == sorted(f"rollout_corr/{key}" for key in ROLLOUT_CORR_KEYS)
    assert out["rollout_corr/kl"] == 0.0 and out["rollout_corr/k3_kl"] == 0.0
    assert out["rollout_corr/chi2_token"] == pytest.approx(0.0) and out["rollout_corr/chi2_seq"] == pytest.approx(0.0)
    assert out["rollout_corr/rollout_is_mean"] == 1.0 and out["rollout_corr/rollout_is_std"] == 0.0
    assert out["rollout_corr/rollout_is_eff_sample_size"] == pytest.approx(1.0)
    assert out["rollout_corr/training_log_ppl"] == out["rollout_corr/rollout_log_ppl"] == pytest.approx(1.5)
    assert out["rollout_corr/training_ppl"] == pytest.approx(math.exp(1.5)) and out["rollout_corr/ppl_ratio"] == 1.0
    assert out["rollout_corr/rollout_rs_masked_fraction"] == 0.0


def test_drifted_tokens_are_counted_masked_and_truncated():
    delta = math.log(4.0)
    stats = OffPolicyMetrics(mask_low=0.5, mask_high=2.0, truncate_at=3.0)
    stats.add_sequence([-1.0, -1.0], [-1.0 + delta, -1.0], [1.0, 1.0])  # ratios 4 and 1
    stats.add_sequence([-1.0], [-1.0 - delta], [1.0])  # ratio 0.25
    out = stats.aggregate()
    assert out["rollout_corr/kl"] == pytest.approx(0.0)  # +delta and -delta cancel in the mean of -delta
    assert out["rollout_corr/k3_kl"] == pytest.approx((4 - delta - 1 + 0 + 0.25 + delta - 1) / 3) and \
        out["rollout_corr/k3_kl"] >= 0.0
    assert out["rollout_corr/rollout_is_max"] == 3.0  # TIS caps the applied weight
    assert out["rollout_corr/rollout_is_min"] == pytest.approx(0.25)
    assert out["rollout_corr/rollout_is_mean"] == pytest.approx((3 + 1 + 0.25) / 3)
    assert out["rollout_corr/rollout_is_ratio_fraction_high"] == pytest.approx(1 / 3)  # above truncate_at
    assert out["rollout_corr/rollout_is_ratio_fraction_low"] == pytest.approx(1 / 3)  # below mask_low
    assert out["rollout_corr/rollout_rs_masked_fraction"] == pytest.approx(2 / 3)
    assert out["rollout_corr/rollout_rs_seq_masked_fraction"] == 1.0
    assert out["rollout_corr/abs_logprob_diff_max"] == pytest.approx(delta)
    assert out["rollout_corr/log_ppl_diff_max"] == pytest.approx(delta)
    assert out["rollout_corr/log_ppl_diff_min"] == pytest.approx(-delta / 2)
    assert out["rollout_corr/rollout_is_catastrophic_token_fraction"] == 0.0


def test_default_thresholds_stale_sequences_and_whole_masked_sequences():
    stats = OffPolicyMetrics()
    assert (stats.upper, stats.lower, stats.cap) == (2.0, 0.5, math.inf)
    stats.add_sequence([-1.0], [-1.0], [1.0], stale=True)
    stats.add_sequence([-1.0], [-1.0], [1.0])
    stats.add_sequence([-1.0], [-1.0], [0.0])  # no supervised token: ignored
    assert stats.sequences == 2
    assert stats.aggregate()["rollout_corr/rollout_rs_seq_masked_fraction"] == 0.5
    assert stats.aggregate(fully_masked_sequences=2)["rollout_corr/rollout_rs_seq_masked_fraction"] == 0.75
    catastrophic = OffPolicyMetrics()
    catastrophic.add_sequence([-1.0, -1.0], [-1.0 + math.log(20), -1.0], [1.0, 1.0])
    assert catastrophic.aggregate()["rollout_corr/rollout_is_catastrophic_token_fraction"] == 0.5


def test_no_supervised_token_gives_zeros_and_misaligned_input_is_refused():
    assert OffPolicyMetrics().aggregate() == {f"rollout_corr/{key}": 0.0 for key in ROLLOUT_CORR_KEYS}
    with pytest.raises(ValueError, match="lengths must match"):
        OffPolicyMetrics().add_sequence([-1.0], [-1.0, -2.0], [1.0])


def test_offpolicy_metrics_from_datums_and_the_trainer_reply():
    trajectory = Trajectory.single_turn("t", "r", prompt_ids=[1, 2], response_ids=[7, 8], logprobs=[-1.0, -2.0],
                                        outcome=Outcome.verdict(1.0), sampling_params=RAW)
    datums = build_rl_datums(trajectory, 1.0, OffPolicyConfig())
    same = compute_offpolicy_metrics(datums, [[-5.0, -1.0, -2.0]])
    assert same["rollout_corr/kl"] == 0.0
    moved = compute_offpolicy_metrics(datums, [[-5.0, -0.5, -1.5]], mask_low=0.9, mask_high=1.1)
    assert moved["rollout_corr/kl"] == pytest.approx(-0.5) and moved["rollout_corr/rollout_rs_masked_fraction"] == 1.0
    with pytest.raises(ValueError):  # one reply row per datum
        compute_offpolicy_metrics(datums, [])


# ===== train_infer_mismatch/* =====


def mismatch_datum(logprobs, weights):
    return PlainDatum(model_input=[0] * len(logprobs), loss_fn_inputs={"logprobs": logprobs, "weights": weights})


def test_train_infer_mismatch_is_measured_on_the_supervised_tokens_only():
    datums = [mismatch_datum([-9.0, -1.0, -2.0], [0.0, 0.5, 0.5]), mismatch_datum([-3.0, -4.0], [1.0, 1.0])]
    deltas = (0.5, -0.5, 0.1, -0.3)  # the prompt token's 4.0 is not one of them
    out = compute_train_infer_mismatch(datums, [[-5.0, -0.5, -2.5], [-2.9, -4.3]])
    assert list(out) == [f"train_infer_mismatch/{key}" for key in TRAIN_INFER_MISMATCH_KEYS]
    assert all(isinstance(value, float) for value in out.values())
    assert out["train_infer_mismatch/tokens"] == 4.0
    assert out["train_infer_mismatch/kl"] == pytest.approx(-sum(deltas) / 4)
    assert out["train_infer_mismatch/k3_kl"] == pytest.approx(sum(math.exp(d) - d - 1 for d in deltas) / 4)
    assert out["train_infer_mismatch/abs_logp_diff"] == pytest.approx(1.4 / 4)
    assert out["train_infer_mismatch/max_abs_logp_diff"] == pytest.approx(0.5)
    assert out["train_infer_mismatch/ppl_ratio"] == pytest.approx((1.0 + math.exp(0.1)) / 2)  # per sequence
    assert out["train_infer_mismatch/mis_masked_fraction"] == 0.0  # no bound given: nothing is masked
    bounded = compute_train_infer_mismatch(datums, [[-5.0, -0.5, -2.5], [-2.9, -4.3]], mask_low=0.7, mask_high=1.2)
    assert bounded["train_infer_mismatch/mis_masked_fraction"] == 0.5  # exp(+-0.5) is outside, exp(-0.3) inside


def test_train_infer_mismatch_agrees_with_the_off_policy_metrics_it_reuses():
    datums = [mismatch_datum([-1.0, -2.0, -3.0], [1.0, 1.0, 1.0]), mismatch_datum([-0.5, -0.7], [0.0, 2.0])]
    answers = [[-1.2, -1.9, -3.4], [-9.0, -0.65]]
    out = compute_train_infer_mismatch(datums, answers, mask_low=0.5, mask_high=2.0)
    corr = compute_offpolicy_metrics(datums, answers, mask_low=0.5, mask_high=2.0)
    for ours, theirs in (("kl", "kl"), ("k3_kl", "k3_kl"), ("ppl_ratio", "ppl_ratio"),
                         ("max_abs_logp_diff", "abs_logprob_diff_max"),
                         ("mis_masked_fraction", "rollout_rs_masked_fraction")):
        assert out[f"train_infer_mismatch/{ours}"] == corr[f"rollout_corr/{theirs}"], ours


def test_the_p95_of_train_infer_mismatch_is_an_exact_sample_quantile():
    def p95(diffs):
        out = compute_train_infer_mismatch([mismatch_datum([-1.0] * len(diffs), [1.0] * len(diffs))],
                                           [[-1.0 - d for d in diffs]])
        return out["train_infer_mismatch/p95_abs_logp_diff"], out["train_infer_mismatch/max_abs_logp_diff"]

    hundredths = [k / 100 for k in range(1, 101)]  # 0.01 .. 1.00, shuffled below: the order does not matter
    assert p95(hundredths[::-1]) == (pytest.approx(0.95), pytest.approx(1.0))  # the 95th of 100, not 0.9505
    assert p95(hundredths[:20]) == (pytest.approx(0.19), pytest.approx(0.20))  # ceil(0.95 * 20) = 19th
    assert p95(hundredths[:21]) == (pytest.approx(0.20), pytest.approx(0.21))  # ceil(19.95) = 20th
    assert p95([0.3]) == (pytest.approx(0.3), pytest.approx(0.3))
    for n in range(1, 400):  # one outlier among n tokens is the p95 exactly while it is more than 5% of them
        assert p95(hundredths[:1] * (n - 1) + [5.0])[0] == pytest.approx(5.0 if 100 * (n - 1) < 95 * n else 0.01), n
    assert p95([0.0, 0.0, 7.0]) == (pytest.approx(7.0), pytest.approx(7.0))  # three tokens: the largest


def test_train_infer_mismatch_without_a_supervised_token_is_empty_not_zero():
    assert compute_train_infer_mismatch([], []) == {}
    assert compute_train_infer_mismatch([mismatch_datum([-1.0, -2.0], [0.0, 0.0])], [[-3.0, -4.0]]) == {}
    identical = compute_train_infer_mismatch([mismatch_datum([-1.0, -2.0], [0.0, 1.0])], [[-3.0, -2.0]])
    assert identical == {**{f"train_infer_mismatch/{key}": 0.0 for key in TRAIN_INFER_MISMATCH_KEYS},
                         "train_infer_mismatch/ppl_ratio": 1.0, "train_infer_mismatch/tokens": 1.0}
    with pytest.raises(ValueError):  # one reply row per datum
        compute_train_infer_mismatch([mismatch_datum([-1.0], [1.0])], [])
    with pytest.raises(ValueError):  # and one logprob per token
        compute_train_infer_mismatch([mismatch_datum([-1.0], [1.0])], [[-1.0, -2.0]])


def test_train_infer_mismatch_leaves_the_off_policy_keys_alone():
    assert obs_package.compute_train_infer_mismatch is compute_train_infer_mismatch
    assert obs_package.TRAIN_INFER_MISMATCH_KEYS == TRAIN_INFER_MISMATCH_KEYS
    assert len(ROLLOUT_CORR_KEYS) == 24 and len(TRAIN_INFER_MISMATCH_KEYS) == 8
    assert OffPolicyMetrics().aggregate() == {f"rollout_corr/{key}": 0.0 for key in ROLLOUT_CORR_KEYS}


# ===== critic/*, response_length/*, perf/* =====


def trajectory(reward, tokens=2, *, stop_reason="stop", cache_hit=0, prompt=(1, 2, 3)) -> Trajectory:
    return Trajectory.single_turn("t", f"r{reward}-{tokens}", prompt_ids=prompt, response_ids=[7] * tokens,
                                  logprobs=[-0.5] * tokens, outcome=Outcome.verdict(reward), stop_reason=stop_reason,
                                  prompt_cache_hit_tokens=cache_hit, sampling_params=RAW)


def test_data_metrics_cover_every_observed_rollout_and_score_only_graded_ones():
    multi = Trajectory.from_calls(
        [ModelCall([1, 2], [7, 8], [-0.1, -0.2], prompt_cache_hit_tokens=0),
         ModelCall([1, 2, 7, 8, 4], [9], [-0.3], prompt_cache_hit_tokens=3)],
        rollout_id="m", task_id="t", outcome=Outcome.verdict(0.0), sampling_params=RAW)
    observed = [trajectory(1.0, 4, stop_reason="length"), multi, Trajectory.failed("t", "f", "sandbox died")]
    row = compute_data_metrics(observed)
    assert (row["critic/rewards/mean"], row["critic/rewards/max"], row["critic/rewards/min"]) == (0.5, 1.0, 0.0)
    assert row["response_length/mean"] == pytest.approx((4 + 3 + 0) / 3) and row["response_length/min"] == 0.0
    assert row["response_length_non_aborted/mean"] == 3.5 and row["response_length_non_aborted/min"] == 3.0
    assert row["response/aborted_ratio"] == pytest.approx(1 / 3)
    assert row["response_length/clip_ratio"] == pytest.approx(1 / 3)
    assert row["response_length_non_aborted/clip_ratio"] == 0.5
    assert (row["num_turns/mean"], row["num_turns/max"]) == (1.5, 2.0)
    assert row["prompt_length/mean"] == 3.0  # 3 and (2 + 1): the failed rollout has no prompt
    assert row["perf/total_num_tokens"] == 3 + 4 + 3 + 3
    assert row["perf/prompt_cache_hit_ratio"] == pytest.approx(3 / 6)
    assert all(isinstance(value, float) for value in row.values())


def test_advantage_statistics_are_taken_over_supervised_tokens_only():
    datums = [PlainDatum([1, 2, 3], {"advantages": [0.0, 2.0, 2.0], "weights": [0.0, 1.0, 1.0]}),
              PlainDatum([1, 2], {"advantages": [0.0, -1.0], "weights": [0.0, 0.5]})]
    row = compute_data_metrics([trajectory(1.0)], datums)
    assert row["critic/advantages/mean"] == pytest.approx(1.0)
    assert (row["critic/advantages/max"], row["critic/advantages/min"]) == (2.0, -1.0)
    assert compute_data_metrics([trajectory(1.0)])["critic/advantages/mean"] == 0.0


def test_data_metrics_of_nothing_are_zeros():
    row = compute_data_metrics([])
    assert row["critic/rewards/mean"] == 0.0 and row["perf/total_num_tokens"] == 0.0
    assert row["perf/prompt_cache_hit_ratio"] == 0.0


# ===== val/* =====


def test_val_metrics_rename_the_summary_and_leave_out_empty_rates():
    summary = {"policy_version": 2, "num_total": 4, "num_graded": 3, "num_no_verdict": 1, "num_infra_failures": 0,
               "mean_reward": 0.5, "pass_at_1": 1 / 3, "avg_output_tokens": 12.0, "length_hit_rate": 0.0,
               "num_thinking_reported": 0, "thinking_closed_rate": None}
    assert compute_val_metrics(summary) == {
        "val/reward/mean": 0.5, "val/pass_at_1": pytest.approx(1 / 3), "val/response_length/mean": 12.0,
        "val/response_length/clip_ratio": 0.0, "val/num_total": 4.0, "val/num_graded": 3.0,
        "val/num_no_verdict": 1.0, "val/num_infra_failures": 0.0}
    assert compute_val_metrics({}) == {}


# ===== One name per metric, one module =====


def test_every_metric_key_is_slash_namespaced_and_there_is_no_alias_module():
    row = {**compute_data_metrics([trajectory(1.0)]), **OffPolicyMetrics().aggregate(),
           **compute_train_infer_mismatch([mismatch_datum([-1.0], [1.0])], [[-1.1]]),
           **compute_val_metrics({"mean_reward": 1.0})}
    assert all("/" in key for key in row)
    assert {key.split("/")[0] for key in row} == {"critic", "response_length", "response_length_non_aborted",
                                                  "response", "prompt_length", "num_turns", "perf", "rollout_corr",
                                                  "train_infer_mismatch", "val"}
    package_dir = Path(obs_package.__file__).parent
    assert sorted(path.name for path in package_dir.glob("*.py")) == ["__init__.py", "metrics.py", "records.py",
                                                                      "run.py", "sinks.py", "trace.py"]
    assert not (package_dir / "metrics").is_dir()
    assert not hasattr(metrics_module, "ALIASES") and not hasattr(metrics_module, "SHORT_KEYS")
