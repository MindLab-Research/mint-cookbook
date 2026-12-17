"""obs.viewer.diagnostics: each rule fires on its signal, and stays quiet without it."""

from __future__ import annotations

import pytest

from mint_cookbook.obs.viewer import diagnostics
from mint_cookbook.obs.viewer.diagnostics import diagnose


def rollout(step: int, status: str = "verdict", **fields) -> dict:
    return {"step": step, "status": status, "num_segments": 1, "truncated": False, "thinking_closed": None, **fields}


def group(step: int, zero_variance: bool | None) -> dict:
    return {"step": step, "zero_variance": zero_variance}


def rules(findings: list[dict]) -> list[str]:
    return [finding["rule"] for finding in findings]


def test_a_healthy_run_and_an_empty_run_raise_nothing():
    healthy = {1: {"response_length/clip_ratio": 0.1, "rollout_corr/k3_kl": 0.01, "train_infer_mismatch/k3_kl": 0.004,
                   "rollout_corr/rollout_is_eff_sample_size": 0.9, "rollout_corr/rollout_rs_masked_fraction": 0.02,
                   "timing_s/publish": 1.0, "timing_s/step": 10.0}}
    assert diagnose(healthy, [rollout(1) for _ in range(8)], [group(1, False), group(1, True), group(1, None)]) == []
    assert diagnose({}, [], []) == []
    assert diagnose({1: {"loss": 2.0}, 2: {"loss": 1.0}}, [], []) == []  # an SFT run


def test_zero_variance_counts_only_comparable_groups():
    found = diagnose({}, [], [group(1, True), group(1, True), group(1, False), group(1, None), group(2, False)])
    (finding,) = found
    assert finding["rule"] == "zero_variance" and finding["steps"] == [1] and finding["severity"] == "warn"
    assert finding["value"] == pytest.approx(2 / 3) and "67%" in finding["detail"]
    assert diagnose({}, [], [group(1, True), group(1, False)]) == []  # exactly half is not "more than half"
    assert diagnose({}, [], [group(1, None)] * 5) == []


def test_truncation_prefers_the_logged_clip_ratio_and_falls_back_to_the_rollouts():
    logged = diagnose({3: {"response_length/clip_ratio": 0.45}}, [rollout(3)], [])
    assert rules(logged) == ["truncation"] and logged[0]["metric"] == "response_length/clip_ratio"
    counted = diagnose({}, [rollout(4, truncated=True), rollout(4, truncated=True), rollout(4)], [])
    assert rules(counted) == ["truncation"] and counted[0]["steps"] == [4] and counted[0]["severity"] == "error"
    assert diagnose({3: {"response_length/clip_ratio": 0.1}}, [rollout(3, truncated=True)], []) == []


def test_off_policy_drift_and_the_mis_mask_read_the_rollout_corr_metrics():
    found = diagnose({1: {"rollout_corr/k3_kl": 0.02}, 2: {"rollout_corr/k3_kl": 0.08},
                      3: {"rollout_corr/rollout_is_eff_sample_size": 0.2,
                          "rollout_corr/rollout_rs_masked_fraction": 0.15}}, [], [])
    by_metric = {finding["metric"]: finding for finding in found}
    assert by_metric["rollout_corr/k3_kl"]["steps"] == [2] and by_metric["rollout_corr/k3_kl"]["severity"] == "warn"
    ess = by_metric["rollout_corr/rollout_is_eff_sample_size"]
    assert ess["rule"] == "off_policy" and ess["severity"] == "error" and ess["value"] == 0.2  # below half of 0.5
    assert by_metric["rollout_corr/rollout_rs_masked_fraction"]["rule"] == "mis_masked"


def test_infrastructure_failures_tito_breaks_and_open_reasoning_are_shares_of_a_step():
    rollouts = ([rollout(1, "infra_failure") for _ in range(2)] + [rollout(1) for _ in range(8)]
                + [rollout(2, num_segments=2) for _ in range(3)] + [rollout(2) for _ in range(5)]
                + [rollout(3, thinking_closed=False) for _ in range(3)] + [rollout(3, thinking_closed=True)]
                + [rollout(3) for _ in range(20)])  # those that do not report thinking are not in the share
    found = {finding["rule"]: finding for finding in diagnose({}, rollouts, [])}
    assert set(found) == {"infra_failure", "tito_break", "thinking_unclosed"}
    assert found["infra_failure"]["steps"] == [1] and found["infra_failure"]["value"] == pytest.approx(0.2)
    assert found["tito_break"]["steps"] == [2] and found["tito_break"]["severity"] == "info"
    assert found["thinking_unclosed"]["steps"] == [3] and found["thinking_unclosed"]["value"] == 0.75
    assert diagnose({}, [rollout(1, "infra_failure")] + [rollout(1)] * 9, []) == []  # exactly 10% is allowed


def test_publish_overhead_is_a_share_of_the_step():
    found = diagnose({1: {"timing_s/publish": 4.0, "timing_s/step": 10.0},
                      2: {"timing_s/publish": 1.0, "timing_s/step": 10.0}, 3: {"timing_s/publish": 5.0}}, [], [])
    assert rules(found) == ["publish_overhead"] and found[0]["steps"] == [1] and found[0]["severity"] == "info"


def test_findings_are_ordered_by_severity_then_first_step_and_list_a_bounded_number_of_steps():
    metrics = {step: {"response_length/clip_ratio": 0.4} for step in range(1, 61)}
    metrics[5]["timing_s/publish"], metrics[5]["timing_s/step"] = 9.0, 10.0  # 90%: info raised to warn
    rollouts = [rollout(2, "infra_failure")] * 9 + [rollout(2)]
    found = diagnose(metrics, rollouts, [])
    assert [(finding["rule"], finding["severity"], finding["first_step"]) for finding in found] == [
        ("infra_failure", "error", 2), ("truncation", "warn", 1), ("publish_overhead", "warn", 5)]
    truncation = found[1]
    assert truncation["num_steps"] == 60 and len(truncation["steps"]) == diagnostics.STEPS_LISTED
    assert all(finding["severity"] in diagnostics.SEVERITIES for finding in found)
    assert all(isinstance(finding["title"], str) and finding["detail"] for finding in found)


# ===== The same-weights mismatch, and where each finding points =====


def test_train_infer_mismatch_is_a_rule_of_its_own_with_its_own_thresholds():
    name = "train_infer_mismatch/k3_kl"
    assert diagnostics.MISMATCH_K3_KL_MAX < diagnostics.K3_KL_MAX  # same weights: far less room than an update gets
    assert diagnose({1: {name: 0.01}, 2: {name: 0.0004}}, [], []) == []  # exactly the threshold is allowed
    (warn,) = diagnose({1: {name: 0.004}, 2: {name: 0.0121}, 3: {name: 0.02}}, [], [])
    assert (warn["rule"], warn["severity"]) == ("train_infer_mismatch", "warn")  # 0.02 is not above twice 0.01
    assert (warn["steps"], warn["value"]) == ([2, 3], 0.02)
    assert (warn["metric"], warn["threshold"]) == (name, 0.01) and diagnostics.MISMATCH_K3_KL_MAX == 0.01
    (error,) = diagnose({5: {name: 0.0201}}, [], [])  # above 0.02: twice the threshold
    assert error["severity"] == "error" and "0.0201" in error["detail"]
    assert error["drill"] == {"tab": "audit", "step": 5, "filter": {"mode": "drift"}}
    # The text says what it is: the same weights disagreeing, which publishing more often does not fix.
    assert "same weights" in error["title"] and "same weights" in error["detail"]
    assert "not policy lag" in error["detail"] and "publishing more often does not lower it" in error["detail"]
    # It is independent of the rollout KL, which includes policy lag and has a looser threshold.
    assert rules(diagnose({1: {name: 0.012, "rollout_corr/k3_kl": 0.03}}, [], [])) == ["train_infer_mismatch"]
    lagging = diagnose({1: {name: 0.001, "rollout_corr/k3_kl": 0.08}}, [], [])
    assert rules(lagging) == ["off_policy"] and "same weights" not in lagging[0]["detail"]
    both = diagnose({1: {name: 0.03, "rollout_corr/k3_kl": 0.2}}, [], [])
    assert sorted(rules(both)) == ["off_policy", "train_infer_mismatch"]
    assert {finding["metric"] for finding in both} == {"rollout_corr/k3_kl", name}
    for odd in (None, "0.5", True, float("nan")):  # nothing checks a row's types: only a number past it fires
        assert diagnose({1: {name: odd}}, [], []) == []


def test_every_finding_says_where_to_look_next():
    metrics = {1: {"response_length/clip_ratio": 0.4, "rollout_corr/k3_kl": 0.06},
               2: {"response_length/clip_ratio": 0.9, "rollout_corr/k3_kl": 0.2,
                   "rollout_corr/rollout_is_eff_sample_size": 0.3, "rollout_corr/rollout_rs_masked_fraction": 0.2,
                   "train_infer_mismatch/k3_kl": 0.05, "timing_s/publish": 6.0, "timing_s/step": 10.0},
               3: {"response_length/clip_ratio": 0.9, "rollout_corr/rollout_is_eff_sample_size": 0.45}}
    rollouts = ([rollout(4, "infra_failure")] * 5 + [rollout(4)] * 5 + [rollout(5, num_segments=2)] * 3 + [rollout(5)]
                + [rollout(6, thinking_closed=False)] * 3)
    found = diagnose(metrics, rollouts, [group(7, True), group(7, True), group(7, False)])
    assert {(finding["rule"], finding["metric"]): finding["drill"] for finding in found} == {
        ("zero_variance", None): {"tab": "trajectories", "step": 7, "filter": {"group": True}},
        ("truncation", "response_length/clip_ratio"): {"tab": "trajectories", "step": 2,  # the first of the worst
                                                       "filter": {"flag": "truncated"}},
        ("off_policy", "rollout_corr/k3_kl"): {"tab": "audit", "step": 2, "filter": {"mode": "drift"}},
        ("off_policy", "rollout_corr/rollout_is_eff_sample_size"): {"tab": "audit", "step": 2,
                                                                    "filter": {"mode": "ratio"}},
        ("mis_masked", "rollout_corr/rollout_rs_masked_fraction"): {"tab": "audit", "step": 2,
                                                                    "filter": {"mode": "ratio"}},
        ("train_infer_mismatch", "train_infer_mismatch/k3_kl"): {"tab": "audit", "step": 2,
                                                                 "filter": {"mode": "drift"}},
        ("infra_failure", None): {"tab": "trajectories", "step": 4, "filter": {"status": "infra_failure"}},
        ("tito_break", None): {"tab": "trajectories", "step": 5, "filter": {"breaks": True}},
        ("thinking_unclosed", None): {"tab": "trajectories", "step": 6, "filter": {"flag": "think_open"}},
        ("publish_overhead", "timing_s/publish"): {"tab": "timeline", "step": 2, "filter": {}},
    }
    for finding in found:  # the step it points at is one it fired on, and the tab is one the viewer has
        assert finding["drill"]["step"] in finding["steps"], finding["rule"]
        assert finding["drill"]["tab"] in ("trajectories", "audit", "timeline")


def test_zero_variance_reads_training_groups_only_and_the_other_rules_still_read_evaluations():
    """Equal rewards in an evaluation are not a missing gradient. A cut answer in one is still a cut answer."""
    def graded(step: int, name: str, **tags) -> list[dict]:
        return [rollout(step, group_id=name, tags=tags, truncated=True, thinking_closed=False) for _ in range(4)]

    flat = lambda step, name: {**group(step, True), "group_id": name}  # noqa: E731
    tagged = graded(2, "eval-a", phase="eval") + graded(2, "eval-b", split="test")
    assert rules(diagnose({}, tagged, [flat(2, "eval-a"), flat(2, "eval-b")])) == ["truncation", "thinking_unclosed"]
    baseline = graded(0, "base")  # step 0 is the baseline evaluation, tagged or not
    assert "zero_variance" not in rules(diagnose({}, baseline, [flat(0, "base")]))
    untagged = graded(3, "probe")
    assert "zero_variance" in rules(diagnose({}, untagged, [flat(3, "probe")]))
    found = diagnose({}, untagged, [flat(3, "probe")], untrained={3})  # the caller knows step 3 did not train
    assert rules(found) == ["truncation", "thinking_unclosed"]
    varied = {**group(2, False), "group_id": "train-b"}
    mixed = diagnose({}, tagged + graded(2, "train-a") + graded(2, "train-b"),
                     [flat(2, "eval-a"), flat(2, "eval-b"), flat(2, "train-a"), varied])
    assert "zero_variance" not in rules(mixed)  # one training group in two: not more than half
    alarm = diagnose({}, tagged + graded(2, "train-a"), [flat(2, "eval-a"), flat(2, "train-a")])
    (finding,) = [item for item in alarm if item["rule"] == "zero_variance"]
    assert finding["value"] == 1.0 and finding["steps"] == [2]
