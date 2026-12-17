"""obs.records: the rollout row and the token audit row, as pure functions of a ``Trajectory``."""

from __future__ import annotations

import json
import math

import pytest

from mint_cookbook.obs.metrics import OffPolicyMetrics
from mint_cookbook.obs.records import DECIMALS, rollout_row, token_audit_row
from mint_cookbook.obs.run import RunWriter
from mint_cookbook.rl import algo
from mint_cookbook.rl.types import ModelCall, Outcome, Trajectory

SAMPLING = {"temperature": 1.0, "top_p": 1.0}


def single() -> Trajectory:
    return Trajectory.single_turn(
        "toy", "toy/0", prompt_ids=[1, 2, 3], response_ids=[4, 5], logprobs=[-0.5, -0.25],
        outcome=Outcome.verdict(1.0), policy_version=3, latency_s=1.5, thinking_closed=True,
        sampling_params=SAMPLING, tags={"kind": "single"})


def compacted() -> Trajectory:
    """Three calls: the second extends the first, the third does not (its prompt shares two tokens)."""
    calls = [ModelCall([1, 2, 3], [4, 5], [-0.1, -0.2], policy_version=1),
             ModelCall([1, 2, 3, 4, 5, 6], [7], [-0.3], policy_version=1),
             ModelCall([1, 2, 9, 9], [8, 8, 8], [-0.4, -0.5, -0.6], policy_version=2, stop_reason="length")]
    return Trajectory.from_calls(calls, rollout_id="agent/0", task_id="agent", outcome=Outcome.verdict(0.5),
                                 sampling_params=SAMPLING)


# ===== rollout_row =====


def test_a_single_turn_rollout_is_one_segment_with_one_turn():
    row = rollout_row(single(), step=7)
    assert (row["step"], row["task_id"], row["rollout_id"], row["group_id"]) == (7, "toy", "toy/0", "toy")
    assert row["outcome"] == {"status": "verdict", "detail": ""} and row["reward"] == 1.0
    assert (row["prompt_tokens"], row["response_tokens"], row["num_turns"], row["latency_s"]) == (3, 2, 1, 1.5)
    assert (row["min_policy_version"], row["max_policy_version"]) == (3, 3)
    assert (row["stop_reason"], row["truncated"], row["thinking_closed"]) == ("stop", False, True)
    assert row["tags"] == {"kind": "single"} and row["scores"] == {} and row["advantage"] is None
    (segment,) = row["segments"]
    assert segment["prefix_break"] is None and segment["num_tokens"] == 5 and segment["policy_versions"] == [3]
    assert segment["turns"] == [{"turn": 0, "policy_version": 3, "stop_reason": "stop", "thinking_closed": True,
                                 "stale_masked": False, "prompt_tokens": 3, "response_tokens": 2}]
    json.dumps(row)  # plain data


def test_text_and_token_ids_are_optional_because_they_are_what_makes_the_file_large():
    plain = rollout_row(single(), step=1)["segments"][0]["turns"][0]
    assert not {"prompt_ids", "response_ids", "prompt_text", "response_text"} & set(plain)
    full = rollout_row(single(), step=1, decode=lambda ids: " ".join(map(str, ids)), include_token_ids=True,
                       group_id="toy@1", advantage=0.5, scores={"strict_score": 1.0})
    turn = full["segments"][0]["turns"][0]
    assert (turn["prompt_ids"], turn["response_ids"]) == ([1, 2, 3], [4, 5])
    assert (turn["prompt_text"], turn["response_text"]) == ("1 2 3", "4 5")
    assert (full["group_id"], full["advantage"], full["scores"]) == ("toy@1", 0.5, {"strict_score": 1.0})


def test_a_multi_segment_rollout_lists_every_segment_and_says_where_the_prefix_broke():
    trajectory = compacted()
    row = rollout_row(trajectory, step=2)
    first, second = row["segments"]
    assert [turn["turn"] for turn in first["turns"]] == [0, 1] and [turn["turn"] for turn in second["turns"]] == [2]
    assert (first["num_tokens"], first["prompt_tokens"], first["response_tokens"]) == (7, 4, 3)
    assert first["prefix_break"] is None and first["policy_versions"] == [1] and not first["truncated"]
    # The third prompt [1, 2, 9, 9] shares two tokens with the seven the first segment held.
    assert second["prefix_break"] == {"shared_tokens": 2, "previous_tokens": 7, "prompt_tokens": 4}
    assert second["truncated"] and second["policy_versions"] == [2] and second["num_tokens"] == 7
    assert (row["min_policy_version"], row["max_policy_version"], row["truncated"]) == (1, 2, True)
    assert len(row["segments"]) == len(trajectory.iter_segments())
    assert sum(segment["num_tokens"] for segment in row["segments"]) == row["prompt_tokens"] + row["response_tokens"]


def test_a_stale_masked_turn_is_reported_on_its_turn_and_its_segment():
    trajectory = compacted()
    trajectory.turns[0].stale_masked = True
    first, second = rollout_row(trajectory, step=1)["segments"]
    assert first["stale_masked"] and first["turns"][0]["stale_masked"] and not first["turns"][1]["stale_masked"]
    assert not second["stale_masked"]


@pytest.mark.parametrize("status", ["infra_failure", "no_verdict"])
def test_a_failure_keeps_no_reward_and_no_segment(status):
    row = rollout_row(Trajectory.failed("toy", "toy/1", "sampler timed out", status), step=4)
    assert row["outcome"] == {"status": status, "detail": "sampler timed out"}
    assert row["reward"] is None and row["segments"] == [] and row["num_turns"] == 0
    assert (row["stop_reason"], row["thinking_closed"], row["truncated"]) == (None, None, False)


# ===== token_audit_row =====


def test_an_audit_row_lines_every_array_up_with_the_tokens_of_the_segment():
    trajectory = single()
    (datum,) = algo.build_rl_datums(trajectory, 2.0, algo.OffPolicyConfig())
    weights = datum.loss_fn_inputs["weights"]
    assert weights == [0.0, 0.0, 1.0, 1.0]  # datum-aligned: one entry per target
    trainer = [-3.0, -2.0, -0.5 + math.log(2.0), -0.25 + math.log(0.25)]
    row = token_audit_row(trajectory, 0, step=7, weights=weights, trainer_logprobs=trainer, mask_low=0.5,
                          mask_high=3.0, token_text=lambda token: f"<{token}>")
    assert (row["step"], row["rollout_id"], row["segment_index"], row["num_segments"]) == (7, "toy/0", 0, 1)
    assert row["token_ids"] == [1, 2, 3, 4, 5] and row["token_texts"] == ["<1>", "<2>", "<3>", "<4>", "<5>"]
    assert row["action_mask"] == [0, 0, 0, 1, 1]
    assert row["weights"] == [None, 0.0, 0.0, 1.0, 1.0]  # token 0 is predicted by nothing
    assert row["behavior_logprobs"] == [None, None, None, -0.5, -0.25]  # a prompt token was never sampled
    assert row["trainer_logprobs"][0] is None and row["trainer_logprobs"][1:3] == [-3.0, -2.0]
    assert row["ratios"][:3] == [None, None, None] and row["ratios"][3:] == pytest.approx([2.0, 0.25], abs=1e-4)
    assert row["mis_masked"] == [None, None, None, False, True]  # 0.25 is outside [0.5, 3.0]
    assert row["version_spans"] == [{"turn": 0, "policy_version": 3, "start": 3, "end": 5, "stale_masked": False}]
    assert (row["mask_low"], row["mask_high"]) == (0.5, 3.0)
    assert all(len(row[name]) == 5 for name in ("token_ids", "token_texts", "action_mask", "weights",
                                                 "behavior_logprobs", "trainer_logprobs", "ratios", "mis_masked"))


def test_an_audit_row_without_trainer_data_still_shows_tokens_versions_and_behaviour():
    row = token_audit_row(single(), 0, step=1)
    assert row["weights"] is None and row["trainer_logprobs"] is None and row["ratios"] is None
    assert row["mis_masked"] is None and row["token_texts"] is None
    assert row["behavior_logprobs"][3:] == [-0.5, -0.25]


def test_every_segment_of_a_multi_segment_rollout_gets_its_own_audit_row():
    trajectory = compacted()
    trajectory.turns[0].stale_masked = True
    rows = [token_audit_row(trajectory, index, step=1) for index in range(2)]
    assert [row["token_ids"] for row in rows] == [[1, 2, 3, 4, 5, 6, 7], [1, 2, 9, 9, 8, 8, 8]]
    assert [row["num_segments"] for row in rows] == [2, 2]
    assert rows[0]["version_spans"] == [
        {"turn": 0, "policy_version": 1, "start": 3, "end": 5, "stale_masked": True},
        {"turn": 1, "policy_version": 1, "start": 6, "end": 7, "stale_masked": False}]
    assert rows[1]["version_spans"] == [{"turn": 2, "policy_version": 2, "start": 4, "end": 7, "stale_masked": False}]


def test_the_ratio_is_clamped_like_the_loss_and_without_a_band_nothing_is_masked():
    row = token_audit_row(single(), 0, step=1, trainer_logprobs=[0.0, 0.0, -100.0, 50.0])
    assert row["ratios"][3] == pytest.approx(math.exp(-20.0), abs=1e-5) and row["ratios"][4] == pytest.approx(
        math.exp(20.0), rel=1e-6)
    assert row["mis_masked"][3:] == [False, False]


def test_a_token_that_already_has_weight_zero_is_not_counted_as_mis_masked():
    """The MIS band removes tokens from the loss. A stale-masked token was never in it, whatever its ratio."""
    trainer = [0.0, 0.0, -0.5 + math.log(0.1), -0.25 + math.log(0.1)]  # both ratios are 0.1: outside the band
    band = {"mask_low": 0.5, "mask_high": 2.0}
    row = token_audit_row(single(), 0, step=1, weights=[0.0, 0.0, 0.0, 1.0], trainer_logprobs=trainer, **band)
    assert row["ratios"][3:] == pytest.approx([0.1, 0.1], abs=1e-4) and row["mis_masked"][3:] == [False, True]
    without_weights = token_audit_row(single(), 0, step=1, trainer_logprobs=trainer, **band)
    assert without_weights["mis_masked"][3:] == [True, True]  # nothing says the token was left out


@pytest.mark.parametrize(("edge", "inside", "outside"), [
    (2.0, -1e-6, 1e-6),  # mask_high: a ratio just below 2 stays, one just above goes
    (0.5, 1e-6, -1e-6),  # mask_low: a ratio just above 0.5 stays, one just below goes
])
def test_a_ratio_on_the_edge_of_the_band_is_masked_exactly_when_the_offpolicy_metrics_mask_it(edge, inside, outside):
    """The band is applied to the logprobs as they are, and the row is rounded afterwards. Rounding to five
    decimals first moves these two ratios across the edge, each the wrong way."""
    band = {"mask_low": 0.5, "mask_high": 2.0}
    behavior = [-1.0, -1.000004 if edge > 1 else -0.999996]
    trainer = [behavior[0] + math.log(edge) + inside, behavior[1] + math.log(edge) + outside]
    trajectory = Trajectory.single_turn("toy", "toy/0", prompt_ids=[1, 2, 3], response_ids=[4, 5], logprobs=behavior,
                                        outcome=Outcome.verdict(1.0), policy_version=1, sampling_params=SAMPLING)
    row = token_audit_row(trajectory, 0, step=1, weights=[0.0, 0.0, 1.0, 1.0], trainer_logprobs=[0.0, 0.0, *trainer],
                          **band)
    assert row["mis_masked"][3:] == [False, True]

    exact = [algo.RatioStats(**band).observe(p - q) for q, p in zip(behavior, trainer, strict=True)]
    assert [masked for _, masked in exact] == row["mis_masked"][3:]
    assert row["ratios"][3:] == [round(ratio, DECIMALS) for ratio, _ in exact] == [edge, edge]
    metrics = OffPolicyMetrics(**band)
    metrics.add_sequence(behavior, trainer, [1.0, 1.0])
    assert metrics.aggregate()["rollout_corr/rollout_rs_masked_fraction"] == sum(row["mis_masked"][3:]) / 2 == 0.5

    # What is written is still rounded, and the rounded numbers alone would have given the opposite answer.
    assert row["behavior_logprobs"][3:] == [round(value, DECIMALS) for value in behavior] == [-1.0, -1.0]
    assert row["trainer_logprobs"][3:] == [round(value, DECIMALS) for value in trainer]
    rounded = [math.exp(p - q) for q, p in zip(row["behavior_logprobs"][3:], row["trainer_logprobs"][3:], strict=True)]
    assert [ratio < 0.5 or ratio > 2.0 for ratio in rounded] == [True, False]


def test_misaligned_arrays_and_unknown_segments_are_refused():
    with pytest.raises(ValueError, match="datum-aligned and needs 4"):
        token_audit_row(single(), 0, step=1, weights=[1.0] * 5)
    with pytest.raises(ValueError, match="datum-aligned and needs 4"):
        token_audit_row(single(), 0, step=1, trainer_logprobs=[0.0] * 3)
    with pytest.raises(ValueError, match="no segment 1"):
        token_audit_row(single(), 1, step=1)
    with pytest.raises(ValueError, match="no segment 0"):
        token_audit_row(Trajectory.failed("toy", "toy/1", "x"), 0, step=1)


def test_both_rows_go_through_the_writer_unchanged(tmp_path):
    writer = RunWriter(tmp_path)
    trajectory = compacted()
    writer.log_rollout(rollout_row(trajectory, step=1, include_token_ids=True))
    writer.log_token_audit(token_audit_row(trajectory, 1, step=1))
    logged = json.loads((tmp_path / "rollouts.jsonl").read_text())
    assert logged == json.loads(json.dumps(rollout_row(trajectory, step=1, include_token_ids=True)))
    audit = json.loads((tmp_path / "token_audit.jsonl").read_text())
    assert audit["token_ids"] == [1, 2, 9, 9, 8, 8, 8]  # `token_ids` is not a credential key: not scrubbed
