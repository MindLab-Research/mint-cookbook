"""rl.types: strict outcomes, multi-segment TITO trajectories, validated groups."""

from __future__ import annotations

import dataclasses

import pytest

from mint_cookbook.rl import types
from mint_cookbook.rl.types import (
    ActionSpan,
    ModelCall,
    Outcome,
    OutcomeStatus,
    RolloutGroup,
    RolloutRunner,
    TopKHead,
    Trajectory,
    Turn,
)
from mint_cookbook.runtime._packed import PackedRows

# ===== Outcome: a failure is never a score =====


def test_a_verdict_carries_a_finite_float_reward():
    assert Outcome.verdict(1).reward == 1.0 and isinstance(Outcome.verdict(1).reward, float)
    assert Outcome.verdict(0.0).reward == 0.0 and Outcome.verdict(-2.5, "penalty").detail == "penalty"
    assert Outcome("verdict", 0.5).status is OutcomeStatus.VERDICT


@pytest.mark.parametrize("reward", [None, float("nan"), float("inf"), float("-inf"), True, False, "1.0", [1.0]])
def test_a_verdict_without_a_finite_number_is_refused(reward):
    with pytest.raises(ValueError, match="a verdict needs a finite reward"):
        Outcome(OutcomeStatus.VERDICT, reward)


@pytest.mark.parametrize("status", [OutcomeStatus.NO_VERDICT, OutcomeStatus.INFRA_FAILURE])
def test_a_failure_cannot_carry_a_reward_not_even_zero(status):
    assert Outcome(status).reward is None
    with pytest.raises(ValueError, match="carries no reward"):
        Outcome(status, 0.0)


def test_outcome_is_frozen_and_rejects_an_unknown_status():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Outcome.no_verdict().reward = 0.0
    with pytest.raises(ValueError):
        Outcome("timeout")


def test_trajectory_reward_is_the_outcome_reward_and_cannot_drift():
    graded = Trajectory("t", "r", [], Outcome.verdict(0.25))
    assert (graded.reward, graded.is_verdict) == (0.25, True)
    failed = Trajectory.failed("t", "r", "sandbox died")
    assert (failed.reward, failed.is_verdict, failed.turns) == (None, False, [])
    assert failed.outcome.status is OutcomeStatus.INFRA_FAILURE and failed.outcome.detail == "sandbox died"
    assert Trajectory.failed("t", "r", "no answer", OutcomeStatus.NO_VERDICT).outcome.status is OutcomeStatus.NO_VERDICT
    with pytest.raises(AttributeError):
        graded.reward = 1.0  # a property: there is one place a reward lives


# ===== Fields the review removed stay removed =====


def test_no_tool_call_type_and_no_free_form_turn_fields():
    assert not hasattr(types, "ToolCall")
    turn_fields = {f.name for f in dataclasses.fields(Turn)}
    assert turn_fields == {"prompt_ids", "response_ids", "logprobs", "stop_reason", "policy_version", "topk_head",
                           "prompt_cache_hit_tokens", "latency_s", "thinking_closed", "starts_segment",
                           "stale_masked"}
    assert {f.name for f in dataclasses.fields(Trajectory)} == {"task_id", "rollout_id", "turns", "outcome",
                                                                "sampling_params", "tags"}


# ===== TopKHead =====


def test_topk_head_packs_nested_rows_and_refuses_ragged_or_mismatched_ones():
    head = TopKHead([[5, 9], [7, 3]], [[-0.1, -2.0], [-0.2, -3.0]])
    assert isinstance(head.token_ids, PackedRows) and isinstance(head.logprobs, PackedRows)
    assert len(head) == 2 and head.token_ids[1] == [7, 3] and head.token_ids.typecode == "q"
    packed = PackedRows("q", 1, 2)
    assert TopKHead(packed, PackedRows("d", 1, 2)).token_ids is packed
    assert len(TopKHead([], [])) == 0
    with pytest.raises(ValueError, match="same width"):
        TopKHead([[5, 9], [7]], [[-0.1, -2.0], [-0.2]])
    with pytest.raises(ValueError, match=r"token_ids is \[2, 2\] but logprobs is \[1, 2\]"):
        TopKHead([[5, 9], [7, 3]], [[-0.1, -2.0]])


# ===== Segments =====


def single(prompt=(1, 2, 3), response=(7, 8), **kwargs) -> Trajectory:
    return Trajectory.single_turn("t", "r", prompt_ids=prompt, response_ids=response,
                                  logprobs=[-0.5] * len(response), outcome=Outcome.verdict(1.0), **kwargs)


def test_a_single_turn_trajectory_is_one_segment():
    trajectory = single(policy_version=3, sampling_params={"temperature": 1.0}, tags={"split": "train"})
    arrays = trajectory.to_token_arrays()
    assert arrays.full_tokens == [1, 2, 3, 7, 8] and arrays.action_mask == [0, 0, 0, 1, 1]
    assert arrays.behavior_logprobs == [0.0, 0.0, 0.0, -0.5, -0.5]
    assert arrays.spans == [ActionSpan(turn=0, version=3, start=3, end=5)]
    assert (trajectory.num_prompt_tokens, trajectory.num_action_tokens) == (3, 2)
    assert (trajectory.min_policy_version, trajectory.max_policy_version) == (3, 3)
    assert trajectory.sampling_params == {"temperature": 1.0} and trajectory.tags == {"split": "train"}


def test_append_only_calls_form_one_segment_storing_only_the_new_tokens():
    calls = [ModelCall([1, 2], [7, 8], [-0.1, -0.2], policy_version=1),
             ModelCall([1, 2, 7, 8, 4, 5], [9], [-0.3], policy_version=2, stop_reason="length")]
    trajectory = Trajectory.from_calls(calls, rollout_id="r", task_id="t", outcome=Outcome.verdict(1.0))
    assert [turn.prompt_ids for turn in trajectory.turns] == [[1, 2], [4, 5]]
    assert [turn.starts_segment for turn in trajectory.turns] == [False, False]
    arrays = trajectory.to_token_arrays()
    assert arrays.full_tokens == [1, 2, 7, 8, 4, 5, 9] and arrays.action_mask == [0, 0, 1, 1, 0, 0, 1]
    assert arrays.spans == [ActionSpan(0, 1, 2, 4), ActionSpan(1, 2, 6, 7)]
    assert (trajectory.min_policy_version, trajectory.max_policy_version) == (1, 2)
    assert trajectory.turns[1].stop_reason == "length"


def test_a_prompt_that_does_not_extend_the_previous_tokens_starts_a_new_segment():
    """Context compaction, rewritten history, a template that drops earlier reasoning: never joined."""
    calls = [ModelCall([1, 2], [7, 8], [-0.1, -0.2]),
             ModelCall([1, 2, 7, 8, 4], [9], [-0.3]),  # extends: same segment
             ModelCall([1, 6, 4], [5, 5], [-0.4, -0.5]),  # compacted: new segment, full prompt kept
             ModelCall([1, 6, 4, 5, 5, 3], [2], [-0.6])]
    trajectory = Trajectory.from_calls(calls, rollout_id="r", task_id="t", outcome=Outcome.verdict(0.0))
    assert [turn.starts_segment for turn in trajectory.turns] == [False, False, True, False]
    assert trajectory.turns[2].prompt_ids == [1, 6, 4]
    first, second = trajectory.iter_segments()
    assert first.full_tokens == [1, 2, 7, 8, 4, 9] and second.full_tokens == [1, 6, 4, 5, 5, 3, 2]
    assert [span.turn for span in first.spans] == [0, 1] and [span.turn for span in second.spans] == [2, 3]
    assert second.spans[0] == ActionSpan(2, 0, 3, 5) and second.action_mask == [0, 0, 0, 1, 1, 0, 1]
    assert trajectory.num_action_tokens == 6 and trajectory.num_prompt_tokens == 2 + 1 + 3 + 1
    with pytest.raises(ValueError, match="has 2 TITO segments"):
        trajectory.to_token_arrays()


def test_a_shorter_prompt_that_only_shares_a_prefix_is_a_new_segment():
    calls = [ModelCall([1, 2, 3], [7], [-0.1]), ModelCall([1, 2, 3], [8], [-0.2])]  # the response was dropped
    trajectory = Trajectory.from_calls(calls, rollout_id="r", task_id="t", outcome=Outcome.verdict(1.0))
    assert trajectory.turns[1].starts_segment and len(trajectory.iter_segments()) == 2


def test_from_calls_refuses_an_empty_prompt_and_accepts_no_calls():
    with pytest.raises(ValueError, match="call 0: empty prompt"):
        Trajectory.from_calls([ModelCall([], [1], [-0.1])], rollout_id="r", task_id="t", outcome=Outcome.verdict(1.0))
    empty = Trajectory.from_calls([], rollout_id="r", task_id="t", outcome=Outcome.no_verdict("no calls"))
    assert empty.iter_segments() == []
    with pytest.raises(ValueError, match="has 0 TITO segments"):
        empty.to_token_arrays()


def test_stale_turns_keep_their_tokens_and_are_flagged_on_the_span():
    trajectory = single()
    trajectory.turns.append(Turn([4], [9, 9], [-0.1, -0.2], policy_version=5, stale_masked=True))
    arrays = trajectory.to_token_arrays()
    assert arrays.full_tokens == [1, 2, 3, 7, 8, 4, 9, 9]
    assert [span.stale_masked for span in arrays.spans] == [False, True]


def test_logprobs_must_align_with_the_response_tokens():
    trajectory = single()
    trajectory.turns[0].logprobs = [-0.5]
    with pytest.raises(ValueError, match="turn 0: 1 logprobs for 2 response tokens"):
        trajectory.iter_segments()


# ===== RolloutGroup =====


def member(task_id: str, rollout_id: str, version: int = 0) -> Trajectory:
    return Trajectory.single_turn(task_id, rollout_id, prompt_ids=[1], response_ids=[2], logprobs=[-0.1],
                                  outcome=Outcome.verdict(1.0), policy_version=version)


def test_a_group_holds_rollouts_of_one_task_with_unique_ids():
    group = RolloutGroup("g", "t", [member("t", "a", 2), member("t", "b", 4)])
    assert (group.min_policy_version, group.max_policy_version) == (2, 4)
    with pytest.raises(ValueError, match="rewards of different tasks are not comparable"):
        RolloutGroup("g", "t", [member("t", "a"), member("other", "b")])
    with pytest.raises(ValueError, match=r"repeats rollout id\(s\) \['a'\]"):
        RolloutGroup("g", "t", [member("t", "a"), member("t", "a")])
    assert RolloutGroup("g", "t", []).min_policy_version == 0


def test_rollout_runner_is_a_structural_protocol():
    class Runner:
        async def run(self, task, sampler, policy_version, rollout_idx):
            return member(task.task_id, "r")

    assert isinstance(Runner(), RolloutRunner) and not isinstance(object(), RolloutRunner)
