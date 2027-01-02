"""rl.algo.minibatch: mini-batch splitting and the three token reductions."""

from __future__ import annotations

import pytest

from mint_cookbook.rl.algo import (
    GroupAdvantages,
    OffPolicyConfig,
    build_minibatch_datums,
    compute_group_advantages,
    split_minibatches,
    warmup_learning_rate,
)
from mint_cookbook.rl.types import ModelCall, Outcome, RolloutGroup, Trajectory

RAW = {"temperature": 1.0, "top_p": 1.0}
CONFIG = OffPolicyConfig()


def episode(rollout_id: str, reward, n_tokens: int = 2) -> Trajectory:
    outcome = Outcome.no_verdict() if reward is None else Outcome.verdict(reward)
    return Trajectory.single_turn("t", rollout_id, prompt_ids=[1, 2], response_ids=[7] * n_tokens,
                                  logprobs=[-0.5] * n_tokens, outcome=outcome, sampling_params=RAW)


def segmented(rollout_id: str, reward: float) -> Trajectory:
    """Two segments with 3 and 5 action tokens: 8 supervised tokens in one episode."""
    calls = [ModelCall([1, 2], [7, 8], [-0.1, -0.2]), ModelCall([1, 2, 7, 8, 4], [9], [-0.3]),
             ModelCall([1, 6], [5] * 5, [-0.4] * 5)]
    return Trajectory.from_calls(calls, rollout_id=rollout_id, task_id="t", outcome=Outcome.verdict(reward),
                                 sampling_params=RAW)


def member(trajectories, advantages) -> tuple[RolloutGroup, GroupAdvantages]:
    return RolloutGroup("g", "t", trajectories), GroupAdvantages(list(advantages), False, 0.0, 1.0)


def weights(datum) -> list[float]:
    return datum.loss_fn_inputs["weights"]


# ===== split_minibatches =====


def test_split_is_seeded_balanced_and_complete():
    items = list(range(13))
    batches = split_minibatches(items, 4, seed=0)
    assert sorted(len(batch) for batch in batches) == [3, 3, 3, 4]
    assert sorted(item for batch in batches for item in batch) == items
    assert batches == split_minibatches(items, 4, seed=0) and batches != split_minibatches(items, 4, seed=1)
    assert items == list(range(13))  # the input is not shuffled in place


def test_split_edge_cases():
    assert split_minibatches([], 4, seed=0) == []
    assert [len(b) for b in split_minibatches([1, 2, 3], 8, seed=0)] == [3]
    assert [len(b) for b in split_minibatches([1, 2, 3], 1, seed=0)] == [1, 1, 1]
    with pytest.raises(ValueError, match="at least 1"):
        split_minibatches([1], 0, seed=0)


# ===== build_minibatch_datums =====


def test_raw_reduction_weighs_every_supervised_token_one():
    datums = build_minibatch_datums([member([episode("a", 1.0, 2), episode("b", 0.0, 4)], [1.0, -1.0])], CONFIG)
    assert [d.rollout_id for d in datums] == ["a", "b"]
    assert weights(datums[0]) == [0.0, 1.0, 1.0] and weights(datums[1]) == [0.0, 1.0, 1.0, 1.0, 1.0]
    assert datums[1].loss_fn_inputs["advantages"] == [0.0, -1.0, -1.0, -1.0, -1.0]


def test_token_mean_normalises_over_the_whole_episode_across_its_segments():
    datums = build_minibatch_datums([member([segmented("a", 1.0), episode("b", 0.0, 2)], [1.0, -1.0])], CONFIG,
                                    token_reduction="token_mean")
    first, second, short = datums
    assert [(d.rollout_id, d.segment_idx) for d in datums] == [("a", 0), ("a", 1), ("b", 0)]
    assert weights(first) == pytest.approx([0.0, 1 / 8, 1 / 8, 0.0, 1 / 8])  # 8 = 3 + 5, not this segment's 3
    assert weights(second) == pytest.approx([0.0] + [1 / 8] * 5)
    assert sum(weights(first)) + sum(weights(second)) == pytest.approx(1.0)  # every episode weighs 1
    assert sum(weights(short)) == pytest.approx(1.0)


def test_seq_mean_token_mean_weighs_episodes_equally_and_sums_to_one():
    datums = build_minibatch_datums(
        [member([segmented("a", 1.0), episode("b", 0.0, 2)], [1.0, -1.0])],
        CONFIG,
        token_reduction="seq_mean_token_mean",
    )
    first, second, short = datums
    assert sum(weights(first)) + sum(weights(second)) == pytest.approx(0.5)
    assert sum(weights(short)) == pytest.approx(0.5)
    assert sum(sum(weights(d)) for d in datums) == pytest.approx(1.0)
    assert weights(first) == pytest.approx([0.0, 1 / 16, 1 / 16, 0.0, 1 / 16])
    assert weights(short) == pytest.approx([0.0, 1 / 4, 1 / 4])


def test_batch_token_mean_normalises_over_the_whole_mini_batch():
    members = [member([segmented("a", 1.0), episode("b", 0.0, 2)], [1.0, -1.0]),
               member([episode("c", 1.0, 6)], [0.5])]
    datums = build_minibatch_datums(members, CONFIG, token_reduction="batch_token_mean")
    total = 8 + 2 + 6
    assert sum(sum(weights(d)) for d in datums) == pytest.approx(1.0)
    assert all(w == pytest.approx(1 / total) for d in datums for w in weights(d) if w)


def test_stale_tokens_do_not_count_in_either_denominator():
    stale = segmented("a", 1.0)
    stale.turns[2].stale_masked = True  # the 5-token segment is gone: 3 supervised tokens remain
    for reduction, expected in (("token_mean", 1 / 3), ("batch_token_mean", 1 / 5)):
        datums = build_minibatch_datums([member([stale, episode("b", 0.0, 2)], [1.0, -1.0])], CONFIG,
                                        token_reduction=reduction)
        assert [(d.rollout_id, d.segment_idx) for d in datums] == [("a", 0), ("b", 0)]
        assert weights(datums[0]) == pytest.approx([0.0, expected, expected, 0.0, expected])


def test_episodes_without_signal_send_no_datum():
    members = [member([episode("a", 1.0), episode("b", None), episode("c", 0.5)], [1.0, 0.0, 0.0])]
    datums = build_minibatch_datums(members, CONFIG, token_reduction="batch_token_mean")
    assert [d.rollout_id for d in datums] == ["a"] and sum(weights(datums[0])) == pytest.approx(1.0)
    assert build_minibatch_datums([member([episode("a", 1.0)], [0.0])], CONFIG) == []
    assert build_minibatch_datums([], CONFIG, token_reduction="batch_token_mean") == []


def test_a_rollout_without_a_verdict_never_trains_even_with_a_non_zero_advantage():
    assert build_minibatch_datums([member([episode("a", None)], [1.0])], CONFIG) == []


def test_a_zero_variance_group_yields_nothing_under_grpo_and_trains_under_norm_none():
    group = RolloutGroup("g", "t", [episode("a", 1.0), episode("b", 1.0)])
    assert build_minibatch_datums([(group, compute_group_advantages(group))], CONFIG) == []
    raw = build_minibatch_datums([(group, compute_group_advantages(group, norm="none"))], CONFIG)
    assert [d.rollout_id for d in raw] == ["a", "b"]


def test_arguments_are_checked():
    with pytest.raises(ValueError, match="token_reduction must be one of"):
        build_minibatch_datums([], CONFIG, token_reduction="mean")
    with pytest.raises(ValueError):  # advantages must line up with the group
        build_minibatch_datums([member([episode("a", 1.0), episode("b", 0.0)], [1.0])], CONFIG)


# ===== warmup_learning_rate =====


def test_linear_warm_up_in_optimizer_steps():
    assert [warmup_learning_rate(1e-4, step, 4) for step in (1, 2, 4, 9)] == pytest.approx(
        [2.5e-5, 5e-5, 1e-4, 1e-4])
    assert warmup_learning_rate(1e-4, 1, 0) == 1e-4 and warmup_learning_rate(1e-4, 1, -3) == 1e-4


def test_compute_learning_rate_schedules():
    from mint_cookbook.rl.algo import compute_learning_rate

    assert compute_learning_rate(2e-4, 1, 10, schedule="cosine", warmup_steps=2, min_ratio=0.1) == pytest.approx(1e-4)
    assert compute_learning_rate(2e-4, 2, 10, schedule="cosine", warmup_steps=2, min_ratio=0.1) == pytest.approx(2e-4)
    assert compute_learning_rate(2e-4, 6, 10, schedule="cosine", warmup_steps=2, min_ratio=0.1) == pytest.approx(1.1e-4)
    assert compute_learning_rate(2e-4, 10, 10, schedule="cosine", warmup_steps=2, min_ratio=0.1) == pytest.approx(2e-5)
    assert compute_learning_rate(1e-4, 5, 10, schedule="linear", warmup_steps=0, min_ratio=0.2) == pytest.approx(6e-5)
    assert compute_learning_rate(1e-4, 9, 10, schedule="constant", warmup_steps=0, min_ratio=0.1) == pytest.approx(1e-4)
    with pytest.raises(ValueError, match="unsupported lr schedule"):
        compute_learning_rate(1e-4, 1, 10, schedule="poly")
