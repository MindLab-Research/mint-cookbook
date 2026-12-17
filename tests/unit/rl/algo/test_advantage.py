"""rl.algo.advantage: one advantage per episode from the rewards of its group."""

from __future__ import annotations

import inspect
import math

import pytest

from mint_cookbook.rl import algo
from mint_cookbook.rl.algo import GroupAdvantages, compute_group_advantages, is_zero_variance
from mint_cookbook.rl.types import Outcome, RolloutGroup, Trajectory


def group_of(*rewards) -> RolloutGroup:
    """``None`` is a rollout without a verdict."""
    members = []
    for index, reward in enumerate(rewards):
        outcome = Outcome.no_verdict("ungraded") if reward is None else Outcome.verdict(reward)
        members.append(Trajectory.single_turn("t", f"r{index}", prompt_ids=[1], response_ids=[2], logprobs=[-0.1],
                                              outcome=outcome))
    return RolloutGroup("g", "t", members)


def test_grpo_normalises_by_the_sample_standard_deviation():
    result = compute_group_advantages(group_of(0.0, 1.0, 1.0, 0.0), std_eps=0.0)
    std = math.sqrt(4 * 0.25 / 3)
    assert isinstance(result, GroupAdvantages) and not result.zero_variance
    assert result.reward_mean == 0.5 and result.reward_std == pytest.approx(std)
    assert result.advantages == pytest.approx([-0.5 / std, 0.5 / std, 0.5 / std, -0.5 / std])
    population = compute_group_advantages(group_of(0.0, 1.0, 1.0, 0.0), ddof=0, std_eps=0.0)
    assert population.advantages == pytest.approx([-1.0, 1.0, 1.0, -1.0])


def test_center_subtracts_the_mean_and_none_keeps_the_raw_reward():
    assert compute_group_advantages(group_of(1.0, 3.0), norm="center").advantages == [-1.0, 1.0]
    assert compute_group_advantages(group_of(1.0, 3.0), norm="none").advantages == [1.0, 3.0]
    with pytest.raises(ValueError, match="norm must be one of"):
        compute_group_advantages(group_of(1.0, 3.0), norm="zscore")


def test_advantages_are_clipped_unless_clipping_is_off():
    rewards = [0.0] * 40 + [100.0]
    assert max(compute_group_advantages(group_of(*rewards)).advantages) == 5.0
    assert max(compute_group_advantages(group_of(*rewards), clip=None).advantages) > 5.0
    assert compute_group_advantages(group_of(-9.0, 9.0), norm="none", clip=2.0).advantages == [-2.0, 2.0]


@pytest.mark.parametrize("norm", ["grpo", "center"])
def test_equal_rewards_give_zero_advantages_under_a_normalising_norm(norm):
    result = compute_group_advantages(group_of(1.0, 1.0, 1.0), norm=norm)
    assert result.zero_variance and result.advantages == [0.0, 0.0, 0.0] and result.reward_std == 0.0


def test_a_constant_non_zero_reward_still_trains_under_norm_none():
    """The flag is information: with raw rewards as advantages there is a gradient even when all are equal."""
    result = compute_group_advantages(group_of(1.0, 1.0, 1.0), norm="none")
    assert result.zero_variance and result.advantages == [1.0, 1.0, 1.0]


def test_a_rollout_without_a_verdict_gets_no_advantage_and_does_not_shift_the_mean():
    result = compute_group_advantages(group_of(0.0, None, 2.0), norm="center")
    assert result.advantages == [-1.0, 0.0, 1.0] and result.reward_mean == 1.0
    assert compute_group_advantages(group_of(0.0, None, 2.0), norm="none").advantages == [0.0, 0.0, 2.0]


def test_degenerate_groups():
    one = compute_group_advantages(group_of(1.0))
    assert one.zero_variance and one.advantages == [0.0] and one.reward_std == 0.0  # ddof falls back to 0
    nothing = compute_group_advantages(group_of(None, None))
    assert nothing.zero_variance and nothing.advantages == [0.0, 0.0] and nothing.reward_mean == 0.0
    assert compute_group_advantages(RolloutGroup("g", "t", [])).advantages == []


def test_is_zero_variance_looks_at_graded_rewards_only():
    assert is_zero_variance(group_of(1.0, 1.0, None)) and is_zero_variance(group_of(None))
    assert not is_zero_variance(group_of(1.0, 1.1))
    assert is_zero_variance(group_of(1.0, 1.0 + 1e-9)) and not is_zero_variance(group_of(1.0, 1.0 + 1e-9), std_eps=0.0)


def test_removed_helpers_stay_removed():
    """Rule-of-Two: nothing without a second user. These three had none."""
    for module in (algo, algo.advantage, algo.minibatch, algo.offpolicy):
        for name in ("filter_zero_variance", "compute_offpolicy_diagnostics", "_active_spans"):
            assert not hasattr(module, name), (module.__name__, name)
    own = [name for name, member in vars(algo.advantage).items()
           if inspect.isfunction(member) and member.__module__ == algo.advantage.__name__]
    assert sorted(own) == ["compute_group_advantages", "is_zero_variance"]
