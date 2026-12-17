"""Group advantages: turn the rewards of one rollout group into one advantage per episode."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..types import RolloutGroup

NORMS = ("grpo", "center", "none")


@dataclass
class GroupAdvantages:
    advantages: list[float]  # one per trajectory, in group order; 0.0 for trajectories without a verdict
    zero_variance: bool  # every graded reward is equal: a normalised advantage carries no signal
    reward_mean: float
    reward_std: float


def is_zero_variance(group: RolloutGroup, std_eps: float = 1e-6) -> bool:
    """True when every graded reward of the group is equal (or nothing was graded)."""
    graded = [float(t.reward) for t in group.trajectories if t.is_verdict]  # type: ignore[arg-type]
    return not graded or max(graded) - min(graded) <= std_eps


def compute_group_advantages(group: RolloutGroup, norm: str = "grpo", clip: float | None = 5.0, *,
                             ddof: int = 1, std_eps: float = 1e-6) -> GroupAdvantages:
    """One advantage per episode of the group. Every TITO segment of an episode shares it.

    - ``norm="grpo"``: ``(r - mean) / (std + std_eps)`` within the group (sample std, ``ddof=1``; a
      one-member group falls back to ``ddof=0``). ``"center"``: ``r - mean``. ``"none"``: ``r``.
    - ``clip``: clamp advantages to ``[-clip, clip]``; ``None`` disables.
    - A group whose graded rewards are all equal is flagged ``zero_variance``. Under ``"grpo"`` and
      ``"center"`` its advantages are 0: there is nothing to learn, so a DAPO-style loop skips it. Under
      ``"none"`` the advantage is the raw reward, so a constant non-zero reward still trains; the flag is
      information only.
    - A trajectory without a verdict gets advantage 0: a failure is never a reward of 0, and it sends no
      datum (``minibatch.build_minibatch_datums``).
    """
    if norm not in NORMS:
        raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")
    graded = [float(t.reward) for t in group.trajectories if t.is_verdict]  # type: ignore[arg-type]
    n = len(graded)
    mean = sum(graded) / n if n else 0.0
    denominator = n - ddof if n - ddof > 0 else max(n, 1)
    std = math.sqrt(sum((r - mean) ** 2 for r in graded) / denominator) if n else 0.0
    zero_variance = is_zero_variance(group, std_eps)

    advantages = []
    for trajectory in group.trajectories:
        if not trajectory.is_verdict:
            advantages.append(0.0)
            continue
        reward = float(trajectory.reward)  # type: ignore[arg-type]
        if norm == "none":
            advantage = reward
        elif zero_variance:
            advantage = 0.0
        elif norm == "grpo":
            advantage = (reward - mean) / (std + std_eps)
        else:
            advantage = reward - mean
        advantages.append(advantage if clip is None else max(-clip, min(clip, advantage)))
    return GroupAdvantages(advantages, zero_variance, mean, std)
