"""Mini-batches: split one RL step's groups into several optimizer updates and weigh tokens over each.

One RL step samples several groups; a mini-batch of them makes one ``forward_backward`` +
``optim_step``. When the sampler snapshot is published per RL step, the later mini-batches of a step
train on data a few optimizer steps old: the importance ratio of the loss corrects for that.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import TypeVar

from ..types import RolloutGroup
from .advantage import GroupAdvantages
from .offpolicy import OffPolicyConfig, RLDatum, build_rl_datums

T = TypeVar("T")
TOKEN_REDUCTIONS = ("raw", "token_mean", "seq_mean_token_mean", "batch_token_mean")


def split_minibatches(items: Sequence[T], size: int, seed: int) -> list[list[T]]:
    """Seeded shuffle, then ``ceil(len / size)`` mini-batches of at most ``size`` items each.

    Sizes differ by at most one (13 items, size 4 -> 4, 3, 3, 3), so a short step never ends on a
    one-group update. The same ``seed`` gives the same split; an empty input gives no mini-batch.
    """
    if size < 1:
        raise ValueError(f"mini-batch size must be at least 1, got {size}")
    order = list(items)
    random.Random(seed).shuffle(order)
    count = -(-len(order) // size)
    return [order[i::count] for i in range(count)]


def _active_tokens(datum: RLDatum) -> int:
    weights = datum.loss_fn_inputs["weights"]
    return len(weights) - weights.count(0.0)


def _scale_weights(datums: Sequence[RLDatum], denominator: int) -> None:
    for datum in datums:
        datum.loss_fn_inputs["weights"] = [weight / denominator for weight in datum.loss_fn_inputs["weights"]]


def build_minibatch_datums(members: Sequence[tuple[RolloutGroup, GroupAdvantages]], config: OffPolicyConfig, *,
                           token_reduction: str = "raw", vocab_size: int | None = None) -> list[RLDatum]:
    """The datums of one mini-batch: one per TITO segment that has something to train on.

    An episode with advantage 0 or without a verdict yields no datum, and neither does a segment whose
    tokens are all stale-masked: such a datum has no gradient, an all-zero ``weights`` row is refused
    under score centering, and an optimizer step on a batch without any gradient leaves the LoRA at its
    zero init, which MinT then refuses to save. An empty result means: skip this mini-batch.

    ``token_reduction`` sets the weight of each supervised token (an action token that is not
    stale-masked):

    - ``"raw"``: 1. Long episodes weigh more.
    - ``"token_mean"``: ``1 / N`` with ``N`` the supervised tokens of the whole *episode*, across all its
      segments, so every episode weighs 1 however many segments it broke into (batch sum = ``N_episodes``).
    - ``"seq_mean_token_mean"``: ``1 / (N_episodes * N)`` (verl ``seq-mean-token-mean``), so every episode
      weighs equally AND total weights across the mini-batch sum to 1, keeping loss and ``grad_norm`` scale
      aligned with ``batch_token_mean``.
    - ``"batch_token_mean"`` (DAPO's token-mean): ``1 / N`` with ``N`` the supervised tokens of the whole
      *mini-batch*, so the weights sum to 1 and an update's size depends neither on response lengths nor
      on the number of rollouts. Tokens the service masks afterwards (MIS) still count in ``N``.
    """
    if token_reduction not in TOKEN_REDUCTIONS:
        raise ValueError(f"token_reduction must be one of {TOKEN_REDUCTIONS}, got {token_reduction!r}")
    datums: list[RLDatum] = []
    episode_count = 0
    for group, group_advantages in members:
        for trajectory, advantage in zip(group.trajectories, group_advantages.advantages, strict=True):
            if advantage == 0.0 or not trajectory.is_verdict:
                continue
            episode = build_rl_datums(trajectory, advantage, config, vocab_size=vocab_size)
            if not episode:
                continue
            episode_count += 1
            if token_reduction in ("token_mean", "seq_mean_token_mean"):
                _scale_weights(episode, sum(_active_tokens(datum) for datum in episode))
            datums += episode
    if token_reduction == "seq_mean_token_mean" and datums and episode_count > 0:
        _scale_weights(datums, episode_count)
    elif token_reduction == "batch_token_mean" and datums:
        _scale_weights(datums, sum(_active_tokens(datum) for datum in datums))
    return datums


def warmup_learning_rate(learning_rate: float, optimizer_step: int, warmup_steps: int) -> float:
    """Linear warm-up counted in optimizer steps: step ``k`` (1-based) of the run uses
    ``learning_rate * min(1, k / warmup_steps)``. ``warmup_steps <= 0`` disables it."""
    if warmup_steps <= 0:
        return learning_rate
    return learning_rate * min(1.0, optimizer_step / warmup_steps)


def compute_learning_rate(
    base_lr: float,
    optim_step: int,
    total_optim_steps: int,
    *,
    schedule: str = "constant",
    warmup_steps: int = 0,
    min_ratio: float = 0.0,
) -> float:
    """Per-optimizer-step LR schedule (``constant`` / ``linear`` / ``cosine``) with linear warm-up."""
    step = max(1, int(optim_step))
    total = max(1, int(total_optim_steps))
    warmup = max(0, int(warmup_steps))
    floor = max(0.0, min(1.0, float(min_ratio)))
    if warmup > 0 and step <= warmup:
        return float(warmup_learning_rate(float(base_lr), step, warmup))
    if schedule == "constant":
        return float(base_lr)
    decay_total = max(1, total - warmup)
    progress = min(1.0, max(0.0, (step - warmup) / float(decay_total)))
    if schedule == "linear":
        factor = floor + (1.0 - floor) * (1.0 - progress)
    elif schedule == "cosine":
        factor = floor + 0.5 * (1.0 - floor) * (1.0 + math.cos(math.pi * progress))
    else:
        raise ValueError(f"unsupported lr schedule: {schedule!r}")
    return float(base_lr * factor)
