"""RL algorithms as plain functions. No registry: import the one you need, or copy and change it."""

from .advantage import GroupAdvantages, compute_group_advantages, is_zero_variance
from .minibatch import build_minibatch_datums, split_minibatches, warmup_learning_rate
from .offpolicy import (
    OffPolicyConfig,
    RatioStats,
    RLDatum,
    build_loss_fn_config,
    build_rl_datums,
    check_raw_sampling,
    sanitize_topk_head,
)

__all__ = [
    "GroupAdvantages",
    "OffPolicyConfig",
    "RLDatum",
    "RatioStats",
    "build_loss_fn_config",
    "build_minibatch_datums",
    "build_rl_datums",
    "check_raw_sampling",
    "compute_group_advantages",
    "is_zero_variance",
    "sanitize_topk_head",
    "split_minibatches",
    "warmup_learning_rate",
]
