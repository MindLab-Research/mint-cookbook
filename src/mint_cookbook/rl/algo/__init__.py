"""RL algorithms as plain functions. No registry: import the one you need, or copy and change it."""

from .advantage import GroupAdvantages, compute_group_advantages, is_zero_variance
from .minibatch import build_minibatch_datums, compute_learning_rate, split_minibatches, warmup_learning_rate
from .offpolicy import (
    OffPolicyConfig,
    PreOptimGateResult,
    RatioStats,
    RLDatum,
    build_loss_fn_config,
    build_rl_datums,
    check_pre_optim_gate,
    check_raw_sampling,
    resolve_loss_config,
    sanitize_topk_head,
)

__all__ = [
    "GroupAdvantages",
    "OffPolicyConfig",
    "PreOptimGateResult",
    "RLDatum",
    "RatioStats",
    "build_loss_fn_config",
    "build_minibatch_datums",
    "build_rl_datums",
    "check_pre_optim_gate",
    "check_raw_sampling",
    "compute_group_advantages",
    "compute_learning_rate",
    "is_zero_variance",
    "resolve_loss_config",
    "sanitize_topk_head",
    "split_minibatches",
    "warmup_learning_rate",
]
