"""Evaluation: one rollout per held-out task on a fixed sampler, summarised with explicit denominators."""

from .runner import EvalResult, EvalSummary, evaluate_tasks, summarize

__all__ = ["EvalResult", "EvalSummary", "evaluate_tasks", "summarize"]
