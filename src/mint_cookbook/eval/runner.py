"""Held-out evaluation: one rollout per task, concurrent, on a sampler. No trainer is involved, so the
same call evaluates a base model, a published snapshot or saved weights."""

from __future__ import annotations

import asyncio
import heapq
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from ..obs.run import metric_line
from ..obs.trace import Tracer
from ..rl.rollout import run_rollout
from ..rl.types import OutcomeStatus, RolloutRunner, RolloutTask, Trajectory


@dataclass
class EvalSummary:
    """Counts first, then rates over the graded tasks. A rate with an empty denominator is ``None``,
    never 0: "nothing was graded" must not read as "everything failed"."""

    policy_version: int
    num_total: int
    num_graded: int  # tasks with a verdict: the denominator of every rate below except thinking_closed_rate
    num_no_verdict: int  # ran, could not be graded
    num_infra_failures: int  # could not be evaluated; not scored 0
    mean_reward: float | None
    pass_at_1: float | None  # share of graded tasks with reward >= pass_threshold
    avg_output_tokens: float | None
    length_hit_rate: float | None  # share of graded tasks that ran into max_tokens
    num_thinking_reported: int  # graded tasks whose runner reported thinking_closed (True or False)
    thinking_closed_rate: float | None  # share of those whose reasoning block was closed

    def to_dict(self) -> dict[str, float | int | None]:
        return asdict(self)

    def metric_lines(self, prefix: str = "eval") -> list[str]:
        """``METRIC eval_<name>=<value>`` lines; a rate that is ``None`` has no line."""
        return [metric_line(f"{prefix}_{name}", value) for name, value in self.to_dict().items() if value is not None]


@dataclass
class EvalResult:
    summary: EvalSummary
    trajectories: list[Trajectory]  # one per task, in task order


def summarize(trajectories: Sequence[Trajectory], *, policy_version: int = 0,
              pass_threshold: float = 1.0) -> EvalSummary:
    graded = [t for t in trajectories if t.is_verdict]
    reported = [t for t in graded if t.turns and t.turns[-1].thinking_closed is not None]

    def share(count: int, of: int) -> float | None:
        return count / of if of else None

    n = len(graded)
    return EvalSummary(
        policy_version=policy_version,
        num_total=len(trajectories),
        num_graded=n,
        num_no_verdict=sum(1 for t in trajectories if t.outcome.status is OutcomeStatus.NO_VERDICT),
        num_infra_failures=sum(1 for t in trajectories if t.outcome.status is OutcomeStatus.INFRA_FAILURE),
        mean_reward=sum(float(t.reward) for t in graded) / n if n else None,  # type: ignore[arg-type]
        pass_at_1=share(sum(1 for t in graded if float(t.reward) >= pass_threshold), n),  # type: ignore[arg-type]
        avg_output_tokens=sum(t.num_action_tokens for t in graded) / n if n else None,
        length_hit_rate=share(sum(1 for t in graded if any(turn.stop_reason == "length" for turn in t.turns)), n),
        num_thinking_reported=len(reported),
        thinking_closed_rate=share(sum(1 for t in reported if t.turns[-1].thinking_closed), len(reported)),
    )


async def evaluate_tasks(tasks: Sequence[RolloutTask], runner: RolloutRunner, sampler: Any, *,
                         policy_version: int = 0, max_concurrency: int = 8, pass_threshold: float = 1.0,
                         max_infra_retries: int = 2, prefix: str = "eval", print_metrics: bool = False,
                         tracer: Tracer | None = None) -> EvalResult:
    """Run every task once on ``sampler`` and summarise.

    Each task goes through ``rl.rollout.run_rollout``, so evaluation follows the training rule exactly: a
    deadline, a 5xx or a rate limit is retried and then counted as an infra failure, not scored; an error
    a retry cannot fix (a rendering or programming error, an HTTP 4xx other than 408 / 429) is raised,
    so a broken prompt or a wrong key never reads as a benchmark result. ``tracer`` gets one span per
    attempt in lane ``eval``, by concurrency slot. Nothing is printed unless ``print_metrics`` is set.
    """
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be positive")
    slots = asyncio.Semaphore(max_concurrency)
    free_slots = list(range(max_concurrency))  # timeline rows

    async def one(task: RolloutTask) -> Trajectory:
        async with slots:
            slot = heapq.heappop(free_slots)
            try:
                return await run_rollout(runner, task, sampler, policy_version, 0, rollout_id=f"{task.task_id}/eval",
                                         max_infra_retries=max_infra_retries, tracer=tracer, trace_lane="eval",
                                         trace_tid=slot)
            finally:
                heapq.heappush(free_slots, slot)

    pending = [asyncio.ensure_future(one(task)) for task in tasks]
    try:
        trajectories = list(await asyncio.gather(*pending))
    finally:  # a fatal error ends the evaluation: do not leave the other rollouts running
        for future in pending:
            future.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    summary = summarize(trajectories, policy_version=policy_version, pass_threshold=pass_threshold)
    if print_metrics:
        for line in summary.metric_lines(prefix):
            print(line, flush=True)
    return EvalResult(summary, trajectories)
