"""Stateless rollout collection: one rollout (``run_rollout``), one group (``run_group``).

No producer object, no buffer, no version manager: each function takes the sampler and policy version
it should use and returns everything that happened. Which tasks to run, how many groups, on which policy
and when is the calling loop's business.

Failures come in two kinds. An infrastructure failure (a deadline, a 5xx, a rate limit, a dropped
connection) is retried and, when retries run out, returned as an ``INFRA_FAILURE`` trajectory: never a
reward of 0. Anything else is raised to the caller at once (``is_fatal_rollout_error``): a rendering or
programming error, or a request the service will refuse the same way every time, would otherwise be
retried forever and read as a flaky service.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Protocol

from ..runtime.client import is_transient_error
from .types import OutcomeStatus, RolloutGroup, RolloutRunner, RolloutTask, Trajectory


class Tracer(Protocol):
    """Where rollout spans go: the ``complete`` of ``obs.trace.Tracer`` (``rl`` does not import ``obs``,
    so the one method it calls is declared here; any ``obs.trace.Tracer`` fits)."""

    def complete(self, name: str, cat: str, start: float, end: float | None = None, *, tid: int = 0,
                 **args: Any) -> None: ...


def is_fatal_rollout_error(exc: BaseException) -> bool:
    """True unless ``exc`` is a recognised infrastructure failure (``runtime.client.is_transient_error``).

    Unknown exceptions are fatal on purpose: an ``AssertionError``, ``KeyError`` or ``TypeError`` from task
    code, a ``RenderError``, an HTTP 4xx other than 408 / 429. Swallowing those as "infra" would hide bugs
    behind retries and silently shrink groups.
    """
    return not is_transient_error(exc)


async def run_rollout(runner: RolloutRunner, task: RolloutTask, sampler: Any, policy_version: int,
                      rollout_idx: int, *, rollout_id: str | None = None, max_infra_retries: int = 2,
                      tracer: Tracer | None = None, trace_lane: str = "rollout", trace_tid: int = 0) -> Trajectory:
    """Run one rollout and return its terminal trajectory, whatever its outcome.

    An infrastructure failure (raised, or returned by the runner as ``INFRA_FAILURE``) is retried up to
    ``max_infra_retries`` times; the last attempt is returned as it is. A fatal error propagates.
    ``rollout_id``, when given, is stamped on the result (``run_group`` uses it to keep ids unique);
    otherwise the runner's own id stands. ``tracer`` gets one span per attempt, in lane ``trace_lane``,
    row ``trace_tid``.
    """
    if max_infra_retries < 0:
        raise ValueError(f"max_infra_retries must be >= 0, got {max_infra_retries}")
    fallback_id = rollout_id or f"{task.task_id}/r{rollout_idx:03d}"
    for attempt in range(max_infra_retries + 1):
        started = time.monotonic()
        try:
            trajectory = await runner.run(task, sampler, policy_version, rollout_idx)
        except Exception as exc:  # CancelledError is a BaseException and passes through
            if is_fatal_rollout_error(exc):
                raise
            trajectory = Trajectory.failed(task.task_id, fallback_id, f"{type(exc).__name__}: {exc}")
        if rollout_id is not None:
            trajectory.rollout_id = rollout_id
        if tracer is not None:
            tracer.complete(
                "rollout", trace_lane, started, time.monotonic(), tid=trace_tid, task_id=task.task_id,
                rollout_id=trajectory.rollout_id, attempt=attempt, policy_version=policy_version,
                prompt_tokens=trajectory.num_prompt_tokens, output_tokens=trajectory.num_action_tokens,
                outcome=trajectory.outcome.status.value, reward=trajectory.reward,
                stop_reason=trajectory.turns[-1].stop_reason if trajectory.turns else None)
        if trajectory.outcome.status is not OutcomeStatus.INFRA_FAILURE:
            break
    return trajectory


@dataclass
class GroupResult:
    """Everything one ``run_group`` call produced.

    ``observed`` always holds every terminal rollout, graded or not, in rollout order, whether or not a
    group was formed: observability reads it from here and never has to be told through a callback.
    """

    group: RolloutGroup | None  # the graded rollouts; None when too few were graded to compare
    observed: list[Trajectory]
    ungraded: list[Trajectory]  # the members of ``observed`` without a verdict
    drop_reason: str | None  # why ``group`` is None


async def run_group(runner: RolloutRunner, task: RolloutTask, sampler: Any, policy_version: int,
                    group_size: int, *, group_id: str | None = None, semaphore: asyncio.Semaphore | None = None,
                    min_group_size: int = 2, max_infra_retries: int = 2,
                    tracer: Tracer | None = None) -> GroupResult:
    """Run ``group_size`` rollouts of one task on one sampler, concurrently, and assemble the group.

    ``semaphore`` bounds concurrency across groups (share one between calls); ``None`` runs the whole
    group at once. Rollout ids are ``<group_id>/rNNN`` (``group_id`` defaults to ``<task_id>@v<version>``).
    Fewer than ``min_group_size`` graded rollouts (capped at ``group_size``) means no group: ``group`` is
    ``None`` and ``drop_reason`` says why, while ``observed`` still carries every rollout that ran,
    including the graded ones. A fatal error cancels the rest of the group and propagates.
    """
    if group_size < 1 or min_group_size < 1:
        raise ValueError("group_size and min_group_size must be positive")
    group_id = group_id or f"{task.task_id}@v{policy_version}"

    async def one(rollout_idx: int) -> Trajectory:
        async def run() -> Trajectory:
            return await run_rollout(runner, task, sampler, policy_version, rollout_idx,
                                     rollout_id=f"{group_id}/r{rollout_idx:03d}",
                                     max_infra_retries=max_infra_retries, tracer=tracer, trace_tid=rollout_idx)

        if semaphore is None:
            return await run()
        async with semaphore:
            return await run()

    pending = [asyncio.ensure_future(one(rollout_idx)) for rollout_idx in range(group_size)]
    try:
        observed = list(await asyncio.gather(*pending))
    finally:  # a fatal error ends the group: do not leave its other rollouts running
        for future in pending:
            future.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    graded = [trajectory for trajectory in observed if trajectory.is_verdict]
    ungraded = [trajectory for trajectory in observed if not trajectory.is_verdict]
    needed = min(min_group_size, group_size)
    if len(graded) < needed:
        reason = f"{len(graded)} of {group_size} rollouts graded, {needed} needed"
        return GroupResult(None, observed, ungraded, reason)
    return GroupResult(RolloutGroup(group_id, task.task_id, graded), observed, ungraded, None)
