"""Shared serial/parallel generation runner for the OTA + instore domains.

Both domains generate ``count`` independent tasks with the same control-flow
skeleton: a serial loop when ``concurrency <= 1``, otherwise a
``ThreadPoolExecutor`` drained via ``as_completed`` with per-task error
classification. Only the per-task work (profile -> blueprint -> task) and the
client isolation differ by domain, so those live in the supplied callbacks.

Delivery is intentionally NOT unified here: it layers ``pipeline_runtime``
progress hooks, SIGUSR1 emergency flush and checkpoint append on top of this
skeleton, which would turn the runner into a leaky abstraction.

rng seeding (matches both domains' prior behavior exactly):
- serial: a single ``Random(seed)`` advanced across tasks in index order
- parallel: a per-task ``Random(seed + index * 10007)`` so threads never share
  global random state

Client isolation is the domain's concern, handled inside the callbacks:
- ``generate_one(index, rng)`` runs on the serial path (closes over whatever
  clients the orchestrator wants serial tasks to use).
- ``generate_one_parallel(index, rng)`` runs inside each worker thread; if not
  given it falls back to ``generate_one``. OTA reuses one callback (its LLM
  client is rebuilt per task internally either way); instore overrides it to
  build a per-task LLMClient + per-worker Gaode cache.
"""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class GenerationResult:
    """Outcome of a generation run.

    ``error_counts`` is keyed by exception type name (the known domain error
    plus any unexpected type). ``skipped`` is derived as ``len(errors)`` so
    callers that only track a skip count stay consistent.
    """

    tasks: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    error_counts: dict[str, int] = field(default_factory=dict)

    @property
    def skipped(self) -> int:
        return len(self.errors)


GenerateOne = Callable[[int, random.Random], dict[str, Any]]


def run_generation(
    *,
    count: int,
    seed: int,
    concurrency: int,
    generate_one: GenerateOne,
    known_error: type[Exception],
    generate_one_parallel: Optional[GenerateOne] = None,
    serial_progress: bool = False,
    parallel_progress: bool = True,
) -> GenerationResult:
    """Run ``count`` generations serially or in parallel.

    Args:
        count: Number of tasks to attempt (>0; caller validates).
        seed: Base rng seed (see module docstring for the seeding scheme).
        concurrency: <=1 runs serial; >1 runs a ThreadPoolExecutor capped at
            ``min(concurrency, count)``.
        generate_one: Serial per-task builder ``(index, rng) -> task``.
        known_error: The domain's expected synthesis error; counted under its
            own type name and otherwise treated identically to any ``Exception``
            (both skip the task). Kept as an explicit param so a domain error is
            never silently lumped under a surprising name.
        generate_one_parallel: Per-worker builder; defaults to ``generate_one``.
        serial_progress: Print ``[i/n] ok/skip`` lines on the serial path.
        parallel_progress: Print ``[done/n] ok/skip (req#i)`` lines on parallel.
    """
    if concurrency <= 1:
        return _run_serial(
            count=count,
            seed=seed,
            generate_one=generate_one,
            known_error=known_error,
            show_progress=serial_progress,
        )
    return _run_parallel(
        count=count,
        seed=seed,
        concurrency=concurrency,
        generate_one=generate_one_parallel or generate_one,
        known_error=known_error,
        show_progress=parallel_progress,
    )


def _record_error(
    result: GenerationResult, index: int, exc: Exception, known_error: type[Exception],
) -> str:
    """Append an error entry + bump the per-type counter; return the type name."""
    kind = type(exc).__name__ if not isinstance(exc, known_error) else known_error.__name__
    result.errors.append({"index": index, "error": str(exc), "type": kind})
    result.error_counts[kind] = result.error_counts.get(kind, 0) + 1
    return kind


def _run_serial(
    *,
    count: int,
    seed: int,
    generate_one: GenerateOne,
    known_error: type[Exception],
    show_progress: bool,
) -> GenerationResult:
    rng = random.Random(seed)
    result = GenerationResult()
    for i in range(count):
        try:
            task = generate_one(i, rng)
            result.tasks.append(task)
            if show_progress:
                print(f"  [{i + 1}/{count}] ok task_id={task['id']}")
        except Exception as exc:  # noqa: BLE001 - classify, never abort the batch
            kind = _record_error(result, i, exc, known_error)
            if show_progress:
                print(f"  [{i + 1}/{count}] skip {kind}: {exc}")
    return result


def _run_parallel(
    *,
    count: int,
    seed: int,
    concurrency: int,
    generate_one: GenerateOne,
    known_error: type[Exception],
    show_progress: bool,
) -> GenerationResult:
    workers = max(1, min(concurrency, count))
    result = GenerationResult()

    def worker(index: int) -> dict[str, Any]:
        # Worker-local rng so threads never share global random state.
        worker_rng = random.Random(seed + index * 10007)
        return generate_one(index, worker_rng)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(worker, i): i for i in range(count)}
        completed = 0
        for future in as_completed(futures):
            i = futures[future]
            completed += 1
            try:
                task = future.result()
                result.tasks.append(task)
                if show_progress:
                    print(f"  [{completed}/{count}] ok task_id={task['id']} (req#{i + 1})")
            except Exception as exc:  # noqa: BLE001 - classify, never abort the batch
                kind = _record_error(result, i, exc, known_error)
                if show_progress:
                    print(f"  [{completed}/{count}] skip {kind} (req#{i + 1}): {exc}")
    return result
