"""Domain-neutral feasibility-gate runtime.

Provides the haversine helper and the bulk aggregator that turns a
per-task ``check_task`` callable into a uniform pass/fail report.
Domain modules supply the actual checks against their own task schema.
"""

from __future__ import annotations

import math
from typing import Any, Callable


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> int:
    radius = 6371000
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return int(radius * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))


def run_feasibility_checks(
    tasks: list[dict[str, Any]],
    *,
    check_task: Callable[[dict[str, Any]], tuple[bool, list[dict[str, str]]]],
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    pass_count = 0
    for task in tasks:
        ok, issues = check_task(task)
        if ok:
            pass_count += 1
        results.append({
            "task_id": task.get("id"),
            "feasible": ok,
            "issues": issues,
        })
    total = len(tasks)
    return {
        "total": total,
        "pass": pass_count,
        "fail": total - pass_count,
        "pass_rate": round(pass_count / max(1, total), 4),
        "results": results,
    }


def summarize_feasibility(
    per_task_failures: list[tuple[Any, list[str]]],
) -> dict[str, Any]:
    """Canonical per-task feasibility summary shared by all domains.

    ``per_task_failures`` is one ``(task_id, failures)`` pair per task, where
    ``failures`` is the (possibly empty) list of failure messages for that task.
    A task is feasible iff its ``failures`` list is empty.

    Returns the canonical shape every domain's check function also emits, so the
    recipe pipeline can read one shape instead of branching per domain::

        {total, pass, fail, pass_rate, results: [{task_id, feasible, failures}]}

    ``pass_rate`` is strictly per-task (fraction of tasks with zero failures),
    matching ``fail`` (count of tasks with >=1 failure). Domains that also expose
    a per-check rate (e.g. instore's ``feasibility_pass_rate``) keep it as an
    explicit extra key; this helper never computes a per-check rate.
    """
    results: list[dict[str, Any]] = []
    pass_count = 0
    for task_id, failures in per_task_failures:
        feasible = not failures
        if feasible:
            pass_count += 1
        results.append({
            "task_id": task_id,
            "feasible": feasible,
            "failures": list(failures),
        })
    total = len(per_task_failures)
    return {
        "total": total,
        "pass": pass_count,
        "fail": total - pass_count,
        "pass_rate": round(pass_count / max(1, total), 4),
        "results": results,
    }
