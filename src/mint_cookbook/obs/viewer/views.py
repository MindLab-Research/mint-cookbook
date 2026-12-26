"""What the viewer shows, computed from ``store.RunRecords``: pure views with no file access, plus one
read-only POSIX PID liveness probe (``os.kill(pid, 0)``) for same-host runs.

The browser only draws. Everything it draws (the run's status, the Overview's six cards and six panels,
the per-step phase timeline, the per-task candidate matrix, the metric groups, the CSV) is decided here,
so the server, the static export and the tests all see the same numbers.

Conventions read from a run, each under one name:

- ``run.json``: ``model``, ``rank``, ``mode``, ``tags``, ``session_id``, ``recipe`` and ``total_steps`` at
  the top level or inside ``config``; ``status`` / ``ended_at`` / ``error`` as ``RunWriter`` records them.
- ``metrics.jsonl``: slash-named scalars. ``timing_s/rollout``, ``timing_s/train``, ``timing_s/publish``
  (plus ``timing_s/save``) and ``timing_s/step`` drive the phase timeline; a step without them falls back
  to the extent of its ``events.jsonl`` spans (those that carry ``step`` in their ``args``).
- ``eval.jsonl``: plotted as ``eval/<name>``, as the writer reports it to the console.

``overview`` answers five questions before any curve is opened: is the policy learning, is it evaluated
better, are answers cut short, do the groups carry a gradient, and is the trainer scoring what the
sampler sampled. Its payload has one fixed shape for every run: six ``kpis`` cards and six ``panels``,
each present even when the run logged nothing for it (``value`` is ``None``, ``empty`` says why).
"""

from __future__ import annotations

import bisect
import csv
import io
import os
import re
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from ..run import local_host_id
from .diagnostics import (
    CLIP_RATIO_MAX,
    ESS_MIN,
    INFRA_FAILURE_MAX,
    K3_KL_MAX,
    MISMATCH_K3_KL_MAX,
    SEVERE,
    THINKING_OPEN_MAX,
    diagnose,
    is_eval_rollout,
)
from .store import CELL, RunRecords

STALE_AFTER_S = 1800.0  # 30 min: no write for this long without same-host PID liveness -> stale
ALIVE_PID_STALE_AFTER_S = 21600.0  # 6 h: silence cap even when a same-host PID still exists (reuse / PID 1 / zombie)
META_KEYS = ("model", "rank", "mode", "tags", "session_id", "recipe", "total_steps")
PHASES = {"rollout": ("timing_s/rollout",), "train": ("timing_s/train",),
          "publish": ("timing_s/publish", "timing_s/save")}
STEP_TOTAL = "timing_s/step"
EVENT_PHASE = {"rollout": "rollout", "trainer": "train", "publish": "publish", "checkpoint": "publish"}
ZERO_VARIANCE_EPS = 1e-6
# Metric groups, in display order: (title, name prefixes). A name without a namespace is a training scalar
# (`loss`, `learning_rate`: what an SFT or DPO run logs); any other namespace gets a group of its own.
GROUPS = (
    ("Rewards & Eval", ("critic/", "val/", "eval/")),
    ("Off-Policy", ("rollout_corr/",)),
    ("Train-Infer Mismatch", ("train_infer_mismatch/",)),
    ("Length & Turns", ("response_length/", "response_length_non_aborted/", "prompt_length/", "num_turns/",
                        "response/")),
    ("Actor / Timing / Async", ("actor/", "timing_s/", "perf/", "async/")),
)
SCALARS = "Training scalars"


def _number(value: Any) -> float | int | None:
    return value if isinstance(value, int | float) and not isinstance(value, bool) else None


def _step(row: Mapping[str, Any]) -> int | None:
    value = _number(row.get("step"))
    return None if value is None else int(value)


def rows_by_step(rows: Iterable[Mapping[str, Any]]) -> dict[int, dict[str, Any]]:
    """Rows merged by ``step`` (a later row wins key by key), in step order. Rows without a step are left out."""
    merged: dict[int, dict[str, Any]] = {}
    for row in rows:
        step = _step(row)
        if step is not None:
            merged.setdefault(step, {}).update(row)
    return dict(sorted(merged.items()))


# ===== Run status and metadata =====


def _pid_alive(pid: int) -> bool | None:
    """Read-only POSIX probe of whether ``pid`` exists on this host (signal 0 sends nothing).

    Returns ``None`` on non-POSIX platforms (never calls ``os.kill`` on Windows, where signal 0
    terminates the process), so ``run_status`` falls back to the write-silence window.
    """
    if os.name != "posix":
        return None
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OverflowError, ValueError, OSError):
        return False
    return True


def _stale_note(stale_after_s: float = STALE_AFTER_S) -> str:
    """Human-readable tooltip for ``stale`` runs, derived from ``STALE_AFTER_S`` in one place."""
    minutes = round(stale_after_s / 60)
    window = f"{minutes} min" if minutes >= 1 else f"{int(stale_after_s)} s"
    return f"No new log writes for {window}+; process liveness cannot be verified"


def run_status(
    run: Mapping[str, Any],
    updated_at: float | None,
    now: float,
    *,
    host_id: str | None = None,
    pid_alive: Callable[[int], bool | None] | None = None,
    alive_stale_after_s: float = ALIVE_PID_STALE_AFTER_S,
) -> str:
    """``finished`` / ``failed`` as recorded; otherwise same-host POSIX PID liveness when ``pid`` and a
    matching ``host_id`` are present (``running`` while alive and written within ``alive_stale_after_s``,
    ``stale`` past that cap, ``stopped`` once gone); otherwise ``running`` while files were written within
    ``STALE_AFTER_S`` and ``stale`` past it."""
    if run.get("status") in ("finished", "failed"):
        return run["status"]
    if run.get("error"):
        return "failed"
    pid, run_host = run.get("pid"), run.get("host_id")
    current_host = local_host_id() if host_id is None else host_id
    if (isinstance(pid, int) and not isinstance(pid, bool) and pid > 0
            and isinstance(run_host, str) and run_host and current_host and run_host == current_host):
        check = _pid_alive if pid_alive is None else pid_alive
        alive = check(pid)
        if alive is True:
            return "running" if updated_at is not None and now - updated_at <= alive_stale_after_s else "stale"
        if alive is False:
            return "stopped"
    return "running" if updated_at is not None and now - updated_at < STALE_AFTER_S else "stale"


def run_meta(
    records: RunRecords,
    now: float,
    *,
    host_id: str | None = None,
    pid_alive: Callable[[int], bool | None] | None = None,
    alive_stale_after_s: float = ALIVE_PID_STALE_AFTER_S,
) -> dict[str, Any]:
    run = records.run
    config = run.get("config") if isinstance(run.get("config"), dict) else {}
    meta = {key: run.get(key, config.get(key)) for key in META_KEYS}
    status = run_status(run, records.updated_at, now, host_id=host_id, pid_alive=pid_alive,
                        alive_stale_after_s=alive_stale_after_s)
    return {"id": records.run_id, "status": status, "status_detail": _stale_note() if status == "stale" else None,
            "started_at": run.get("started_at"), "ended_at": run.get("ended_at"), "error": run.get("error"),
            "updated_at": records.updated_at, **meta}


def run_summary(
    records: RunRecords,
    now: float | None = None,
    *,
    host_id: str | None = None,
    pid_alive: Callable[[int], bool | None] | None = None,
    alive_stale_after_s: float = ALIVE_PID_STALE_AFTER_S,
) -> dict[str, Any]:
    """One line of the run list."""
    steps = [step for step in map(_step, records.metrics) if step is not None]
    rollouts = len(records.rollouts) or int(records.files.get("rollouts", {}).get("rows", 0))
    return {**run_meta(records, time.time() if now is None else now, host_id=host_id, pid_alive=pid_alive,
                       alive_stale_after_s=alive_stale_after_s),
            "step": max(steps, default=None), "rollouts": rollouts}


# ===== Groups: the candidate matrix =====


def group_matrix(rollouts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One entry per ``(step, group_id)``, in first-seen order, with a cell per rollout:
    ``[index, kind, reward]`` where kind is ``+`` (positive verdict), ``0`` (verdict of zero or less),
    ``?`` (no verdict) or ``x`` (infrastructure failure).

    ``zero_variance`` follows ``rl.algo.is_zero_variance``: ``True`` when every graded reward of the group
    is equal, ``False`` when they differ. It is ``None`` when there is nothing to compare: a group of one
    rollout, or one where nothing was graded.
    """
    groups: dict[tuple[Any, str], dict[str, Any]] = {}
    for row in rollouts:
        group = groups.setdefault((row.get("step"), row["group_id"]), {
            "step": row.get("step"), "group_id": row["group_id"], "task_id": row.get("task_id"), "cells": []})
        group["cells"].append([row["i"], row["cell"], row.get("reward")])
    for group in groups.values():
        rewards = [reward for _, kind, reward in group["cells"] if kind in (CELL["positive"], CELL["zero"])]
        comparable = len(group["cells"]) >= 2 and rewards
        group["zero_variance"] = max(rewards) - min(rewards) <= ZERO_VARIANCE_EPS if comparable else None
        group["reward_mean"] = sum(rewards) / len(rewards) if rewards else None
    return list(groups.values())


# ===== The step timeline =====


def _event_phases(events: Sequence[Mapping[str, Any]]) -> dict[int, dict[str, float]]:
    """Per step, the wall-clock extent in seconds of the spans of each phase's lanes."""
    extents: dict[tuple[int, str], list[int]] = {}
    for event in events:
        if event.get("ph", "X") != "X":
            continue
        args = event.get("args")
        if not isinstance(args, Mapping):
            continue
        step, phase = _number(args.get("step")), EVENT_PHASE.get(event.get("cat", ""))
        if step is None or phase is None:
            continue
        ts, dur = int(event["ts"]), max(int(event.get("dur", 0)), 0)
        extent = extents.setdefault((int(step), phase), [ts, ts + dur])
        extent[0], extent[1] = min(extent[0], ts), max(extent[1], ts + dur)
    phases: dict[int, dict[str, float]] = {}
    for (step, phase), (start, end) in extents.items():
        phases.setdefault(step, {})[phase] = (end - start) / 1e6
    return phases


def is_async_run(
    run_meta_or_run: Mapping[str, Any] | None,
    metrics: Mapping[int, Mapping[str, Any]] | Iterable[Mapping[str, Any]],
) -> bool:
    """Whether a run is asynchronous RL.

    1. Prefer ``run.json`` ``mode == "async"`` (top-level or under ``config``); explicitly ``False`` if ``"sync"``.
    2. Otherwise return ``True`` only when at least one metrics row has ``async/in_flight_groups > 0``.
    3. Never treat zero-valued ``async/*`` keys (which sync runs also emit) as async.
    """
    if isinstance(run_meta_or_run, Mapping):
        mode = run_meta_or_run.get("mode")
        if not isinstance(mode, str) or not mode:
            config = run_meta_or_run.get("config")
            mode = config.get("mode") if isinstance(config, Mapping) else None
        if mode == "async":
            return True
        if mode == "sync":
            return False
    rows = metrics.values() if isinstance(metrics, Mapping) else metrics
    for row in rows:
        if isinstance(row, Mapping):
            in_flight = _number(row.get("async/in_flight_groups"))
            if in_flight is not None and in_flight > 0:
                return True
    return False


def _buffer_wait_s(row: Mapping[str, Any]) -> float | None:
    """Async trainer wait time: ``timing_s/buffer_wait`` if present, else fallback ``timing_s/rollout``."""
    val = _number(row.get("timing_s/buffer_wait"))
    if val is not None:
        return float(val)
    fallback = _number(row.get("timing_s/rollout"))
    return None if fallback is None else float(fallback)


def _probe_s(row: Mapping[str, Any]) -> float | None:
    """Combined probe time: ``timing_s/mismatch_probe`` + ``timing_s/drift_probe`` when either is present."""
    parts = [float(v) for key in ("timing_s/mismatch_probe", "timing_s/drift_probe")
             if (v := _number(row.get(key))) is not None]
    return sum(parts) if parts else None


def step_timeline(metrics: Mapping[int, Mapping[str, Any]], rollouts: Sequence[Mapping[str, Any]],
                  groups: Sequence[Mapping[str, Any]], events: Sequence[Mapping[str, Any]],
                  status: str, *, is_async: bool = False) -> list[dict[str, Any]]:
    """One entry per step: seconds per phase (``rollout`` or ``buffer_wait`` / ``train`` / ``publish``),
    the rest of the step as ``other_s``, any further ``timing_s/*`` under ``extra``, and the step's rollout
    counts.

    A step that has rollouts or spans but no metrics row yet is still in progress: it is appended with
    ``status: "running"`` while the run is.
    """
    from_events = _event_phases(events)
    cells: dict[int, dict[str, int]] = {}
    for row in rollouts:
        if row.get("step") is not None:
            counts = cells.setdefault(int(row["step"]), dict.fromkeys(CELL.values(), 0))
            counts[row["cell"]] += 1
    grouped: dict[int, list[Mapping[str, Any]]] = {}
    for group in groups:
        if group.get("step") is not None:
            grouped.setdefault(int(group["step"]), []).append(group)

    def entry(step: int, row: Mapping[str, Any], state: str) -> dict[str, Any]:
        if is_async:
            phases: dict[str, float] = {}
            bw = _buffer_wait_s(row)
            if bw is not None:
                phases["buffer_wait"] = bw
            if (tr := _number(row.get("timing_s/train"))) is not None:
                phases["train"] = float(tr)
            if any(_number(row.get(k)) is not None for k in ("timing_s/publish", "timing_s/save")):
                phases["publish"] = sum(float(_number(row.get(k)) or 0.0)
                                        for k in ("timing_s/publish", "timing_s/save"))
            known = {"timing_s/buffer_wait", "timing_s/rollout", "timing_s/train",
                     "timing_s/publish", "timing_s/save", STEP_TOTAL}
        else:
            phases = {name: sum(_number(row.get(key)) or 0.0 for key in keys) for name, keys in PHASES.items()
                      if any(_number(row.get(key)) is not None for key in keys)}
            known = {key for keys in PHASES.values() for key in keys} | {STEP_TOTAL}
        timed = bool(phases) or _number(row.get(STEP_TOTAL)) is not None
        if not timed:
            fallback = dict(from_events.get(step, {}))
            if is_async and "rollout" in fallback:
                fallback["buffer_wait"] = fallback.pop("rollout")
            phases = fallback
        spent = sum(phases.values())
        total = _number(row.get(STEP_TOTAL)) or spent
        members = grouped.get(step, [])
        return {
            "step": step, "status": state, "phases": phases, "total_s": total, "other_s": max(total - spent, 0.0),
            "extra": {key: value for key, value in row.items()
                      if key.startswith("timing_s/") and key not in known and _number(value) is not None},
            "reward_mean": _number(row.get("critic/rewards/mean")),
            "cells": cells.get(step, dict.fromkeys(CELL.values(), 0)), "groups": len(members),
            "zero_variance_groups": sum(1 for group in members if group["zero_variance"]),
        }

    timeline = [entry(step, row, "done") for step, row in metrics.items()]
    ahead = sorted({*cells, *from_events} - set(metrics))
    last = max(metrics, default=None)
    if status == "running" and ahead and (last is None or ahead[-1] > last):
        timeline.append(entry(ahead[-1], {}, "running"))
    return timeline


# ===== Metrics =====


def metric_series(metrics: Mapping[int, Mapping[str, Any]], evals: Iterable[Mapping[str, Any]]) -> dict[str, list]:
    """``{name: [[step, value], ...]}`` in step order: every finite number of ``metrics.jsonl``, and every
    one of ``eval.jsonl`` as ``eval/<name>``. A series holds only the steps that logged it."""
    series: dict[str, list] = {}
    for step, row in metrics.items():
        for name, value in row.items():
            if name != "step" and _number(value) is not None:
                series.setdefault(name, []).append([step, value])
    for step, row in rows_by_step(evals).items():
        for name, value in row.items():
            if name != "step" and _number(value) is not None:
                series.setdefault(f"eval/{name}", []).append([step, value])
    return series


def metric_groups(names: Iterable[str]) -> list[dict[str, Any]]:
    """The names sorted into titled groups: the ``verl`` groups first (``GROUPS``), then un-namespaced
    training scalars, then one group per remaining namespace. Empty groups are left out."""
    placed: dict[str, list[str]] = {}
    for name in sorted(names):
        title = next((title for title, prefixes in GROUPS if name.startswith(prefixes)), None)
        if title is None:
            title = name.split("/", 1)[0] if "/" in name else SCALARS
        placed.setdefault(title, []).append(name)
    order = [title for title, _ in GROUPS] + [SCALARS]
    order += sorted(title for title in placed if title not in order)
    return [{"title": title, "names": placed[title]} for title in order if title in placed]


def metrics_csv(metrics: Iterable[Mapping[str, Any]], evals: Iterable[Mapping[str, Any]] = ()) -> str:
    """Step-level metrics as CSV: one row per step, one column per series (``eval/<name>`` included)."""
    series = metric_series(rows_by_step(metrics), evals)
    table: dict[int, dict[str, Any]] = {}
    for name, points in series.items():
        for step, value in points:
            table.setdefault(step, {})[name] = value
    names = sorted(series)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    # A header that a spreadsheet would run as a formula is quoted as text.
    writer.writerow(["step", *(f"'{name}" if name[:1] in "=+-@" else name for name in names)])
    for step in sorted(table):
        writer.writerow([step, *(table[step].get(name, "") for name in names)])
    return out.getvalue()


# ===== The Overview: six cards and six panels =====

TRAIN_REWARD = ("critic/rewards/mean", "reward/mean")  # the first one a run logged is its train reward
# (name in metrics.jsonl, name in eval.jsonl, unit): the first pair a run logged is its eval score.
EVAL_SCORE = (("val/pass_at_1", "pass_at_1", "pct"), ("val/reward/mean", "mean_reward", "num"))
TRAINER_PREFIXES = ("actor/", "rollout_corr/", "train_infer_mismatch/")  # only an optimizer step logs these
TRAINING_MODES = ("sync", "async")  # a run recorded with one of these meant to train
TRAINING_PREFIXES = ("critic/", "train/", "rollout/", "actor/")  # a `pass_at_<k>` under these is not an evaluation
SIGNAL_EPS = 1e-9
SIGNAL_KINDS = ("has_signal", "all_wrong", "all_right", "failed")
SIGNAL_LABELS = {"has_signal": "has signal", "all_wrong": "all wrong (too hard)",
                 "all_right": "all right (too easy)", "failed": "nothing graded", "zero_variance": "zero variance"}
SIGNAL_COLORS = {"has_signal": 3, "all_wrong": 8, "all_right": 1, "failed": 0, "zero_variance": 4}
EMA_WEIGHT = 0.6
KL_WARN, KL_ERROR = MISMATCH_K3_KL_MAX, MISMATCH_K3_KL_MAX * SEVERE  # the reference lines of the drift panel
TIMING_PHASES = ("rollout", "train", "save", "publish", "eval", "probe")
ASYNC_TIMING_PHASES = ("buffer_wait", "train", "save", "publish", "eval", "probe")
TIMING_COLORS = {"rollout": 1, "buffer_wait": 1, "train": 3, "save": 4, "publish": 2, "eval": 7, "probe": 5, "other": 0}
PHASE_LABELS = {"buffer_wait": "buffer wait", "probe": "probe"}  # the others read as they are spelled
OTHER_SHARE_MIN = 0.005  # a remainder smaller than this share of every step is rounding, not a phase
# What a per-split evaluation metric measures, as the end of its name: `math/eval_<split>_exact_match`.
SCORE_SUFFIXES = ("exact_match", "pass_at_1", "accuracy", "acc", "success_rate", "mean_reward", "reward_mean",
                  "reward", "score", "f1")
MAX_SPLITS = 8
CHECKPOINT_KINDS = ("state", "weights", "sampler", "resume")
PANELS = ("learning", "length", "signal", "drift", "eval_breakdown", "timing")
ASYNC_PANELS = ("async_latency", "async_backlog", "async_staleness")
CARDS = ("train_reward", "eval_score", "response_length", "signal_groups", "drift", "step_time")
ASYNC_COMPACT_WORKERS = 24
_ROLLOUT_SUFFIX = re.compile(r"/r\d+$")
_PUBLISH_VERSION = re.compile(r"\bv(\d+)\b")
_ASYNC_DERIVE_CACHE_MAX = 32
_ASYNC_DERIVE_LOCK = threading.Lock()
# Keyed by run_id -> (signature_tuple, result), keeping at most 1 latest entry per run_id.
_ASYNC_DERIVE_CACHE: OrderedDict[str, tuple[tuple[Any, ...], dict[str, Any]]] = OrderedDict()
# A name that counts or configures something is not a score: `eval_k`, `eval_<split>_num_problems`.
_NOT_A_SCORE = re.compile(r"(^|_)(num|count|total|tokens|seconds|elapsed|every|size|seed|steps|k|n)(_|$)")
_PASS_AT = re.compile(r"(?:^|/)pass_at_(\d+)$")
_LOSS = re.compile(r"(?:^|/)loss$")

Points = list[list[Any]]  # [[step, value], ...] in step order


def is_training_step(step: int, row: Mapping[str, Any]) -> bool:
    """Whether a metrics row is a real optimizer step, as opposed to a baseline or an evaluation.

    Step 0 is the baseline evaluation, and an ``--eval-only`` run logs ``critic/rewards/mean`` for the
    rollouts it evaluated: neither belongs on a training curve. A later row counts when it carries a
    trainer signal (``timing_s/train``, ``actor/*``, ``rollout_corr/*``, ``train_infer_mismatch/*``), or when
    it carries no ``val/*`` at all (a minimal loop that logs a reward or a loss and nothing else)."""
    if step <= 0:
        return False
    if any(name == "timing_s/train" or name.startswith(TRAINER_PREFIXES) for name in row):
        return True
    return not any(name.startswith("val/") for name in row)


def declared_eval_only(run: Mapping[str, Any]) -> bool:
    """Whether ``run.json`` records an evaluation-only run: ``config.eval_only``, or ``mode: eval``."""
    config = run.get("config") if isinstance(run.get("config"), dict) else {}
    return config.get("eval_only") is True or run.get("mode") == "eval"


def training_steps(run: Mapping[str, Any], metrics: Mapping[int, Mapping[str, Any]]) -> list[int]:
    """The steps that trained. None for a run recorded as evaluation only."""
    return [] if declared_eval_only(run) else [step for step, row in metrics.items() if is_training_step(step, row)]


def declared_training(run: Mapping[str, Any]) -> bool:
    """Whether ``run.json`` records a run that meant to train: ``mode: sync`` / ``async``, or
    ``config.eval_only: false``. Such a run that stopped after its baseline is unfinished, not eval-only."""
    config = run.get("config") if isinstance(run.get("config"), dict) else {}
    return config.get("eval_only") is False or run.get("mode") in TRAINING_MODES


def untrained_steps(run: Mapping[str, Any], metrics: Mapping[int, Mapping[str, Any]],
                    rollouts: Iterable[Mapping[str, Any]]) -> set[int]:
    """The steps whose rollouts were not training data: every step with rollouts in a run recorded as
    evaluation only, else the steps whose metrics row is not a training step."""
    if declared_eval_only(run):
        return {int(row["step"]) for row in rollouts if row.get("step") is not None}
    return {step for step, row in metrics.items() if not is_training_step(step, row)}


def ema(points: Sequence[Sequence[Any]], weight: float = EMA_WEIGHT) -> Points:
    """The debiased exponential moving average of a series. One or two points come back as they are:
    there is nothing to smooth, and a smoothed pair would misstate both."""
    if len(points) <= 2:
        return [list(point) for point in points]
    smooth, last = [], 0.0
    for count, (step, value) in enumerate(points, 1):
        last = last * weight + (1.0 - weight) * value
        smooth.append([step, last / (1.0 - weight ** count)])
    return smooth


def signal_kind(graded: Sequence[float]) -> str:
    """What one group gives the gradient, from the rewards of its graded rollouts: ``has_signal`` when
    they differ, ``all_wrong`` / ``all_right`` when they are equal (at zero / above it), ``failed`` when
    nothing was graded (every rollout failed in the infrastructure or got no verdict)."""
    if not graded:
        return "failed"
    if max(graded) - min(graded) > SIGNAL_EPS:
        return "has_signal"
    return "all_right" if sum(graded) / len(graded) > SIGNAL_EPS else "all_wrong"


def group_signal(rollouts: Iterable[Mapping[str, Any]], trained: Iterable[int],
                 logged: Iterable[int]) -> list[dict[str, int]]:
    """Per training step, its groups counted by ``signal_kind``: ``{"step", "groups", "has_signal",
    "all_wrong", "all_right", "failed"}``, in step order.

    Reads the light index rows only (``store.rollout_index_row``), never a rollout's text. A group is a
    ``(step, group_id)``. Evaluation rollouts are left out: those tagged as such, those of step 0, and
    those of a step whose metrics row is not a training step. A step with rollouts and no metrics row yet
    is still being trained and counts."""
    trained, logged = set(trained), set(logged)
    rewards: dict[tuple[int, str], list[float]] = {}
    for row in rollouts:
        step = row.get("step")
        if step is None or step <= 0 or is_eval_rollout(row):
            continue
        step = int(step)
        if step in logged and step not in trained:
            continue
        graded = rewards.setdefault((step, row["group_id"]), [])
        if row.get("reward") is not None:
            graded.append(row["reward"])
    steps: dict[int, dict[str, int]] = {}
    for (step, _), graded in rewards.items():
        entry = steps.setdefault(step, {"step": step, "groups": 0, **dict.fromkeys(SIGNAL_KINDS, 0)})
        entry["groups"] += 1
        entry[signal_kind(graded)] += 1
    return [steps[step] for step in sorted(steps)]


def scalar_signal(series: Mapping[str, Points], trained: Iterable[int]) -> tuple[str | None, list[dict[str, int]]]:
    """The same per-step counts for a run without ``rollouts.jsonl``, from the scalars a recipe may log:
    ``<ns>/zero_variance_groups`` next to ``<ns>/groups``. Scalars cannot tell too hard from too easy, so
    the entries hold ``has_signal`` and ``zero_variance`` only. Returns the metric read and the entries."""
    trained = set(trained)
    for name in sorted(series):
        if not name.endswith("/zero_variance_groups") or name.startswith(("eval/", "val/")):
            continue
        totals = dict(map(tuple, series.get(name.removesuffix("zero_variance_groups") + "groups", ())))
        steps = []
        for step, zero in series[name]:
            total = totals.get(step, 0)
            if step in trained and total > 0:
                zero = int(min(max(zero, 0), total))
                steps.append({"step": step, "groups": int(total), "has_signal": int(total) - zero,
                              "zero_variance": zero})
        if steps:
            return name, steps
    return None, []


def eval_splits(series: Mapping[str, Points]) -> tuple[str, list[tuple[str, Points]], int]:
    """The per-split evaluation scores a run logged, whatever its task: ``(what they measure, [(split,
    points)], how many more splits were left out)``.

    A split is read from the last component of a namespaced name, ``<ns>/eval_<split>_<score>``
    (``math/eval_apex_exact_match`` is the split ``apex``; without a known score ending the whole rest is
    the split), or from a ``split/<name>`` component (``eval/split/hard``). The same quantity logged to
    both ``eval.jsonl`` and ``metrics.jsonl`` is one series; ``eval.jsonl`` wins where both hold a step.
    When splits are scored in several ways, the score most splits share is shown. Counts and settings
    (``eval_k``, ``eval_<split>_num_problems``) are not scores, and a score over the whole evaluation
    (``<ns>/eval_exact_match``) is not a split."""
    found: dict[str, dict[str, dict[int, Any]]] = {}  # score -> split -> step -> value
    for name in sorted(series, key=lambda name: (name.startswith("eval/"), name)):
        parts = name.removeprefix("eval/").split("/")
        split, score = "", ""
        if len(parts) > 1 and parts[-1].startswith("eval_"):
            rest = parts[-1][len("eval_"):]
            if rest in SCORE_SUFFIXES:  # `eval_exact_match`, `eval_mean_reward`: the whole evaluation, no split
                continue
            score = next((suffix for suffix in SCORE_SUFFIXES if rest.endswith(f"_{suffix}")), "")
            split = rest[:-len(score) - 1] if score else ("" if _NOT_A_SCORE.search(rest) else rest)
        elif "split" in parts[:-1]:
            at = parts.index("split")
            split, score = parts[at + 1], "/".join(parts[at + 2:])
            split = "" if _NOT_A_SCORE.search(score) else split
        if split:
            found.setdefault(score, {}).setdefault(split, {}).update((step, value) for step, value in series[name])
    if not found:
        return "", [], 0
    rank = {suffix: position for position, suffix in enumerate(SCORE_SUFFIXES)}
    score = max(found, key=lambda score: (len(found[score]), -rank.get(score, len(rank))))
    splits = [(split, [[step, values[step]] for step in sorted(values)])
              for split, values in sorted(found[score].items())]
    return score, splits[:MAX_SPLITS], max(len(splits) - MAX_SPLITS, 0)


def _merged(*sources: Iterable[Sequence[Any]]) -> Points:
    """Several series of one quantity as one, by step: a later source wins where two hold a step."""
    by_step: dict[Any, Any] = {}
    for points in sources:
        by_step.update((step, value) for step, value in points)
    return [[step, by_step[step]] for step in sorted(by_step)]


def _series(key: str, label: str, points: Points, *, axis: str = "left", unit: str = "num", color: int = 1,
            metric: str | None = None, counts: Points | None = None, smooth: bool = True) -> dict[str, Any]:
    """One drawn series: ``points`` as logged, ``smooth`` their EMA (the points themselves where a
    moving average means nothing: bars), ``counts`` the absolute numbers behind shares."""
    return {"key": key, "label": label, "metric": metric, "axis": axis, "unit": unit, "color": color,
            "points": points, "smooth": ema(points) if smooth else points, "counts": counts}


def _axis(label: str, unit: str, low: float | None = None, high: float | None = None) -> dict[str, Any]:
    return {"label": label, "unit": unit, "min": low, "max": high}


def _tip(label: str, points: Iterable[Sequence[Any]], unit: str = "num") -> dict[str, Any]:
    return {"label": label, "unit": unit, "points": [list(point) for point in points]}


def _panel(key: str, title: str, kind: str, series: list[dict[str, Any]], left: dict[str, Any], *,
           right: dict[str, Any] | None = None, compare: bool = False, refs: Sequence[dict[str, Any]] = (),
           tips: Sequence[dict[str, Any]] = (), badges: Sequence[str] = (), note: str | None = None,
           empty: str = "", extra_lines: Sequence[dict[str, Any]] = ()) -> dict[str, Any]:
    """One panel, in the shape the page draws: ``kind`` is ``lines`` (one or two axes), ``stack`` (one
    bar per step, split by series) or ``bars`` (one bar per series: a single evaluation). ``compare``
    says whether other runs are overlaid. ``empty`` is set, and says why, when no series holds a point."""
    series = [line for line in series if line["points"]]
    overlays = [line for line in extra_lines if line["points"]]
    payload: dict[str, Any] = {
        "key": key, "title": title, "kind": kind, "compare": compare, "axes": {"left": left, "right": right},
        "series": series, "refs": list(refs), "tips": [tip for tip in tips if tip["points"]],
        "badges": list(badges), "note": note, "empty": None if (series or overlays) else empty,
    }
    if overlays:
        payload["extraLines"] = overlays
    return payload


def _card(key: str, label: str, value: Any = None, unit: str = "num", *, step: int | None = None,
          metric: str | None = None, delta: float | None = None, delta_from: int | None = None,
          badge: str | None = None, level: str | None = None, subs: Sequence[dict[str, Any]] = (),
          note: str | None = None) -> dict[str, Any]:
    return {"key": key, "label": label, "metric": metric, "value": value, "unit": unit, "step": step,
            "delta": delta, "delta_from": delta_from, "badge": badge, "level": level,
            "subs": [sub for sub in subs if sub["value"] is not None], "note": note}


def _sub(label: str, value: Any, unit: str = "num", level: str | None = None) -> dict[str, Any]:
    return {"label": label, "value": value, "unit": unit, "level": level}


def _level(value: float | None, warn: float, error: float | None = None, *, below: bool = False) -> str | None:
    """``warn`` / ``error`` when ``value`` is past that threshold (under it with ``below``), else ``None``."""
    if value is None:
        return None
    past = (lambda limit: value < limit) if below else (lambda limit: value > limit)
    return "error" if error is not None and past(error) else "warn" if past(warn) else None


def _at(points: Sequence[Sequence[Any]], step: int | None) -> Any:
    return next((value for at, value in points if at == step), None)


def _latest(points: Sequence[Sequence[Any]]) -> tuple[Any, Any]:
    return tuple(points[-1]) if points else (None, None)


def _is_multi_attempt_eval(row: Mapping[str, Any]) -> bool:
    """Whether an ``eval.jsonl`` row evaluated multiple attempts per problem."""
    eval_k = _number(row.get("eval_k"))
    if eval_k is not None and eval_k > 1:
        return True
    num_total = _number(row.get("num_total"))
    if num_total is None:
        num_total = _number(row.get("math/num_problems"))
    if num_total is not None and num_total > 0:
        for key in ("math/num_graded", "num_attempts"):
            count = _number(row.get(key))
            if count is not None and count > num_total:
                return True
    return False


def _learning(
    series: Mapping[str, Points],
    trained: set[int],
    eval_only: bool,
    evals: Iterable[Mapping[str, Any]] = (),
) -> tuple[dict, dict, dict]:
    """The learning-curve panel and the two cards read from it: train reward and eval score."""
    names = [*TRAIN_REWARD, *sorted(name for name in series if _LOSS.search(name))]  # an SFT run plots its loss
    reward_name = next((name for name in names if any(step in trained for step, _ in series.get(name, ()))), None)
    reward = [point for point in series.get(reward_name, ()) if point[0] in trained]
    logged, evaluated, unit = next((pair for pair in EVAL_SCORE if pair[0] in series or f"eval/{pair[1]}" in series),
                                   EVAL_SCORE[0])
    fallback_score = _merged(series.get(logged, ()), series.get(f"eval/{evaluated}", ()))
    eval_rows = rows_by_step(evals)
    exact_match = series.get("eval/math/exact_match_rate", [])
    use_exact_match = bool(exact_match) and any(
        _number(row.get("math/exact_match_rate")) is not None and _is_multi_attempt_eval(row)
        for row in eval_rows.values()
    )
    if use_exact_match:
        score = exact_match
        unit = "pct"
        score_metric = "eval/math/exact_match_rate"
        score_label = "eval exact match (all)"
        shared_axis_label = "reward \u00b7 exact match"
        pass_at_1 = _merged(series.get("val/pass_at_1", ()), series.get("eval/pass_at_1", ()))
        tips = [_tip("eval pass@1", pass_at_1, "pct")] if pass_at_1 else []
    else:
        score = fallback_score
        score_metric = logged
        score_label = "eval pass@1" if unit == "pct" else "eval reward"
        shared_axis_label = "reward \u00b7 pass@1"
        pass_at_1 = []
        tips = []
    reward_label = "train reward" if reward_name in TRAIN_REWARD else reward_name or "train reward"
    # The eval score keeps its own axis when the reward is not on a 0..1 scale as well.
    shared = unit == "pct" and reward_name in TRAIN_REWARD and all(0.0 <= value <= 1.0 for _, value in reward)
    lines = [_series("train_reward", reward_label, reward, metric=reward_name, color=1),
             _series("eval_score", score_label, score, metric=score_metric, unit=unit,
                     axis="left" if shared or not reward else "right", color=2)]
    two_axes = bool(reward) and bool(score) and not shared
    note_parts = []
    if reward:
        note_parts.append(f"{reward_label}: optimizer steps only")
    if score:
        has_baseline = any(step == 0 for step, _ in score)
        eval_prefix = "eval exact match (all)" if use_exact_match else "eval"
        note_parts.append(f"{eval_prefix}: includes the step 0 baseline" if has_baseline
                          else f"{eval_prefix}: no step 0 baseline")
    elif reward:
        note_parts.append("no evaluation logged")
    panel = _panel(
        "learning", "Learning curve", "lines", lines,
        _axis(shared_axis_label if shared and score else reward_label if reward else lines[1]["label"],
              "num" if reward else unit, *((0.0, 1.0) if shared and score else (None, None))),
        right=_axis(lines[1]["label"], unit, *((0.0, 1.0) if unit == "pct" else (None, None))) if two_axes else None,
        compare=True, tips=tips, badges=["eval-only"] if eval_only else [],
        note=" \u00b7 ".join(note_parts) or None,
        empty="No train reward and no evaluation score was logged.")
    step, value = _latest(reward)
    train = _card(
        "train_reward", "Train Reward" if reward_name in TRAIN_REWARD or not reward_name else reward_name, value,
        step=step, metric=reward_name, badge="eval-only" if eval_only else None,
        delta=value - reward[0][1] if len(reward) > 1 else None, delta_from=reward[0][0] if len(reward) > 1 else None,
        note="no optimizer step: this run only evaluates" if eval_only else None if reward
        else "no optimizer step yet" if not trained else "no reward logged")
    step, value = _latest(score)
    eval_note: str | None
    if not score:
        eval_note = "no evaluation logged"
    elif use_exact_match:
        pass1_at_step = _at(pass_at_1, step)
        eval_note = (f"exact match (all) \u00b7 pass@1 {pass1_at_step:.1%}"
                     if pass1_at_step is not None else "exact match (all)")
    else:
        eval_note = None
    scored = _card(
        "eval_score", "Eval Score", value, unit, step=step, metric=score_metric if score else None,
        delta=value - score[0][1] if len(score) > 1 else None, delta_from=score[0][0] if len(score) > 1 else None,
        note=eval_note)
    return panel, train, scored


def _length(series: Mapping[str, Points]) -> tuple[dict, dict]:
    """The length-and-truncation panel and its card."""
    mean, clip = series.get("response_length/mean", []), series.get("response_length/clip_ratio", [])
    own = sorted(name for name in series if name.endswith("/unclosed_think_rate")
                 and not name.startswith(("eval/", "val/")))
    if own:
        open_name, unclosed = own[0], series[own[0]]
    else:  # no task metric for it: what the evaluation left open
        open_name = "1 \u2212 val/thinking_closed_rate"
        unclosed = [[step, 1.0 - value] for step, value in series.get("val/thinking_closed_rate", ())]
    turns = series.get("num_turns/mean", [])
    multi_turn = bool(turns) and max(value for _, value in turns) > 1.0
    # Without a length there is nothing for a token axis to measure: the shares take the left axis.
    side, shares = "right" if mean else "left", _axis("share of rollouts", "pct", 0.0, 1.0)
    panel = _panel(
        "length", "Length & truncation", "lines",
        [_series("mean", "response length", mean, metric="response_length/mean", unit="tokens", color=1),
         _series("clip", "clip ratio", clip, metric="response_length/clip_ratio", axis=side, unit="pct", color=8),
         _series("unclosed", "unclosed think", unclosed, metric=open_name, axis=side, unit="pct", color=7)],
        _axis("tokens", "tokens") if mean else shares, right=shares if mean else None, compare=True,
        tips=[_tip("length min", series.get("response_length/min", ()), "tokens"),
              _tip("length max", series.get("response_length/max", ()), "tokens"),
              _tip("non-aborted mean", series.get("response_length_non_aborted/mean", ()), "tokens"),
              *([_tip("turns / episode", turns)] if multi_turn else [])],
        badges=[f"multi-turn \u00b7 {turns[-1][1]:.1f} turns"] if multi_turn else [],
        note=f"unclosed think: {open_name}" if unclosed else None,
        empty="No response_length/* metric was logged.")
    step, value = _latest(mean)
    last_clip, last_open = _latest(clip)[1], _latest(unclosed)[1]
    card = _card(
        "response_length", "Resp Len / Clip", value, "tokens", step=step, metric="response_length/mean",
        level=_level(last_clip, CLIP_RATIO_MAX, CLIP_RATIO_MAX * SEVERE),
        subs=[_sub("clip", last_clip, "pct", _level(last_clip, CLIP_RATIO_MAX, CLIP_RATIO_MAX * SEVERE)),
              _sub("unclosed think", last_open, "pct", _level(last_open, THINKING_OPEN_MAX))],
        note=None if mean else "no response length logged")
    return panel, card


def _signal(records: RunRecords, series: Mapping[str, Points], trained: set[int],
            logged: set[int]) -> tuple[dict, dict]:
    """The group-signal panel and its card, from the rollout index or, without one, from scalars."""
    source, kinds = "rollouts.jsonl", SIGNAL_KINDS
    # A run recorded as evaluation only has no training group, whether its rollouts are tagged or not.
    steps = [] if declared_eval_only(records.run) else group_signal(records.rollouts, trained, logged)
    if not steps:
        source, steps = scalar_signal(series, trained)
        kinds = ("has_signal", "zero_variance")
    lines = [_series(kind, SIGNAL_LABELS[kind], [[entry["step"], entry[kind] / entry["groups"]] for entry in steps],
                     unit="pct", color=SIGNAL_COLORS[kind], counts=[[entry["step"], entry[kind]] for entry in steps],
                     smooth=False) for kind in kinds if any(entry[kind] for entry in steps)]
    panel = _panel(
        "signal", "Group signal", "stack", lines, _axis("share of groups", "pct", 0.0, 1.0),
        tips=[_tip("groups", [[entry["step"], entry["groups"]] for entry in steps])],
        note=f"training groups only \u00b7 from {source}" if steps else None,
        empty="No training group to classify: this run has no training rollouts in rollouts.jsonl and logged "
              "no */zero_variance_groups next to */groups.")
    last = steps[-1] if steps else None
    share = (lambda kind: last[kind] / last["groups"]) if last else (lambda kind: None)
    wasted = None if last is None else 1.0 - share("has_signal")
    card = _card(
        "signal_groups", "Signal Groups", share("has_signal"), "pct", step=last["step"] if last else None,
        level=_level(wasted, 0.5, 0.9),
        subs=[_sub(label, share(kind), "pct") for kind, label in (
            ("all_wrong", "all wrong"), ("all_right", "all right"), ("zero_variance", "zero variance"))
            if last and kind in last] + ([_sub("nothing graded", share("failed"), "pct")]
                                         if last and last.get("failed") else []),
        note=f"{last['groups']} groups" if last else "no training groups")
    return panel, card


def _drift(series: Mapping[str, Points]) -> tuple[dict, dict]:
    """The drift panel (rollout KL, which includes policy lag, against the same-weights mismatch) and its
    card."""
    rollout, mismatch = series.get("rollout_corr/k3_kl", []), series.get("train_infer_mismatch/k3_kl", [])
    ess = series.get("rollout_corr/rollout_is_eff_sample_size", [])
    panel = _panel(
        "drift", "Policy drift vs train-infer mismatch", "lines",
        [_series("rollout_k3_kl", "rollout k3_kl (with policy lag)", rollout, metric="rollout_corr/k3_kl", color=1),
         _series("mismatch_k3_kl", "mismatch k3_kl (same weights)", mismatch, metric="train_infer_mismatch/k3_kl",
                 color=2),
         _series("ess", "ESS", ess, metric="rollout_corr/rollout_is_eff_sample_size", axis="right", unit="pct",
                 color=3)],
        _axis("k3_kl", "num", 0.0), right=_axis("effective sample size", "pct", 0.0, 1.0), compare=True,
        refs=[{"axis": "left", "value": KL_WARN, "label": f"warn {KL_WARN:g}", "level": "warn"},
              {"axis": "left", "value": KL_ERROR, "label": f"error {KL_ERROR:g}", "level": "error"}],
        tips=[_tip("MIS masked", series.get("rollout_corr/rollout_rs_masked_fraction", ()), "pct"),
              _tip("mismatch masked", series.get("train_infer_mismatch/mis_masked_fraction", ()), "pct"),
              _tip("mismatch p95 |\u0394 logp|", series.get("train_infer_mismatch/p95_abs_logp_diff", ())),
              _tip("staleness mean", series.get("async/staleness_mean", ())),
              _tip("stale masked", series.get("async/stale_masked_fraction", ()), "pct")],
        note=None if mismatch or not rollout else "no train_infer_mismatch/* logged: the KL shown includes policy lag",
        empty="No rollout_corr/* or train_infer_mismatch/* metric was logged.")
    (step, value), last_mismatch, last_ess = _latest(rollout), _latest(mismatch)[1], _latest(ess)[1]
    levels = [_level(value, K3_KL_MAX, K3_KL_MAX * SEVERE), _level(last_mismatch, KL_WARN, KL_ERROR),
              _level(last_ess, ESS_MIN, ESS_MIN / SEVERE, below=True)]
    card = _card(
        "drift", "KL / Mismatch / ESS", value, step=step, metric="rollout_corr/k3_kl",
        level="error" if "error" in levels else "warn" if "warn" in levels else None,
        subs=[_sub("mismatch", last_mismatch, "num", levels[1]), _sub("ESS", last_ess, "pct", levels[2])],
        note=None if rollout else "no rollout_corr/k3_kl logged")
    return panel, card


def _eval_breakdown(series: Mapping[str, Points]) -> tuple[dict, list[dict]]:
    """The per-split evaluation panel, and the split lines of the eval-score card. Without per-split
    metrics it falls back to every ``pass_at_<k>`` and the evaluation's mean reward, so it is only empty
    for a run that never evaluated. One evaluation is drawn as bars, several as lines."""
    score, splits, more = eval_splits(series)
    if splits:
        lines = [_series(f"split:{split}", split, points, unit="pct", color=position % MAX_SPLITS + 1)
                 for position, (split, points) in enumerate(splits)]
        left_out = f" \u00b7 {more} more in All Metrics" if more else ""
        note = f"{score.replace('_', ' ') or 'score'} by split{left_out}"
    else:
        passes: dict[int, list[Points]] = {}
        for name in sorted(series, key=lambda name: (name.startswith("eval/"), name)):
            match = _PASS_AT.search(name)
            if match and not name.startswith(TRAINING_PREFIXES):
                passes.setdefault(int(match.group(1)), []).append(series[name])
        lines = [_series(f"pass_at_{k}", f"pass@{k}", _merged(*passes[k]), unit="pct", color=position % MAX_SPLITS + 1)
                 for position, k in enumerate(sorted(passes))]
        reward = _merged(series.get("val/reward/mean", ()), series.get("eval/mean_reward", ()))
        lines.append(_series("eval_reward", "eval reward mean", reward, color=len(lines) % MAX_SPLITS + 1))
        note = "no per-split metric logged: overall evaluation scores"
    lines = [line for line in lines if line["points"]]
    steps = {step for line in lines for step, _ in line["points"]}
    single = len(steps) == 1
    for line in lines:
        line["smooth"] = line["points"] if single else line["smooth"]
    within_unit = all(0.0 <= value <= 1.0 for line in lines for _, value in line["points"])
    for line in lines if splits else ():  # a split scored outside 0..1 (a mean reward) is not a share
        line["unit"] = "pct" if within_unit else "num"
    panel = _panel(
        "eval_breakdown", "Eval breakdown", "bars" if single else "lines", lines,
        _axis("score", "pct" if within_unit else "num", 0.0, 1.0 if within_unit else None), compare=True,
        note=(note + (f" \u00b7 one evaluation, at step {next(iter(steps))}" if single else "")) if lines else None,
        empty="No evaluation was logged: eval.jsonl is empty and there is no val/* metric.")
    latest = max(steps, default=None)
    ranked = sorted(((_at(points, latest), split) for split, points in splits if _at(points, latest) is not None))
    shown = ranked if len(ranked) <= 3 else [*ranked[:2], ranked[-1]]  # the two weakest splits and the strongest
    return panel, [_sub(split, value, "pct" if within_unit else "num") for value, split in shown]


def _timing(
    metrics: Mapping[int, Mapping[str, Any]],
    series: Mapping[str, Points],
    *,
    is_async: bool = False,
    config: Mapping[str, Any] | None = None,
) -> tuple[dict, dict]:
    """The per-step phase panel and the step-time card."""
    phase_order = ASYNC_TIMING_PHASES if is_async else TIMING_PHASES
    steps = []
    for step, row in metrics.items():
        phases: dict[str, float] = {}
        for phase in phase_order:
            if phase == "buffer_wait":
                val = _buffer_wait_s(row)
            elif phase == "probe":
                val = _probe_s(row)
            else:
                raw = _number(row.get(f"timing_s/{phase}"))
                val = None if raw is None else float(raw)
            if val is not None:
                phases[phase] = val
        total = _number(row.get(STEP_TOTAL))
        if phases or total is not None:
            spent = sum(phases.values())
            total = spent if total is None else total
            steps.append({"step": step, "phases": phases, "total_s": total, "other": max(total - spent, 0.0)})
    names = [phase for phase in phase_order if any(phase in entry["phases"] for entry in steps)]

    def _phase_metric(phase: str) -> str:
        if phase == "buffer_wait":
            return "timing_s/buffer_wait" if "timing_s/buffer_wait" in series else "timing_s/rollout"
        if phase == "probe":
            if "timing_s/drift_probe" in series and "timing_s/mismatch_probe" not in series:
                return "timing_s/drift_probe"
            return "timing_s/mismatch_probe"
        return f"timing_s/{phase}"

    lines = [_series(phase, PHASE_LABELS.get(phase, phase), [[entry["step"], entry["phases"][phase]]
                                                             for entry in steps if phase in entry["phases"]],
                     metric=_phase_metric(phase), unit="secs", color=TIMING_COLORS[phase], smooth=False)
             for phase in names]
    if any(entry["other"] > OTHER_SHARE_MIN * entry["total_s"] for entry in steps):
        lines.append(_series("other", "other", [[entry["step"], entry["other"]] for entry in steps], unit="secs",
                             color=TIMING_COLORS["other"], smooth=False))
    tallest = max((sum(value for line in lines for at, value in line["points"] if at == entry["step"])
                   for entry in steps), default=None)
    tips = [_tip("step total", [[entry["step"], entry["total_s"]] for entry in steps], "secs"),
            _tip("prompt cache hit", series.get("perf/prompt_cache_hit_ratio", ()), "pct"),
            _tip("tokens", series.get("perf/total_num_tokens", ()), "tokens")]
    if is_async and "timing_s/rollout_wall" in series:
        tips.append(_tip("slot dispatch\u2192done (max)", series["timing_s/rollout_wall"], "secs"))
    panel_note = ("Trainer wall-clock; rollouts run concurrently in background pool" if is_async else None)
    panel = _panel(
        "timing", "Step time by phase", "stack", lines, _axis("seconds", "secs", 0.0, tallest),
        tips=tips, note=panel_note, empty="No timing_s/* metric was logged.")
    if not steps:
        return panel, _card("step_time", "Step Wall Time", unit="secs", metric=STEP_TOTAL, note="no step timing logged")
    last = steps[-1]
    slowest = sorted(last["phases"], key=last["phases"].get, reverse=True)  # the phase to look at comes first
    subs = [_sub(PHASE_LABELS.get(phase, phase), last["phases"][phase], "secs") for phase in slowest]
    card_note: str | None = None
    if is_async:
        note_parts: list[str] = []
        bw = last["phases"].get("buffer_wait")
        wait_ratio = (bw / last["total_s"]) if (bw is not None and last["total_s"] > 0) else None
        if wait_ratio is not None:
            subs.append(_sub("Wait ratio", wait_ratio, "pct"))
            note_parts.append(f"Wait ratio {wait_ratio:.1%}")
        cfg = config if isinstance(config, Mapping) else {}
        gps = _number(cfg.get("groups_per_step"))
        backlog_pts = series.get("async/completed_backlog") or series.get("async/buffer_groups") or []
        backlog_val = _latest(backlog_pts)[1]
        if backlog_val is not None and gps is not None and gps > 0:
            backlog_steps = float(backlog_val) / float(gps)
            subs.append(_sub("Backlog", round(backlog_steps, 2), "num"))
            note_parts.append(f"Backlog {backlog_steps:.1f} steps")
        elif backlog_val is not None:
            subs.append(_sub("Backlog", float(backlog_val), "num"))
            note_parts.append(f"Backlog {backlog_val:g} groups")
        card_note = " \u00b7 ".join(note_parts) or None
    card = _card("step_time", "Step Wall Time", last["total_s"], "secs", step=last["step"], metric=STEP_TOTAL,
                 subs=subs, note=card_note)
    return panel, card


# ===== Async historical derivation, overview panels, and 5-swimlane timeline =====


def clear_async_cache() -> None:
    """Clear the bounded derivation/timeline cache (for tests)."""
    with _ASYNC_DERIVE_LOCK:
        _ASYNC_DERIVE_CACHE.clear()


def _async_cap_config(config: Mapping[str, Any] | None) -> tuple[float | None, str | None]:
    cfg = config if isinstance(config, Mapping) else {}
    gps = _number(cfg.get("groups_per_step"))
    steps_ahead = _number(cfg.get("sampling_steps_ahead"))
    if steps_ahead is None:
        steps_ahead = _number(cfg.get("steps_ahead"))
    if steps_ahead is not None and gps is not None and gps > 0:
        cap = float((steps_ahead + 1) * gps)
        return cap, f"cap {cap:g} ({steps_ahead:g}+1)\u00d7{gps:g}"
    mif = _number(cfg.get("max_in_flight_groups"))
    if mif is not None and mif > 0:
        return float(mif), f"max in-flight {mif:g}"
    return None, None


def _async_cache_sig(records: RunRecords, config: Mapping[str, Any]) -> tuple[Any, ...]:
    stamps = records.stream_stamps
    if stamps:
        sig: tuple[Any, ...] = (
            stamps.get("metrics", (0, 0)),
            stamps.get("events", (0, 0)),
            stamps.get("rollouts", (0, 0)),
        )
    else:
        sig = (records.version, len(records.metrics), len(records.events), len(records.rollouts))
    cfg_sig = (
        _number(config.get("groups_per_step")),
        _number(config.get("group_size")),
        _number(config.get("max_staleness")),
        _number(config.get("sampling_steps_ahead")),
        _number(config.get("steps_ahead")),
        _number(config.get("max_in_flight_groups")),
        _number(config.get("concurrency")),
    )
    return (sig, cfg_sig)


def _derive_async_data(
    records: RunRecords,
    metrics: Mapping[int, Mapping[str, Any]],
    config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Compute cached derived async per-step metrics and the 5-swimlane async timeline model.

    Cached per ``run_id`` with a single ``(signature, result)`` entry so live polling overwrites
    the superseded snapshot instead of accumulating stale entries.
    """
    cfg = config if isinstance(config, Mapping) else {}
    sig = _async_cache_sig(records, cfg)
    run_id = records.run_id
    with _ASYNC_DERIVE_LOCK:
        cached = _ASYNC_DERIVE_CACHE.get(run_id)
        if cached is not None and cached[0] == sig:
            _ASYNC_DERIVE_CACHE.move_to_end(run_id)
            return cached[1]

    result = _compute_async_data(records, metrics, cfg)
    with _ASYNC_DERIVE_LOCK:
        _ASYNC_DERIVE_CACHE[run_id] = (sig, result)
        _ASYNC_DERIVE_CACHE.move_to_end(run_id)
        while len(_ASYNC_DERIVE_CACHE) > _ASYNC_DERIVE_CACHE_MAX:
            _ASYNC_DERIVE_CACHE.popitem(last=False)
    return result


def reconciled_buffer_counters(records: RunRecords) -> list[dict[str, Any]]:
    """Reconciled Chrome Trace ``"C"`` ``buffer`` ``{ready, running}`` events for an async run."""
    metrics = rows_by_step(records.metrics)
    if not is_async_run(records.run, metrics):
        return []
    config = records.run.get("config") if isinstance(records.run.get("config"), dict) else {}
    tl = _derive_async_data(records, metrics, config)["timeline"]
    if not tl:
        return []
    pts = (tl.get("backlog") or {}).get("points") or []
    return [
        {"name": "buffer", "cat": "async", "ph": "C", "pid": 0, "tid": 0, "ts": int(ts),
         "args": {"ready": int(ready), "running": int(running)}}
        for ts, ready, running in pts
    ]


def _compute_async_data(
    records: RunRecords,
    metrics: Mapping[int, Mapping[str, Any]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Pure derivation over ``records.events``, ``records.rollouts``, and ``metrics``."""
    # 1. Index training rollouts by rollout_id and step.
    rollout_by_id: dict[str, Mapping[str, Any]] = {}
    rollouts_by_step: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in records.rollouts:
        if is_eval_rollout(row):
            continue
        rid = row.get("rollout_id")
        step = _step(row)
        if isinstance(rid, str) and rid:
            rollout_by_id[rid] = row
        if step is not None and step > 0:
            rollouts_by_step[step].append(row)

    # 2. Scan events.jsonl (X, i, C).
    step_spans: dict[int, dict[str, Any]] = {}
    fb_start_by_step: dict[int, int] = {}
    opt_end_by_step: dict[int, int] = {}
    trainer_phases: list[dict[str, Any]] = []
    publish_markers: list[dict[str, Any]] = []
    policy_live_versions: set[int] = set()
    slot_dispatch_ts: dict[str, int] = {}
    group_ready_ts: dict[str, int] = {}
    group_consumed_info: dict[str, dict[str, Any]] = {}
    explicit_buffer_pts: list[list[int]] = []
    raw_rollout_spans: list[dict[str, Any]] = []

    min_ts: int | None = None
    max_ts: int | None = None

    def _touch(a: int, b: int) -> None:
        nonlocal min_ts, max_ts
        min_ts = a if min_ts is None else min(min_ts, a)
        max_ts = b if max_ts is None else max(max_ts, b)

    for event in records.events:
        ph = event.get("ph", "X")
        ts = _number(event.get("ts"))
        if ts is None:
            continue
        ts_i = int(ts)
        args = event.get("args") if isinstance(event.get("args"), Mapping) else {}
        name = str(event.get("name", ""))
        cat = str(event.get("cat", ""))

        if ph == "C":
            _touch(ts_i, ts_i)
            if name == "buffer":
                ready_v = _number(args.get("ready"))
                running_v = _number(args.get("running"))
                if ready_v is not None or running_v is not None:
                    explicit_buffer_pts.append([ts_i, int(round(ready_v or 0)), int(round(running_v or 0))])
            continue

        if ph == "i":
            _touch(ts_i, ts_i)
            if name == "policy_live":
                ver = _number(args.get("policy_version"))
                step_v = _step(args)
                if ver is not None:
                    ver_i = int(ver)
                    policy_live_versions.add(ver_i)
                    publish_markers.append({"ts": ts_i, "version": ver_i, "step": step_v, "label": f"v{ver_i} live"})
            elif name == "slot_dispatch":
                gid = args.get("group_id")
                if isinstance(gid, str) and gid:
                    slot_dispatch_ts[gid] = min(slot_dispatch_ts.get(gid, ts_i), ts_i)
                if args.get("slot") is not None:
                    slot_key = f"slot-{args['slot']}"
                    slot_dispatch_ts[slot_key] = min(slot_dispatch_ts.get(slot_key, ts_i), ts_i)
            elif name == "group_ready":
                gid = args.get("group_id")
                if isinstance(gid, str) and gid:
                    group_ready_ts[gid] = ts_i
                elif args.get("slot") is not None:
                    group_ready_ts[f"slot-{args['slot']}"] = ts_i
            elif name == "group_consumed":
                gid = args.get("group_id")
                key = gid if isinstance(gid, str) and gid else (
                    f"slot-{args['slot']}" if args.get("slot") is not None else None)
                if key is not None:
                    group_consumed_info[key] = {
                        "ts": ts_i,
                        "step": _step(args),
                        "staleness": _number(args.get("staleness")),
                    }
            continue

        if ph != "X":
            continue

        dur_i = max(int(_number(event.get("dur")) or 0), 0)
        end_i = ts_i + dur_i
        _touch(ts_i, end_i)

        if cat == "step":
            step_v = _step(args)
            if step_v is not None:
                prev = step_spans.get(step_v)
                if prev is None:
                    step_spans[step_v] = {"step": step_v, "t0": ts_i, "t1": end_i, "updated": args.get("updated")}
                else:
                    prev["t0"] = min(prev["t0"], ts_i)
                    prev["t1"] = max(prev["t1"], end_i)
        elif cat == "trainer":
            step_v = _step(args)
            kind = "probe" if "probe" in name else "train"
            if name == "forward_backward" and step_v is not None:
                fb_start_by_step[step_v] = min(fb_start_by_step.get(step_v, ts_i), ts_i)
            elif name == "optim_step" and step_v is not None:
                opt_end_by_step[step_v] = max(opt_end_by_step.get(step_v, end_i), end_i)
            trainer_phases.append({"name": name, "kind": kind, "step": step_v, "t0": ts_i, "t1": end_i, "dur": dur_i})
        elif cat == "publish":
            step_v = _step(args)
            ver = _number(args.get("policy_version"))
            if ver is None:
                match = _PUBLISH_VERSION.search(name)
                ver = int(match.group(1)) if match else None
            trainer_phases.append({
                "name": name, "kind": "publish", "step": step_v, "t0": ts_i, "t1": end_i, "dur": dur_i,
            })
            if ver is not None and int(ver) not in policy_live_versions:
                publish_markers.append({"ts": end_i, "version": int(ver), "step": step_v, "label": f"v{int(ver)} live"})
        elif cat == "checkpoint":
            step_v = _step(args)
            trainer_phases.append({"name": name, "kind": "save", "step": step_v, "t0": ts_i, "t1": end_i, "dur": dur_i})
        elif cat == "eval":
            step_v = _step(args)
            trainer_phases.append({"name": name, "kind": "eval", "step": step_v, "t0": ts_i, "t1": end_i, "dur": dur_i})
        elif cat == "rollout":
            raw_rollout_spans.append({
                "ts": ts_i, "end": end_i, "dur": dur_i, "name": name, "args": args,
            })

    # Add synthetic buffer_wait phase bars inside Trainer Steps: [step_t0, fb_start].
    for step_v, frame in sorted(step_spans.items()):
        fb_start = fb_start_by_step.get(step_v)
        if fb_start is not None and fb_start > frame["t0"]:
            trainer_phases.append({
                "name": "buffer_wait", "kind": "buffer_wait", "step": step_v,
                "t0": frame["t0"], "t1": fb_start, "dur": fb_start - frame["t0"],
            })

    trainer_phases.sort(key=lambda item: (item["t0"], item["t1"]))
    # Deduplicate publish_markers (policy_live wins over publish span for the same version).
    seen_pub: dict[int, dict[str, Any]] = {}
    for marker in publish_markers:
        ver_i = marker["version"]
        if ver_i not in seen_pub or ver_i in policy_live_versions:
            seen_pub[ver_i] = marker
    publishes = sorted(seen_pub.values(), key=lambda m: (m["ts"], m["version"]))

    # 3. Build trainer version timeline from optim_step completions for staleness decomposition.
    opt_ends: list[tuple[int, int]] = []
    for step_v, opt_end in sorted(opt_end_by_step.items(), key=lambda kv: kv[1]):
        row = metrics.get(step_v, {})
        tv = _number(row.get("async/trainer_version"))
        if tv is None:
            tv = _number(row.get("policy_version"))
        opt_ends.append((opt_end, int(tv) if tv is not None else step_v))
    opt_end_ts = [t for t, _ in opt_ends]

    def _trainer_version_at(t: int) -> int:
        idx = bisect.bisect_right(opt_end_ts, t)
        return opt_ends[idx - 1][1] if idx > 0 else 0

    # 4. Pack rollout spans by start-time first-fit & join with rollouts.jsonl for true behavior version.
    raw_rollout_spans.sort(key=lambda s: (s["ts"], s["dur"]))
    worker_ends: list[int] = []
    rollout_spans: list[dict[str, Any]] = []
    span_by_rid: dict[str, dict[str, Any]] = {}
    group_spans: dict[str, list[dict[str, Any]]] = defaultdict(list)
    versions_seen: set[int] = set()

    for sp in raw_rollout_spans:
        args = sp["args"]
        rid = args.get("rollout_id")
        if not (isinstance(rid, str) and rid):
            rid = sp["name"] if sp["name"] in rollout_by_id else None
        rrow = rollout_by_id.get(rid) if isinstance(rid, str) else None

        gid: str | None = None
        if rrow is not None and isinstance(rrow.get("group_id"), str) and rrow["group_id"]:
            gid = rrow["group_id"]
        elif isinstance(args.get("group_id"), str) and args["group_id"]:
            gid = args["group_id"]
        elif isinstance(rid, str) and rid:
            gid = _ROLLOUT_SUFFIX.sub("", rid)
        elif args.get("slot") is not None:
            gid = f"slot-{args['slot']}"
        elif isinstance(sp["name"], str) and _ROLLOUT_SUFFIX.search(sp["name"]):
            gid = _ROLLOUT_SUFFIX.sub("", sp["name"])

        # True behavior policy_version from rollouts.jsonl; fallback to span dispatch policy_version.
        beh_v = _number(rrow.get("min_policy_version")) if rrow is not None else None
        if beh_v is not None:
            ver_i: int | None = int(beh_v)
            ver_dispatch = False
        else:
            disp_v = _number(args.get("policy_version"))
            ver_i = int(disp_v) if disp_v is not None else None
            ver_dispatch = ver_i is not None
        if ver_i is not None:
            versions_seen.add(ver_i)

        consumed_step = _step(rrow) if rrow is not None else None
        if consumed_step is None and gid is not None and gid in group_consumed_info:
            consumed_step = group_consumed_info[gid]["step"]
        if consumed_step is None:
            span_step = _step(args)
            if span_step is not None and span_step > 0:
                consumed_step = span_step

        bad = bool(args.get("outcome") == "infra_failure" or args.get("error"))
        task_id = (rrow.get("task_id") if rrow is not None else None) or args.get("task_id")

        ts_i, end_i = sp["ts"], sp["end"]
        chosen = next((w for w, w_end in enumerate(worker_ends) if w_end <= ts_i), None)
        if chosen is None:
            chosen = len(worker_ends)
            worker_ends.append(end_i)
        else:
            worker_ends[chosen] = end_i

        packed = {
            "t0": ts_i, "t1": end_i, "dur": sp["dur"], "w": chosen,
            "v": ver_i, "vd": ver_dispatch, "gid": gid, "rid": rid or sp["name"],
            "step": consumed_step, "bad": bad,
            "task": None if task_id is None else str(task_id),
            "slot": args.get("slot"),
        }
        rollout_spans.append(packed)
        if isinstance(rid, str) and rid:
            # Prefer non-failed / latest attempt when joining for staleness derivation.
            prev_sp = span_by_rid.get(rid)
            if prev_sp is None or (prev_sp["bad"] and not bad) or (not bad and ts_i >= prev_sp["t0"]):
                span_by_rid[rid] = packed
        if gid is not None:
            group_spans[gid].append(packed)

    # 5. Build Group Lifecycle rows (first-fit packed).
    latest_ts = max_ts or 0
    raw_group_size = _number(config.get("group_size"))
    expected_group_size = int(raw_group_size) if raw_group_size is not None and raw_group_size > 1 else None
    raw_groups: list[dict[str, Any]] = []
    groups_by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for gid, g_list in group_spans.items():
        gen_t0 = min(s["t0"] for s in g_list)
        gen_t1 = max(s["t1"] for s in g_list)
        if gid in group_ready_ts:
            gen_t1 = max(gen_t1, group_ready_ts[gid])
        c_info = group_consumed_info.get(gid)
        c_step = c_info["step"] if c_info and c_info.get("step") is not None else next(
            (s["step"] for s in g_list if s["step"] is not None), None)
        distinct_finished = len({s["rid"] for s in g_list if s.get("rid")}) or len(g_list)
        still_generating = (
            c_step is None
            and gid not in group_ready_ts
            and expected_group_size is not None
            and distinct_finished < expected_group_size
        )
        if still_generating:
            gen_t1 = max(latest_ts, gen_t1)
            wait_t1 = gen_t1
            is_open = True
        elif c_info is not None:
            wait_t1 = max(c_info["ts"], gen_t1)
            is_open = False
        elif c_step is not None and c_step in fb_start_by_step:
            wait_t1 = max(fb_start_by_step[c_step], gen_t1)
            is_open = False
        elif c_step is not None and c_step in step_spans:
            wait_t1 = max(step_spans[c_step]["t0"], gen_t1)
            is_open = False
        else:
            wait_t1 = max(latest_ts, gen_t1)
            is_open = c_step is None

        # Compute group consumption staleness if consumed.
        staleness_val: float | None = None
        if c_info is not None and c_info.get("staleness") is not None:
            staleness_val = float(c_info["staleness"])
        elif c_step is not None:
            row_m = metrics.get(c_step, {})
            tv = _number(row_m.get("async/trainer_version"))
            if tv is not None:
                v_con = max(int(tv) - 1, 0)
            elif c_step in fb_start_by_step and opt_ends:
                v_con = _trainer_version_at(fb_start_by_step[c_step])
            else:
                pv = _number(row_m.get("policy_version"))
                v_con = int(pv) if pv is not None else None
            if v_con is not None:
                vers = [s["v"] for s in g_list if s["v"] is not None and not s["bad"]]
                if vers:
                    staleness_val = sum(max(v_con - v, 0) for v in vers) / len(vers)

        slot_val = next((s["slot"] for s in g_list if s.get("slot") is not None), None)
        dispatch_t = slot_dispatch_ts.get(gid)
        if dispatch_t is None and slot_val is not None:
            dispatch_t = slot_dispatch_ts.get(f"slot-{slot_val}")
        task_id = next((s["task"] for s in g_list if s["task"]), None)
        bad_count = sum(1 for s in g_list if s["bad"])
        entry = {
            "gid": gid, "task": task_id, "gen_t0": gen_t0, "gen_t1": gen_t1,
            "wait_t1": wait_t1, "open": is_open, "generating": still_generating, "step": c_step,
            "staleness": None if staleness_val is None else round(staleness_val, 3),
            "count": len(g_list), "bad_count": bad_count,
            "dispatch_t0": dispatch_t,
        }
        raw_groups.append(entry)
        if c_step is not None:
            groups_by_step[c_step].append(entry)

    raw_groups.sort(key=lambda g: (g["gen_t0"], g["wait_t1"]))
    group_row_ends: list[int] = []
    groups_packed: list[dict[str, Any]] = []
    for g in raw_groups:
        row_idx = next((r for r, r_end in enumerate(group_row_ends) if r_end <= g["gen_t0"]), None)
        if row_idx is None:
            row_idx = len(group_row_ends)
            group_row_ends.append(g["wait_t1"])
        else:
            group_row_ends[row_idx] = g["wait_t1"]
        groups_packed.append({k: v for k, v in g.items() if k != "dispatch_t0"} | {"row": row_idx})

    # 6. Derive per-step latency & staleness series when missing from metrics.jsonl.
    derived_group_gen_mean: Points = []
    derived_group_gen_max: Points = []
    derived_buf_wait_mean: Points = []
    derived_buf_wait_max: Points = []
    derived_disp_wait_mean: Points = []
    derived_disp_wait_max: Points = []
    derived_rollout_gen_mean: Points = []
    derived_rollout_gen_max: Points = []
    derived_stale_pub: Points = []
    derived_stale_gen: Points = []
    derived_stale_queue: Points = []
    dispatch_wait_estimated = False

    all_steps = sorted(set(metrics) | set(groups_by_step) | set(rollouts_by_step))
    for step_v in all_steps:
        if step_v <= 0:
            continue
        row_m = metrics.get(step_v, {})
        g_list = groups_by_step.get(step_v, [])
        if g_list:
            gen_secs = [(g["gen_t1"] - g["gen_t0"]) / 1e6 for g in g_list]
            derived_group_gen_mean.append([step_v, round(sum(gen_secs) / len(gen_secs), 4)])
            derived_group_gen_max.append([step_v, round(max(gen_secs), 4)])
            wait_secs = [max(g["wait_t1"] - g["gen_t1"], 0) / 1e6 for g in g_list if not g["open"]]
            if wait_secs:
                derived_buf_wait_mean.append([step_v, round(sum(wait_secs) / len(wait_secs), 4)])
                derived_buf_wait_max.append([step_v, round(max(wait_secs), 4)])
            exact_disp = [max(g["gen_t0"] - g["dispatch_t0"], 0) / 1e6 for g in g_list if g["dispatch_t0"] is not None]
            if exact_disp:
                derived_disp_wait_mean.append([step_v, round(sum(exact_disp) / len(exact_disp), 4)])
                derived_disp_wait_max.append([step_v, round(max(exact_disp), 4)])
            else:
                rwall = _number(row_m.get("timing_s/rollout_wall"))
                if rwall is not None and gen_secs:
                    est = max(float(rwall) - max(gen_secs), 0.0)
                    derived_disp_wait_max.append([step_v, round(est, 4)])
                    dispatch_wait_estimated = True

        # Per-rollout latency from rollouts.jsonl (if logged) or spans.
        step_rs = rollouts_by_step.get(step_v, [])
        lats = [float(lat) for r in step_rs if (lat := _number(r.get("latency_s"))) is not None]
        if lats:
            derived_rollout_gen_mean.append([step_v, round(sum(lats) / len(lats), 4)])
            derived_rollout_gen_max.append([step_v, round(max(lats), 4)])

        # 3-part staleness decomposition from span start/end vs optim_step completions.
        if step_rs and opt_ends:
            tv = _number(row_m.get("async/trainer_version"))
            if tv is not None:
                v_con = max(int(tv) - 1, 0)
            elif step_v in fb_start_by_step:
                v_con = _trainer_version_at(fb_start_by_step[step_v])
            else:
                pv = _number(row_m.get("policy_version"))
                v_con = int(pv) if pv is not None else None
            if v_con is not None:
                pub_parts: list[int] = []
                gen_parts: list[int] = []
                q_parts: list[int] = []
                for r in step_rs:
                    rid = r.get("rollout_id")
                    vb_num = _number(r.get("min_policy_version"))
                    sp = span_by_rid.get(rid) if isinstance(rid, str) else None
                    if sp is None or vb_num is None:
                        continue
                    vb = int(vb_num)
                    vs = min(max(_trainer_version_at(sp["t0"]), vb), v_con)
                    ve = min(max(_trainer_version_at(sp["t1"]), vs), v_con)
                    pub_parts.append(vs - vb)
                    gen_parts.append(ve - vs)
                    q_parts.append(v_con - ve)
                if pub_parts:
                    n_p = len(pub_parts)
                    derived_stale_pub.append([step_v, round(sum(pub_parts) / n_p, 4)])
                    derived_stale_gen.append([step_v, round(sum(gen_parts) / n_p, 4)])
                    derived_stale_queue.append([step_v, round(sum(q_parts) / n_p, 4)])

    # 7. Buffer Backlog step curve (explicit "C" buffer events or derived + checkpoint reconciliation).
    cap_val, cap_label = _async_cap_config(config)
    if explicit_buffer_pts:
        backlog_points = sorted(explicit_buffer_pts, key=lambda p: p[0])
    else:
        # (ts, priority, kind, value)
        # priority: 0=start (+running), 1=ready (-running, +ready), 2=consume (-ready), 3=checkpoint reconcile
        events_b: list[tuple[int, int, str, int]] = []
        for g in raw_groups:
            events_b.append((g["gen_t0"], 0, "start", 1))
            if not g["generating"]:
                events_b.append((g["gen_t1"], 1, "ready", 1))
                if not g["open"]:
                    events_b.append((g["wait_t1"], 2, "consume", 1))
        for step_v, row_m in sorted(metrics.items()):
            logged_bl = _number(row_m.get("async/completed_backlog"))
            if logged_bl is None:
                continue
            ckpt_ts = fb_start_by_step.get(step_v)
            if ckpt_ts is None and step_v in step_spans:
                ckpt_ts = step_spans[step_v]["t0"]
            if ckpt_ts is not None:
                events_b.append((ckpt_ts, 3, "reconcile", int(round(logged_bl))))
        events_b.sort(key=lambda item: (item[0], item[1]))
        ready_c = running_c = 0
        backlog_points = []
        last_pair: tuple[int, int] | None = None
        i = 0
        n_ev = len(events_b)
        while i < n_ev:
            cur_ts = events_b[i][0]
            while i < n_ev and events_b[i][0] == cur_ts:
                _, _, kind, val = events_b[i]
                if kind == "start":
                    running_c += val
                elif kind == "ready":
                    running_c = max(running_c - val, 0)
                    ready_c += val
                elif kind == "consume":
                    ready_c = max(ready_c - val, 0)
                elif kind == "reconcile":
                    ready_c = max(val, 0)
                i += 1
            pair = (ready_c, running_c)
            if pair != last_pair:
                backlog_points.append([cur_ts, ready_c, running_c])
                last_pair = pair

    # Derived per-step backlog/running fallback (only if metrics lacks explicit async/completed_backlog).
    derived_backlog_step: Points = []
    derived_running_step: Points = []
    if backlog_points:
        bl_ts = [p[0] for p in backlog_points]
        for step_v in sorted(step_spans):
            if step_v <= 0:
                continue
            sample_ts = fb_start_by_step.get(step_v, step_spans[step_v]["t0"])
            idx = bisect.bisect_right(bl_ts, sample_ts)
            if idx > 0:
                _, rdy, run_g = backlog_points[idx - 1]
                derived_backlog_step.append([step_v, rdy])
                derived_running_step.append([step_v, run_g])

    # 8. Step windows for Consumed lifecycle & Step wall-clock linkage.
    step_windows: dict[str, dict[str, Any]] = {}
    for step_v in sorted(set(step_spans) | set(groups_by_step)):
        if step_v <= 0:
            continue
        frame = step_spans.get(step_v)
        g_list = groups_by_step.get(step_v, [])
        g_ids = [g["gid"] for g in g_list]
        g_id_set = set(g_ids)
        matched_rollout_count = sum(
            1 for sp in rollout_spans if sp["step"] == step_v or (sp["gid"] is not None and sp["gid"] in g_id_set)
        )
        if frame is not None:
            wall = [frame["t0"], frame["t1"]]
        elif g_list:
            wall = [min(g["gen_t0"] for g in g_list), max(g["wait_t1"] for g in g_list)]
        else:
            continue
        if g_list:
            life_t0 = min(min(g["gen_t0"] for g in g_list), wall[0])
            life_t1 = max(wall[1], max(g["wait_t1"] for g in g_list))
            lifecycle = [life_t0, life_t1]
        else:
            lifecycle = list(wall)
        step_windows[str(step_v)] = {
            "wall": wall,
            "lifecycle": lifecycle,
            "group_ids": g_ids,
            "rollout_count": matched_rollout_count,
        }

    derived_metrics: dict[str, Any] = {
        "group_gen_s_mean": derived_group_gen_mean,
        "group_gen_s_max": derived_group_gen_max,
        "buffer_wait_s_mean": derived_buf_wait_mean,
        "buffer_wait_s_max": derived_buf_wait_max,
        "dispatch_wait_s_mean": derived_disp_wait_mean,
        "dispatch_wait_s_max": derived_disp_wait_max,
        "rollout_gen_s_mean": derived_rollout_gen_mean,
        "rollout_gen_s_max": derived_rollout_gen_max,
        "staleness_publish_mean": derived_stale_pub,
        "staleness_gen_mean": derived_stale_gen,
        "staleness_queue_mean": derived_stale_queue,
        "completed_backlog": derived_backlog_step,
        "in_flight_groups": derived_running_step,
        "dispatch_wait_estimated": dispatch_wait_estimated,
    }

    has_timeline = min_ts is not None and max_ts is not None and (
        bool(step_spans) or bool(trainer_phases) or bool(rollout_spans) or bool(publishes) or bool(backlog_points)
    )
    max_bl_y = max(
        [0, *(p[1] for p in backlog_points), *(p[2] for p in backlog_points),
         *([int(cap_val)] if cap_val is not None else [])],
    )
    timeline_payload = None if not has_timeline else {
        "t0": min_ts,
        "t1": max(max_ts, (min_ts or 0) + 1),
        "worker_count": len(worker_ends),
        "compact_threshold": ASYNC_COMPACT_WORKERS,
        "versions": sorted(versions_seen),
        "trainer_steps": [step_spans[s] for s in sorted(step_spans)],
        "trainer_phases": trainer_phases,
        "publishes": publishes,
        "rollout_spans": rollout_spans,
        "groups": groups_packed,
        "group_row_count": len(group_row_ends),
        "backlog": {
            "points": backlog_points,
            "cap": cap_val,
            "cap_label": cap_label,
            "max_y": max_bl_y,
        },
        "step_windows": step_windows,
    }
    return {"derived_metrics": derived_metrics, "timeline": timeline_payload}


def _async_latency_panel(
    series: Mapping[str, Points],
    derived: Mapping[str, Any],
) -> dict[str, Any]:
    """Overview panel: Async pipeline latency (group gen, buffer wait, dispatch wait)."""
    used_derived = False
    disp_est = False

    def _pick(metric_key: str, derived_key: str) -> tuple[Points, bool]:
        if metric_key in series and series[metric_key]:
            return series[metric_key], False
        pts = derived.get(derived_key) or []
        return pts, bool(pts)

    gg_mean, d1 = _pick("async/group_gen_s_mean", "group_gen_s_mean")
    gg_max, d2 = _pick("async/group_gen_s_max", "group_gen_s_max")
    bw_mean, d3 = _pick("async/buffer_wait_s_mean", "buffer_wait_s_mean")
    bw_max, d4 = _pick("async/buffer_wait_s_max", "buffer_wait_s_max")
    dw_mean, d5 = _pick("async/dispatch_wait_s_mean", "dispatch_wait_s_mean")
    dw_max, d6 = _pick("async/dispatch_wait_s_max", "dispatch_wait_s_max")
    if d1 or d2 or d3 or d4 or d5 or d6:
        used_derived = True
    if d6 and derived.get("dispatch_wait_estimated"):
        disp_est = True

    lines = [
        _series("group_gen_mean", "group gen mean", gg_mean, metric="async/group_gen_s_mean", unit="secs", color=1),
        _series("group_gen_max", "group gen max", gg_max, metric="async/group_gen_s_max", unit="secs", color=7),
        _series("buffer_wait_mean", "buffer wait mean", bw_mean,
                metric="async/buffer_wait_s_mean", unit="secs", color=2),
        _series("buffer_wait_max", "buffer wait max", bw_max,
                metric="async/buffer_wait_s_max", unit="secs", color=8),
        _series("dispatch_wait_mean", "dispatch wait mean", dw_mean,
                metric="async/dispatch_wait_s_mean", unit="secs", color=4),
        _series(
            "dispatch_wait_max",
            "dispatch wait max (est.)" if disp_est else "dispatch wait max",
            dw_max,
            metric="async/dispatch_wait_s_max",
            unit="secs",
            color=5,
        ),
    ]
    note_parts: list[str] = []
    if used_derived:
        note_parts.append("derived from events.jsonl + rollouts.jsonl")
    if disp_est:
        note_parts.append("dispatch wait est. (rollout_wall \u2212 group_gen)")
    rg_mean = series.get("async/rollout_gen_s_mean") or derived.get("rollout_gen_s_mean") or []
    rg_max = series.get("async/rollout_gen_s_max") or derived.get("rollout_gen_s_max") or []
    tips = [
        _tip("rollout gen mean", rg_mean, "secs"),
        _tip("rollout gen max", rg_max, "secs"),
        _tip("sampler busy ratio", series.get("async/sampler_busy_ratio", ()), "pct"),
    ]
    return _panel(
        "async_latency", "Async pipeline latency", "lines", lines, _axis("seconds", "secs", 0.0),
        compare=True, tips=tips, note=" \u00b7 ".join(note_parts) or None,
        empty="No async pipeline latency metrics or rollout spans logged.",
    )


def _async_backlog_panel(
    series: Mapping[str, Points],
    derived: Mapping[str, Any],
    config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Overview panel: Rollout buffer backlog and in-flight groups."""
    used_derived = False
    backlog = series.get("async/completed_backlog") or series.get("async/buffer_groups") or []
    backlog_metric = "async/completed_backlog" if "async/completed_backlog" in series else "async/buffer_groups"
    if not backlog and derived.get("completed_backlog"):
        backlog = derived["completed_backlog"]
        backlog_metric = "async/completed_backlog"
        used_derived = True
    in_flight = series.get("async/in_flight_groups") or []
    if not in_flight and derived.get("in_flight_groups"):
        in_flight = derived["in_flight_groups"]
        used_derived = True

    cap_val, cap_label = _async_cap_config(config)
    refs = [{"axis": "left", "value": cap_val, "label": cap_label, "level": "warn"}] if (
        cap_val is not None and cap_label) else []
    lines = [
        _series("completed_backlog", "completed backlog", backlog, metric=backlog_metric, unit="num", color=1),
        _series("in_flight_groups", "in-flight groups", in_flight,
                metric="async/in_flight_groups", unit="num", color=3),
    ]
    gps = _number((config or {}).get("groups_per_step"))
    backlog_steps = [[s, round(v / gps, 2)] for s, v in backlog] if (gps is not None and gps > 0) else []
    tips = [
        _tip("backlog (steps)", backlog_steps),
        _tip("produced groups", series.get("async/produced_groups", ())),
        _tip("consumed groups", series.get("async/consumed_groups", ())),
    ]
    return _panel(
        "async_backlog", "Rollout buffer backlog", "lines", lines, _axis("groups", "num", 0.0),
        compare=True, refs=refs, tips=tips,
        note="derived from events.jsonl" if used_derived else None,
        empty="No async buffer backlog metrics or rollout spans logged.",
    )


def _async_staleness_panel(
    series: Mapping[str, Points],
    derived: Mapping[str, Any],
    config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Overview panel: Async staleness 3-part stack + staleness_max overlay + max_staleness ref line."""
    used_derived = False

    def _pick(metric_key: str, derived_key: str) -> tuple[Points, bool]:
        if metric_key in series and series[metric_key]:
            return series[metric_key], False
        pts = derived.get(derived_key) or []
        return pts, bool(pts)

    pub, d1 = _pick("async/staleness_publish_mean", "staleness_publish_mean")
    gen, d2 = _pick("async/staleness_gen_mean", "staleness_gen_mean")
    queue, d3 = _pick("async/staleness_queue_mean", "staleness_queue_mean")
    if d1 or d2 or d3:
        used_derived = True

    stack_lines = [
        _series("staleness_publish", "publish lag", pub, metric="async/staleness_publish_mean",
                unit="num", color=4, smooth=False),
        _series("staleness_gen", "sampling", gen, metric="async/staleness_gen_mean",
                unit="num", color=1, smooth=False),
        _series("staleness_queue", "buffer queue", queue, metric="async/staleness_queue_mean",
                unit="num", color=2, smooth=False),
    ]
    # If 3-part breakdown is unavailable but staleness_mean exists, keep stack empty and overlay mean + max.
    overlays: list[dict[str, Any]] = []
    if not any(line["points"] for line in stack_lines) and series.get("async/staleness_mean"):
        overlays.append(_series("staleness_mean", "staleness mean", series["async/staleness_mean"],
                                metric="async/staleness_mean", unit="num", color=1, smooth=False))
    if series.get("async/staleness_max"):
        overlays.append(_series("staleness_max", "staleness max", series["async/staleness_max"],
                                metric="async/staleness_max", unit="num", color=8, smooth=False))

    max_stale = _number((config or {}).get("max_staleness"))
    refs = [{"axis": "left", "value": float(max_stale), "label": f"max_staleness {max_stale:g}", "level": "error"}] \
        if max_stale is not None and max_stale > 0 else []
    tips = [
        _tip("staleness mean", series.get("async/staleness_mean", ())),
        _tip("stale masked", series.get("async/stale_masked_fraction", ()), "pct"),
        _tip("stale requeued", series.get("async/stale_requeued_groups", ())),
        _tip("stale dropped", series.get("async/stale_dropped_groups", ())),
    ]
    return _panel(
        "async_staleness", "Async staleness breakdown", "stack", stack_lines,
        _axis("staleness (versions)", "num", 0.0),
        refs=refs, tips=tips, extra_lines=overlays,
        note="3-part breakdown derived from events.jsonl + rollouts.jsonl" if used_derived else None,
        empty="No async staleness metrics or rollout spans logged.",
    )


def _health(records: RunRecords, series: Mapping[str, Points]) -> list[dict[str, Any]]:
    """The three numbers of the one-line summary shown when no rule fired: the same-weights mismatch, the
    effective sample size, and the share of infrastructure failures at the newest step with rollouts."""
    mismatch, ess = _latest(series.get("train_infer_mismatch/k3_kl", ())), _latest(
        series.get("rollout_corr/rollout_is_eff_sample_size", ()))
    stepped = [row for row in records.rollouts if row.get("step") is not None]
    newest = max((row["step"] for row in stepped), default=None)
    rows = [row for row in stepped if row["step"] == newest]
    failed = sum(row["status"] == "infra_failure" for row in rows) / len(rows) if rows else None
    return [{**_sub("mismatch k3_kl", mismatch[1], "num", _level(mismatch[1], KL_WARN, KL_ERROR)), "step": mismatch[0]},
            {**_sub("ESS", ess[1], "pct", _level(ess[1], ESS_MIN, ESS_MIN / SEVERE, below=True)), "step": ess[0]},
            {**_sub("infra_fail", failed, "pct", _level(failed, INFRA_FAILURE_MAX, INFRA_FAILURE_MAX * SEVERE)),
             "step": None if newest is None else int(newest)}]


def checkpoint_summary(checkpoints: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Checkpoints by kind (``state`` / ``weights`` / ``sampler`` / ``resume`` first, then any other):
    how many, how many failed, the seconds they took and the last step; and ``resume``, the newest
    training state that was saved with a path, which is what a resumed run would load."""
    kinds: dict[str, dict[str, Any]] = {}
    resume = None
    for row in checkpoints:
        kind = row.get("kind") if isinstance(row.get("kind"), str) and row.get("kind") else "unknown"
        entry = kinds.setdefault(kind, {"kind": kind, "count": 0, "failed": 0, "elapsed_s": 0.0, "last_step": None})
        entry["count"] += 1
        entry["failed"] += bool(row.get("error"))
        entry["elapsed_s"] += _number(row.get("elapsed_s")) or 0.0
        step = _step(row)
        entry["last_step"] = step if step is not None else entry["last_step"]
        if kind in ("state", "resume") and isinstance(row.get("path"), str) and not row.get("error"):
            resume = {"kind": kind, "step": step, "name": row.get("name"), "path": row["path"]}
    order = [kind for kind in CHECKPOINT_KINDS if kind in kinds] + sorted(set(kinds) - set(CHECKPOINT_KINDS))
    return {"kinds": [kinds[kind] for kind in order], "resume": resume}


def overview(records: RunRecords, metrics: Mapping[int, Mapping[str, Any]], series: Mapping[str, Points],
             status: str = "finished", *, async_data: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The Overview's payload.

    - ``kpis``: six cards, in ``CARDS`` order. Each is ``{"key", "label", "metric", "value", "unit",
      "step", "delta", "delta_from", "badge", "level", "subs": [{"label", "value", "unit", "level"}],
      "note"}``; ``unit`` is ``num`` / ``pct`` / ``secs`` / ``tokens`` and ``level`` is ``None`` / ``warn``
      / ``error``.
    - ``panels``: six base panels in ``PANELS`` order, plus three async panels in ``ASYNC_PANELS`` order
      when ``is_async_run`` is ``True``.
    - ``train_steps``: the optimizer steps; ``eval_only``: the run is recorded as evaluation only, or it
      finished having logged something and trained nothing (a run that meant to train and failed after
      its baseline is not); ``steps``: every step a panel draws; ``health``: see ``_health``;
      ``checkpoints``: ``checkpoint_summary``; ``is_async``: whether the run is async RL.
    """
    trained = set(training_steps(records.run, metrics))
    logged_untrained = (not trained and bool(metrics or records.evals) and status == "finished"
                        and not declared_training(records.run))
    eval_only = declared_eval_only(records.run) or logged_untrained
    is_async = is_async_run(records.run, metrics)
    config = records.run.get("config") if isinstance(records.run.get("config"), dict) else {}
    learning, train_card, eval_card = _learning(series, trained, eval_only, records.evals)
    length, length_card = _length(series)
    signal, signal_card = _signal(records, series, trained, set(metrics))
    drift, drift_card = _drift(series)
    breakdown, split_subs = _eval_breakdown(series)
    timing, timing_card = _timing(metrics, series, is_async=is_async, config=config)
    eval_card["subs"] = split_subs
    panels = [learning, length, signal, drift, breakdown, timing]
    if is_async:
        derived = (async_data if async_data is not None
                   else _derive_async_data(records, metrics, config))["derived_metrics"]
        panels.extend([
            _async_latency_panel(series, derived),
            _async_backlog_panel(series, derived, config),
            _async_staleness_panel(series, derived, config),
        ])
    steps = sorted({
        step
        for panel in panels
        for line in (*panel["series"], *panel.get("extraLines", ()))
        for step, _ in line["points"]
    })
    return {"eval_only": eval_only, "is_async": is_async, "train_steps": sorted(trained), "steps": steps,
            "kpis": [train_card, eval_card, length_card, signal_card, drift_card, timing_card], "panels": panels,
            "health": _health(records, series), "checkpoints": checkpoint_summary(records.checkpoints)}


# ===== KPIs and the snapshot =====


def kpis(records: RunRecords, metrics: Mapping[int, Mapping[str, Any]], groups: Sequence[Mapping[str, Any]],
         meta: Mapping[str, Any]) -> dict[str, Any]:
    rollouts = records.rollouts
    counts = dict.fromkeys(("verdict", "no_verdict", "infra_failure"), 0)
    for row in rollouts:
        counts[row["status"]] += 1
    comparable = [group for group in groups if group["zero_variance"] is not None]
    zero = sum(1 for group in comparable if group["zero_variance"])
    reward = next(((step, row["critic/rewards/mean"]) for step, row in reversed(metrics.items())
                   if _number(row.get("critic/rewards/mean")) is not None), (None, None))
    evals = rows_by_step(records.evals)
    passed = next(((step, row["pass_at_1"]) for step, row in reversed(evals.items())
                   if _number(row.get("pass_at_1")) is not None), (None, None))
    versions = [value for row in (*records.checkpoints, *metrics.values(), *evals.values())
                if (value := _number(row.get("policy_version"))) is not None]
    versions += [row["max_policy_version"] for row in rollouts if row["max_policy_version"] is not None]
    sampled = [row["response_tokens"] for row in rollouts if row["response_tokens"] is not None]
    logged = [value for row in metrics.values() if (value := _number(row.get("perf/total_num_tokens"))) is not None]
    step, total = max(metrics, default=None), _number(meta.get("total_steps"))
    return {
        "step": step, "total_steps": total,
        "progress": min(step / total, 1.0) if step is not None and total else None,
        "rollouts": len(rollouts), "valid_rollouts": counts["verdict"], "no_verdict": counts["no_verdict"],
        "infra_failure": counts["infra_failure"], "groups": len(comparable), "zero_variance_groups": zero,
        "zero_variance_share": zero / len(comparable) if comparable else None,
        "train_reward": reward[1], "train_reward_step": reward[0],
        "eval_pass_at_1": passed[1], "eval_step": passed[0],
        "generated_tokens": sum(sampled) if sampled else None, "total_tokens": sum(logged) if logged else None,
        "policy_version": max(versions, default=None),
    }


def build_snapshot(
    records: RunRecords,
    now: float | None = None,
    *,
    host_id: str | None = None,
    pid_alive: Callable[[int], bool | None] | None = None,
    alive_stale_after_s: float = ALIVE_PID_STALE_AFTER_S,
) -> dict[str, Any]:
    """Everything the Overview and Timeline tabs draw for one run."""
    now = time.time() if now is None else now
    meta = run_meta(records, now, host_id=host_id, pid_alive=pid_alive, alive_stale_after_s=alive_stale_after_s)
    metrics = rows_by_step(records.metrics)
    groups = group_matrix(records.rollouts)
    series = metric_series(metrics, records.evals)
    is_async = is_async_run(records.run, metrics)
    config = records.run.get("config") if isinstance(records.run.get("config"), dict) else {}
    async_data = _derive_async_data(records, metrics, config) if is_async else None
    return {
        "version": f"{records.version}-{meta['status']}", "run": meta, "summary": records.run.get("summary"),
        "config": records.run.get("config"), "files": records.files,
        "kpis": kpis(records, metrics, groups, meta),
        "overview": overview(records, metrics, series, meta["status"], async_data=async_data),
        "steps": step_timeline(metrics, records.rollouts, groups, records.events, meta["status"], is_async=is_async),
        "groups": groups, "diagnostics": diagnose(
            metrics, records.rollouts, groups, untrained=untrained_steps(records.run, metrics, records.rollouts)),
        "checkpoints": records.checkpoints, "evals": records.evals,
        "metrics": {"series": series, "groups": metric_groups(series)},
        "num_events": len(records.events),
        "async_timeline": async_data["timeline"] if async_data is not None else None,
    }
