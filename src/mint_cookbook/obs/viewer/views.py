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

import csv
import io
import os
import re
import time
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
    return {**run_meta(records, time.time() if now is None else now, host_id=host_id, pid_alive=pid_alive,
                       alive_stale_after_s=alive_stale_after_s),
            "step": max(steps, default=None), "rollouts": len(records.rollouts)}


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
        step, phase = _number(event["args"].get("step")), EVENT_PHASE.get(event["cat"])
        if step is None or phase is None:
            continue
        extent = extents.setdefault((int(step), phase), [event["ts"], event["ts"] + event["dur"]])
        extent[0], extent[1] = min(extent[0], event["ts"]), max(extent[1], event["ts"] + event["dur"])
    phases: dict[int, dict[str, float]] = {}
    for (step, phase), (start, end) in extents.items():
        phases.setdefault(step, {})[phase] = (end - start) / 1e6
    return phases


def step_timeline(metrics: Mapping[int, Mapping[str, Any]], rollouts: Sequence[Mapping[str, Any]],
                  groups: Sequence[Mapping[str, Any]], events: Sequence[Mapping[str, Any]],
                  status: str) -> list[dict[str, Any]]:
    """One entry per step: seconds per phase (``rollout`` / ``train`` / ``publish``), the rest of the step
    as ``other_s``, any further ``timing_s/*`` under ``extra``, and the step's rollout counts.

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
        phases = {name: sum(_number(row.get(key)) or 0.0 for key in keys) for name, keys in PHASES.items()
                  if any(_number(row.get(key)) is not None for key in keys)}
        timed = bool(phases) or _number(row.get(STEP_TOTAL)) is not None
        if not timed:
            phases = dict(from_events.get(step, {}))
        spent = sum(phases.values())
        total = _number(row.get(STEP_TOTAL)) or spent
        known = {key for keys in PHASES.values() for key in keys} | {STEP_TOTAL}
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
TIMING_PHASES = ("rollout", "train", "save", "publish", "eval", "mismatch_probe")
TIMING_COLORS = {"rollout": 1, "train": 3, "save": 4, "publish": 2, "eval": 7, "mismatch_probe": 5, "other": 0}
PHASE_LABELS = {"mismatch_probe": "probe"}  # the others read as they are spelled
OTHER_SHARE_MIN = 0.005  # a remainder smaller than this share of every step is rounding, not a phase
# What a per-split evaluation metric measures, as the end of its name: `math/eval_<split>_exact_match`.
SCORE_SUFFIXES = ("exact_match", "pass_at_1", "accuracy", "acc", "success_rate", "mean_reward", "reward_mean",
                  "reward", "score", "f1")
MAX_SPLITS = 8
CHECKPOINT_KINDS = ("state", "weights", "sampler", "resume")
PANELS = ("learning", "length", "signal", "drift", "eval_breakdown", "timing")
CARDS = ("train_reward", "eval_score", "response_length", "signal_groups", "drift", "step_time")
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
           empty: str = "") -> dict[str, Any]:
    """One panel, in the shape the page draws: ``kind`` is ``lines`` (one or two axes), ``stack`` (one
    bar per step, split by series) or ``bars`` (one bar per series: a single evaluation). ``compare``
    says whether other runs are overlaid. ``empty`` is set, and says why, when no series holds a point."""
    series = [line for line in series if line["points"]]
    return {"key": key, "title": title, "kind": kind, "compare": compare, "axes": {"left": left, "right": right},
            "series": series, "refs": list(refs), "tips": [tip for tip in tips if tip["points"]],
            "badges": list(badges), "note": note, "empty": None if series else empty}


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


def _learning(series: Mapping[str, Points], trained: set[int], eval_only: bool) -> tuple[dict, dict, dict]:
    """The learning-curve panel and the two cards read from it: train reward and eval score."""
    names = [*TRAIN_REWARD, *sorted(name for name in series if _LOSS.search(name))]  # an SFT run plots its loss
    reward_name = next((name for name in names if any(step in trained for step, _ in series.get(name, ()))), None)
    reward = [point for point in series.get(reward_name, ()) if point[0] in trained]
    logged, evaluated, unit = next((pair for pair in EVAL_SCORE if pair[0] in series or f"eval/{pair[1]}" in series),
                                   EVAL_SCORE[0])
    score = _merged(series.get(logged, ()), series.get(f"eval/{evaluated}", ()))
    reward_label = "train reward" if reward_name in TRAIN_REWARD else reward_name or "train reward"
    # The eval score keeps its own axis when the reward is not on a 0..1 scale as well.
    shared = unit == "pct" and reward_name in TRAIN_REWARD and all(0.0 <= value <= 1.0 for _, value in reward)
    lines = [_series("train_reward", reward_label, reward, metric=reward_name, color=1),
             _series("eval_score", "eval pass@1" if unit == "pct" else "eval reward", score, metric=logged, unit=unit,
                     axis="left" if shared or not reward else "right", color=2)]
    two_axes = bool(reward) and bool(score) and not shared
    note_parts = []
    if reward:
        note_parts.append(f"{reward_label}: optimizer steps only")
    if score:
        has_baseline = any(step == 0 for step, _ in score)
        note_parts.append("eval: includes the step 0 baseline" if has_baseline else "eval: no step 0 baseline")
    elif reward:
        note_parts.append("no evaluation logged")
    panel = _panel(
        "learning", "Learning curve", "lines", lines,
        _axis("reward \u00b7 pass@1" if shared and score else reward_label if reward else lines[1]["label"],
              "num" if reward else unit, *((0.0, 1.0) if shared and score else (None, None))),
        right=_axis(lines[1]["label"], unit, *((0.0, 1.0) if unit == "pct" else (None, None))) if two_axes else None,
        compare=True, badges=["eval-only"] if eval_only else [],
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
    scored = _card(
        "eval_score", "Eval Score", value, unit, step=step, metric=logged if score else None,
        delta=value - score[0][1] if len(score) > 1 else None, delta_from=score[0][0] if len(score) > 1 else None,
        note=None if score else "no evaluation logged")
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


def _timing(metrics: Mapping[int, Mapping[str, Any]], series: Mapping[str, Points]) -> tuple[dict, dict]:
    """The per-step phase panel and the step-time card."""
    steps = []
    for step, row in metrics.items():
        phases = {phase: value for phase in TIMING_PHASES
                  if (value := _number(row.get(f"timing_s/{phase}"))) is not None}
        total = _number(row.get(STEP_TOTAL))
        if phases or total is not None:
            spent = sum(phases.values())
            total = spent if total is None else total
            steps.append({"step": step, "phases": phases, "total_s": total, "other": max(total - spent, 0.0)})
    names = [phase for phase in TIMING_PHASES if any(phase in entry["phases"] for entry in steps)]
    lines = [_series(phase, PHASE_LABELS.get(phase, phase), [[entry["step"], entry["phases"][phase]]
                                                             for entry in steps if phase in entry["phases"]],
                     metric=f"timing_s/{phase}", unit="secs", color=TIMING_COLORS[phase], smooth=False)
             for phase in names]
    if any(entry["other"] > OTHER_SHARE_MIN * entry["total_s"] for entry in steps):
        lines.append(_series("other", "other", [[entry["step"], entry["other"]] for entry in steps], unit="secs",
                             color=TIMING_COLORS["other"], smooth=False))
    tallest = max((sum(value for line in lines for at, value in line["points"] if at == entry["step"])
                   for entry in steps), default=None)
    panel = _panel(
        "timing", "Step time by phase", "stack", lines, _axis("seconds", "secs", 0.0, tallest),
        tips=[_tip("step total", [[entry["step"], entry["total_s"]] for entry in steps], "secs"),
              _tip("prompt cache hit", series.get("perf/prompt_cache_hit_ratio", ()), "pct"),
              _tip("tokens", series.get("perf/total_num_tokens", ()), "tokens")],
        empty="No timing_s/* metric was logged.")
    if not steps:
        return panel, _card("step_time", "Step Wall Time", unit="secs", metric=STEP_TOTAL, note="no step timing logged")
    last = steps[-1]
    slowest = sorted(last["phases"], key=last["phases"].get, reverse=True)  # the phase to look at comes first
    card = _card("step_time", "Step Wall Time", last["total_s"], "secs", step=last["step"], metric=STEP_TOTAL,
                 subs=[_sub(PHASE_LABELS.get(phase, phase), last["phases"][phase], "secs") for phase in slowest])
    return panel, card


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
             status: str = "finished") -> dict[str, Any]:
    """The Overview's payload, in one fixed shape for every run.

    - ``kpis``: six cards, in ``CARDS`` order. Each is ``{"key", "label", "metric", "value", "unit",
      "step", "delta", "delta_from", "badge", "level", "subs": [{"label", "value", "unit", "level"}],
      "note"}``; ``unit`` is ``num`` / ``pct`` / ``secs`` / ``tokens`` and ``level`` is ``None`` / ``warn``
      / ``error``.
    - ``panels``: six panels, in ``PANELS`` order: see ``_panel`` and ``_series``. Series are keyed by
      step, so the panels of several runs overlay on one step axis.
    - ``train_steps``: the optimizer steps; ``eval_only``: the run is recorded as evaluation only, or it
      finished having logged something and trained nothing (a run that meant to train and failed after
      its baseline is not); ``steps``: every
      step a panel draws; ``health``: see ``_health``; ``checkpoints``: ``checkpoint_summary``.
    """
    trained = set(training_steps(records.run, metrics))
    logged_untrained = (not trained and bool(metrics or records.evals) and status == "finished"
                        and not declared_training(records.run))
    eval_only = declared_eval_only(records.run) or logged_untrained
    learning, train_card, eval_card = _learning(series, trained, eval_only)
    length, length_card = _length(series)
    signal, signal_card = _signal(records, series, trained, set(metrics))
    drift, drift_card = _drift(series)
    breakdown, split_subs = _eval_breakdown(series)
    timing, timing_card = _timing(metrics, series)
    eval_card["subs"] = split_subs
    panels = [learning, length, signal, drift, breakdown, timing]
    steps = sorted({step for panel in panels for line in panel["series"] for step, _ in line["points"]})
    return {"eval_only": eval_only, "train_steps": sorted(trained), "steps": steps,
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
    return {
        "version": f"{records.version}-{meta['status']}", "run": meta, "summary": records.run.get("summary"),
        "config": records.run.get("config"), "files": records.files,
        "kpis": kpis(records, metrics, groups, meta),
        "overview": overview(records, metrics, series, meta["status"]),
        "steps": step_timeline(metrics, records.rollouts, groups, records.events, meta["status"]),
        "groups": groups, "diagnostics": diagnose(
            metrics, records.rollouts, groups, untrained=untrained_steps(records.run, metrics, records.rollouts)),
        "checkpoints": records.checkpoints, "evals": records.evals,
        "metrics": {"series": series, "groups": metric_groups(series)},
        "num_events": len(records.events),
    }
