"""The run's timeline as Chrome Trace events, one per line in ``events.jsonl``.

Every line is a Chrome Trace event — Complete (``"ph": "X"``), Instant (``"ph": "i"``), or Counter
(``"ph": "C"``) — with ``name``, ``cat``, ``pid``, ``tid``, ``ts`` (and ``dur`` for ``"X"``) in
microseconds since the recorder was created, and ``args``. ``cat`` names the lane, ``pid`` is that
lane's number and ``tid`` a row inside it (the concurrency slot of a rollout). The file is opened,
appended and closed per event, so it can be read while the run is still going, and a run that dies keeps
everything up to its last event.

``load_chrome_trace`` wraps the events in the JSON object the Chrome trace viewer and Perfetto
(``ui.perfetto.dev``) open directly, adding the metadata events that name the lanes there, repacking
non-nested overlapping tracks into ``worker N`` lanes, and emitting ``buffer`` counter tracks.

A leaf module: it imports ``scrub`` (and the file name) from ``obs.run`` and nothing else from the
package. Code that emits spans depends on the ``Tracer`` protocol, not on the recorder.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .run import EVENTS_FILE, scrub

# Lane -> pid. The order is the order of the lanes in a viewer.
LANES = {"step": 1, "rollout": 2, "trainer": 3, "publish": 4, "eval": 5, "checkpoint": 6}
OTHER_LANE = 9
SUPPORTED_PHASES = frozenset({"X", "i", "C"})
_ROLLOUT_SUFFIX = re.compile(r"/r\d+$")


@runtime_checkable
class Tracer(Protocol):
    """Anything that records a finished span. Callers pass ``time.monotonic()`` readings."""

    def complete(self, name: str, cat: str, start: float, end: float | None = None, *, tid: int = 0,
                 **args: Any) -> None: ...


class TraceRecorder:
    """Appends Chrome Trace events to ``path`` (conventionally ``<run dir>/events.jsonl``). Thread-safe.
    ``path=None`` records nothing. The file is created by the first event and never truncated."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path is not None else None
        self._origin = time.monotonic()
        self._lock = threading.Lock()

    @classmethod
    def in_run_dir(cls, output_dir: str | Path) -> TraceRecorder:
        return cls(Path(output_dir) / EVENTS_FILE)

    def _ts(self, at: float | None = None) -> int:
        now = time.monotonic() if at is None else at
        return max(int(round((now - self._origin) * 1e6)), 0)

    def _write(self, event: Mapping[str, Any]) -> None:
        if self.path is None:
            return
        line = json.dumps(event, sort_keys=True, default=str) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)

    def complete(self, name: str, cat: str, start: float, end: float | None = None, *, tid: int = 0,
                 **args: Any) -> None:
        """Record ``name`` in lane ``cat`` from ``start`` to ``end`` (``end`` defaults to now). ``args`` are
        scrubbed like every other artifact: no credential, no endpoint. ``None`` values are dropped."""
        if self.path is None:
            return
        end = time.monotonic() if end is None else end
        event = {
            "name": name, "cat": cat, "ph": "X", "pid": LANES.get(cat, OTHER_LANE), "tid": int(tid),
            "ts": self._ts(start),
            "dur": max(int(round((end - start) * 1e6)), 0),
            "args": scrub({key: value for key, value in args.items() if value is not None}),
        }
        self._write(event)

    def instant(
        self,
        name: str,
        *,
        cat: str = "async",
        pid: int = 0,
        tid: int = 0,
        scope: str = "g",
        args: dict[str, Any] | None = None,
    ) -> None:
        """Record an Instant Event (``"ph": "i"``) at the current monotonic time."""
        if self.path is None:
            return
        event = {
            "name": name,
            "cat": cat,
            "ph": "i",
            "s": scope,
            "ts": self._ts(),
            "pid": int(pid),
            "tid": int(tid),
            "args": scrub({key: value for key, value in (args or {}).items() if value is not None}),
        }
        self._write(event)

    def counter(
        self,
        name: str,
        values: dict[str, int | float],
        *,
        cat: str = "async",
        pid: int = 0,
        tid: int = 0,
    ) -> None:
        """Record a Counter Event (``"ph": "C"``) at the current monotonic time."""
        if self.path is None:
            return
        event = {
            "name": name,
            "cat": cat,
            "ph": "C",
            "ts": self._ts(),
            "pid": int(pid),
            "tid": int(tid),
            "args": scrub({key: value for key, value in values.items() if value is not None}),
        }
        self._write(event)


def read_events(events_jsonl_path: str | Path) -> list[dict[str, Any]]:
    """The events of an ``events.jsonl`` file, in file order. A missing file is an empty timeline, and a
    line cut off by a crash (or still being written) is skipped."""
    path = Path(events_jsonl_path)
    if not path.is_file():
        return []
    events = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("ph") in SUPPORTED_PHASES:
                events.append(event)
    return events


def _has_non_nested_overlap(spans: list[tuple[int, int]]) -> bool:
    """Whether any two ``(start, end)`` spans on one track overlap without proper nesting."""
    if len(spans) < 2:
        return False
    ordered = sorted(spans, key=lambda item: (item[0], -item[1]))
    stack: list[int] = []
    for start, end in ordered:
        while stack and stack[-1] <= start:
            stack.pop()
        if stack and end > stack[-1]:
            return True
        stack.append(end)
    return False


def _group_key_for_span(event: Mapping[str, Any]) -> str | None:
    args = event.get("args") if isinstance(event.get("args"), Mapping) else {}
    gid = args.get("group_id")
    if isinstance(gid, str) and gid:
        return gid
    rid = args.get("rollout_id")
    if isinstance(rid, str) and rid:
        return _ROLLOUT_SUFFIX.sub("", rid)
    slot = args.get("slot")
    if slot is not None:
        return f"slot-{slot}"
    name = event.get("name")
    if isinstance(name, str) and _ROLLOUT_SUFFIX.search(name):
        return _ROLLOUT_SUFFIX.sub("", name)
    return None


def _derive_buffer_counters(events: list[dict[str, Any]], *, track_name: str = "buffer (est.)") -> list[dict[str, Any]]:
    """Derive ``"C"`` ``buffer`` ``{ready, running}`` events for historical async ``events.jsonl``."""
    rollout_pid = LANES["rollout"]
    groups: dict[str, list[int]] = {}
    fb_by_step: dict[int, int] = {}
    step_start_by_step: dict[int, int] = {}
    ready_instants: list[int] = []
    consumed_instants: list[int] = []

    for event in events:
        ph = event.get("ph")
        pid = int(event.get("pid", OTHER_LANE))
        ts = int(event.get("ts", 0))
        args = event.get("args") if isinstance(event.get("args"), Mapping) else {}
        if ph == "i":
            if event.get("name") == "group_ready":
                ready_instants.append(ts)
            elif event.get("name") == "group_consumed":
                consumed_instants.append(ts)
            continue
        if ph != "X":
            continue
        dur = max(int(event.get("dur", 0)), 0)
        if pid == rollout_pid or event.get("cat") == "rollout":
            key = _group_key_for_span(event)
            if key is not None:
                bounds = groups.get(key)
                if bounds is None:
                    groups[key] = [ts, ts + dur]
                else:
                    bounds[0] = min(bounds[0], ts)
                    bounds[1] = max(bounds[1], ts + dur)
        elif (pid == LANES["trainer"] or event.get("cat") == "trainer") and event.get("name") == "forward_backward":
            step = args.get("step")
            if isinstance(step, int) and not isinstance(step, bool):
                fb_by_step[step] = min(fb_by_step.get(step, ts), ts)
        elif pid == LANES["step"] or event.get("cat") == "step":
            step = args.get("step")
            if isinstance(step, int) and not isinstance(step, bool):
                step_start_by_step[step] = min(step_start_by_step.get(step, ts), ts)

    if not groups and not ready_instants and not consumed_instants:
        return []

    # (ts, priority, d_ready, d_running, consume_step_marker)
    deltas: list[tuple[int, int, int, int, bool]] = []
    for start, end in groups.values():
        deltas.append((start, 0, 0, 1, False))
        deltas.append((end, 1, 1, -1, False))

    consume_times = sorted(fb_by_step.values()) or sorted(step_start_by_step.values())
    groups_per_step = 0
    if consumed_instants:
        for ts in consumed_instants:
            deltas.append((ts, 2, -1, 0, False))
    elif consume_times and groups:
        first_ready = sum(1 for _, end in groups.values() if end <= consume_times[0])
        groups_per_step = first_ready if first_ready > 0 else max(1, len(groups) // max(len(consume_times), 1))
        for ts in consume_times:
            deltas.append((ts, 2, 0, 0, True))

    deltas.sort(key=lambda item: (item[0], item[1]))
    ready = running = 0
    counters: list[dict[str, Any]] = []
    last_state: tuple[int, int] | None = None

    idx = 0
    total = len(deltas)
    while idx < total:
        ts = deltas[idx][0]
        while idx < total and deltas[idx][0] == ts:
            _, _, d_ready, d_running, is_consume = deltas[idx]
            if is_consume:
                ready = max(ready - groups_per_step, 0)
            else:
                ready = max(ready + d_ready, 0)
                running = max(running + d_running, 0)
            idx += 1
        state = (ready, running)
        if state != last_state:
            counters.append({
                "name": track_name,
                "cat": "async",
                "ph": "C",
                "pid": 0,
                "tid": 0,
                "ts": ts,
                "args": {"ready": ready, "running": running},
            })
            last_state = state
    return counters


def chrome_trace(
    events: Iterable[Mapping[str, Any]],
    *,
    repack_overlaps: bool = True,
    buffer_counters: Iterable[Mapping[str, Any]] | None = None,
    is_async: bool | None = None,
) -> dict[str, Any]:
    """``{"traceEvents": [...], "displayTimeUnit": "ms"}`` for the Chrome trace viewer and Perfetto.

    Complete, Instant, and Counter events are copied and sorted by start time. When
    ``repack_overlaps=True`` (the default for Perfetto exports), tracks containing non-nested
    overlapping ``"X"`` spans are repacked by start-time first-fit into non-overlapping ``worker N``
    rows; when ``False`` (in-app sync Timeline), original ``tid`` slots are preserved.

    Explicit ``"C"`` ``buffer`` events in ``events`` are always preserved. Otherwise, when
    ``buffer_counters`` is provided (reconciled from run metrics/rollouts by the viewer), those
    exact ``"buffer"`` counters are emitted; on standalone async traces (``is_async=True``, or
    detected via async instant events or unstepped slotted rollout spans — never merely by overlap),
    derived ``"buffer (est.)"`` counters are emitted. Sync traces emit zero derived buffer counters.
    """
    copied: list[dict[str, Any]] = []
    for event in events:
        if not isinstance(event, Mapping):
            continue
        ph = event.get("ph")
        if ph is not None and ph not in SUPPORTED_PHASES:
            continue
        copied.append(dict(event))

    # 1. Detect (pid, tid) tracks with non-nested overlapping "X" spans (only when repacking for export).
    repacked_pids: set[int] = set()
    if repack_overlaps:
        track_spans: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        for event in copied:
            if event.get("ph") != "X":
                continue
            pid = int(event.get("pid", OTHER_LANE))
            tid = int(event.get("tid", 0))
            ts = int(event.get("ts", 0))
            dur = max(int(event.get("dur", 0)), 0)
            track_spans[(pid, tid)].append((ts, ts + dur))

        repacked_pids = {
            pid for (pid, _tid), spans in track_spans.items() if _has_non_nested_overlap(spans)
        }

        # 2. First-fit repack all "X" spans for any pid that had non-nested overlaps.
        for pid in repacked_pids:
            lane_spans = [e for e in copied if e.get("ph") == "X" and int(e.get("pid", OTHER_LANE)) == pid]
            lane_spans.sort(key=lambda e: (int(e.get("ts", 0)), max(int(e.get("dur", 0)), 0)))
            worker_ends: list[int] = []
            for span in lane_spans:
                ts = int(span.get("ts", 0))
                end = ts + max(int(span.get("dur", 0)), 0)
                chosen = next((w for w, w_end in enumerate(worker_ends) if w_end <= ts), None)
                if chosen is None:
                    chosen = len(worker_ends)
                    worker_ends.append(end)
                else:
                    worker_ends[chosen] = end
                span["tid"] = chosen

    # 3. Emit "C" buffer {ready, running} events when explicit ones are absent on async traces.
    has_explicit_buffer = any(
        e.get("ph") == "C" and str(e.get("name", "")) in ("buffer", "buffer (est.)") for e in copied
    )
    if not has_explicit_buffer:
        if buffer_counters is not None:
            for item in buffer_counters:
                if isinstance(item, Mapping):
                    copied.append(dict(item))
        else:
            rollout_pid = LANES["rollout"]
            if is_async is None:
                # Never infer async merely from overlapping tracks (sync runs can overlap slightly).
                is_async_trace = (
                    any(
                        e.get("ph") == "i"
                        and e.get("name") in ("group_ready", "group_consumed", "slot_dispatch", "policy_live")
                        for e in copied
                    )
                    or any(
                        e.get("ph") == "X"
                        and (int(e.get("pid", OTHER_LANE)) == rollout_pid or e.get("cat") == "rollout")
                        and isinstance(e.get("args"), Mapping)
                        and e["args"].get("slot") is not None
                        and e["args"].get("step") is None
                        for e in copied
                    )
                )
            else:
                is_async_trace = bool(is_async)
            if is_async_trace:
                copied.extend(_derive_buffer_counters(copied, track_name="buffer (est.)"))

    copied.sort(key=lambda event: (event.get("ts", 0), event.get("pid", 0)))
    names = {pid: lane for lane, pid in LANES.items()}
    metadata: list[dict[str, Any]] = []
    for pid in sorted({int(event.get("pid", OTHER_LANE)) for event in copied}):
        lane = names.get(pid, "async" if pid == 0 else "other")
        metadata.append({"name": "process_name", "ph": "M", "pid": pid, "tid": 0, "args": {"name": lane}})
        metadata.append({"name": "process_sort_index", "ph": "M", "pid": pid, "tid": 0, "args": {"sort_index": pid}})
        for tid in sorted({int(e.get("tid", 0)) for e in copied if int(e.get("pid", OTHER_LANE)) == pid}):
            if pid in repacked_pids:
                label = f"worker {tid}"
            elif lane in ("rollout", "eval"):
                label = f"slot {tid}"
            else:
                label = lane
            metadata.append({"name": "thread_name", "ph": "M", "pid": pid, "tid": tid, "args": {"name": label}})
    return {"traceEvents": metadata + copied, "displayTimeUnit": "ms"}


def load_chrome_trace(events_jsonl_path: str | Path) -> dict[str, Any]:
    """``chrome_trace`` of the events in an ``events.jsonl`` file."""
    return chrome_trace(read_events(events_jsonl_path))


def export_chrome_trace(events_jsonl_path: str | Path, out_path: str | Path) -> Path:
    """Write ``load_chrome_trace`` to ``out_path`` (conventionally ``*.trace.json``) and return the path."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(load_chrome_trace(events_jsonl_path)) + "\n", encoding="utf-8")
    return out
