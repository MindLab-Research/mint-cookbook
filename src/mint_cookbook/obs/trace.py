"""The run's timeline as Chrome Trace events, one per line in ``events.jsonl``.

Every line is a *Complete Event* (``"ph": "X"``) with ``name``, ``cat``, ``pid``, ``tid``, ``ts`` and
``dur`` in microseconds since the recorder was created, and ``args``. ``cat`` names the lane, ``pid`` is
that lane's number and ``tid`` a row inside it (the concurrency slot of a rollout). The file is opened,
appended and closed per event, so it can be read while the run is still going, and a run that dies keeps
everything up to its last event.

``load_chrome_trace`` wraps the events in the JSON object the Chrome trace viewer and Perfetto
(``ui.perfetto.dev``) open directly, adding the metadata events that name the lanes there.

A leaf module: it imports ``scrub`` (and the file name) from ``obs.run`` and nothing else from the
package. Code that emits spans depends on the ``Tracer`` protocol, not on the recorder.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .run import EVENTS_FILE, scrub

# Lane -> pid. The order is the order of the lanes in a viewer.
LANES = {"step": 1, "rollout": 2, "trainer": 3, "publish": 4, "eval": 5, "checkpoint": 6}
OTHER_LANE = 9


@runtime_checkable
class Tracer(Protocol):
    """Anything that records a finished span. Callers pass ``time.monotonic()`` readings."""

    def complete(self, name: str, cat: str, start: float, end: float | None = None, *, tid: int = 0,
                 **args: Any) -> None: ...


class TraceRecorder:
    """Appends Complete Events to ``path`` (conventionally ``<run dir>/events.jsonl``). Thread-safe.
    ``path=None`` records nothing. The file is created by the first event and never truncated."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path is not None else None
        self._origin = time.monotonic()
        self._lock = threading.Lock()

    @classmethod
    def in_run_dir(cls, output_dir: str | Path) -> TraceRecorder:
        return cls(Path(output_dir) / EVENTS_FILE)

    def complete(self, name: str, cat: str, start: float, end: float | None = None, *, tid: int = 0,
                 **args: Any) -> None:
        """Record ``name`` in lane ``cat`` from ``start`` to ``end`` (``end`` defaults to now). ``args`` are
        scrubbed like every other artifact: no credential, no endpoint. ``None`` values are dropped."""
        if self.path is None:
            return
        end = time.monotonic() if end is None else end
        event = {
            "name": name, "cat": cat, "ph": "X", "pid": LANES.get(cat, OTHER_LANE), "tid": int(tid),
            "ts": max(int(round((start - self._origin) * 1e6)), 0),
            "dur": max(int(round((end - start) * 1e6)), 0),
            "args": scrub({key: value for key, value in args.items() if value is not None}),
        }
        line = json.dumps(event, sort_keys=True, default=str) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)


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
            if isinstance(event, dict) and event.get("ph") == "X":
                events.append(event)
    return events


def chrome_trace(events: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """``{"traceEvents": [...], "displayTimeUnit": "ms"}`` for the Chrome trace viewer and Perfetto.

    The Complete Events are passed through unchanged, sorted by start time. In front of them go the
    metadata events (``"ph": "M"``) that give each lane its name and order, and each row its label.
    """
    events = sorted(events, key=lambda event: (event.get("ts", 0), event.get("pid", 0)))
    names = {pid: lane for lane, pid in LANES.items()}
    metadata: list[dict[str, Any]] = []
    for pid in sorted({int(event.get("pid", OTHER_LANE)) for event in events}):
        lane = names.get(pid, "other")
        metadata.append({"name": "process_name", "ph": "M", "pid": pid, "tid": 0, "args": {"name": lane}})
        metadata.append({"name": "process_sort_index", "ph": "M", "pid": pid, "tid": 0, "args": {"sort_index": pid}})
        for tid in sorted({int(e.get("tid", 0)) for e in events if int(e.get("pid", OTHER_LANE)) == pid}):
            label = f"slot {tid}" if lane in ("rollout", "eval") else lane
            metadata.append({"name": "thread_name", "ph": "M", "pid": pid, "tid": tid, "args": {"name": label}})
    return {"traceEvents": metadata + events, "displayTimeUnit": "ms"}


def load_chrome_trace(events_jsonl_path: str | Path) -> dict[str, Any]:
    """``chrome_trace`` of the events in an ``events.jsonl`` file."""
    return chrome_trace(read_events(events_jsonl_path))


def export_chrome_trace(events_jsonl_path: str | Path, out_path: str | Path) -> Path:
    """Write ``load_chrome_trace`` to ``out_path`` (conventionally ``*.trace.json``) and return the path."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(load_chrome_trace(events_jsonl_path)) + "\n", encoding="utf-8")
    return out
