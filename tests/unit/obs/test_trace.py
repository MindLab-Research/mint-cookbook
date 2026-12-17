"""obs.trace: Chrome Trace Complete Events, appended one per line; exported for a trace viewer."""

from __future__ import annotations

import inspect
import json
import time

from mint_cookbook.obs import trace as trace_module
from mint_cookbook.obs.run import RunWriter
from mint_cookbook.obs.trace import (
    LANES,
    Tracer,
    TraceRecorder,
    chrome_trace,
    export_chrome_trace,
    load_chrome_trace,
    read_events,
)


def test_no_file_until_the_first_event_and_then_one_line_per_event(tmp_path):
    recorder = TraceRecorder.in_run_dir(tmp_path)
    assert recorder.path == tmp_path / "events.jsonl" and not recorder.path.exists()
    start = time.monotonic()
    recorder.complete("rollout", "rollout", start, start + 0.25, tid=3, rollout_id="r1", reward=1.0, missing=None)
    recorder.complete("optim_step", "trainer", start + 0.25, start + 0.5)
    lines = recorder.path.read_text().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert set(first) == {"name", "cat", "ph", "pid", "tid", "ts", "dur", "args"}
    assert (first["name"], first["cat"], first["ph"], first["pid"], first["tid"]) == ("rollout", "rollout", "X", 2, 3)
    assert first["dur"] == 250000 and first["ts"] >= 0
    assert first["args"] == {"rollout_id": "r1", "reward": 1.0}  # None values are dropped
    assert json.loads(lines[1])["pid"] == LANES["trainer"]


def test_events_are_appended_never_truncated_even_by_a_second_recorder(tmp_path):
    path = tmp_path / "nested" / "events.jsonl"
    TraceRecorder(path).complete("a", "step", time.monotonic())
    before = path.read_bytes()
    TraceRecorder(path).complete("b", "step", time.monotonic())
    assert path.read_bytes().startswith(before) and [e["name"] for e in read_events(path)] == ["a", "b"]
    source = inspect.getsource(trace_module)
    assert '.open("a"' in source and '"w"' not in source.replace('write_text', '')


def test_a_recorder_without_a_path_records_nothing(tmp_path):
    recorder = TraceRecorder(None)
    recorder.complete("a", "step", time.monotonic())
    assert recorder.path is None and list(tmp_path.iterdir()) == []


def test_span_arguments_are_scrubbed_and_unknown_lanes_get_the_other_pid(tmp_path, monkeypatch):
    monkeypatch.setenv("MINT_BASE_URL", "http://mint.internal.test")
    recorder = TraceRecorder(tmp_path / "events.jsonl")
    start = time.monotonic()
    recorder.complete("save", "custom", start, start - 1.0, api_key="sk-1", detail="http://mint.internal.test down")
    (event,) = read_events(recorder.path)
    assert event["args"] == {"api_key": "***", "detail": "*** down"}
    assert event["pid"] == trace_module.OTHER_LANE and event["dur"] == 0  # a negative duration is clamped


def test_reading_tolerates_a_missing_file_and_a_cut_off_line(tmp_path):
    assert read_events(tmp_path / "none.jsonl") == []
    path = tmp_path / "events.jsonl"
    TraceRecorder(path).complete("a", "step", time.monotonic())
    with path.open("a") as handle:
        handle.write('{"name": "b", "ph": "X", "ts": 5\n')  # the process died mid-write
        handle.write('{"name": "meta", "ph": "M"}\n["not", "an", "event"]\n')
    assert [event["name"] for event in read_events(path)] == ["a"]


def test_chrome_trace_export_names_the_lanes_and_sorts_by_start(tmp_path):
    recorder = TraceRecorder(tmp_path / "events.jsonl")
    origin = time.monotonic()
    recorder.complete("eval", "eval", origin + 2.0, origin + 3.0, tid=1)
    recorder.complete("rollout", "rollout", origin + 1.0, origin + 2.0, tid=0)
    recorder.complete("step", "step", origin + 1.0, origin + 3.0)
    trace = load_chrome_trace(recorder.path)
    assert trace["displayTimeUnit"] == "ms"
    spans = [event for event in trace["traceEvents"] if event["ph"] == "X"]
    assert [event["name"] for event in spans] == ["step", "rollout", "eval"]
    metadata = [event for event in trace["traceEvents"] if event["ph"] == "M"]
    assert trace["traceEvents"][:len(metadata)] == metadata  # metadata first
    names = {event["pid"]: event["args"]["name"] for event in metadata if event["name"] == "process_name"}
    assert names == {1: "step", 2: "rollout", 5: "eval"}
    threads = {(event["pid"], event["tid"]): event["args"]["name"] for event in metadata
               if event["name"] == "thread_name"}
    assert threads == {(1, 0): "step", (2, 0): "slot 0", (5, 1): "slot 1"}
    out = export_chrome_trace(recorder.path, tmp_path / "out" / "run.trace.json")
    assert json.loads(out.read_text()) == trace
    assert load_chrome_trace(tmp_path / "none.jsonl") == {"traceEvents": [], "displayTimeUnit": "ms"}


def test_chrome_trace_is_a_pure_function_of_events_already_in_memory(tmp_path):
    """A reader that tailed ``events.jsonl`` itself (the viewer) gets the same object without a second read."""
    recorder = TraceRecorder(tmp_path / "events.jsonl")
    origin = time.monotonic()
    recorder.complete("rollout", "rollout", origin + 1.0, origin + 2.0, tid=2)
    recorder.complete("step", "step", origin, origin + 2.0)
    events = read_events(recorder.path)
    before = json.dumps(events)
    assert chrome_trace(events) == load_chrome_trace(recorder.path)
    assert json.dumps(events) == before  # the input is neither sorted in place nor extended
    assert chrome_trace(iter(events)) == chrome_trace(events) and chrome_trace([])["traceEvents"] == []


def test_tracer_is_a_protocol_the_recorder_and_any_duck_satisfy():
    class Spy:
        def complete(self, name, cat, start, end=None, *, tid=0, **args):
            return None

    assert isinstance(TraceRecorder(None), Tracer) and isinstance(Spy(), Tracer) and not isinstance(object(), Tracer)


def test_the_run_writer_guards_the_timeline_file_too(tmp_path):
    TraceRecorder.in_run_dir(tmp_path).complete("a", "step", time.monotonic())
    RunWriter(tmp_path, overwrite=True)
    assert not (tmp_path / "events.jsonl").exists()


def test_trace_is_a_leaf_of_the_package():
    imports = [line for line in inspect.getsource(trace_module).splitlines() if line.startswith(("from .", "from .."))]
    assert imports == ["from .run import EVENTS_FILE, scrub"]
