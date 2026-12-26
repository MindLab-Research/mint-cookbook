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


def test_instant_and_counter_events_schema_scrubbing_and_reader_compat(tmp_path, monkeypatch):
    monkeypatch.setenv("MINT_BASE_URL", "http://mint.internal.test")
    recorder = TraceRecorder.in_run_dir(tmp_path)
    start = time.monotonic()
    recorder.complete("rollout", "rollout", start, start + 0.1, tid=0, rollout_id="g1/r000")
    recorder.instant("group_ready", cat="async", pid=0, tid=0, scope="g",
                     args={"group_id": "g1", "api_key": "sk-secret", "empty": None})
    recorder.counter("buffer", {"ready": 4, "running": 2}, cat="async", pid=0, tid=0)
    # Path=None recorder writes nothing for instant/counter either.
    noop = TraceRecorder(None)
    noop.instant("noop")
    noop.counter("buffer", {"ready": 1, "running": 0})

    # Unknown ph is ignored gracefully; X, i, C are all read in order.
    with recorder.path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"name": "unknown", "ph": "Z", "ts": 10}) + "\n")
        handle.write(json.dumps({"name": "meta", "ph": "M", "pid": 1, "tid": 0}) + "\n")

    events = read_events(recorder.path)
    assert [e["ph"] for e in events] == ["X", "i", "C"]
    inst = events[1]
    assert (inst["name"], inst["cat"], inst["ph"], inst["s"], inst["pid"], inst["tid"]) == (
        "group_ready", "async", "i", "g", 0, 0)
    assert inst["ts"] >= 0 and inst["args"] == {"group_id": "g1", "api_key": "***"}
    cnt = events[2]
    assert (cnt["name"], cnt["cat"], cnt["ph"], cnt["pid"], cnt["tid"]) == ("buffer", "async", "C", 0, 0)
    assert cnt["ts"] >= 0 and cnt["args"] == {"ready": 4, "running": 2}


def test_chrome_trace_repacks_overlapping_tracks_and_emits_buffer_counters():
    # Overlapping rollout spans on pid=2, tid=0 (non-nested crossing overlap) + non-overlapping step/trainer/eval.
    raw = [
        {"name": "step 1", "cat": "step", "ph": "X", "pid": 1, "tid": 0, "ts": 0, "dur": 400_000, "args": {"step": 1}},
        {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 10_000, "dur": 100_000,
         "args": {"rollout_id": "g1/r000", "slot": 1}},
        {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 50_000, "dur": 120_000,
         "args": {"rollout_id": "g2/r000", "slot": 2}},
        {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 115_000, "dur": 80_000,
         "args": {"rollout_id": "g3/r000", "slot": 3}},
        {"name": "forward_backward", "cat": "trainer", "ph": "X", "pid": 3, "tid": 0, "ts": 200_000, "dur": 100_000,
         "args": {"step": 1}},
        {"name": "eval", "cat": "eval", "ph": "X", "pid": 5, "tid": 1, "ts": 310_000, "dur": 50_000,
         "args": {"step": 1}},
    ]
    before = json.dumps(raw)
    trace = chrome_trace(raw)
    assert json.dumps(raw) == before  # pure: input not mutated

    te = trace["traceEvents"]
    threads = {(e["pid"], e["tid"]): e["args"]["name"]
               for e in te if e.get("ph") == "M" and e.get("name") == "thread_name"}
    # pid=2 had non-nested overlaps -> repacked into 2 disjoint workers named worker 0, worker 1.
    assert threads[(2, 0)] == "worker 0" and threads[(2, 1)] == "worker 1"
    assert (2, 2) not in threads  # g3 starts at 115k after g1 ends at 110k -> fits in worker 0
    # Non-overlapping tracks keep their original names.
    assert threads[(1, 0)] == "step" and threads[(3, 0)] == "trainer" and threads[(5, 1)] == "slot 1"

    rollout_spans = [e for e in te if e.get("ph") == "X" and e.get("pid") == 2]
    assert [e["tid"] for e in rollout_spans] == [0, 1, 0]

    # Standalone derived "C" buffer {ready, running} events are named "buffer (est.)" (P2-2).
    buf_events = [e for e in te if e.get("ph") == "C" and e.get("name") == "buffer (est.)"]
    assert len(buf_events) >= 3
    assert all("ready" in e["args"] and "running" in e["args"] for e in buf_events)
    assert max(e["args"]["running"] for e in buf_events) == 2

    # P1-2: repack_overlaps=False preserves original tid slots for in-app sync Timeline.
    unrepacked = chrome_trace(raw, repack_overlaps=False, is_async=False)
    unrep_threads = {(e["pid"], e["tid"]): e["args"]["name"]
                     for e in unrepacked["traceEvents"] if e.get("ph") == "M" and e.get("name") == "thread_name"}
    assert unrep_threads[(2, 0)] == "slot 0" and (2, 1) not in unrep_threads
    assert [e for e in unrepacked["traceEvents"] if e.get("ph") == "C"] == []

    # P2-1: Overlapping sync rollout spans (carrying args.step, no async instants) emit ZERO "C" buffer events!
    sync_overlap = [
        {"name": "step 1", "cat": "step", "ph": "X", "pid": 1, "tid": 0, "ts": 0, "dur": 200_000, "args": {"step": 1}},
        {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 10_000, "dur": 100_000,
         "args": {"step": 1, "slot": 0}},
        {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 50_000, "dur": 120_000,
         "args": {"step": 1, "slot": 0}},
    ]
    sync_trace = chrome_trace(sync_overlap)
    assert [e for e in sync_trace["traceEvents"] if e.get("ph") == "C"] == []
    sync_threads = {(e["pid"], e["tid"]): e["args"]["name"]
                    for e in sync_trace["traceEvents"] if e.get("ph") == "M" and e.get("name") == "thread_name"}
    assert sync_threads[(2, 0)] == "worker 0" and sync_threads[(2, 1)] == "worker 1"

    # P2-2: Explicit reconciled buffer_counters passed by viewer emit exact "buffer" track.
    reconciled = [{"name": "buffer", "cat": "async", "ph": "C", "pid": 0, "tid": 0, "ts": 50_000,
                   "args": {"ready": 18, "running": 2}}]
    rec_trace = chrome_trace(raw, buffer_counters=reconciled, is_async=True)
    rec_buf = [e for e in rec_trace["traceEvents"] if e.get("ph") == "C"]
    assert len(rec_buf) == 1 and rec_buf[0]["name"] == "buffer" and rec_buf[0]["args"] == {"ready": 18, "running": 2}

    # Explicit "C" buffer events in events.jsonl are preserved without synthesizing duplicates.
    with_explicit = [*raw, {"name": "buffer", "cat": "async", "ph": "C", "pid": 0, "tid": 0, "ts": 15_000,
                            "args": {"ready": 7, "running": 3}}]
    trace_exp = chrome_trace(with_explicit)
    exp_buf = [e for e in trace_exp["traceEvents"] if e.get("ph") == "C" and e.get("name") == "buffer"]
    assert len(exp_buf) == 1 and exp_buf[0]["args"] == {"ready": 7, "running": 3}

    # Properly nested spans on one track are NOT treated as non-nested overlaps.
    nested = [
        {"name": "outer", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 0, "dur": 100, "args": {"step": 1}},
        {"name": "inner", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 20, "dur": 30, "args": {"step": 1}},
    ]
    nested_trace = chrome_trace(nested)
    nested_threads = {(e["pid"], e["tid"]): e["args"]["name"]
                      for e in nested_trace["traceEvents"] if e.get("ph") == "M" and e.get("name") == "thread_name"}
    assert nested_threads == {(2, 0): "slot 0"}
