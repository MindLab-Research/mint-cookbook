"""obs.viewer.store: read-only discovery, path safety, incremental tailing and redaction."""

from __future__ import annotations

import gzip
import inspect
import json
import os
import threading
import tracemalloc

import pytest

from mint_cookbook.obs.metrics import compute_train_infer_mismatch
from mint_cookbook.obs.run import RunWriter
from mint_cookbook.obs.viewer import store as store_module
from mint_cookbook.obs.viewer.store import (
    SPIKE_TOKEN_LIMIT,
    RunStore,
    Tail,
    UnknownRunError,
    UnsafePathError,
    audit_segment_stats,
    check_run_id,
    query_rollouts,
    redact_text,
    rollout_index_row,
    sanitize,
)

from .conftest import append, tree_state

# ===== Discovery =====


def test_a_run_directory_is_its_own_single_run(tmp_path):
    run = tmp_path / "my-run"
    RunWriter(run).log_metrics({"loss": 1.0}, step=1)
    store = RunStore(run)
    assert store.run_ids() == ["my-run"]
    assert store.records("my-run").metrics == [{"step": 1, "loss": 1.0}]


def test_runs_are_found_below_a_root_up_to_three_directories_down(tmp_path):
    for name in ("b-run", "a-run", "group/seed-0", "group/deep/seed-1", "too/deep/for/us"):
        RunWriter(tmp_path / name)
    (tmp_path / "not-a-run").mkdir()
    (tmp_path / "not-a-run" / "notes.txt").write_text("x")
    RunWriter(tmp_path / ".hidden" / "run")
    (tmp_path / "loose-file.jsonl").write_text("{}\n")
    assert RunStore(tmp_path).run_ids() == ["a-run", "b-run", "group/deep/seed-1", "group/seed-0"]


def test_a_directory_with_only_a_stream_file_is_a_run_and_an_empty_root_has_none(tmp_path):
    assert RunStore(tmp_path).run_ids() == []
    (tmp_path / "bare").mkdir()
    append(tmp_path / "bare" / "metrics.jsonl", {"step": 1, "loss": 2.0})
    store = RunStore(tmp_path)
    assert store.run_ids() == ["bare"]
    records = store.records("bare")
    assert records.run == {} and records.metrics == [{"step": 1, "loss": 2.0}]
    with pytest.raises(NotADirectoryError):
        RunStore(tmp_path / "missing")


def test_a_run_that_appears_later_is_discovered_without_a_restart(tmp_path):
    store = RunStore(tmp_path)
    with pytest.raises(UnknownRunError):
        store.records("late")
    RunWriter(tmp_path / "late")
    assert store.run_ids() == ["late"] and "started_at" in store.records("late").run


# ===== Path safety =====


@pytest.mark.parametrize("run_id", [
    "", ".", "..", "../outside", "a/../b", "a/./b", "a//b", "/absolute", "a/", "a\\b", "..\\outside", "a\x00b",
    "C:evil", "x" * 600, None, 7, ["a"]])
def test_an_unsafe_run_id_is_refused_before_the_file_system_is_touched(tmp_path, run_id):
    with pytest.raises(UnsafePathError):
        check_run_id(run_id)
    RunWriter(tmp_path / "ok")
    store = RunStore(tmp_path)
    for call in (store.records, lambda rid: store.rollout(rid, 0), lambda rid: store.token_audit(rid, 0)):
        with pytest.raises(UnsafePathError):
            call(run_id)


def test_a_well_formed_id_must_still_name_a_discovered_run(tmp_path):
    RunWriter(tmp_path / "root" / "ok")
    RunWriter(tmp_path / "sibling")  # a real run, but outside the root
    store = RunStore(tmp_path / "root")
    assert check_run_id("group/seed-0") == ("group", "seed-0")
    for run_id in ("nope", "ok/metrics.jsonl", "ok/nested", "sibling"):
        with pytest.raises(UnknownRunError):
            store.records(run_id)


def test_symlinks_that_leave_the_root_are_ignored(tmp_path):
    outside = tmp_path / "outside"
    RunWriter(outside / "secret-run").log_metrics({"loss": 9.0}, step=1)
    (outside / "private.jsonl").write_text('{"step": 1, "leak": "yes"}\n')
    root = tmp_path / "root"
    RunWriter(root / "real").log_metrics({"loss": 1.0}, step=1)
    os.symlink(outside / "secret-run", root / "linked-run", target_is_directory=True)
    os.symlink(outside / "private.jsonl", root / "real" / "eval.jsonl")
    os.symlink(root / "real", root / "alias", target_is_directory=True)  # stays inside: allowed
    store = RunStore(root)
    assert store.run_ids() == ["alias", "real"]
    records = store.records("real")
    assert records.evals == [] and "eval" not in records.files and "leak" not in json.dumps(records.metrics)
    with pytest.raises(UnknownRunError):
        store.records("linked-run")
    assert store.records("alias").metrics == records.metrics


# ===== Tailing =====


def test_rows_appended_between_polls_are_read_once_each(tmp_path):
    writer = RunWriter(tmp_path / "run")
    store = RunStore(tmp_path)
    assert store.records("run").metrics == []
    writer.log_metrics({"loss": 3.0}, step=1)
    first = store.records("run")
    assert first.metrics == [{"step": 1, "loss": 3.0}]
    writer.log_metrics({"loss": 2.0}, step=2)
    writer.log_eval({"pass_at_1": 0.5}, step=2)
    second = store.records("run")
    assert [row["step"] for row in second.metrics] == [1, 2] and second.evals == [{"step": 2, "pass_at_1": 0.5}]
    assert first.metrics == [{"step": 1, "loss": 3.0}]  # an earlier answer is a copy, not a live view
    assert second.files["metrics"] == {"rows": 2, "bytes": (tmp_path / "run" / "metrics.jsonl").stat().st_size,
                                       "skipped": 0, "compressed": False}


def test_a_row_still_being_written_is_left_for_the_next_poll(tmp_path):
    """The writer is half-way through a line: no crash, no partial row, and the row arrives once complete."""
    run = tmp_path / "run"
    RunWriter(run).log_metrics({"loss": 3.0}, step=1)
    store = RunStore(tmp_path)
    with (run / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"step": 2, "lo')
        handle.flush()
        assert [row["step"] for row in store.records("run").metrics] == [1]
        assert [row["step"] for row in store.records("run").metrics] == [1]  # polling again changes nothing
        handle.write('ss": 2.0}')
        handle.flush()
        assert [row["step"] for row in store.records("run").metrics] == [1]  # complete JSON, but no newline yet
        handle.write("\n")
    records = store.records("run")
    assert records.metrics == [{"step": 1, "loss": 3.0}, {"step": 2, "loss": 2.0}]
    assert records.files["metrics"]["skipped"] == 0


def test_a_run_that_died_mid_line_keeps_everything_before_it(tmp_path):
    run = tmp_path / "run"
    RunWriter(run).log_metrics({"loss": 3.0}, step=1)
    with (run / "metrics.jsonl").open("ab") as handle:
        handle.write(b'{"step": 2, "loss": 1.')
    with (run / "rollouts.jsonl").open("ab") as handle:
        handle.write(b'{"rollout_id": "r", "reward"')
    store = RunStore(tmp_path)
    for _ in range(3):
        records = store.records("run")
        assert records.metrics == [{"step": 1, "loss": 3.0}] and records.rollouts == []


def test_complete_lines_that_are_not_json_objects_are_skipped_and_counted(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.jsonl").write_bytes(
        b'{"step": 1, "loss": 3.0}\n{not json}\n[1, 2]\n\n\xff\xfe not utf-8\n"text"\n{"step": 2, "loss": 2.0}\n')
    records = RunStore(tmp_path).records("run")
    assert [row["step"] for row in records.metrics] == [1, 2]
    assert records.files["metrics"]["skipped"] == 4  # the blank line is not counted


def test_a_truncated_or_replaced_file_is_read_again_from_the_start(tmp_path):
    run = tmp_path / "run"
    writer = RunWriter(run)
    for step in (1, 2, 3):
        writer.log_metrics({"loss": float(step)}, step=step)
    store = RunStore(tmp_path)
    assert len(store.records("run").metrics) == 3
    # Truncated in place and restarted: shorter than the offset already consumed.
    (run / "metrics.jsonl").write_text('{"step": 10, "loss": 0.5}\n')
    assert store.records("run").metrics == [{"step": 10, "loss": 0.5}]
    # Replaced by a new file (what RunWriter(overwrite=True) does): a new inode, even when it is longer.
    RunWriter(run, overwrite=True).log_metrics({"loss": 0.25, "note": "a much longer row than before" * 3}, step=20)
    assert [row["step"] for row in store.records("run").metrics] == [20]
    # Rewritten in place to at least the old size: only the head gives it away.
    size = (run / "metrics.jsonl").stat().st_size
    with (run / "metrics.jsonl").open("r+b") as handle:
        handle.write(b'{"step": 30, "loss": 0.125, "pad": "' + b"x" * size + b'"}\n')
    assert [row["step"] for row in store.records("run").metrics] == [30]
    # Removed altogether: the rows go with it.
    (run / "metrics.jsonl").unlink()
    assert store.records("run").metrics == []


def test_a_reset_of_the_rollouts_file_resets_its_index_and_offsets(tmp_path):
    run = tmp_path / "run"
    writer = RunWriter(run)
    writer.log_rollout({"step": 1, "rollout_id": "old/0", "reward": 1.0, "text": "old"})
    writer.log_rollout({"step": 1, "rollout_id": "old/1", "reward": 0.0, "text": "older"})
    store = RunStore(tmp_path)
    assert store.rollout("run", 1)["rollout_id"] == "old/1"
    RunWriter(run, overwrite=True).log_rollout({"step": 5, "rollout_id": "new/0", "reward": 0.5, "text": "new"})
    assert [row["rollout_id"] for row in store.records("run").rollouts] == ["new/0"]
    assert store.rollout("run", 0)["text"] == "new" and store.rollout("run", 1) is None


def test_a_compressed_stream_is_read_when_the_plain_one_is_absent(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    rows = [{"step": step, "rollout_id": f"r/{step}", "reward": 1.0, "text": "t" * 50} for step in range(3)]
    packed = b"".join(gzip.compress((json.dumps(row) + "\n").encode()) for row in rows)  # one member per append
    (run / "rollouts.jsonl.gz").write_bytes(packed)
    store = RunStore(tmp_path)
    records = store.records("run")
    assert [row["rollout_id"] for row in records.rollouts] == ["r/0", "r/1", "r/2"]
    assert records.files["rollouts"]["compressed"] and store.rollout("run", 2)["text"] == "t" * 50
    # A member cut short (still being written, or a crash): everything before it stays readable.
    (run / "rollouts.jsonl.gz").write_bytes(packed + gzip.compress(b'{"step": 3}\n')[:-6])
    assert len(store.records("run").rollouts) >= 3
    # The plain file wins as soon as it exists.
    append(run / "rollouts.jsonl", {"step": 9, "rollout_id": "plain/0", "reward": 0.0})
    records = store.records("run")
    assert [row["rollout_id"] for row in records.rollouts] == ["plain/0"]
    assert not records.files["rollouts"]["compressed"]


def test_tail_reports_offsets_that_read_the_same_row_back(tmp_path):
    path = tmp_path / "rollouts.jsonl"
    append(path, {"a": 1}, {"b": "two"}, {"c": [3]})
    tail = Tail(tmp_path, "rollouts.jsonl", tmp_path.resolve())
    reset, found = tail.poll()
    rows = list(found)
    assert not reset and [row for _, _, row in rows] == [{"a": 1}, {"b": "two"}, {"c": [3]}]
    assert [tail.read(offset, length) for offset, length, _ in rows] == [{"a": 1}, {"b": "two"}, {"c": [3]}]
    reset, found = tail.poll()
    assert not reset and list(found) == [] and tail.offset == path.stat().st_size
    assert tail.read(10_000, 5) is None


def read_all(tail: Tail) -> list[tuple[int, int, dict]]:
    reset, rows = tail.poll()
    assert not reset
    return list(rows)


@pytest.mark.parametrize("block", [1, 2, 3, 5, 7, 16, 17, 64, 4096])
def test_a_stream_is_read_in_blocks_and_a_row_that_crosses_a_block_comes_out_whole(tmp_path, monkeypatch, block):
    """Whatever the block size: the same rows, at the same offsets, each parsed once. A row longer than
    several blocks, a multi-byte character cut by a block edge, blank and broken lines, and a last row
    still being written."""
    monkeypatch.setattr(store_module, "READ_CHUNK_BYTES", block)
    rows = [{"i": 0}, {"text": "x" * 100}, {"accent": "\u00e9\u4e2d\U0001f600" * 5}, {}, {"i": 4, "text": "y" * 15},
            {"z": [1, {"deep": None}]}]
    path = tmp_path / "rollouts.jsonl"
    with path.open("wb") as handle:
        for row in rows[:3]:
            handle.write(json.dumps(row, ensure_ascii=False).encode("utf-8") + b"\n")
        handle.write(b"\n   \nnot json\n[1, 2]\n")  # two blank lines; two complete lines that are not a row
        for row in rows[3:]:
            handle.write(json.dumps(row).encode("utf-8") + b"\n")
        handle.write(b'{"half": "writt')  # the writer is in the middle of this one
    raw = path.read_bytes()
    tail = Tail(tmp_path, "rollouts.jsonl", tmp_path.resolve())
    found = read_all(tail)
    assert [row for _, _, row in found] == rows and tail.skipped == 2
    for offset, length, row in found:
        assert json.loads(raw[offset:offset + length]) == row and raw[offset + length - 1:offset + length] == b"\n"
        assert tail.read(offset, length) == row
    assert tail.offset == raw.rfind(b"\n") + 1 and read_all(tail) == []
    with path.open("ab") as handle:  # the row is finished, and one more follows
        handle.write(b'en"}\n{"last": true}\n')
    more = read_all(tail)
    assert [row for _, _, row in more] == [{"half": "written"}, {"last": True}]
    assert more[0][0] == raw.rfind(b"\n") + 1 and tail.offset == path.stat().st_size


@pytest.mark.parametrize("packed", [False, True])
def test_rows_are_handed_out_one_at_a_time_and_a_reader_that_stops_loses_none(tmp_path, monkeypatch, packed):
    monkeypatch.setattr(store_module, "READ_CHUNK_BYTES", 24)
    rows = [{"i": i, "pad": "p" * (i * 7 % 40)} for i in range(30)]
    text = "".join(json.dumps(row) + "\n" for row in rows).encode()
    name = "rollouts.jsonl.gz" if packed else "rollouts.jsonl"
    (tmp_path / name).write_bytes(gzip.compress(text) if packed else text)
    tail = Tail(tmp_path, "rollouts.jsonl", tmp_path.resolve())
    reset, found = tail.poll()
    assert not reset and tail.offset == 0  # nothing is read before it is asked for
    offset, length, first = next(found)
    assert first == rows[0] and (offset, tail.offset) == (0, length) and tail.offset < len(text)
    assert next(found)[2] == rows[1]
    del found  # the reader walks away after two rows
    assert [row for _, _, row in read_all(tail)] == rows[2:] and tail.offset == len(text)
    assert read_all(tail) == []


def test_opening_a_large_stream_does_not_hold_the_file_in_memory(tmp_path, monkeypatch):
    """A cold start on a big ``token_audit.jsonl``: memory peaks at a few blocks, not at the file's size,
    and a later poll reads only what was appended."""
    monkeypatch.setattr(store_module, "READ_CHUNK_BYTES", 32 * 1024)
    run = tmp_path / "run"
    run.mkdir()
    count = 300
    append(run / "rollouts.jsonl", *({"step": 1, "rollout_id": f"r/{i}", "reward": 0.0} for i in range(count)))
    append(run / "token_audit.jsonl", *({"step": 1, "rollout_id": f"r/{i}", "segment_index": i % 2,
                                         "text": "t" * 10_000} for i in range(count)))
    size = (run / "token_audit.jsonl").stat().st_size
    assert size > 3_000_000 > 64 * store_module.READ_CHUNK_BYTES
    tail = Tail(run, "token_audit.jsonl", tmp_path.resolve())
    tracemalloc.start()
    try:
        assert sum(1 for _ in tail.poll()[1]) == count
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < size // 8, f"peak {peak} bytes for a {size}-byte file"
    store = RunStore(tmp_path)
    records = store.records("run")
    assert [row["audit"] for row in records.rollouts] == [[i % 2] for i in range(count)]
    assert store.token_audit("run", count - 1)[0]["text"] == "t" * 10_000
    reads: list[int] = []
    real_open = store_module.Path.open

    def counting_open(path, *args, **kwargs):
        handle = real_open(path, *args, **kwargs)
        if path.name == "token_audit.jsonl":
            real_read = handle.read
            handle = type("Counted", (), {
                "read": lambda self, n=-1: reads.append(len(data := real_read(n))) or data,
                "seek": handle.seek, "fileno": handle.fileno, "close": handle.close,
                "__enter__": lambda self: self, "__exit__": lambda self, *exc: handle.close()})()
        return handle

    append(run / "rollouts.jsonl", {"step": 2, "rollout_id": "late/0", "reward": 1.0})
    append(run / "token_audit.jsonl", {"step": 2, "rollout_id": "late/0", "segment_index": 3, "token_ids": [1]})
    monkeypatch.setattr(store_module.Path, "open", counting_open)
    records = store.records("run")
    monkeypatch.undo()
    assert records.rollouts[-1]["audit"] == [3] and len(records.rollouts) == count + 1
    assert 0 < sum(reads) < 1024, reads  # the head and the new row, not the two megabytes before it


def test_a_token_audit_row_joins_its_rollout_when_the_id_holds_something_that_is_redacted(tmp_path):
    """The index shows a rollout id with its key-shaped part blanked. The audit rows are found by the same
    blanked id: before, the raw id was the key and such a rollout lost its token audit."""
    run = tmp_path / "run"
    run.mkdir()
    ids = [f"task/{KEY}/0", "retry MINT_API_" + "KEY=abc123 /1", "plain/2"]
    append(run / "rollouts.jsonl", *({"step": 3, "rollout_id": rollout_id, "reward": 1.0} for rollout_id in ids))
    append(run / "token_audit.jsonl", *({"step": 3, "rollout_id": rollout_id, "segment_index": segment,
                                         "token_ids": [position, segment]}
                                        for position, rollout_id in enumerate(ids) for segment in (0, 1)))
    store = RunStore(tmp_path)
    records = store.records("run")
    assert [row["rollout_id"] for row in records.rollouts] == ["task/***/0", "retry MINT_API_KEY=*** /1", "plain/2"]
    assert [row["audit"] for row in records.rollouts] == [[0, 1]] * 3
    for position in range(3):
        audit = store.token_audit("run", position)
        assert [row["token_ids"] for row in audit] == [[position, 0], [position, 1]]
        assert audit[0]["rollout_id"] == records.rollouts[position]["rollout_id"]
    assert KEY not in json.dumps([store.token_audit("run", 0), records.rollouts]) and "abc123" not in json.dumps(
        store.token_audit("run", 1))
    assert store_module.audit_key({"step": 3, "rollout_id": ids[0]}) == (3, "task/***/0")
    assert store_module.audit_key({"step": float("nan")}) == (None, None)


def test_the_version_changes_exactly_when_something_was_read(tmp_path):
    writer = RunWriter(tmp_path / "run")
    store = RunStore(tmp_path)
    before = store.records("run").version
    assert store.records("run").version == before
    writer.log_metrics({"loss": 1.0}, step=1)
    after = store.records("run").version
    assert after != before and store.records("run").version == after
    writer.write_run(note="changed run.json only")
    assert store.records("run").version != after
    assert store.records("run").updated_at >= (tmp_path / "run" / "metrics.jsonl").stat().st_mtime


def test_reading_while_a_writer_appends_never_fails_and_loses_nothing(tmp_path):
    writer = RunWriter(tmp_path / "run")
    store = RunStore(tmp_path)
    failures: list[BaseException] = []
    done = threading.Event()

    def read() -> None:
        try:
            while not done.is_set():
                rows = store.records("run").metrics
                assert [row["step"] for row in rows] == list(range(1, len(rows) + 1))
        except BaseException as error:  # noqa: BLE001 - reported by the main thread
            failures.append(error)

    readers = [threading.Thread(target=read) for _ in range(4)]
    for reader in readers:
        reader.start()
    for step in range(1, 301):
        writer.log_metrics({"loss": 1.0 / step, "note": "x" * (step % 97)}, step=step)
    done.set()
    for reader in readers:
        reader.join(timeout=30)
    assert not failures and len(store.records("run").metrics) == 300


# ===== Read-only =====


def test_the_store_never_writes_to_the_runs_directory(demo_root):
    before = tree_state(demo_root)
    store = RunStore(demo_root)
    for run_id in store.run_ids():
        records = store.records(run_id)
        for row in records.rollouts[:20]:
            store.rollout(run_id, row["i"])
            store.token_audit(run_id, row["i"])
    assert tree_state(demo_root) == before
    assert sorted(path.name for path in demo_root.iterdir()) == ["demo-async-rl", "demo-sync-rl"]


def test_the_store_opens_files_for_reading_only():
    source = inspect.getsource(store_module)
    for forbidden in ('"w"', '"a"', '"wb"', '"ab"', '"r+', '"xb"', "write_text", "write_bytes", ".unlink(", ".mkdir(",
                      ".rename(", "os.replace", "os.remove", ".touch(", "shutil", ".truncate("):
        assert forbidden not in source, forbidden
    assert source.count('.open("rb")') == 4 and "read_bytes" in source


# ===== Redaction =====

KEY = "sk" + "-" + "a1B2c3D4e5F6g7H8i9J0"
BEARER = "Bearer" + " " + "abcdefghijklmnopqrstuvwxyz012345"


def test_text_shaped_like_a_credential_is_blanked():
    text = redact_text(f"auth {KEY} then Authorization: {BEARER} and MIND_RECURSIVE_API_" + "KEY=abc123 "
                       "MINT_BASE_URL: 'http://mint.internal.test/v1' MINT_API_" + 'KEY="quoted value" done')
    assert KEY not in text and "abcdefghijklmnopqrstuvwxyz" not in text and "abc123" not in text
    assert "mint.internal.test" not in text and "quoted value" not in text
    assert text.count("***") == 5 and text.endswith("done") and "MIND_RECURSIVE_API_KEY=***" in text
    assert redact_text("max_tokens=512, sk-short, a bearer of news") == "max_tokens=512, sk-short, a bearer of news"


def test_sanitize_scrubs_keys_env_values_and_non_finite_numbers(monkeypatch):
    monkeypatch.setenv("MIND_RECURSIVE_API_KEY", "live-key-value-123")
    monkeypatch.setenv("MIND_RECURSIVE_BASE_URL", "https://mint.internal.test:8443")
    clean = sanitize({"api_key": "anything", "config": {"password": "p", "max_tokens": 64, "token": "t"},
                      "note": "POST https://mint.internal.test:8443/v1 with live-key-value-123",
                      "numbers": [1, 2.5, float("nan"), float("inf"), -float("inf"), True, None],
                      "tuple": (KEY,), 7: "int key", "object": object})
    assert clean["api_key"] == "***" and clean["config"] == {"password": "***", "max_tokens": 64, "token": "***"}
    assert "mint.internal.test" not in clean["note"] and "live-key-value-123" not in clean["note"]
    assert clean["numbers"] == [1, 2.5, None, None, None, True, None]
    assert clean["tuple"] == ["***"] and clean["7"] == "int key" and isinstance(clean["object"], str)
    json.dumps(clean, allow_nan=False)


def test_everything_the_store_hands_out_is_redacted_again(tmp_path):
    """A run written by something other than RunWriter (or before a key was exported) is still not shown raw."""
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"config": {"api_key": "raw-secret", "rank": 8}, "note": f"used {KEY}"}))
    append(run / "metrics.jsonl", {"step": 1, "loss": float("nan"), "detail": BEARER})
    append(run / "rollouts.jsonl", {"step": 1, "rollout_id": "r/0", "reward": 1.0, "tags": {"hint": KEY},
                                    "segments": [{"index": 0, "turns": [{"response_text": f"my key is {KEY}"}]}]})
    append(run / "token_audit.jsonl", {"step": 1, "rollout_id": "r/0", "segment_index": 0, "token_ids": [1],
                                       "token_texts": [KEY]})
    append(run / "checkpoints.jsonl", {"step": 1, "path": "mint://run/checkpoints/s1", "error": f"denied {KEY}"})
    append(run / "events.jsonl", {"name": "x", "cat": "step", "ph": "X", "pid": 1, "tid": 0, "ts": 0, "dur": 5,
                                  "args": {"authorization": BEARER, "detail": KEY}})
    store = RunStore(tmp_path)
    records = store.records("run")
    shown = json.dumps([records.run, records.metrics, records.rollouts, records.checkpoints, records.events,
                        store.rollout("run", 0), store.token_audit("run", 0)])
    assert KEY not in shown and "raw-secret" not in shown and "abcdefghijklmnopqrstuvwxyz" not in shown
    assert records.run["config"] == {"api_key": "***", "rank": 8} and records.metrics[0]["loss"] is None
    assert records.checkpoints[0]["path"] == "mint://run/checkpoints/s1"  # a mint:// path is kept whole


# ===== The rollout index =====


def test_the_index_row_reads_the_three_outcomes_and_never_scores_a_failure_zero():
    verdict = rollout_index_row(0, {"step": 3, "task_id": "t", "rollout_id": "t/0", "group_id": "t@3",
                                    "outcome": {"status": "verdict", "detail": "ok"}, "reward": 1.0,
                                    "segments": [{}, {}], "tags": {"kind": "agentic", "nested": {"dropped": 1}},
                                    "scores": {"strict_score": 0.0, "text": "dropped"}, "truncated": True})
    assert (verdict["status"], verdict["reward"], verdict["cell"], verdict["num_segments"]) == ("verdict", 1.0, "+", 2)
    assert verdict["tags"] == {"kind": "agentic"} and verdict["scores"] == {"strict_score": 0.0}
    assert verdict["detail"] == "ok" and verdict["truncated"] and verdict["group_id"] == "t@3"
    zero = rollout_index_row(1, {"outcome": {"status": "verdict"}, "reward": 0.0})
    negative = rollout_index_row(1, {"outcome": "verdict", "reward": -1.5})
    assert (zero["cell"], negative["cell"], negative["reward"]) == ("0", "0", -1.5)
    for status, cell in (("no_verdict", "?"), ("infra_failure", "x")):
        failed = rollout_index_row(2, {"outcome": {"status": status}, "reward": 0.0})  # a stray 0 is not a score
        assert (failed["status"], failed["reward"], failed["cell"]) == (status, None, cell)


def test_rows_without_an_outcome_are_read_by_their_reward_and_prompt_id_names_the_task():
    assert rollout_index_row(0, {"rollout_id": "r", "reward": 1.0})["status"] == "verdict"
    bare = rollout_index_row(0, {"rollout_id": "r"})
    assert (bare["status"], bare["cell"], bare["reward"]) == ("no_verdict", "?", None)
    assert rollout_index_row(0, {"reward": float("nan")})["status"] == "no_verdict"
    assert rollout_index_row(0, {"outcome": {"status": "passed"}, "reward": True})["status"] == "no_verdict"
    prompt = rollout_index_row(0, {"prompt_id": "p-7", "reward": 0.5})
    assert (prompt["task_id"], prompt["group_id"]) == ("p-7", "p-7")
    many = rollout_index_row(0, {"tags": {f"k{i}": i for i in range(40)}, "outcome": {"detail": "d" * 900}})
    assert len(many["tags"]) == store_module.TAG_LIMIT and len(many["detail"]) == store_module.TEXT_LIMIT


def test_full_rows_and_audits_are_looked_up_by_row_number_and_by_step(tmp_path):
    writer = RunWriter(tmp_path / "run")
    for step in (1, 2):  # the same rollout id in two steps: the audit must not cross over
        writer.log_rollout({"step": step, "rollout_id": "t/0", "reward": float(step), "text": f"step {step}"})
        writer.log_token_audit({"step": step, "rollout_id": "t/0", "segment_index": 1, "token_ids": [step, step]})
        writer.log_token_audit({"step": step, "rollout_id": "t/0", "segment_index": 0, "token_ids": [step]})
    writer.log_rollout({"step": 2, "rollout_id": "t/1", "reward": 0.0})
    store = RunStore(tmp_path)
    records = store.records("run")
    assert [row["audit"] for row in records.rollouts] == [[0, 1], [0, 1], []]
    assert records.files["token_audit"]["rows"] == 2  # audited rollouts
    assert store.rollout("run", 1) == {"i": 1, "step": 2, "rollout_id": "t/0", "reward": 2.0, "text": "step 2"}
    assert [row["token_ids"] for row in store.token_audit("run", 0)] == [[1], [1, 1]]  # ordered by segment
    assert [row["token_ids"] for row in store.token_audit("run", 1)] == [[2], [2, 2]]
    assert store.token_audit("run", 2) == [] and store.token_audit("run", 99) == []
    assert store.rollout("run", -1) is None and store.rollout("run", 3) is None


def test_only_complete_events_with_numbers_reach_the_timeline(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    append(run / "events.jsonl",
           {"name": "ok", "cat": "rollout", "ph": "X", "pid": 2, "tid": 1, "ts": 10, "dur": 5, "args": {"step": 1}},
           {"name": "meta", "ph": "M", "pid": 2, "tid": 0},
           {"name": "bad-ts", "cat": "rollout", "ph": "X", "pid": 2, "tid": 1, "ts": "soon", "dur": 5},
           {"name": "no-pid", "cat": "rollout", "ph": "X", "tid": 1, "ts": 1, "dur": 5},
           {"name": "negative", "cat": "step", "ph": "X", "pid": 1, "tid": 0, "ts": 2.0, "dur": -4, "args": "text"})
    events = RunStore(tmp_path).records("run").events
    assert [event["name"] for event in events] == ["ok", "negative"]
    assert events[1] == {"name": "negative", "cat": "step", "ph": "X", "pid": 1, "tid": 0, "ts": 2, "dur": 0,
                         "args": {}}


def test_a_broken_or_oversized_run_file_reads_as_empty(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text("")  # the instant after RunWriter claimed the directory
    store = RunStore(tmp_path)
    assert store.records("run").run == {}
    (run / "run.json").write_text('{"config": {"rank": 8}}')
    assert store.records("run").run == {"config": {"rank": 8}}
    (run / "run.json").write_text("[1, 2]")
    assert store.records("run").run == {}
    monkeypatch.setattr(store_module, "MAX_RUN_FILE_BYTES", 8)
    (run / "run.json").write_text('{"config": {"rank": 16}}')
    assert store.records("run").run == {}


# ===== Audit summary and query_rollouts =====


def test_audit_summary_matches_compute_train_infer_mismatch_sign_and_multi_segment(tmp_path):
    """``audit_summary`` uses the exact same ``delta = trainer - behavior`` sign and K3 KL definition as
    ``obs.metrics.compute_train_infer_mismatch``, rolls up multi-segment trajectories, ignores prompt or
    non-finite entries, and redacts/truncates ``spike_token``."""
    writer = RunWriter(tmp_path / "run")
    writer.log_rollout({"step": 7, "rollout_id": "multi/0", "reward": 1.0, "segments": [{"index": 0}, {"index": 1}]})
    writer.log_rollout({"step": 7, "rollout_id": "unaudited/0", "reward": 0.0})
    writer.log_rollout({"step": 7, "rollout_id": "no-trainer/0", "reward": 0.0})
    # Segment 0: negative delta = -5.0 has largest |delta| (k3 = exp(-5) - (-5) - 1 ≈ 4.00674)
    # Prompt token 0 has huge fake diff (-50.0) and must be ignored because action_mask == 0.
    seg0_beh = [-0.1, -1.0, -0.5]
    seg0_trn = [-50.1, -6.0, -0.7]
    # Segment 1: positive delta = +4.0 has smaller |delta| (4.0) than seg 0, but much larger single-token k3
    # (exp(4) - 4 - 1 ≈ 49.59815), proving sign direction (trainer - behavior) is not inverted!
    seg1_beh = [None, -5.0, -1.0]
    seg1_trn = [None, -1.0, float("nan")]
    writer.log_token_audit({
        "step": 7, "rollout_id": "multi/0", "segment_index": 0, "num_segments": 2,
        "token_ids": [10, 11, 12], "token_texts": ["prompt", f"prefix-{KEY}-" + "z" * 60, "ok"],
        "action_mask": [0, 1, 1], "behavior_logprobs": seg0_beh, "trainer_logprobs": seg0_trn,
        "mis_masked": [True, True, False],
    })
    writer.log_token_audit({
        "step": 7, "rollout_id": "multi/0", "segment_index": 1, "num_segments": 2,
        "token_ids": [20, 21, 22], "token_texts": ["p", "+", "nan"],
        "action_mask": [0, 1, 1], "behavior_logprobs": seg1_beh, "trainer_logprobs": seg1_trn,
        "mis_masked": [None, True, False],
    })
    writer.log_token_audit({
        "step": 7, "rollout_id": "no-trainer/0", "segment_index": 0,
        "token_ids": [1, 2], "action_mask": [0, 1], "behavior_logprobs": [None, -0.2],
    })

    store = RunStore(tmp_path)
    records = store.records("run")
    by_id = {row["rollout_id"]: row for row in records.rollouts}

    # Exact reference from obs/metrics.py over the 3 active finite tokens across both segments.
    datum = type("D", (), {"loss_fn_inputs": {"logprobs": [-1.0, -0.5, -5.0], "weights": [1.0, 1.0, 1.0]}})()
    expected = compute_train_infer_mismatch([datum], [[-6.0, -0.7, -1.0]])

    summary = by_id["multi/0"]["audit_summary"]
    assert summary["active_tokens"] == 3
    assert summary["mis_masked"] == 2  # prompt token's mis_masked=True was ignored
    assert summary["max_abs_diff"] == pytest.approx(expected["train_infer_mismatch/max_abs_logp_diff"], rel=1e-9)
    assert summary["k3_kl"] == pytest.approx(expected["train_infer_mismatch/k3_kl"], rel=1e-9)
    assert summary["spike_seg"] == 0 and summary["spike_pos"] == 1
    assert summary["spike_delta"] == pytest.approx(-5.0)
    assert summary["spike_k3"] == pytest.approx(store_module.math.exp(-5.0) - (-5.0) - 1.0, rel=1e-9)
    assert summary["k3_spike_seg"] == 1 and summary["k3_spike_pos"] == 1
    assert summary["max_token_k3"] == pytest.approx(store_module.math.exp(4.0) - 4.0 - 1.0, rel=1e-9)
    assert KEY not in summary["spike_token"] and "***" in summary["spike_token"]
    assert len(summary["spike_token"]) <= SPIKE_TOKEN_LIMIT

    assert by_id["unaudited/0"]["audit_summary"] is None
    assert by_id["no-trainer/0"]["audit_summary"]["active_tokens"] == 0
    assert by_id["no-trainer/0"]["audit_summary"]["max_abs_diff"] is None

    # Truncating/replacing token_audit.jsonl resets audit_meta cleanly.
    (tmp_path / "run" / "token_audit.jsonl").unlink()
    assert store.records("run").rollouts[0]["audit_summary"] is None


def test_query_rollouts_filters_and_sorts_before_truncating_beyond_500_rows(tmp_path):
    """With >500 rollouts across many steps, an extreme spike in an early step is never pushed out by
    newer steps when filtering by ``step`` or sorting by ``max_abs_diff`` / ``k3_kl`` / ``mis_masked``."""
    run = tmp_path / "run"
    run.mkdir()
    rollout_rows, audit_rows = [], []
    for step in range(1, 66):  # 650 rollouts total (> DEFAULT_ROLLOUT_LIMIT = 500)
        for slot in range(10):
            rid = f"s{step:02d}/r{slot}"
            rollout_rows.append({"step": step, "rollout_id": rid, "reward": 1.0 if slot % 2 else 0.0})
            if slot < 2:  # 130 audited rollouts across all 65 steps
                if step == 5 and slot == 1:
                    delta, mis, tok = -13.63628, [False, True, True, True], "."
                elif step == 12 and slot == 0:
                    delta, mis, tok = 5.5, [False, True, False, False], "+"
                elif step == 20 and slot == 0:
                    delta, mis, tok = -1.5, [False, True, True, True, True], " "
                else:
                    delta, mis, tok = -0.02, [False, False, False, False], "a"
                n = len(mis)
                audit_rows.append({
                    "step": step, "rollout_id": rid, "segment_index": 0, "num_segments": 1,
                    "token_ids": list(range(n)), "token_texts": ["p", "x", "y", tok, "z"][:n],
                    "action_mask": [0, *([1] * (n - 1))],
                    "behavior_logprobs": [None, *([-1.0] * (n - 1))],
                    "trainer_logprobs": [None, *([-1.0] * (n - 2)), -1.0 + delta],
                    "mis_masked": [None, *mis[1:]],
                })
    append(run / "rollouts.jsonl", *rollout_rows)
    append(run / "token_audit.jsonl", *audit_rows)

    records = RunStore(tmp_path).records("run")
    assert len(records.rollouts) == 650

    by_abs, total, steps = query_rollouts(records.rollouts, audited=True, sort="max_abs_diff", limit=50)
    assert total == 130 and len(by_abs) == 50 and steps == list(range(1, 66))
    assert by_abs[0]["rollout_id"] == "s05/r1"
    assert by_abs[0]["audit_summary"]["spike_pos"] == 3 and by_abs[0]["audit_summary"]["spike_token"] == "."
    assert by_abs[0]["audit_summary"]["max_abs_diff"] == pytest.approx(13.63628)

    by_k3, _, _ = query_rollouts(records.rollouts, audited=True, sort="k3_kl", limit=10)
    assert by_k3[0]["rollout_id"] == "s12/r0"  # positive delta +5.5 yields largest k3_kl

    by_mis, _, _ = query_rollouts(records.rollouts, audited=True, sort="mis_masked", limit=10)
    assert by_mis[0]["rollout_id"] == "s20/r0" and by_mis[0]["audit_summary"]["mis_masked"] == 4

    by_recent, _, _ = query_rollouts(records.rollouts, audited=True, sort="recent", limit=10)
    assert by_recent[0]["step"] == 65 and by_recent[0]["i"] > by_recent[1]["i"]

    step5_only, step5_total, step5_steps = query_rollouts(
        records.rollouts, step=5, audited=True, sort="max_abs_diff", limit=500,
    )
    assert step5_total == 2 and len(step5_only) == 2 and step5_steps == list(range(1, 66))
    assert step5_only[0]["rollout_id"] == "s05/r1"

    # Deep-link include_i preserves an older row that fell outside the top-N sliced window.
    with_pinned, total_pinned, _ = query_rollouts(
        records.rollouts, audited=True, sort="max_abs_diff", limit=5, include_i=0,
    )
    assert total_pinned == 130 and len(with_pinned) == 6 and with_pinned[-1]["i"] == 0


def test_stale_masked_weight_zero_token_is_excluded_like_compute_train_infer_mismatch(tmp_path):
    """P1-1: When ``weights`` is a list, a stale-masked token (``weight == 0``) with a huge ``|Δ| = 9.0``
    is excluded from ``audit_summary`` and ``audit_segment_stats``, matching ``compute_train_infer_mismatch``."""
    writer = RunWriter(tmp_path / "run")
    writer.log_rollout({"step": 1, "rollout_id": "stale/0", "reward": 1.0, "segments": [{"index": 0}]})
    # 1 prompt token + 1 stale-masked token (weight=0, delta=-9.0) + 2 active supervised tokens (weight=1.0).
    beh = [None, -1.0, -0.5, -0.8]
    trn = [None, -10.0, -0.6, -0.92]
    wts = [None, 0.0, 1.0, 1.0]
    row = {
        "step": 1, "rollout_id": "stale/0", "segment_index": 0, "num_segments": 1,
        "token_ids": [1, 2, 3, 4], "token_texts": ["p", "STALE", "ok1", "ok2"],
        "action_mask": [0, 1, 1, 1], "weights": wts,
        "behavior_logprobs": beh, "trainer_logprobs": trn,
        "mis_masked": [None, True, False, False],
    }
    writer.log_token_audit(row)

    store = RunStore(tmp_path)
    records = store.records("run")
    summary = records.rollouts[0]["audit_summary"]
    seg_stats = audit_segment_stats(store.token_audit("run", 0)[0])

    datum = type("D", (), {"loss_fn_inputs": {"logprobs": [-1.0, -0.5, -0.8], "weights": [0.0, 1.0, 1.0]}})()
    expected = compute_train_infer_mismatch([datum], [[-10.0, -0.6, -0.92]])

    assert summary["active_tokens"] == int(expected["train_infer_mismatch/tokens"]) == 2
    assert summary["max_abs_diff"] == pytest.approx(expected["train_infer_mismatch/max_abs_logp_diff"], rel=1e-6)
    assert summary["k3_kl"] == pytest.approx(expected["train_infer_mismatch/k3_kl"], rel=1e-6)
    assert summary["spike_pos"] == 3 and summary["spike_token"] == "ok2" and summary["mis_masked"] == 0

    assert seg_stats["sampled"] == 3 and seg_stats["trained"] == 2 and seg_stats["active"] == 2
    assert seg_stats["max_abs_diff"] == pytest.approx(expected["train_infer_mismatch/max_abs_logp_diff"], rel=1e-6)
    assert seg_stats["mean_k3"] == pytest.approx(expected["train_infer_mismatch/k3_kl"], rel=1e-6)
    assert seg_stats["top_abs_pos"] == 3 and seg_stats["deltas"][1] is None and seg_stats["k3s"][1] is None
    assert [it["pos"] for it in seg_stats["outliers_abs"]] == [3, 2]


def test_huge_integers_and_float_steps_never_overflow_or_mismatch_filter(tmp_path):
    """P2-2 & P2-7: JSON integers like ``10**400`` never raise ``OverflowError`` in ``_number`` /
    ``_is_active_mask`` / ``audit_segment_stats``, and non-integer float steps are never listed as
    unfilterable integer steps."""
    run = tmp_path / "run"
    run.mkdir()
    huge = 10**400
    append(
        run / "rollouts.jsonl",
        {"step": 1, "rollout_id": "huge/0", "reward": huge},
        {"step": 2.5, "rollout_id": "frac/0", "reward": 1.0},
        {"step": 3.0, "rollout_id": "whole-float/0", "reward": 1.0},
    )
    append(
        run / "token_audit.jsonl",
        {"step": 1, "rollout_id": "huge/0", "segment_index": 0, "token_ids": [1, 2, 3],
         "action_mask": [huge, 1, 1], "weights": [None, huge, 1.0],
         "behavior_logprobs": [None, huge, -0.5], "trainer_logprobs": [None, -1.0, -1.5]},
        {"step": 2.5, "rollout_id": "frac/0", "segment_index": 0, "token_ids": [1, 2],
         "action_mask": [0, 1], "behavior_logprobs": [None, -0.5], "trainer_logprobs": [None, -0.6]},
        {"step": 3.0, "rollout_id": "whole-float/0", "segment_index": 0, "token_ids": [1, 2],
         "action_mask": [0, 1], "behavior_logprobs": [None, -0.5], "trainer_logprobs": [None, -0.7]},
    )
    store = RunStore(tmp_path)
    records = store.records("run")
    by_id = {row["rollout_id"]: row for row in records.rollouts}
    assert by_id["huge/0"]["reward"] is None
    assert by_id["huge/0"]["audit_summary"]["active_tokens"] == 1
    assert by_id["huge/0"]["audit_summary"]["spike_pos"] == 2
    seg_stats = audit_segment_stats(store.token_audit("run", 0)[0])
    assert seg_stats["active"] == 1 and seg_stats["top_abs_pos"] == 2

    rows, total, steps = query_rollouts(records.rollouts, audited=True, sort="max_abs_diff")
    assert total == 3 and steps == [1, 3]  # 2.5 is not emitted as phantom step 2; 3.0 matches integer step 3
    step3_rows, step3_total, _ = query_rollouts(records.rollouts, step=3, audited=True)
    assert step3_total == 1 and step3_rows[0]["rollout_id"] == "whole-float/0"


def test_lazy_list_records_and_snapshot_streams_do_not_open_heavy_streams(tmp_path, monkeypatch):
    """Cold ``list_records`` never opens ``token_audit.jsonl``, ``events.jsonl`` or ``checkpoints.jsonl``,
    counts ``rollouts.jsonl`` via stat-cached binary newlines without JSON parsing, tracks live growth
    even for an already-opened run, keeps ``snapshot`` version stable across pure lazy loading, and
    returns non-blocking results while a run lock is held."""
    for name in ("run-a", "run-b"):
        with RunWriter(tmp_path / name) as writer:
            writer.write_run(mode="sync", model="m")
            writer.log_metrics({"critic/rewards/mean": 0.5, "math/num_graded": 8, "timing_s/train": 1.0}, step=1)
            writer.log_eval({"pass_at_1": 0.5, "num_total": 4}, step=0)
            writer.log_rollout({"step": 1, "rollout_id": f"{name}/0", "reward": 1.0,
                                "segments": [{"index": 0, "turns": [{"response_text": "hello"}]}]})
            writer.log_token_audit({
                "step": 1, "rollout_id": f"{name}/0", "segment_index": 0, "num_segments": 1,
                "token_ids": [1, 2], "token_texts": ["p", "!"], "action_mask": [0, 1], "weights": [None, 1.0],
                "behavior_logprobs": [None, -0.5], "trainer_logprobs": [None, -5.5],
            })
        append(tmp_path / name / "events.jsonl",
               {"name": "s", "cat": "step", "ph": "X", "pid": 1, "tid": 0, "ts": 10, "dur": 5, "args": {"step": 1}})

    opened: list[tuple[str, str]] = []
    real_open = store_module.Path.open

    def spy_open(path, *args, **kwargs):
        if path.parent.parent == tmp_path:
            opened.append((path.parent.name, path.name))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(store_module.Path, "open", spy_open)
    store = RunStore(tmp_path)

    # 1. Cold list_records: counts rollouts.jsonl lines (1), never touches token_audit/events/checkpoints.
    listed = store.list_records()
    assert [r.run_id for r in listed] == ["run-a", "run-b"]
    assert not any(fname in ("token_audit.jsonl", "events.jsonl", "checkpoints.jsonl")
                   for _, fname in opened), opened
    for rec in listed:
        assert rec.files["token_audit"]["bytes"] > 0 and rec.files["token_audit"]["rows"] == 0
        assert rec.files["rollouts"]["rows"] == 1 and rec.updated_at is not None

    # Warm list_records hits stat cache: does not re-open rollouts.jsonl.
    opened.clear()
    listed_warm = store.list_records()
    assert [r.files["rollouts"]["rows"] for r in listed_warm] == [1, 1]
    assert not any(fname == "rollouts.jsonl" for _, fname in opened), opened

    # 2. SNAPSHOT_STREAMS loads rollouts/events for run-a only; token_audit.jsonl is never opened.
    opened.clear()
    snap_a = store.records("run-a", streams=store_module.SNAPSHOT_STREAMS)
    assert len(snap_a.rollouts) == 1 and len(snap_a.events) == 1
    assert snap_a.files["token_audit"]["bytes"] > 0 and snap_a.files["token_audit"]["rows"] == 0
    assert snap_a.rollouts[0]["audit"] == []
    assert not any(fname == "token_audit.jsonl" for _, fname in opened), opened
    assert not any(run_name == "run-b" for run_name, _ in opened), opened

    # 3. Lazy token_audit indexing for run-a does NOT mutate snapshot version or touch run-b.
    opened.clear()
    audit_a = store.token_audit("run-a", 0)
    assert len(audit_a) == 1 and audit_a[0]["token_texts"] == ["p", "!"]
    assert ("run-a", "token_audit.jsonl") in opened
    assert not any(run_name == "run-b" for run_name, _ in opened), opened
    snap_after_lazy = store.records("run-a", streams=store_module.SNAPSHOT_STREAMS)
    assert snap_after_lazy.files["token_audit"]["rows"] == 1
    assert snap_after_lazy.version == snap_a.version  # pure lazy load must not invalidate snapshot cache

    # 4. Live growth after opening updates list_records rollouts, snapshot version, and audit_summary.
    append(tmp_path / "run-a" / "metrics.jsonl", {"step": 2, "critic/rewards/mean": 0.7, "timing_s/train": 1.0})
    append(tmp_path / "run-a" / "rollouts.jsonl", {"step": 2, "rollout_id": "run-a/1", "reward": 0.0})
    append(tmp_path / "run-a" / "token_audit.jsonl", {
        "step": 2, "rollout_id": "run-a/1", "segment_index": 0, "num_segments": 1,
        "token_ids": [1, 2], "token_texts": ["p", "?"], "action_mask": [0, 1], "weights": [None, 1.0],
        "behavior_logprobs": [None, -0.5], "trainer_logprobs": [None, -8.5],
    })
    listed_grown = {r.run_id: r for r in store.list_records()}
    assert listed_grown["run-a"].files["rollouts"]["rows"] == 2
    assert listed_grown["run-a"].metrics[-1]["step"] == 2
    snap_grown = store.records("run-a", streams=store_module.SNAPSHOT_STREAMS)
    assert snap_grown.version != snap_a.version
    assert [row["audit"] for row in snap_grown.rollouts] == [[], []]  # P2-c: consistent non-audit view
    audited_grown = store.records("run-a", streams=("rollouts", "token_audit"))
    assert [row["audit"] for row in audited_grown.rollouts] == [[0], [0]]
    assert audited_grown.rollouts[1]["audit_summary"]["max_abs_diff"] == pytest.approx(8.0)

    # 5. Non-blocking list_records when run-a's lock is held by heavy indexing.
    run_a_obj = store._run("run-a")
    assert run_a_obj.lock.acquire(blocking=False)
    try:
        fast_list = store.list_records()
        assert [r.run_id for r in fast_list] == ["run-a", "run-b"]
        # Also verify cold-lock fallback (no summary_cache yet) still does not block.
        run_a_obj.summary_cache = None
        cold_fast_list = store.list_records()
        assert {r.run_id: r.files["rollouts"]["rows"] for r in cold_fast_list} == {"run-a": 2, "run-b": 1}
    finally:
        run_a_obj.lock.release()

    # 6. Deleting token_audit.jsonl clears cached audit rows on the next snapshot peek without polling it.
    (tmp_path / "run-a" / "token_audit.jsonl").unlink()
    after_unlink = store.records("run-a", streams=store_module.SNAPSHOT_STREAMS)
    assert "token_audit" not in after_unlink.files and after_unlink.rollouts[0]["audit"] == []


def test_store_reads_instant_and_counter_events_and_records_stream_stamps(tmp_path):
    run_dir = tmp_path / "async-ev"
    with RunWriter(run_dir) as writer:
        writer.write_run(mode="async")
        writer.log_metrics({"timing_s/train": 1.0}, step=1)
        writer.log_rollout({"step": 1, "rollout_id": "g1/r000", "group_id": "g1", "reward": 1.0,
                            "latency_s": 2.5, "min_policy_version": 0, "max_policy_version": 0})
    append(run_dir / "events.jsonl",
           {"name": "rollout", "cat": "rollout", "ph": "X", "pid": 2, "tid": 0, "ts": 100, "dur": 500, "args": {}},
           {"name": "group_ready", "cat": "async", "ph": "i", "s": "g", "pid": 0, "tid": 0, "ts": 600,
            "args": {"group_id": "g1"}},
           {"name": "buffer", "cat": "async", "ph": "C", "pid": 0, "tid": 0, "ts": 600,
            "args": {"ready": 1, "running": 0}},
           {"name": "ignored", "cat": "other", "ph": "Z", "ts": 700, "args": {}},
           {"name": "bad_i", "cat": "async", "ph": "i", "ts": "nan", "args": {}})
    store = RunStore(tmp_path)
    records = store.records("async-ev")
    assert [e["ph"] for e in records.events] == ["X", "i", "C"]
    assert records.events[1]["s"] == "g" and records.events[2]["args"] == {"ready": 1, "running": 0}
    assert records.rollouts[0]["latency_s"] == 2.5
    for stream_name in ("metrics", "events", "rollouts"):
        mtime_ns, size = records.stream_stamps[stream_name]
        assert mtime_ns > 0 and size > 0


