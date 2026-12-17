"""The viewer's read-only store: finds runs under a root directory and tails their append-only files.

Everything here opens files for reading and nothing else: the store never creates, renames, truncates or
writes anything under the root, so it can watch a run that is still training.

- **Discovery.** The root is one run (it holds ``run.json`` or a stream file) or a tree of runs, found up
  to ``MAX_DEPTH`` directories down. A run's id is its path relative to the root, with ``/``.
- **Path safety.** A run id is checked component by component (no ``..``, no absolute path, no NUL, no
  backslash) and must then be one of the discovered runs: the discovery is the allow-list. A directory
  or file that resolves outside the root (a symlink) is ignored. Only the fixed artifact names are opened.
- **Tailing.** Each stream is read from the byte offset the previous poll stopped at, and only up to its
  last newline: a row the writer is half-way through is left for the next poll, never parsed. A file
  that shrank, was replaced, or changed at its head is read again from the start. A plain file is read
  ``READ_CHUNK_BYTES`` at a time and handed on row by row, so opening a very large stream never holds
  the whole file in memory. ``<stream>.jsonl.gz`` is read when the plain file is absent (a finished run
  compressed to save space); a compressed file is decompressed whole.
- **Redaction.** Everything handed out passes through ``sanitize``: the writer's own ``scrub`` again, plus
  key-looking strings (``sk-...``, bearer tokens, ``MIND_RECURSIVE_*=`` / ``MINT_*=`` assignments), and
  non-finite numbers become ``None`` so the payload is strict JSON.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import zlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..run import EVENTS_FILE, RUN_FILE, SECRET_KEY, STREAMS, redact

MAX_DEPTH = 3  # how far below the root a run directory may sit
MAX_RUN_ID_CHARS = 512
MAX_RUN_FILE_BYTES = 8 * 1024 * 1024  # run.json is a config and a summary, not a stream
HEAD_BYTES = 64  # compared on every poll: a file rewritten in place no longer starts the same way
READ_CHUNK_BYTES = 4 * 1024 * 1024  # a plain stream is read this much at a time, cut at the last newline
FILES = {**STREAMS, "events": EVENTS_FILE}
STATUSES = ("verdict", "no_verdict", "infra_failure")
CELL = {"positive": "+", "zero": "0", "no_verdict": "?", "infra_failure": "x"}
TAG_LIMIT, TEXT_LIMIT = 16, 200  # how much of a rollout's tags and outcome detail the index keeps

_KEY_SHAPES = (
    re.compile(r"\b(?:sk|tml|ghp|gho|xox[abp])-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/\-]{12,}=*"),
)
_ENV_SHAPE = re.compile(r"""\b((?:MIND_RECURSIVE|MINT)_[A-Z0-9_]+\s*[=:]\s*)("[^"]*"|'[^']*'|[^\s,;&"']+)""")


class UnsafePathError(ValueError):
    """A run id that is not a plain relative path below the root."""


class UnknownRunError(LookupError):
    """A well-formed run id that names no run under the root."""


# ===== Redaction =====


def redact_text(text: str) -> str:
    """``text`` without anything shaped like a key, a bearer token or an endpoint variable's value."""
    for shape in _KEY_SHAPES:
        text = shape.sub("***", text)
    return redact(_ENV_SHAPE.sub(r"\1***", text))


def sanitize(value: Any) -> Any:
    """A JSON-safe, redacted copy of ``value``: what the viewer is allowed to show."""
    if isinstance(value, str):
        return redact_text(value)
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): ("***" if SECRET_KEY.search(str(key)) and item not in (None, "", [], {}) else sanitize(item))
                for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [sanitize(item) for item in value]
    return redact_text(str(value))


# ===== Path safety =====


def check_run_id(run_id: Any) -> tuple[str, ...]:
    """The components of a run id, or ``UnsafePathError``."""
    if not isinstance(run_id, str) or not run_id or len(run_id) > MAX_RUN_ID_CHARS:
        raise UnsafePathError("a run id is a non-empty relative path")
    if "\x00" in run_id or "\\" in run_id or run_id.startswith("/") or (len(run_id) > 1 and run_id[1] == ":"):
        raise UnsafePathError("a run id is a relative path with forward slashes")
    parts = tuple(run_id.split("/"))
    if any(part in ("", ".", "..") for part in parts):
        raise UnsafePathError("a run id has no empty, `.` or `..` component")
    return parts


def _inside(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root)
    except OSError:
        return False


# ===== Tailing one file =====


def _gunzip_prefix(raw: bytes) -> bytes:
    """Everything that decompresses, member by member; a member cut short keeps what it gave."""
    parts = []
    while raw:
        member = zlib.decompressobj(wbits=31)
        try:
            parts.append(member.decompress(raw))
        except zlib.error:
            break
        if not member.eof:
            break
        raw = member.unused_data
    return b"".join(parts)


Row = tuple[int, int, dict[str, Any]]  # where a row starts in its file, its length in bytes, the row


class Tail:
    """Reads the complete rows appended to one JSONL file since the previous ``poll``."""

    def __init__(self, directory: Path, name: str, root: Path):
        self.plain, self.packed, self.root = directory / name, directory / f"{name}.gz", root
        self.offset = 0  # bytes consumed; always just after a newline
        self.skipped = 0  # complete lines that were not a JSON object
        self.size = 0
        self.mtime = 0.0
        self.compressed = False
        self._identity: tuple[Any, ...] | None = None
        self._head = b""
        self._blob = b""  # the decompressed content of a .gz file

    def _source(self) -> Path | None:
        for path in (self.plain, self.packed):
            if path.is_file() and _inside(path, self.root):
                return path
        return None

    def _reset(self) -> None:
        self.offset = self.skipped = 0
        self._head = self._blob = b""

    def poll(self) -> tuple[bool, Iterator[Row]]:
        """``(reset, rows)``: ``reset`` says everything read before is void (the file was replaced or
        truncated); ``rows`` yields the new ``(offset, length, row)``, in file order.

        ``rows`` reads as it is consumed, and ``offset`` moves past each row as it is handed out: a caller
        that stops early gets the rest from the next poll."""
        path = self._source()
        try:
            stat = path.stat() if path else None
        except OSError:
            stat = None
        if path is None or stat is None:
            reset = self._identity is not None
            self._identity, self.size, self.mtime, self.compressed = None, 0, 0.0, False
            self._reset()
            return reset, iter(())
        packed = path == self.packed
        identity = (stat.st_dev, stat.st_ino, packed)
        self.size, self.mtime, self.compressed = stat.st_size, stat.st_mtime, packed
        try:
            if packed:
                return self._poll_packed(path, (*identity, stat.st_size, stat.st_mtime_ns))
            return self._poll_plain(path, identity, stat.st_size)
        except OSError:
            return False, iter(())

    def _poll_plain(self, path: Path, identity: tuple[Any, ...], size: int) -> tuple[bool, Iterator[Row]]:
        reset = False
        with path.open("rb") as handle:
            head = handle.read(HEAD_BYTES)
        replaced = self._identity not in (None, identity) or size < self.offset
        if replaced or (self.offset and not head.startswith(self._head)):
            reset = True
            self._reset()
        self._identity = identity
        if not self.offset:
            self._head = head  # bytes already in an append-only file never change
        return reset, self._stream(path, identity, size)

    def _stream(self, path: Path, identity: tuple[Any, ...], size: int) -> Iterator[Row]:
        """The complete rows between ``offset`` and ``size``, read ``READ_CHUNK_BYTES`` at a time.

        Each block is cut at its last newline and what follows is carried into the next one, so a row
        that crosses a block boundary is parsed once, whole. At most one block and one row longer than a
        block are in memory at a time."""
        try:
            with path.open("rb") as handle:
                stat = os.fstat(handle.fileno())
                if (stat.st_dev, stat.st_ino) != identity[:2]:
                    return  # replaced since the poll looked at it: the next poll starts over
                handle.seek(self.offset)
                remaining, carried = size - self.offset, []
                while remaining > 0:
                    block = handle.read(min(READ_CHUNK_BYTES, remaining))
                    if not block:
                        return
                    remaining -= len(block)
                    cut = block.rfind(b"\n") + 1
                    if not cut:
                        carried.append(block)  # still inside one long row
                        continue
                    data = b"".join((*carried, block[:cut]))
                    carried = [block[cut:]]
                    yield from self._rows(data, 0)
        except OSError:
            return

    def _poll_packed(self, path: Path, identity: tuple[Any, ...]) -> tuple[bool, Iterator[Row]]:
        reset = False
        if identity != self._identity:
            reset = self._identity is not None
            self._reset()
            self._identity = identity
            self._blob = _gunzip_prefix(path.read_bytes())
        return reset, self._rows(self._blob, self.offset)

    def _rows(self, data: bytes, start: int) -> Iterator[Row]:
        """The complete rows of ``data`` from ``start``, which sits at ``offset`` in the file. What follows
        the last newline is a row still being written, and is left alone."""
        end = data.rfind(b"\n") + 1
        while start < end:
            stop = data.index(b"\n", start) + 1
            line, at = data[start:stop], self.offset
            start = stop
            self.offset += len(line)  # before the row is handed out: a caller that stops here has it
            row = _parse(line)
            if row is None:
                self.skipped += bool(line.strip())
            else:
                yield at, len(line), row

    def read(self, offset: int, length: int) -> dict[str, Any] | None:
        """The row at ``offset``, read again from the file (the store keeps only an index of large rows)."""
        if self.compressed:
            return _parse(self._blob[offset:offset + length])
        path = self._source()
        if path is None or path != self.plain:
            return None
        try:
            with path.open("rb") as handle:
                handle.seek(offset)
                return _parse(handle.read(length))
        except OSError:
            return None


def _parse(line: bytes) -> dict[str, Any] | None:
    try:
        row = json.loads(line)
    except ValueError:  # includes a line that is not UTF-8
        return None
    return row if isinstance(row, dict) else None


# ===== One run =====


def _number(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return value


def _event(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """A Complete Event with the numbers a timeline needs, or ``None``."""
    numbers = [_number(row.get(key)) for key in ("ts", "dur", "pid", "tid")]
    if row.get("ph") != "X" or any(value is None for value in numbers):
        return None
    ts, dur, pid, tid = (int(value) for value in numbers)  # type: ignore[arg-type]
    args = row.get("args")
    return {"name": str(row.get("name", "")), "cat": str(row.get("cat", "")), "ph": "X", "pid": pid, "tid": tid,
            "ts": ts, "dur": max(dur, 0), "args": args if isinstance(args, dict) else {}}


def audit_key(row: Mapping[str, Any]) -> tuple[float | int | None, str | None]:
    """What joins a ``token_audit.jsonl`` row to its rollout: the step and the rollout id, the id redacted
    exactly as the rollout index shows it (an id that holds something key-shaped still matches)."""
    rollout_id = sanitize(row.get("rollout_id"))
    return _number(row.get("step")), None if rollout_id is None else str(rollout_id)


def rollout_index_row(index: int, row: Mapping[str, Any]) -> dict[str, Any]:
    """The light row the viewer lists and filters by; the full row stays in the file.

    A row without an ``outcome`` is read by its ``reward``: a finite number is a verdict, anything else
    is ``no_verdict``. A failure is never shown as a reward of 0.
    """
    outcome = row.get("outcome")
    status = outcome.get("status") if isinstance(outcome, dict) else outcome
    reward = _number(row.get("reward"))
    if status not in STATUSES:
        status = "verdict" if reward is not None else "no_verdict"
    if status != "verdict":
        reward, cell = None, CELL[status]
    else:
        cell = CELL["positive"] if reward is not None and reward > 0 else CELL["zero"]
    segments = row.get("segments") if isinstance(row.get("segments"), list) else []
    tags = row.get("tags") if isinstance(row.get("tags"), dict) else {}
    scores = row.get("scores") if isinstance(row.get("scores"), dict) else {}
    task = row.get("task_id", row.get("prompt_id"))
    detail = outcome.get("detail") if isinstance(outcome, dict) else None
    return {
        "i": index, "step": _number(row.get("step")), "task_id": None if task is None else str(task),
        "rollout_id": None if row.get("rollout_id") is None else str(row["rollout_id"]),
        "group_id": str(row.get("group_id") if row.get("group_id") is not None else task),
        "status": status, "reward": reward, "cell": cell, "advantage": _number(row.get("advantage")),
        "scores": {str(key): value for key, value in scores.items() if _number(value) is not None},
        "tags": {str(key): value for key, value in list(tags.items())[:TAG_LIMIT]
                 if isinstance(value, str | int | float | bool) or value is None},
        "detail": str(detail)[:TEXT_LIMIT] if detail else "",
        "prompt_tokens": _number(row.get("prompt_tokens")), "response_tokens": _number(row.get("response_tokens")),
        "num_turns": _number(row.get("num_turns")), "num_segments": len(segments),
        "truncated": bool(row.get("truncated")), "thinking_closed": row.get("thinking_closed"),
        "min_policy_version": _number(row.get("min_policy_version")),
        "max_policy_version": _number(row.get("max_policy_version")),
    }


@dataclass
class RunRecords:
    """One run as read so far: small streams whole, large ones as an index. A copy: safe to keep."""

    run_id: str
    run: dict[str, Any]  # run.json
    metrics: list[dict[str, Any]]
    evals: list[dict[str, Any]]
    checkpoints: list[dict[str, Any]]
    events: list[dict[str, Any]]
    rollouts: list[dict[str, Any]]  # ``rollout_index_row``, in file order; ``audit`` lists audited segments
    files: dict[str, dict[str, Any]]  # per file: rows, bytes, skipped, compressed
    updated_at: float | None  # the newest modification time among the run's files
    version: str  # changes whenever anything above may have changed


@dataclass
class _Run:
    directory: Path
    root: Path
    lock: threading.Lock = field(default_factory=threading.Lock)
    tails: dict[str, Tail] = field(default_factory=dict)
    rows: dict[str, list] = field(default_factory=dict)
    rollout_at: list[tuple[int, int]] = field(default_factory=list)
    audit_at: dict[tuple[Any, Any], dict[int, tuple[int, int]]] = field(default_factory=dict)  # by `audit_key`
    run: dict[str, Any] = field(default_factory=dict)
    run_stamp: tuple[Any, ...] | None = None

    def __post_init__(self) -> None:
        self.tails = {name: Tail(self.directory, filename, self.root) for name, filename in FILES.items()}
        self.rows = {name: [] for name in FILES if name != "token_audit"}

    def refresh(self) -> None:
        for name, tail in self.tails.items():
            reset, new = tail.poll()
            if name == "token_audit":
                if reset:
                    self.audit_at.clear()
                for offset, length, row in new:
                    segment = _number(row.get("segment_index"))
                    self.audit_at.setdefault(audit_key(row), {})[int(segment or 0)] = (offset, length)
                continue
            if reset:
                self.rows[name].clear()
                if name == "rollouts":
                    self.rollout_at.clear()
            for offset, length, row in new:
                if name == "rollouts":
                    self.rows[name].append(rollout_index_row(len(self.rollout_at), sanitize(row)))
                    self.rollout_at.append((offset, length))
                elif name == "events":
                    event = _event(row)
                    if event is not None:
                        self.rows[name].append(sanitize(event))
                else:
                    self.rows[name].append(sanitize(row))
        self._read_run_file()

    def _read_run_file(self) -> None:
        path = self.directory / RUN_FILE
        try:
            stat = path.stat() if path.is_file() and _inside(path, self.root) else None
        except OSError:
            stat = None
        stamp = None if stat is None else (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if stamp == self.run_stamp:
            return
        self.run_stamp, self.run = stamp, {}
        if stat is None or stat.st_size > MAX_RUN_FILE_BYTES:
            return
        try:
            loaded = _parse(path.read_bytes())
        except OSError:
            loaded = None
        self.run = sanitize(loaded) if loaded else {}

    def records(self, run_id: str) -> RunRecords:
        files = {name: {"rows": len(self.audit_at) if name == "token_audit" else len(self.rows[name]),
                        "bytes": tail.size, "skipped": tail.skipped, "compressed": tail.compressed}
                 for name, tail in self.tails.items() if tail.size or tail.offset}
        stamps = [tail.mtime for tail in self.tails.values() if tail.mtime]
        if self.run_stamp is not None:
            stamps.append(self.run_stamp[2] / 1e9)
        state = [self.run_stamp,
                 [(name, tail.offset, tail.size, tail.skipped, tail.compressed) for name, tail in self.tails.items()]]
        rollouts = [{**row, "audit": sorted(self.audit_at.get(audit_key(row), {}))}
                    for row in self.rows["rollouts"]]
        return RunRecords(
            run_id=run_id, run=dict(self.run), metrics=list(self.rows["metrics"]), evals=list(self.rows["eval"]),
            checkpoints=list(self.rows["checkpoints"]), events=list(self.rows["events"]), rollouts=rollouts,
            files=files, updated_at=max(stamps, default=None),
            version=hashlib.sha256(repr(state).encode()).hexdigest()[:16])


# ===== The store =====


def _is_run(directory: Path, root: Path) -> bool:
    names = (RUN_FILE, *FILES.values(), *(f"{name}.gz" for name in FILES.values()))
    return any((directory / name).is_file() and _inside(directory / name, root) for name in names)


class RunStore:
    """Read-only access to the runs under ``root``. Thread-safe: one lock per run."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(f"not a directory: {root}")
        self._lock = threading.Lock()
        self._runs: dict[str, _Run] = {}

    def run_ids(self) -> list[str]:
        """Every run under the root, sorted. The root itself, when it is a run, is the only one."""
        if _is_run(self.root, self.root):
            return [self.root.name or "run"]
        found: list[str] = []

        def walk(directory: Path, depth: int) -> None:
            try:
                entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
            except OSError:
                return
            for entry in entries:
                path = Path(entry.path)
                if entry.name.startswith(".") or not path.is_dir() or not _inside(path, self.root):
                    continue
                if _is_run(path, self.root):
                    found.append(path.relative_to(self.root).as_posix())
                elif depth < MAX_DEPTH:
                    walk(path, depth + 1)

        walk(self.root, 1)
        return sorted(found)

    def _run(self, run_id: str) -> _Run:
        check_run_id(run_id)
        if run_id not in self.run_ids():
            raise UnknownRunError(run_id)
        with self._lock:
            if run_id not in self._runs:
                single = _is_run(self.root, self.root)
                self._runs[run_id] = _Run(self.root if single else self.root.joinpath(*run_id.split("/")), self.root)
            return self._runs[run_id]

    def records(self, run_id: str) -> RunRecords:
        """Poll the run's files and return what has been read so far."""
        run = self._run(run_id)
        with run.lock:
            run.refresh()
            return run.records(run_id)

    def rollout(self, run_id: str, index: int) -> dict[str, Any] | None:
        """The full ``rollouts.jsonl`` row number ``index`` (0-based, file order), redacted."""
        run = self._run(run_id)
        with run.lock:
            run.refresh()
            if not 0 <= index < len(run.rollout_at):
                return None
            row = run.tails["rollouts"].read(*run.rollout_at[index])
            return None if row is None else {"i": index, **sanitize(row)}

    def token_audit(self, run_id: str, index: int) -> list[dict[str, Any]]:
        """The ``token_audit.jsonl`` rows of rollout number ``index``, by segment. Empty when none was written."""
        run = self._run(run_id)
        with run.lock:
            run.refresh()
            if not 0 <= index < len(run.rollout_at):
                return []
            places = run.audit_at.get(audit_key(run.rows["rollouts"][index]), {})
            rows = [run.tails["token_audit"].read(*places[segment]) for segment in sorted(places)]
            return [sanitize(row) for row in rows if row is not None]
