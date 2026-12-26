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
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ...rl.algo.offpolicy import LOG_RATIO_CLAMP
from ..run import EVENTS_FILE, RUN_FILE, SECRET_KEY, STREAMS, redact

MAX_DEPTH = 3  # how far below the root a run directory may sit
MAX_RUN_ID_CHARS = 512
MAX_RUN_FILE_BYTES = 8 * 1024 * 1024  # run.json is a config and a summary, not a stream
HEAD_BYTES = 64  # compared on every poll: a file rewritten in place no longer starts the same way
READ_CHUNK_BYTES = 4 * 1024 * 1024  # a plain stream is read this much at a time, cut at the last newline
FILES = {**STREAMS, "events": EVENTS_FILE}
ALL_STREAMS = frozenset(FILES)
SUMMARY_STREAMS = frozenset({"metrics", "eval"})
SNAPSHOT_STREAMS = frozenset({"metrics", "eval", "checkpoints", "events", "rollouts"})
_ROLLOUT_INDEX_KEYS = frozenset({
    "outcome", "reward", "tags", "scores", "task_id", "prompt_id", "rollout_id", "group_id",
    "step", "advantage", "prompt_tokens", "response_tokens", "num_turns", "truncated",
    "thinking_closed", "min_policy_version", "max_policy_version", "latency_s",
})
STATUSES = ("verdict", "no_verdict", "infra_failure")
CELL = {"positive": "+", "zero": "0", "no_verdict": "?", "infra_failure": "x"}
TAG_LIMIT, TEXT_LIMIT = 16, 200  # how much of a rollout's tags and outcome detail the index keeps
SPIKE_TOKEN_LIMIT = 32  # max characters kept from the worst token's text in the light index
TOP_OUTLIERS = 15
DRIFT_MID, DRIFT_HIGH = 1.0, 3.0
ROLLOUT_SORTS = ("recent", "max_abs_diff", "k3_kl", "mis_masked")
DEFAULT_ROLLOUT_LIMIT = 500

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
        self.ino = 0
        self.size = 0
        self.mtime = 0.0
        self.mtime_ns = 0
        self.compressed = False
        self._identity: tuple[Any, ...] | None = None
        self._stat_stamp: tuple[Any, ...] | None = None
        self._polled_stamp: tuple[Any, ...] | None = None
        self._line_stamp: tuple[Any, ...] | None = None
        self._line_head = b""
        self._line_count = 0
        self._head = b""
        self._blob = b""  # the decompressed content of a .gz file

    def _source(self) -> Path | None:
        for path in (self.plain, self.packed):
            if path.is_file() and _inside(path, self.root):
                return path
        return None

    def _reset(self) -> None:
        self.offset = self.skipped = 0
        self._polled_stamp = None
        self._head = self._blob = b""

    def is_current(self) -> bool:
        """Whether this tail has already parsed every byte of the file's latest observed stat."""
        if self._polled_stamp is None or self._polled_stamp != self._stat_stamp:
            return False
        return self.offset == (len(self._blob) if self.compressed else self.size)

    def peek(self) -> bool:
        """Update file stat metadata without opening the file.

        Returns ``True`` when a previously polled file has disappeared so the caller can drop cached rows.
        """
        path = self._source()
        try:
            stat = path.stat() if path else None
        except OSError:
            stat = None
        if path is None or stat is None:
            gone = self._identity is not None
            self._identity = self._stat_stamp = self._line_stamp = None
            self.ino = self.size = self.mtime_ns = self._line_count = 0
            self.mtime, self.compressed, self._line_head = 0.0, False, b""
            if gone:
                self._reset()
            return gone
        packed = path == self.packed
        self.ino, self.size, self.mtime, self.mtime_ns, self.compressed = (
            stat.st_ino, stat.st_size, stat.st_mtime, stat.st_mtime_ns, packed,
        )
        self._stat_stamp = (stat.st_dev, stat.st_ino, packed, stat.st_size, stat.st_mtime_ns)
        return False

    def count_lines(self) -> int:
        """Count complete newline-delimited rows without parsing JSON, cached by ``(dev, ino, size, mtime_ns)``."""
        if self._stat_stamp is not None and self._stat_stamp == self._line_stamp:
            return self._line_count
        path = self._source()
        try:
            stat = path.stat() if path else None
        except OSError:
            stat = None
        if path is None or stat is None:
            self._line_stamp, self._line_head, self._line_count = None, b"", 0
            return 0
        packed = path == self.packed
        stamp = (stat.st_dev, stat.st_ino, packed, stat.st_size, stat.st_mtime_ns)
        self.ino, self.size, self.mtime, self.mtime_ns, self.compressed = (
            stat.st_ino, stat.st_size, stat.st_mtime, stat.st_mtime_ns, packed,
        )
        self._stat_stamp = stamp
        if stamp == self._line_stamp:
            return self._line_count
        if packed:
            try:
                blob = self._blob if self._identity == stamp else _gunzip_prefix(path.read_bytes())
            except OSError:
                return self._line_count
            self._line_count = blob.count(b"\n")
            self._line_stamp, self._line_head = stamp, b""
            return self._line_count
        count = 0
        can_resume = (
            self._line_stamp is not None
            and self._line_stamp[:3] == stamp[:3]
            and stat.st_size >= self._line_stamp[3]
        )
        try:
            with path.open("rb") as handle:
                if can_resume:
                    head = handle.read(HEAD_BYTES)
                    if head.startswith(self._line_head):
                        count = self._line_count
                        handle.seek(self._line_stamp[3])
                    else:
                        handle.seek(0)
                else:
                    head = b""
                while block := handle.read(READ_CHUNK_BYTES):
                    if not head:
                        head = block[:HEAD_BYTES]
                    count += block.count(b"\n")
        except OSError:
            return self._line_count
        self._line_count = count
        self._line_stamp = stamp
        self._line_head = head
        return count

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
            self._identity = self._stat_stamp = self._line_stamp = None
            self.ino = self.size = self.mtime_ns = self._line_count = 0
            self.mtime, self.compressed, self._line_head = 0.0, False, b""
            self._reset()
            return reset, iter(())
        packed = path == self.packed
        identity = (stat.st_dev, stat.st_ino, packed)
        stamp = (*identity, stat.st_size, stat.st_mtime_ns)
        unchanged = (
            stamp == self._polled_stamp
            and self.offset == (len(self._blob) if packed else stat.st_size)
        )
        self.ino, self.size, self.mtime, self.mtime_ns, self.compressed = (
            stat.st_ino, stat.st_size, stat.st_mtime, stat.st_mtime_ns, packed,
        )
        self._stat_stamp = self._polled_stamp = stamp
        if unchanged:
            return False, iter(())
        try:
            if packed:
                return self._poll_packed(path, stamp)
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
        if size <= self.offset:
            return reset, iter(())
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
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:
        return None


def _int_step(value: Any) -> int | None:
    num = _number(value)
    if num is None:
        return None
    if isinstance(num, int):
        return num
    return int(num) if num.is_integer() else None


def _event(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """A Complete (``X``), Instant (``i``), or Counter (``C``) event with finite numbers, or ``None``."""
    ph = row.get("ph")
    args = row.get("args")
    clean_args = args if isinstance(args, dict) else {}
    if ph == "X":
        numbers = [_number(row.get(key)) for key in ("ts", "dur", "pid", "tid")]
        if any(value is None for value in numbers):
            return None
        ts, dur, pid, tid = (int(value) for value in numbers)  # type: ignore[arg-type]
        return {"name": str(row.get("name", "")), "cat": str(row.get("cat", "")), "ph": "X", "pid": pid, "tid": tid,
                "ts": ts, "dur": max(dur, 0), "args": clean_args}
    if ph == "i":
        ts_val = _number(row.get("ts"))
        pid_val = _number(row.get("pid", 0))
        tid_val = _number(row.get("tid", 0))
        if ts_val is None or pid_val is None or tid_val is None:
            return None
        return {"name": str(row.get("name", "")), "cat": str(row.get("cat", "")), "ph": "i",
                "s": str(row.get("s", "g")), "pid": int(pid_val), "tid": int(tid_val),
                "ts": int(ts_val), "args": clean_args}
    if ph == "C":
        ts_val = _number(row.get("ts"))
        pid_val = _number(row.get("pid", 0))
        tid_val = _number(row.get("tid", 0))
        if ts_val is None or pid_val is None or tid_val is None:
            return None
        return {"name": str(row.get("name", "")), "cat": str(row.get("cat", "")), "ph": "C",
                "pid": int(pid_val), "tid": int(tid_val), "ts": int(ts_val), "args": clean_args}
    return None


def audit_key(row: Mapping[str, Any]) -> tuple[float | int | None, str | None]:
    """What joins a ``token_audit.jsonl`` row to its rollout: the step and the rollout id, the id redacted
    exactly as the rollout index shows it (an id that holds something key-shaped still matches)."""
    rollout_id = sanitize(row.get("rollout_id"))
    return _number(row.get("step")), None if rollout_id is None else str(rollout_id)


def _is_active_mask(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    num = _number(value)
    return bool(num) if num is not None else False


def _is_truthy_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    num = _number(value)
    return bool(num) if num is not None else False


def _is_supervised_token(pos: int, mask: list[Any] | None, weights: list[Any] | None) -> bool:
    """Whether token ``pos`` enters the mismatch reduction.

    Matches ``obs.metrics.OffPolicyMetrics.add_sequence`` / ``compute_train_infer_mismatch``:
    when ``weights`` is a list, only tokens with finite ``weight > 0`` count (excluding prompt
    tokens and stale-masked turns); when ``weights`` is absent/``None``, falls back to
    ``action_mask != 0``.
    """
    if mask is not None and (pos >= len(mask) or not _is_active_mask(mask[pos])):
        return False
    if weights is not None:
        if pos >= len(weights):
            return False
        weight = _number(weights[pos])
        return weight is not None and weight > 0
    return mask is not None


def _token_mismatch(q: float, p: float) -> tuple[float, float, float] | None:
    """``(delta, rho, k3)`` with ``delta = p - q`` matching ``obs.metrics.OffPolicyMetrics``."""
    delta = p - q
    if not math.isfinite(delta):
        return None
    clamped = max(-LOG_RATIO_CLAMP, min(LOG_RATIO_CLAMP, delta))
    rho = math.exp(clamped)
    k3 = rho - delta - 1.0
    if not math.isfinite(k3):
        return None
    return delta, rho, k3


def _segment_audit_summary(row: Mapping[str, Any], segment: int) -> dict[str, Any]:
    """Lightweight per-segment mismatch summary computed while tailing ``token_audit.jsonl``.

    Matches ``obs.metrics.compute_train_infer_mismatch``: when ``weights`` is a list, only tokens
    with finite ``weight > 0`` (and ``action_mask != 0`` when present) and finite
    ``behavior_logprobs`` / ``trainer_logprobs`` contribute; when ``weights`` is ``None``/absent,
    falls back to ``action_mask != 0``. ``delta = trainer_lp - behavior_lp`` and
    ``k3_kl = exp(clip(delta, -20, 20)) - delta - 1``.
    """
    mask = row.get("action_mask") if isinstance(row.get("action_mask"), list) else None
    weights = row.get("weights") if isinstance(row.get("weights"), list) else None
    behavior = row.get("behavior_logprobs")
    trainer = row.get("trainer_logprobs")
    if not (isinstance(behavior, list) and isinstance(trainer, list) and (weights is not None or mask is not None)):
        return {"segment": segment, "active_tokens": 0, "mis_masked": 0, "k3_sum": 0.0}
    mis = row.get("mis_masked") if isinstance(row.get("mis_masked"), list) else None
    texts = row.get("token_texts") if isinstance(row.get("token_texts"), list) else None
    lengths = [len(behavior), len(trainer)]
    if mask is not None:
        lengths.append(len(mask))
    if weights is not None:
        lengths.append(len(weights))
    count = min(lengths)
    active = mis_masked = 0
    k3_sum = 0.0
    max_abs_diff = -1.0
    spike_pos: int | None = None
    spike_delta = spike_k3 = 0.0
    max_token_k3 = -1.0
    k3_spike_pos: int | None = None
    for pos in range(count):
        if not _is_supervised_token(pos, mask, weights):
            continue
        q = _number(behavior[pos])
        p = _number(trainer[pos])
        if q is None or p is None:
            continue
        calc = _token_mismatch(float(q), float(p))
        if calc is None:
            continue
        delta, _rho, k3 = calc
        abs_diff = abs(delta)
        active += 1
        k3_sum += k3
        if mis is not None and pos < len(mis) and _is_truthy_flag(mis[pos]):
            mis_masked += 1
        if abs_diff > max_abs_diff:
            max_abs_diff = abs_diff
            spike_pos = pos
            spike_delta = delta
            spike_k3 = k3
        if k3 > max_token_k3:
            max_token_k3 = k3
            k3_spike_pos = pos
    if not active or spike_pos is None:
        return {"segment": segment, "active_tokens": 0, "mis_masked": 0, "k3_sum": 0.0}
    raw_tok = texts[spike_pos] if texts is not None and spike_pos < len(texts) else None
    spike_token = None if raw_tok is None else redact_text(str(raw_tok))[:SPIKE_TOKEN_LIMIT]
    return {
        "segment": segment,
        "active_tokens": active,
        "mis_masked": mis_masked,
        "k3_sum": k3_sum,
        "max_abs_diff": max_abs_diff,
        "spike_pos": spike_pos,
        "spike_token": spike_token,
        "spike_delta": spike_delta,
        "spike_k3": spike_k3,
        "max_token_k3": max_token_k3,
        "k3_spike_pos": k3_spike_pos,
    }


def audit_segment_stats(row: Mapping[str, Any]) -> dict[str, Any]:
    """Per-segment mismatch stats and Top-15 outliers computed in Python for ``/api/audit``.

    Uses the exact same ``weight > 0`` (falling back to ``action_mask != 0``) and
    ``k3 = exp(clip(trainer - behavior, +-20)) - delta - 1`` rules as ``_segment_audit_summary``
    and ``obs.metrics.compute_train_infer_mismatch``, so the browser only draws.
    """
    ids = row.get("token_ids") if isinstance(row.get("token_ids"), list) else []
    n = len(ids)
    mask = row.get("action_mask") if isinstance(row.get("action_mask"), list) else None
    weights = row.get("weights") if isinstance(row.get("weights"), list) else None
    behavior = row.get("behavior_logprobs") if isinstance(row.get("behavior_logprobs"), list) else None
    trainer = row.get("trainer_logprobs") if isinstance(row.get("trainer_logprobs"), list) else None
    ratios = row.get("ratios") if isinstance(row.get("ratios"), list) else None
    mis_list = row.get("mis_masked") if isinstance(row.get("mis_masked"), list) else None

    deltas: list[float | None] = [None] * n
    k3s: list[float | None] = [None] * n
    computed_ratios: list[float | None] | None = [None] * n if ratios is None else None
    active_items: list[dict[str, Any]] = []
    mis_positions: list[int] = []
    sampled = trained = masked = count_abs1 = count_abs3 = 0
    k3_sum = 0.0
    max_abs_diff = 0.0

    for pos in range(n):
        action = (_is_active_mask(mask[pos]) if mask is not None and pos < len(mask)
                  else behavior is not None and pos < len(behavior) and behavior[pos] is not None)
        if not action:
            continue
        sampled += 1
        weight = _number(weights[pos]) if weights is not None and pos < len(weights) else None
        if weight is not None and weight > 0:
            trained += 1
        supervised = _is_supervised_token(pos, mask, weights)
        mis = supervised and mis_list is not None and pos < len(mis_list) and _is_truthy_flag(mis_list[pos])
        if mis:
            masked += 1
            mis_positions.append(pos)
        if not supervised or behavior is None or trainer is None or pos >= len(behavior) or pos >= len(trainer):
            continue
        q = _number(behavior[pos])
        p = _number(trainer[pos])
        if q is None or p is None:
            continue
        calc = _token_mismatch(float(q), float(p))
        if calc is None:
            continue
        delta, rho, k3 = calc
        abs_diff = abs(delta)
        logged_ratio = _number(ratios[pos]) if ratios is not None and pos < len(ratios) else None
        ratio = float(logged_ratio) if logged_ratio is not None else rho
        deltas[pos] = round(delta, 6)
        k3s[pos] = float(f"{k3:.6g}")
        if computed_ratios is not None:
            computed_ratios[pos] = float(f"{rho:.6g}")
        k3_sum += k3
        if abs_diff > max_abs_diff:
            max_abs_diff = abs_diff
        if abs_diff >= DRIFT_MID:
            count_abs1 += 1
        if abs_diff >= DRIFT_HIGH:
            count_abs3 += 1
        active_items.append({
            "pos": pos, "q": float(q), "p": float(p), "delta": round(delta, 6),
            "abs_diff": round(abs_diff, 6), "k3": float(f"{k3:.6g}"), "ratio": float(f"{ratio:.6g}"), "mis": mis,
        })

    outliers_abs = sorted(active_items, key=lambda it: (-it["abs_diff"], -it["k3"], it["pos"]))[:TOP_OUTLIERS]
    outliers_k3 = sorted(active_items, key=lambda it: (-it["k3"], -it["abs_diff"], it["pos"]))[:TOP_OUTLIERS]
    mean_k3 = (k3_sum / len(active_items)) if active_items and math.isfinite(k3_sum / len(active_items)) else None
    result: dict[str, Any] = {
        "n": n, "sampled": sampled, "trained": trained, "active": len(active_items), "masked": masked,
        "max_abs_diff": round(max_abs_diff, 6) if active_items else 0.0,
        "mean_k3": mean_k3,
        "count_abs1": count_abs1, "count_abs3": count_abs3,
        "top_abs_pos": outliers_abs[0]["pos"] if outliers_abs else None,
        "top_k3_pos": outliers_k3[0]["pos"] if outliers_k3 else None,
        "mis_positions": mis_positions,
        "outliers_abs": outliers_abs, "outliers_k3": outliers_k3,
        "deltas": deltas, "k3s": k3s,
    }
    if computed_ratios is not None:
        result["ratios"] = computed_ratios
    return result


def _merge_audit_summaries(segments: Mapping[int, Mapping[str, Any]]) -> dict[str, Any] | None:
    """Roll up per-segment mismatch summaries into one trajectory-level ``audit_summary``."""
    if not segments:
        return None
    ordered = [segments[seg] for seg in sorted(segments)]
    active = sum(int(item["active_tokens"]) for item in ordered)
    mis_masked = sum(int(item["mis_masked"]) for item in ordered)
    if not active:
        return {
            "max_abs_diff": None, "k3_kl": None, "mis_masked": mis_masked, "active_tokens": 0,
            "spike_seg": None, "spike_pos": None, "spike_token": None, "spike_delta": None,
            "spike_k3": None, "max_token_k3": None, "k3_spike_seg": None, "k3_spike_pos": None,
        }
    k3_sum = sum(float(item["k3_sum"]) for item in ordered)
    k3_mean = k3_sum / active
    scored = [item for item in ordered if item["active_tokens"] > 0]
    worst_abs = max(scored, key=lambda item: (item["max_abs_diff"], -item["segment"]))
    worst_k3 = max(scored, key=lambda item: (item["max_token_k3"], -item["segment"]))
    return {
        "max_abs_diff": float(worst_abs["max_abs_diff"]),
        "k3_kl": float(k3_mean) if math.isfinite(k3_mean) else None,
        "mis_masked": mis_masked,
        "active_tokens": active,
        "spike_seg": int(worst_abs["segment"]),
        "spike_pos": int(worst_abs["spike_pos"]),
        "spike_token": worst_abs["spike_token"],
        "spike_delta": float(worst_abs["spike_delta"]),
        "spike_k3": float(worst_abs["spike_k3"]),
        "max_token_k3": float(worst_k3["max_token_k3"]),
        "k3_spike_seg": int(worst_k3["segment"]),
        "k3_spike_pos": int(worst_k3["k3_spike_pos"]),
    }


def query_rollouts(
    rollouts: list[dict[str, Any]],
    *,
    step: int | None = None,
    audited: bool = False,
    sort: str = "recent",
    limit: int | None = DEFAULT_ROLLOUT_LIMIT,
    include_i: int | None = None,
) -> tuple[list[dict[str, Any]], int, list[int]]:
    """Filter by ``audited`` and ``step``, sort across the full set, then slice ``limit``.

    Returns ``(rows, total_matching, available_steps)``, where ``available_steps`` lists every integer
    step present after the ``audited`` filter (before ``step`` filtering and ``limit`` truncation).
    When ``include_i`` names an existing rollout that matches ``audited`` but fell outside the sliced
    window, that row is appended so deep links are never silently lost past ``limit``.
    """
    if sort not in ROLLOUT_SORTS:
        raise ValueError(f"sort must be one of {ROLLOUT_SORTS}, got {sort!r}")
    if limit is not None and limit < 0:
        raise ValueError("limit must be nonnegative")
    audited_pool = [row for row in rollouts if row.get("audit")] if audited else list(rollouts)
    steps = sorted({s for row in audited_pool if (s := _int_step(row.get("step"))) is not None})
    pool = ([row for row in audited_pool if _int_step(row.get("step")) == step]
            if step is not None else list(audited_pool))

    def sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
        idx = int(row.get("i", 0))
        if sort == "recent":
            return (1, idx)
        summary = row.get("audit_summary")
        if not isinstance(summary, Mapping):
            return (0, 0.0, 0.0, idx)
        primary = summary.get(sort)
        if primary is None:
            return (0, 0.0, 0.0, idx)
        tie = summary.get("k3_kl") if sort == "max_abs_diff" else summary.get("max_abs_diff")
        return (1, float(primary), float(tie) if tie is not None else -1.0, idx)

    pool.sort(key=sort_key, reverse=True)
    total = len(pool)
    sliced = pool if limit is None else pool[:limit]
    if include_i is not None and not any(row.get("i") == include_i for row in sliced):
        pinned = next((row for row in audited_pool if row.get("i") == include_i), None)
        if pinned is not None:
            sliced = [*sliced, pinned]
    return sliced, total, steps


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
        "latency_s": _number(row.get("latency_s")),
        "audit_summary": None,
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
    stream_stamps: dict[str, tuple[int, int]] = field(default_factory=dict)  # stream -> (mtime_ns, size)


@dataclass
class _Run:
    directory: Path
    root: Path
    lock: threading.Lock = field(default_factory=threading.Lock)
    tails: dict[str, Tail] = field(default_factory=dict)
    rows: dict[str, list] = field(default_factory=dict)
    rollout_at: list[tuple[int, int]] = field(default_factory=list)
    audit_at: dict[tuple[Any, Any], dict[int, tuple[int, int]]] = field(default_factory=dict)  # by `audit_key`
    audit_meta: dict[tuple[Any, Any], dict[int, dict[str, Any]]] = field(default_factory=dict)
    run: dict[str, Any] = field(default_factory=dict)
    run_stamp: tuple[Any, ...] | None = None
    summary_cache: RunRecords | None = None

    def __post_init__(self) -> None:
        self.tails = {name: Tail(self.directory, filename, self.root) for name, filename in FILES.items()}
        self.rows = {name: [] for name in FILES if name != "token_audit"}

    def _clear_stream(self, name: str) -> None:
        if name == "token_audit":
            self.audit_at.clear()
            self.audit_meta.clear()
            return
        self.rows[name].clear()
        if name == "rollouts":
            self.rollout_at.clear()

    def refresh(self, streams: Collection[str] | None = None) -> None:
        wanted = FILES.keys() if streams is None else streams
        for name, tail in self.tails.items():
            if name not in wanted:
                if tail.peek():
                    self._clear_stream(name)
                continue
            reset, new = tail.poll()
            if name == "token_audit":
                if reset:
                    self._clear_stream(name)
                for offset, length, row in new:
                    segment = int(_number(row.get("segment_index")) or 0)
                    key = audit_key(row)
                    self.audit_at.setdefault(key, {})[segment] = (offset, length)
                    self.audit_meta.setdefault(key, {})[segment] = _segment_audit_summary(row, segment)
                continue
            if reset:
                self._clear_stream(name)
            for offset, length, row in new:
                if name == "rollouts":
                    meta = sanitize({key: row[key] for key in _ROLLOUT_INDEX_KEYS if key in row})
                    if isinstance(row.get("segments"), list):
                        meta["segments"] = row["segments"]
                    self.rows[name].append(rollout_index_row(len(self.rollout_at), meta))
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

    def records(
        self,
        run_id: str,
        *,
        include_rollouts: bool = True,
        include_audit: bool = True,
        count_rollouts: bool = False,
    ) -> RunRecords:
        rollout_tail = self.tails["rollouts"]
        rollout_rows = (rollout_tail.count_lines()
                        if count_rollouts and not rollout_tail.is_current()
                        else len(self.rows["rollouts"]))
        files = {
            name: {
                "rows": (len(self.audit_at) if name == "token_audit"
                         else rollout_rows if name == "rollouts"
                         else len(self.rows[name])),
                "bytes": tail.size, "skipped": tail.skipped, "compressed": tail.compressed,
            }
            for name, tail in self.tails.items() if tail.size or tail.offset
        }
        stamps = [tail.mtime for tail in self.tails.values() if tail.mtime]
        if self.run_stamp is not None:
            stamps.append(self.run_stamp[2] / 1e9)
        state = [self.run_stamp,
                 [(name, tail.ino, tail.size, tail.mtime_ns, tail.compressed) for name, tail in self.tails.items()]]
        rollouts: list[dict[str, Any]] = []
        if include_rollouts:
            if not include_audit or not self.audit_at:
                rollouts = [{**row, "audit": [], "audit_summary": None} for row in self.rows["rollouts"]]
            else:
                for row in self.rows["rollouts"]:
                    key = (row["step"], row["rollout_id"])
                    rollouts.append({
                        **row,
                        "audit": sorted(self.audit_at.get(key, {})),
                        "audit_summary": _merge_audit_summaries(self.audit_meta.get(key, {})),
                    })
        return RunRecords(
            run_id=run_id, run=dict(self.run), metrics=list(self.rows["metrics"]), evals=list(self.rows["eval"]),
            checkpoints=list(self.rows["checkpoints"]), events=list(self.rows["events"]), rollouts=rollouts,
            files=files, updated_at=max(stamps, default=None),
            version=hashlib.sha256(repr(state).encode()).hexdigest()[:16],
            stream_stamps={name: (tail.mtime_ns, tail.size) for name, tail in self.tails.items()})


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
        self._heavy_active = 0
        self._list_cache: list[RunRecords] | None = None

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

    def _run(self, run_id: str, *, known: Collection[str] | None = None) -> _Run:
        check_run_id(run_id)
        if run_id not in (self.run_ids() if known is None else known):
            raise UnknownRunError(run_id)
        with self._lock:
            if run_id not in self._runs:
                single = _is_run(self.root, self.root)
                self._runs[run_id] = _Run(self.root if single else self.root.joinpath(*run_id.split("/")), self.root)
            return self._runs[run_id]

    def records(self, run_id: str, *, streams: Collection[str] | None = None) -> RunRecords:
        """Poll ``streams`` (all streams by default) for one run and return what has been read so far.

        Streams not in ``streams`` are only ``stat()``-ed for ``size`` and ``mtime`` without reading
        their contents, so heavy streams such as ``token_audit.jsonl`` can be indexed lazily on demand.
        """
        run = self._run(run_id)
        heavy = streams is None or "token_audit" in streams or "rollouts" in streams
        if heavy:
            with self._lock:
                self._heavy_active += 1
        try:
            with run.lock:
                run.refresh(streams=streams)
                include_rollouts = streams is None or "rollouts" in streams
                include_audit = streams is None or "token_audit" in streams
                rec = run.records(run_id, include_rollouts=include_rollouts, include_audit=include_audit)
                if streams is None or SUMMARY_STREAMS <= set(streams):
                    run.summary_cache = run.records(run_id, include_rollouts=False, include_audit=False)
                return rec
        finally:
            if heavy:
                with self._lock:
                    self._heavy_active -= 1

    def list_records(self) -> list[RunRecords]:
        """Lightweight metadata records for every discovered run: reads ``run.json``, ``metrics.jsonl`` and
        ``eval.jsonl``, uses a stat-cached binary newline count for ``rollouts.jsonl``, and never blocks
        on a run whose lock is currently held by heavy stream indexing."""
        cached_list = self._list_cache
        if self._heavy_active > 0 and cached_list is not None:
            return list(cached_list)
        ids = self.run_ids()
        known = set(ids)
        out: list[RunRecords] = []
        for run_id in ids:
            run = self._run(run_id, known=known)
            if run.lock.acquire(blocking=False):
                try:
                    run.refresh(streams=SUMMARY_STREAMS)
                    rec = run.records(run_id, include_rollouts=False, include_audit=False, count_rollouts=True)
                    run.summary_cache = rec
                finally:
                    run.lock.release()
                out.append(rec)
            else:
                cached = run.summary_cache
                if cached is not None:
                    out.append(cached)
                else:
                    probe = _Run(run.directory, run.root)
                    probe.refresh(streams=SUMMARY_STREAMS)
                    out.append(probe.records(run_id, include_rollouts=False, include_audit=False, count_rollouts=True))
        self._list_cache = list(out)
        return out

    def rollout(self, run_id: str, index: int) -> dict[str, Any] | None:
        """The full ``rollouts.jsonl`` row number ``index`` (0-based, file order), redacted."""
        run = self._run(run_id)
        with run.lock:
            run.refresh(streams=("rollouts",))
            if not 0 <= index < len(run.rollout_at):
                return None
            row = run.tails["rollouts"].read(*run.rollout_at[index])
            return None if row is None else {"i": index, **sanitize(row)}

    def token_audit(self, run_id: str, index: int) -> list[dict[str, Any]]:
        """The ``token_audit.jsonl`` rows of rollout number ``index``, by segment. Empty when none was written."""
        run = self._run(run_id)
        with self._lock:
            self._heavy_active += 1
        try:
            with run.lock:
                run.refresh(streams=("rollouts", "token_audit"))
                if not 0 <= index < len(run.rollout_at):
                    return []
                places = run.audit_at.get(audit_key(run.rows["rollouts"][index]), {})
                rows = [run.tails["token_audit"].read(*places[segment]) for segment in sorted(places)]
                return [sanitize(row) for row in rows if row is not None]
        finally:
            with self._lock:
                self._heavy_active -= 1
