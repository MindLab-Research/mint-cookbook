"""RunWriter: one run's artifacts as plain, append-only text files. Shared by SFT, DPO, RL and agentic runs.

``run.json`` (config, summary, error) is the only file written at start-up. Every other file is a JSONL
stream that exists only once something was logged to it and is only ever appended to: a row, once
written, is never rewritten, so ``tail -f`` and ``jq`` read a live run safely and a run that dies keeps
everything up to its last row. There are no binary side files.

Everything passes through ``scrub`` on its way to disk: values under credential-looking keys are
blanked, and the configured endpoint and key are removed from free text.

The writer only writes. It returns nothing a training loop could branch on, and a loop must behave
identically with or without one.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import socket
import sys
import threading
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

# Key names that hold credentials. Deliberately narrow: `max_tokens` is not a secret.
SECRET_KEY = re.compile(
    r"(api[_-]?key|secret|password|credential|authorization|^token$|(access|auth|bearer)[_-]?token)", re.IGNORECASE)
# Redacted from everything written. The client reads only the MIND_RECURSIVE pair; the direct-MinT pair is
# covered as well because a value that happens to be exported must not reach an artifact either.
ENDPOINT_ENV = ("MIND_RECURSIVE_API_KEY", "MIND_RECURSIVE_BASE_URL", "MINT_API_KEY", "MINT_BASE_URL")
RUN_FILE = "run.json"
EVENTS_FILE = "events.jsonl"  # the timeline, written by ``obs.trace.TraceRecorder``
STREAMS = {"metrics": "metrics.jsonl", "eval": "eval.jsonl", "rollouts": "rollouts.jsonl",
           "checkpoints": "checkpoints.jsonl", "token_audit": "token_audit.jsonl"}
ERROR_CHARS = 300


def redact(text: str) -> str:
    """Blank the configured endpoint (URL, host name) and key wherever free text, such as an error
    message, repeats them."""
    for name in ENDPOINT_ENV:
        value = os.environ.get(name, "")
        if not value:
            continue
        host = urlsplit(value).hostname if "://" in value else None
        for secret in (value, value.rstrip("/"), host):
            if secret and secret in text:
                text = text.replace(secret, "***")
    return text


def scrub(value: Any) -> Any:
    """Drop anything that looks like a credential, and the endpoint itself, before it is written to disk."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, int | float | bool) or value is None:
        return value
    if isinstance(value, Mapping):
        return {str(k): ("***" if SECRET_KEY.search(str(k)) and v not in (None, "", [], {}) else scrub(v))
                for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [scrub(v) for v in value]
    return value


def _stable_node() -> int | None:
    """Hardware MAC from ``uuid.getnode()``, or ``None`` if it fell back to a random multicast node."""
    try:
        node = uuid.getnode()
    except (OSError, ValueError):
        return None
    # RFC 4122 sets the multicast bit (1 << 40) on random fallback nodes, which differ across processes.
    return None if (node & (1 << 40)) else node


def local_host_id() -> str | None:
    """A hashed host fingerprint (16 hex chars) scoped to this POSIX host and PID namespace, or ``None``
    on non-POSIX platforms or when no usable machine identifier can be read safely."""
    if os.name != "posix":
        return None
    parts: list[str] = []
    try:
        hostname = socket.gethostname().strip()
    except (OSError, UnicodeError):
        hostname = ""
    if hostname:
        parts.append(f"host={hostname}")
    if sys.platform.startswith("linux"):
        try:
            machine_id = Path("/etc/machine-id").read_text(encoding="utf-8", errors="surrogatepass").strip()
        except (OSError, UnicodeError):
            machine_id = ""
        if machine_id:
            parts.append(f"machine={machine_id}")
        try:
            pid_ns = os.stat("/proc/self/ns/pid").st_ino
        except OSError:
            pid_ns = None
        if pid_ns is not None:
            parts.append(f"pidns={pid_ns}")
    else:
        node = _stable_node()
        if node is not None:
            parts.append(f"node={node:012x}")
    if not parts:
        return None
    try:
        payload = "\0".join(["mint-cookbook-host", *parts]).encode("utf-8", "surrogatepass")
    except UnicodeError:
        return None
    return hashlib.sha256(payload).hexdigest()[:16]


def metric_line(name: str, value: float | int) -> str:
    """The repo-wide stdout contract for benchmark numbers: ``METRIC name=value``."""
    return f"METRIC {name}={value:.4f}" if isinstance(value, float) else f"METRIC {name}={value}"


class OutputExistsError(FileExistsError):
    """The selected directory already contains run artifacts."""


class RunWriter:
    """Writes one run's artifacts under ``output_dir``.

    - ``run.json``: ``write_run`` (config and anything else known up front) and ``write_summary``.
    - ``metrics.jsonl``: ``log_metrics``, one row per training step. An evaluation never amends a
      metrics row: it gets its own row in ``eval.jsonl`` (``log_eval``), joined by ``step``.
    - ``rollouts.jsonl``: ``log_rollout``, one row per rollout a recipe chooses to record.
    - ``checkpoints.jsonl``: ``log_checkpoint``, one row per saved (or failed) checkpoint.
    - ``token_audit.jsonl``: ``log_token_audit``, one row per TITO segment a recipe chooses to audit token
      by token (``obs.records.token_audit_row``). Optional, and large: it is never part of a rollout row.

    Used as a context manager, the writer also records how the run ended: ``status`` (``"finished"`` or
    ``"failed"``) and ``ended_at`` in ``run.json``.

    A directory that already holds run artifacts is refused unless ``overwrite=True``, which removes the
    files named above (and ``events.jsonl``) and nothing else.

    ``service_client`` (a ``mind_recursive.ServiceClient``, or anything with its ``metric`` / ``log`` /
    ``artifact`` / ``summary``) mirrors what is written to the MinT console. That is best effort: a
    report that fails is noted once on stderr and never reaches the caller.
    """

    def __init__(self, output_dir: str | Path, *, overwrite: bool = False, service_client: Any = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        owned = [self.output_dir / name for name in (*STREAMS.values(), EVENTS_FILE)]
        run_file = self.output_dir / RUN_FILE
        if overwrite:
            for path in (*owned, run_file):
                path.unlink(missing_ok=True)
        try:
            if any(path.exists() for path in owned):
                raise FileExistsError
            run_file.touch(exist_ok=False)  # claims the directory, also against another process
        except FileExistsError:
            raise OutputExistsError(f"run artifacts already exist in {self.output_dir}; pick another directory "
                                    "or pass overwrite=True") from None
        self._service_client = service_client
        self._bridge_warned = False
        self._lock = threading.Lock()
        self._run: dict[str, Any] = {}
        self._host_id = local_host_id()
        self.write_run()

    def __enter__(self) -> RunWriter:
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, traceback: Any) -> None:
        ended = {"ended_at": _utc_now()}
        if exc is not None:
            self.write_run(status="failed", error=f"{type(exc).__name__}: {str(exc)[:ERROR_CHARS]}", **ended)
        else:
            self.write_run(status="finished", **ended)

    # ----- run.json -----

    def write_run(self, **fields: Any) -> None:
        """Merge ``fields`` into ``run.json``. The file is replaced atomically, never edited in place."""
        with self._lock:
            self._run.update(scrub(fields))
            self._run.setdefault("started_at", _utc_now())
            self._run.setdefault("pid", os.getpid())
            if self._host_id is not None:
                self._run.setdefault("host_id", self._host_id)
            scratch = self.output_dir / f"{RUN_FILE}.tmp"
            scratch.write_text(json.dumps(self._run, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
            os.replace(scratch, self.output_dir / RUN_FILE)

    def write_summary(self, **scalars: Any) -> None:
        """Final numbers of the run: merged into ``run.json`` under ``summary`` and sent to ``sc.summary``."""
        self.write_run(summary={**self._run.get("summary", {}), **scalars})
        self._report("summary", scrub(scalars))

    # ----- streams -----

    def _append(self, stream: str, row: Mapping[str, Any]) -> None:
        line = json.dumps(scrub(dict(row)), sort_keys=True, default=str) + "\n"
        with self._lock, (self.output_dir / STREAMS[stream]).open("a", encoding="utf-8") as handle:
            handle.write(line)

    def log_metrics(self, row: Mapping[str, Any], *, step: int, stage: str = "training") -> None:
        """One training step. The finite numbers of ``row`` also go to ``sc.metric`` at ``step``."""
        self._append("metrics", {"step": step, **row})
        self._report("metric", _numbers(row), step=step, stage=stage)

    def log_eval(self, row: Mapping[str, Any], *, step: int, stage: str = "evaling") -> None:
        """One evaluation, taken after training step ``step`` (0: before any). Its numbers go to
        ``sc.metric`` under ``eval/<name>``, so they never collide with a training metric."""
        self._append("eval", {"step": step, **row})
        self._report("metric", {f"eval/{key}": value for key, value in _numbers(row).items()}, step=step, stage=stage)

    def log_rollout(self, row: Mapping[str, Any]) -> None:
        self._append("rollouts", row)

    def log_token_audit(self, row: Mapping[str, Any]) -> None:
        """One TITO segment, token by token (see ``obs.records.token_audit_row``). Never sent to the console."""
        self._append("token_audit", row)

    def log_checkpoint(self, row: Mapping[str, Any], *, artifact_type: str | None = None) -> None:
        """One checkpoint: saved (``path`` set) or failed (``error`` set).

        Saves made through ``mind_recursive`` register themselves as console artifacts, so nothing is
        reported for them here. Pass ``artifact_type`` only for a ``path`` produced outside the SDK (a
        custom backend): it is then sent to ``sc.artifact``.
        """
        self._append("checkpoints", row)
        if artifact_type and row.get("path"):
            self._report("artifact", str(row["path"]), type=artifact_type, name=row.get("name"))

    def log(self, message: str, *, level: str = "info", step: int | None = None) -> None:
        """A human-readable line: ``sc.log`` when a service client is attached (it echoes to the terminal
        itself), stderr otherwise."""
        text = redact(str(message))
        if self._service_client is None:
            print(text, file=sys.stderr, flush=True)
        else:
            self._report("log", text, level=level, step=step)

    # ----- the MinT console bridge -----

    def _report(self, kind: str, *args: Any, **kwargs: Any) -> None:
        if self._service_client is None or (kind in ("metric", "summary") and not args[0]):
            return
        try:
            getattr(self._service_client, kind)(*args, **kwargs)
        except Exception as exc:  # reporting never breaks, or changes, a run
            if not self._bridge_warned:
                self._bridge_warned = True
                print(f"warning: reporting to the MinT console failed and is skipped from here on where it "
                      f"fails: {type(exc).__name__}: {redact(str(exc))[:ERROR_CHARS]}", file=sys.stderr)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _numbers(row: Mapping[str, Any]) -> dict[str, float | int]:
    """The finite, non-boolean numbers of a row: the console locks a metric's type on first sight."""
    return {str(key): value for key, value in row.items()
            if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)}
