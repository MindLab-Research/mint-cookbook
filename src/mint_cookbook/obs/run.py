"""RunWriter: one run's artifacts as plain, append-only text files. Shared by SFT, DPO, RL and agentic runs.

``run.json`` (config, summary, error) is the only file written at start-up. Every other file is a JSONL
stream that exists only once something was logged to it and is only ever appended to: a row, once
written, is never rewritten, so ``tail -f`` and ``jq`` read a live run safely and a run that dies keeps
everything up to its last row. There are no binary side files.

Everything passes through ``scrub`` on its way to disk and to any attached sinks: values under
credential-looking keys are blanked, and keys, tokens, URL userinfo, ``site=`` fields and configured
endpoints are removed from free text.

The writer only writes. It returns nothing a training loop could branch on, and a loop must behave
identically with or without one.
"""

from __future__ import annotations

import atexit
import copy
import hashlib
import inspect
import json
import math
import os
import re
import socket
import sys
import threading
import time
import uuid
import weakref
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

# Key names that hold credentials. Deliberately narrow: `max_tokens` is not a secret.
SECRET_KEY = re.compile(
    r"(api[_-]?key|secret|password|credential|authorization|^token$|(access|auth|bearer)[_-]?token)", re.IGNORECASE)
_SAFE_TOKEN_KEYS = {
    "tokens", "max_tokens", "min_tokens", "fb_max_tokens", "new_tokens", "max_new_tokens",
    "token_reduction", "log_token_audit", "no_log_token_audit", "topk_sample_logprobs",
    "eos_token", "bos_token", "pad_token", "unk_token", "sep_token", "cls_token", "mask_token",
    "stop_token", "stop_tokens", "special_tokens", "add_special_tokens",
    "prompt_tokens", "completion_tokens", "total_tokens", "input_tokens", "output_tokens",
}
_EXPLICIT_SECRET_KEY = re.compile(
    r"(?i)(?:(?:^|[_-])(?:api[_-]?key|apikey|secret|password|passwd|credentials?|auth|authorization)"
    r"|(?:^|[_-])[a-z0-9_-]*[_-]token)$"
)
_KEY_SHAPES = (
    re.compile(r"\b(?:sk|tml|ghp|gho|xox[abp])-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/\-]{12,}=*"),
)
_SITE_SHAPE = re.compile(r"""\bsite=(?:"[^"]*"|'[^']*'|[^\s,;)'"]+)""", re.IGNORECASE)
_ENV_SHAPE = re.compile(r"""\b((?:MIND_RECURSIVE|MINT|WANDB)_[A-Z0-9_]+\s*[=:]\s*)("[^"]*"|'[^']*'|[^\s,;&"']+)""")
_URL_USERINFO_SHAPE = re.compile(r"(https?://)([^/\s:@]+:[^/\s@]+@)")
_ARGV_ENV_ASSIGN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_ARGV_SENSITIVE_ENV_PREFIXES = ("MIND_RECURSIVE_", "MINT_", "WANDB_")

# Redacted from everything written. The client reads only the MIND_RECURSIVE pair; the direct-MinT pair is
# covered as well because a value that happens to be exported must not reach an artifact either.
ENDPOINT_ENV = ("MIND_RECURSIVE_API_KEY", "MIND_RECURSIVE_BASE_URL", "MINT_API_KEY", "MINT_BASE_URL")
RUN_FILE = "run.json"
EVENTS_FILE = "events.jsonl"  # the timeline, written by ``obs.trace.TraceRecorder``
STREAMS = {"metrics": "metrics.jsonl", "eval": "eval.jsonl", "rollouts": "rollouts.jsonl",
           "checkpoints": "checkpoints.jsonl", "token_audit": "token_audit.jsonl"}
ERROR_CHARS = 300
MAX_ARGV_ITEMS = 256
MAX_ARGV_ITEM_CHARS = 2048
_TRUNCATED_MARKER = "<truncated>"
_TERMINAL_STATUSES = frozenset({"finished", "failed", "cancelled"})


def is_secret_key(key: str) -> bool:
    """Whether ``key`` names a credential or auth token while preserving ordinary ML names like ``max_tokens``."""
    normalized = key.lstrip("-").replace("-", "_").lower()
    if normalized in _SAFE_TOKEN_KEYS or normalized.endswith("_tokens"):
        return False
    return bool(SECRET_KEY.search(normalized) or _EXPLICIT_SECRET_KEY.search(normalized))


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


def redact_text(text: str) -> str:
    """Blank bare keys/tokens, ``site=`` fields, sensitive env assignments, URL userinfo, and configured endpoints."""
    for shape in _KEY_SHAPES:
        text = shape.sub("***", text)
    text = _SITE_SHAPE.sub("site=***", text)
    text = _ENV_SHAPE.sub(r"\1***", text)
    text = _URL_USERINFO_SHAPE.sub(r"\1***@", text)
    return redact(text)


def _clip_argv_item(item: str) -> str:
    if len(item) <= MAX_ARGV_ITEM_CHARS:
        return item
    return item[: MAX_ARGV_ITEM_CHARS - len(_TRUNCATED_MARKER)] + _TRUNCATED_MARKER


def redact_argv(argv: Sequence[str]) -> list[str]:
    """Flag-aware redaction of a process command line (bounded to 256 items, 2048 chars each)."""
    raw = [str(token) for token in argv]
    truncated = len(raw) > MAX_ARGV_ITEMS
    work = raw[: MAX_ARGV_ITEMS - 1] if truncated else raw
    out: list[str] = []
    i = 0
    while i < len(work):
        tok = work[i]
        if tok.startswith("-") and "=" in tok:
            opt, val = tok.split("=", 1)
            norm = opt.lstrip("-").replace("-", "_")
            if is_secret_key(norm) and val != "":
                out.append(_clip_argv_item(f"{opt}=***"))
            else:
                out.append(_clip_argv_item(f"{opt}={redact_text(val)}"))
            i += 1
            continue
        if tok.startswith("-"):
            norm = tok.lstrip("-").replace("-", "_")
            out.append(_clip_argv_item(redact_text(tok)))
            if is_secret_key(norm) and i + 1 < len(work) and not work[i + 1].startswith("--"):
                out.append("***")
                i += 2
                continue
            i += 1
            continue
        match = _ARGV_ENV_ASSIGN.match(tok)
        if match is not None:
            lhs, rhs = match.group(1), match.group(2)
            if rhs != "" and (is_secret_key(lhs) or lhs.upper().startswith(_ARGV_SENSITIVE_ENV_PREFIXES)):
                out.append(_clip_argv_item(f"{lhs}=***"))
            else:
                out.append(_clip_argv_item(redact_text(tok)))
            i += 1
            continue
        out.append(_clip_argv_item(redact_text(tok)))
        i += 1
    if truncated:
        out.append(_TRUNCATED_MARKER)
    return out


def scrub(value: Any) -> Any:
    """Drop anything that looks like a credential, and the endpoint itself, before it is written to disk."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, int | float | bool) or value is None:
        return value
    if isinstance(value, Mapping):
        return {str(k): ("***" if is_secret_key(str(k)) and v not in (None, "", [], {}) else scrub(v))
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
    ``artifact`` / ``summary``) mirrors what is written to the MinT console. Optional ``sinks`` receive
    scrubbed copies of each write. Both are best effort and fault-isolated: a failing backend is noted
    once on stderr and never reaches the caller.
    """

    def __init__(
        self,
        output_dir: str | Path,
        *,
        overwrite: bool = False,
        service_client: Any = None,
        sinks: Sequence[Any] = (),
        argv: Sequence[str] | None = None,
    ):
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
        self._sinks: tuple[Any, ...] = tuple(sinks)
        self._sink_warned: set[str] = set()
        self._sinks_finished = False
        self._atexit_registered = False
        self._atexit_cb: Any = None
        self._lock = threading.Lock()
        self._run: dict[str, Any] = {}
        self._host_id = local_host_id()
        if argv is not None:
            self.write_run(argv=argv)
        else:
            self.write_run()

    def _ensure_runtime_state(self) -> None:
        """Populate internal attributes for subclasses that skip ``RunWriter.__init__``."""
        if getattr(self, "_lock", None) is None:
            self._lock = threading.Lock()
        if getattr(self, "_run", None) is None:
            self._run = {}
        if not hasattr(self, "_host_id"):
            self._host_id = None
        if not hasattr(self, "_service_client"):
            self._service_client = None
        if not hasattr(self, "_bridge_warned"):
            self._bridge_warned = False
        if not hasattr(self, "_sinks"):
            self._sinks = ()
        elif not isinstance(self._sinks, tuple):
            self._sinks = tuple(self._sinks)
        if not hasattr(self, "_sink_warned"):
            self._sink_warned = set()
        if not hasattr(self, "_sinks_finished"):
            self._sinks_finished = False
        if not hasattr(self, "_atexit_registered"):
            self._atexit_registered = False
        if not hasattr(self, "_atexit_cb"):
            self._atexit_cb = None

    def _register_atexit(self) -> None:
        self._ensure_runtime_state()
        with self._lock:
            if not self._sinks or self._atexit_registered or self._sinks_finished:
                return
            self._atexit_registered = True
            ref = weakref.ref(self)

            def _on_exit() -> None:
                writer = ref()
                if writer is not None:
                    writer._finish_sinks(status="finished", timeout_s=2.0)

            self._atexit_cb = _on_exit
            atexit.register(_on_exit)

    def _warn_sink(self, sink: Any, action: str, exc: BaseException) -> None:
        self._ensure_runtime_state()
        name = str(getattr(sink, "name", type(sink).__name__))
        with self._lock:
            if name in self._sink_warned:
                return
            self._sink_warned.add(name)
        detail = redact_text(str(exc))[:ERROR_CHARS]
        print(
            f"warning: sink {name!r} failed during {action} and further errors from it are suppressed: "
            f"{type(exc).__name__}: {detail}",
            file=sys.stderr,
        )

    def _dispatch(self, method: str, *args: Any, **kwargs: Any) -> None:
        self._ensure_runtime_state()
        for sink in self._sinks:
            handler = getattr(sink, method, None)
            if handler is None:
                continue
            try:
                handler(*args, **kwargs)
            except Exception as exc:
                self._warn_sink(sink, method, exc)

    def _finish_sinks(self, *, status: str = "finished", error: str | None = None, timeout_s: float = 5.0) -> None:
        self._ensure_runtime_state()
        with self._lock:
            if self._sinks_finished or not self._sinks:
                self._sinks_finished = True
                return
            self._sinks_finished = True
            sinks = tuple(self._sinks)
            cb = self._atexit_cb
            self._atexit_registered = False
            self._atexit_cb = None
        if cb is not None:
            atexit.unregister(cb)
        deadline = time.monotonic() + max(0.0, timeout_s)
        clean_error = redact_text(str(error))[:ERROR_CHARS] if error is not None else None
        for sink in sinks:
            flush = getattr(sink, "flush", None)
            if flush is not None:
                try:
                    flush(timeout_s=max(0.05, deadline - time.monotonic()))
                except Exception as exc:
                    self._warn_sink(sink, "flush", exc)
            finish = getattr(sink, "finish", None)
            if finish is not None:
                try:
                    if _accepts_kwarg(finish, "timeout_s"):
                        finish(status=status, error=clean_error, timeout_s=max(0.05, deadline - time.monotonic()))
                    else:
                        finish(status=status, error=clean_error)
                except Exception as exc:
                    self._warn_sink(sink, "finish", exc)

    def __enter__(self) -> RunWriter:
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, traceback: Any) -> None:
        ended = {"ended_at": _utc_now()}
        status = "failed" if exc is not None else "finished"
        error = f"{type(exc).__name__}: {redact_text(str(exc))[:ERROR_CHARS]}" if exc is not None else None
        try:
            if error is not None:
                self.write_run(status=status, error=error, **ended)
            else:
                self.write_run(status=status, **ended)
        finally:
            self._finish_sinks(status=status, error=error)

    # ----- run.json -----

    def write_run(self, **fields: Any) -> None:
        """Merge ``fields`` into ``run.json``. The file is replaced atomically, never edited in place."""
        self._ensure_runtime_state()
        prepared = dict(fields)
        if (
            "argv" in prepared
            and isinstance(prepared["argv"], Sequence)
            and not isinstance(prepared["argv"], str | bytes)
        ):
            prepared["argv"] = redact_argv(prepared["argv"])
        clean_fields = scrub(prepared)
        with self._lock:
            if clean_fields.get("status") == "running":
                self._sinks_finished = False
            self._run.update(clean_fields)
            self._run.setdefault("started_at", _utc_now())
            self._run.setdefault("pid", os.getpid())
            if self._host_id is not None:
                self._run.setdefault("host_id", self._host_id)
            scratch = self.output_dir / f"{RUN_FILE}.tmp"
            scratch.write_text(json.dumps(self._run, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
            os.replace(scratch, self.output_dir / RUN_FILE)
            snapshot = copy.deepcopy(self._run)
        if self._sinks:
            self._register_atexit()
            self._dispatch("on_run", snapshot)
            status = clean_fields.get("status")
            if isinstance(status, str) and status in _TERMINAL_STATUSES:
                error = clean_fields.get("error")
                self._finish_sinks(status=status, error=None if error is None else str(error))

    def write_summary(self, **scalars: Any) -> None:
        """Final numbers of the run: merged into ``run.json`` under ``summary`` and sent to ``sc.summary``."""
        self._ensure_runtime_state()
        clean = scrub(scalars)
        with self._lock:
            merged = {**self._run.get("summary", {}), **clean}
        self.write_run(summary=merged)
        self._report("summary", clean)
        self._dispatch("on_summary", copy.deepcopy(clean))

    # ----- streams -----

    def _append(self, stream: str, row: Mapping[str, Any]) -> dict[str, Any]:
        self._ensure_runtime_state()
        clean = scrub(dict(row))
        line = json.dumps(clean, sort_keys=True, default=str) + "\n"
        with self._lock, (self.output_dir / STREAMS[stream]).open("a", encoding="utf-8") as handle:
            handle.write(line)
        return clean

    def log_metrics(self, row: Mapping[str, Any], *, step: int, stage: str = "training") -> None:
        """One training step. The finite numbers of ``row`` also go to ``sc.metric`` at ``step``."""
        clean = self._append("metrics", {"step": step, **row})
        self._report("metric", _numbers(row), step=step, stage=stage)
        self._dispatch("on_metrics", copy.deepcopy(clean), step=step, stage=stage)

    def log_eval(self, row: Mapping[str, Any], *, step: int, stage: str = "evaling") -> None:
        """One evaluation, taken after training step ``step`` (0: before any). Its numbers go to
        ``sc.metric`` under ``eval/<name>``, so they never collide with a training metric."""
        clean = self._append("eval", {"step": step, **row})
        self._report("metric", {f"eval/{key}": value for key, value in _numbers(row).items()}, step=step, stage=stage)
        self._dispatch("on_eval", copy.deepcopy(clean), step=step, stage=stage)

    def log_rollout(self, row: Mapping[str, Any]) -> None:
        clean = self._append("rollouts", row)
        self._dispatch("on_rollout", copy.deepcopy(clean))

    def log_token_audit(self, row: Mapping[str, Any]) -> None:
        """One TITO segment, token by token (see ``obs.records.token_audit_row``). Never sent to the console."""
        clean = self._append("token_audit", row)
        self._dispatch("on_token_audit", copy.deepcopy(clean))

    def log_checkpoint(self, row: Mapping[str, Any], *, artifact_type: str | None = None) -> None:
        """One checkpoint: saved (``path`` set) or failed (``error`` set).

        Saves made through ``mind_recursive`` register themselves as console artifacts, so nothing is
        reported for them here. Pass ``artifact_type`` only for a ``path`` produced outside the SDK (a
        custom backend): it is then sent to ``sc.artifact``.
        """
        clean = self._append("checkpoints", row)
        if artifact_type and clean.get("path"):
            self._report("artifact", str(clean["path"]), type=artifact_type, name=clean.get("name"))
        self._dispatch("on_checkpoint", copy.deepcopy(clean), artifact_type=artifact_type)

    def log(self, message: str, *, level: str = "info", step: int | None = None) -> None:
        """A human-readable line: ``sc.log`` when a service client is attached (it echoes to the terminal
        itself), stderr otherwise."""
        self._ensure_runtime_state()
        text = redact_text(str(message))
        if self._service_client is None:
            print(text, file=sys.stderr, flush=True)
        else:
            self._report("log", text, level=level, step=step)
        self._dispatch("on_log", text, level=level, step=step)

    # ----- the MinT console bridge -----

    def _report(self, kind: str, *args: Any, **kwargs: Any) -> None:
        self._ensure_runtime_state()
        if self._service_client is None or (kind in ("metric", "summary") and not args[0]):
            return
        try:
            getattr(self._service_client, kind)(*args, **kwargs)
        except Exception as exc:  # reporting never breaks, or changes, a run
            if not self._bridge_warned:
                self._bridge_warned = True
                print(f"warning: reporting to the MinT console failed and is skipped from here on where it "
                      f"fails: {type(exc).__name__}: {redact_text(str(exc))[:ERROR_CHARS]}", file=sys.stderr)


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        param.kind is inspect.Parameter.VAR_KEYWORD
        or (
            param.name == name
            and param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
        for param in params
    )


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _numbers(row: Mapping[str, Any]) -> dict[str, float | int]:
    """The finite, non-boolean numbers of a row: the console locks a metric's type on first sight."""
    return {str(key): value for key, value in row.items()
            if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)}
