"""Thin MinT client layer over the native ``mind_recursive`` SDK. The only file that imports it.

There is no vendor abstraction here: ``mind_recursive`` is the client, and callers hold its
``ServiceClient`` / ``LoraTrainer`` / ``Sampler`` objects directly. This module only smooths over what
bites in practice, each rule measured on MinT or read from the SDK source (0.3.0):

- The SDK's async calls wait without a deadline, so every call here takes one (``call_async``).
- ``sample_tokens_async`` defaults to native token streaming (``sample_stream_async`` on ``/generate``),
  with ``contextlib.aclosing`` for server-side cancellation, strict event/top-k validation, bounded
  retries for transient disconnects (the SDK does zero transport retries on ``/generate``), and
  ``stream=False`` to fall back to ``sample_async``.
- ``LoraTrainer.forward_backward_async`` submits the chunks of a batch concurrently, and MinT's megatron
  worker merges concurrent calls into one primitive with no token budget. ``forward_backward_async``
  here cuts the batch itself and awaits one bounded call at a time.
- ``loss_fn_inputs`` dtypes are inferred from the key or, for keys the SDK does not know
  (``sampler_topk_*``), from the array: every tensor is built explicitly instead (``to_sdk_datum``).
- A sampler published from fresh weights is not ready at once (``publish_sampler_weights``).
- The platform Model Catalog resolves canonical names (including ``:512K`` suffixes) server-side for
  both trainers and samplers (``sampler_model_name`` preserves the canonical name).

``mind_recursive`` is imported lazily, inside the functions that build its types, so importing this
package stays cheap and the offline fake (``runtime.fake``) needs no session.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import numbers
import os
import sys
import time
from array import array
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from ._packed import PackedRows
from .protocols import PublishResult

T = TypeVar("T")

# Measured on MinT (DeepSeek ``:512K``): the optim_step after a publish took 183-198 s, a cold sampler up
# to 283 s to load new weights. The defaults leave room for both.
DEFAULT_TRAIN_TIMEOUT_S = 2400.0
DEFAULT_WARMUP_TIMEOUT_S = 1200.0
DEFAULT_SAMPLE_TIMEOUT_S = 1200.0
# ``/generate`` bypasses SDK transport retries, while ``rl.rollout.run_rollout`` defaults to
# ``max_infra_retries=2`` (3 episode attempts). One stream retry here absorbs a single mid-stream
# hiccup in-place (saving earlier turns of a multi-turn rollout and protecting direct callers) without
# silently multiplying attempts to 3x3=9; ``publish_sampler_weights`` passes ``stream_retries=0``.
DEFAULT_STREAM_RETRIES = 1
_STREAM_RETRY_BACKOFF_S = 0.25
_STREAM_RETRY_BACKOFF_CAP_S = 5.0
DEFAULT_MAX_TOKENS_PER_CALL = 32768
DEFAULT_MAX_DATUMS_PER_CALL = 4
DEFAULT_LORA_RANK = 32  # a fresh trainer only; a resume keeps the checkpoint's rank unless one is passed
CHECKPOINT_TTL_S = 259200  # 72 h, the SDK's own default for ``save_state``; sent explicitly
SAMPLER_EXPORT_TTL_S = 86400  # 24 h, what the SDK gives its own ``ephemeral-<seq>`` sampler export
# MinT's scheduler answers this while freshly published sampler weights are still loading.
NOT_READY_MARKER = "input artifact cannot satisfy load options"
# SDK ``GenerateStream.error()`` emits bare ``APIError(path="/generate", status=None, retryable=False)``
# for both mid-stream truncation and deterministic score errors; only truncation markers are transient.
TRANSIENT_STREAM_ERROR_MARKERS = (
    "stream ended before [DONE]",
    "missing sequence finish before [DONE]",
)
TRANSIENT_TRANSPORT_ERROR_MARKERS = (
    "unexpected_eof_while_reading",
    "unexpected eof while reading",
    "eof occurred in violation of protocol",
)
FENCED_ERROR_MARKERS = (
    "is fenced",
    "availability=blocked",
    "work cancelled",
    "work canceled",
)
SESSION_LOST_MARKERS = (
    "status=410",
    "session_not_found",
    "session is finished or lost",
    "lost connection",
    "idempotency conflict",
    "resource sequence already exists",
)
SDK_PAD_ID, SDK_PAD_LOGPROB = 0, -99999.0  # an empty cell of ``mind_recursive.TopkLogprobs``
RETRYABLE_HTTP_STATUS = (408, 429)  # request timeout, rate limit
COMPLETIONS_ALLOWED_PARAMS = frozenset({"max_tokens", "temperature", "top_p", "top_k", "seed", "stop", "stop_tokens"})
DEFAULT_DEPLOY_POLL_INTERVAL_S = 5.0
DEFAULT_DEPLOY_CREATE_RETRIES = 2
DEFAULT_DEPLOY_CREATE_RETRY_DELAY_S = 10.0
DEFAULT_CLEANUP_PENDING_RETRIES = 6
DEFAULT_CLEANUP_PENDING_DELAY_S = 15.0
DEFAULT_STOP_TIMEOUT_S = 300.0
DEFAULT_STOP_POLL_INTERVAL_S = 3.0
DEFAULT_ARTIFACT_LOOKUP_TIMEOUT_S = 60.0
DEFAULT_COMPLETIONS_MAX_CONNECTIONS = 128
DEFAULT_STREAM_IDLE_TIMEOUT_S = 300.0
# Server codes returned by managed deployment endpoints.
DEPLOYMENT_NOT_FOUND_CODE = 170001
DEPLOYMENT_CLEANUP_PENDING_CODE = 170063
DEPLOYMENT_TERMINAL_FAILURE_STATES = frozenset({"failed", "stopped", "deleting", "unknown"})
DEPLOYMENT_DELETE_DIRECT_STATES = frozenset({"stopped", "failed", "unknown"})
# Credentials of a direct MinT endpoint. Never read as credentials here; named only to say so in an error.
DIRECT_MINT_ENV = ("MINT_API_KEY", "MINT_BASE_URL")


class MissingCredentialsError(RuntimeError):
    """No API key in the environment."""


class MintCallTimeoutError(TimeoutError):
    """A MinT call did not return within its deadline. The request was cancelled, not sent again."""


class StreamTruncatedError(RuntimeError):
    """A generation stream ended before every sequence emitted a finish event."""

    retryable = True

    def __init__(self, message: str, *, request_id: str | None = None):
        super().__init__(message)
        self.request_id = request_id


class CircuitBreakerError(RuntimeError):
    """Raised when consecutive or windowed infrastructure failures exceed configured limits."""


class CircuitBreaker:
    """Thread-safe Fireworks-aligned infrastructure failure breaker; parser discards never trip it."""

    def __init__(
        self,
        *,
        max_consecutive: int = 5,
        max_failure_rate: float = 0.5,
        window_size: int = 20,
        min_observations: int | None = None,
    ) -> None:
        import threading
        from collections import deque

        self.max_consecutive = max(0, int(max_consecutive))
        self.max_failure_rate = float(max_failure_rate)
        self.window_size = max(1, int(window_size))
        self.min_observations = self.window_size if min_observations is None else max(1, int(min_observations))
        self._lock = threading.Lock()
        self.window: deque[bool] = deque(maxlen=self.window_size)
        self.consecutive_failures = 0
        self.total_failures = 0

    def observe(self, is_infra_failure: bool) -> None:
        with self._lock:
            self.window.append(bool(is_infra_failure))
            if is_infra_failure:
                self.consecutive_failures += 1
                self.total_failures += 1
            else:
                self.consecutive_failures = 0
            if self.max_consecutive > 0 and self.consecutive_failures >= self.max_consecutive:
                raise CircuitBreakerError(
                    f"circuit breaker tripped: {self.consecutive_failures} consecutive infrastructure failures"
                )
            if len(self.window) >= self.min_observations:
                rate = sum(self.window) / len(self.window)
                if rate >= self.max_failure_rate:
                    raise CircuitBreakerError(
                        f"circuit breaker tripped: infra failure rate {rate:.2f} >= {self.max_failure_rate:.2f} "
                        f"over last {len(self.window)} rollouts"
                    )


class CompletionsAPIError(RuntimeError):
    """Non-200 HTTP response or mid-stream error from ``POST /v1/completions``."""

    def __init__(self, message: str, *, status: int, path: str = "/v1/completions",
                 request_id: str | None = None, retry_after: float | None = None):
        detail = f"HTTP {status} on {path}: {message}"
        if request_id:
            detail += f" (x-request-id={request_id})"
        super().__init__(detail)
        self.message = message
        self.status = int(status)
        self.path = path
        self.request_id = request_id
        self.retry_after = retry_after
        self.retryable = self.status in RETRYABLE_HTTP_STATUS or self.status >= 500


class DeploymentCleanupError(RuntimeError):
    """One or more managed deployments could not be stopped and deleted on exit or orphan recovery."""

    retryable = False

    def __init__(self, failed: Mapping[str, BaseException | str], *, state_file: Path | None = None):
        self.failed = dict(failed)
        self.state_file = state_file
        details = "; ".join(f"{dep_id}: {err}" for dep_id, err in self.failed.items())
        ledger_note = f" (ledger retained at {state_file})" if state_file is not None else ""
        super().__init__(f"failed to clean up {len(self.failed)} managed deployment(s){ledger_note}: {details}")


class _DeploymentStartupFailedError(RuntimeError):
    """A managed deployment entered ``state='failed'`` while waiting to reach ``ready``."""

    def __init__(
        self,
        message: str,
        *,
        deployment_id: str,
        fleet_state: str | None = None,
        last_error: str | None = None,
    ):
        super().__init__(message)
        self.deployment_id = deployment_id
        self.fleet_state = fleet_state
        self.last_error = last_error


async def _await_uninterruptible(awaitable: Awaitable[T]) -> T:
    """Await ``awaitable`` to completion even if repeated ``CancelledError``s arrive while waiting.

    Cancellation received during execution is deferred until the inner task finishes, then re-raised
    (unless the inner task itself failed with an exception, which takes precedence so cleanup failures
    are never masked by a repeat Ctrl-C).
    """
    task = asyncio.ensure_future(awaitable)
    cancelled = False
    result: Any = None
    while not task.done():
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                raise exc
        raise asyncio.CancelledError
    return result


def _annotate_sdk_error(exc: BaseException, *, what: str) -> None:
    """Attach SDK ``code`` / ``request_id`` to ``exc.__notes__`` so scrubbed server errors stay traceable."""
    parts = [f"what={what}"]
    code = getattr(exc, "code", None)
    if code is not None:
        parts.append(f"code={code}")
    request_id = getattr(exc, "request_id", None)
    if request_id:
        parts.append(f"request_id={request_id}")
    if len(parts) > 1:
        note = "MinT error context: " + ", ".join(parts)
        if note not in getattr(exc, "__notes__", ()):
            exc.add_note(note)


def _sdk() -> Any:
    import mind_recursive  # lazy: see the module docstring

    return mind_recursive


# ===== Endpoint config and session =====


@dataclass(frozen=True)
class EndpointConfig:
    """How to authenticate and, optionally, where MinT lives. Read from the environment, never from code.

    ``base_url=None`` leaves the SDK on its production origin.
    """

    api_key: str = field(repr=False)
    base_url: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> EndpointConfig:
        """``MIND_RECURSIVE_API_KEY`` and, optionally, ``MIND_RECURSIVE_BASE_URL``: the pair the SDK reads.

        ``MINT_API_KEY`` / ``MINT_BASE_URL`` are never read, not even as a fallback. They are the
        credentials of a direct MinT endpoint, while ``MIND_RECURSIVE_API_KEY`` is the platform login
        key: mixing the two pairs would send one credential to the other's endpoint.
        """
        env = os.environ if env is None else env
        # Surrounding whitespace (a trailing newline from a secret file, a quoted blank) is never part of
        # a key or an origin: strip it, and treat a value that is only whitespace as not set.
        api_key = (env.get("MIND_RECURSIVE_API_KEY") or "").strip()
        base_url = (env.get("MIND_RECURSIVE_BASE_URL") or "").strip()
        if not api_key:
            found = [name for name in DIRECT_MINT_ENV if (env.get(name) or "").strip()]
            hint = (f" {' and '.join(found)} {'is' if len(found) == 1 else 'are'} set, but not used here: "
                    "the direct-MinT pair and the MIND_RECURSIVE pair must not be mixed." if found else "")
            raise MissingCredentialsError(
                "missing environment variable MIND_RECURSIVE_API_KEY (the platform login key; it is not the "
                f"direct-MinT MINT_API_KEY).{hint} Export MIND_RECURSIVE_API_KEY, or use the offline backend "
                "in mint_cookbook.runtime.fake.")
        return cls(api_key=api_key, base_url=base_url or None)


def create_service_client(endpoint: EndpointConfig | None = None, *, name: str | None = None) -> Any:
    """A ``mind_recursive.ServiceClient``. Constructing it opens a (billable) session: this is the only
    function here that does. ``name`` is the run's title in the web console. Blocking: call it once, at
    start-up."""
    endpoint = endpoint or EndpointConfig.from_env()
    return _sdk().ServiceClient(api_key=endpoint.api_key, base_url=endpoint.base_url, name=name)


def create_user_client(endpoint: EndpointConfig | None = None, *, timeout: float = 60.0) -> Any:
    """A session-less ``mind_recursive.UserClient`` for artifacts and managed deployments."""
    endpoint = endpoint or EndpointConfig.from_env()
    return _sdk().UserClient(api_key=endpoint.api_key, base_url=endpoint.base_url, timeout=timeout)


def resolve_relay_origin(endpoint: EndpointConfig | None = None, user_client: Any = None) -> str:
    """Resolve the relay origin URL (without ``/api/...``) for ``POST /v1/completions``."""
    cfg = getattr(user_client, "_config", None)
    origin = getattr(cfg, "origin", None)
    if isinstance(origin, str) and origin.strip():
        return origin.strip().rstrip("/")
    if endpoint is not None and endpoint.base_url:
        raw = endpoint.base_url.strip().rstrip("/")
        return raw.split("/api/", 1)[0].rstrip("/")
    sdk = _sdk()
    ep = endpoint or EndpointConfig.from_env()
    return str(sdk.build_config(api_key=ep.api_key, base_url=ep.base_url).origin).rstrip("/")


async def close_service_client(service_client: Any, status: str = "success", detail: str | None = None, *,
                               timeout_s: float = 60.0) -> None:
    """Finish the session (``ServiceClient.aclose``): ``status`` is ``success``, ``errored`` or
    ``interrupted`` and lands on the ``session.closing`` event. The SDK keeps a heartbeat alive until the
    session is closed, so whoever created the client closes it."""
    await call_async(service_client.aclose(status, detail), timeout_s=timeout_s, what="aclose")


def expand_sample_stream_pool(service_client: Any, max_connections: int) -> None:
    """Raise the live SDK ``sample-stream`` httpx pool above 64 while keeping HTTP/2, timeouts, and keepalive."""
    async_transport_attr = getattr(service_client, "async_transport", None)
    if async_transport_attr is None or max_connections <= 0:
        return
    import types

    import httpx

    transport = async_transport_attr() if callable(async_transport_attr) else async_transport_attr
    if transport is None:
        return
    if getattr(transport, "_clients", None):
        raise RuntimeError("sample-stream pool must be raised before the first sample")
    original = transport._client
    config = transport._config
    client_options = getattr(transport, "_client_options", None)

    def _client(self: Any, pool: str, base_url: str) -> Any:
        if pool != "sample-stream":
            return original(pool, base_url)
        if self._closed:
            raise RuntimeError("transport is closed")
        key = f"{pool}:{base_url}"
        client = self._clients.get(key)
        if client is None:
            limits = httpx.Limits(
                max_connections=max_connections, max_keepalive_connections=max_connections,
            )
            if callable(client_options):
                options = dict(client_options(pool, asynchronous=True))
                options["limits"] = limits
                if "transport" in options:
                    old_transport = options.pop("transport")
                    sock_opts = getattr(getattr(old_transport, "_pool", None), "_socket_options", None)
                    transport_kwargs: dict[str, Any] = {
                        "limits": limits,
                        "http2": options.get("http2", False),
                        "trust_env": options.get("trust_env", config.trust_env),
                    }
                    if sock_opts is not None:
                        transport_kwargs["socket_options"] = sock_opts
                    options["transport"] = httpx.AsyncHTTPTransport(**transport_kwargs)
                client = httpx.AsyncClient(
                    base_url=base_url,
                    **options,
                    follow_redirects=False,
                    headers={"Accept-Encoding": "identity"},
                )
            else:
                read_timeout = getattr(config, "stream_read_timeout", config.timeout)
                client = httpx.AsyncClient(
                    base_url=base_url,
                    timeout=httpx.Timeout(config.timeout, connect=config.connect_timeout, read=read_timeout),
                    trust_env=config.trust_env,
                    follow_redirects=False,
                    limits=limits,
                    headers={"Accept-Encoding": "identity"},
                )
            self._clients[key] = client
        return client

    transport._client = types.MethodType(_client, transport)


async def call_async(awaitable: Awaitable[T], *, timeout_s: float, what: str = "MinT call") -> T:
    """Await one SDK call under a hard deadline.

    The SDK's async twins resolve their future with ``timeout=None``: measured on MinT, a request sent to
    weights that are still loading is accepted and never answered. On the deadline the call is cancelled
    and ``MintCallTimeoutError`` is raised; nothing is re-sent here. A ``TimeoutError`` raised by the call
    itself passes through unchanged.
    """
    if not (isinstance(timeout_s, int | float) and math.isfinite(timeout_s) and timeout_s > 0):
        if asyncio.iscoroutine(awaitable):
            awaitable.close()
        raise ValueError(f"{what}: timeout_s must be a positive, finite number of seconds, got {timeout_s!r}")
    try:
        async with asyncio.timeout(timeout_s) as deadline:
            return await awaitable
    except TimeoutError as exc:
        if deadline.expired():
            raise MintCallTimeoutError(f"{what} did not return within {timeout_s:g} s") from exc
        _annotate_sdk_error(exc, what=what)
        raise
    except Exception as exc:
        _annotate_sdk_error(exc, what=what)
        raise


def is_fenced_error(exc: BaseException) -> bool:
    """True when the trainer worker was fenced or cancelled and must be recreated from checkpoint."""
    text = str(exc).lower()
    return any(marker in text for marker in FENCED_ERROR_MARKERS)


def is_session_lost_error(exc: BaseException) -> bool:
    """True when the relay/Fleet rejected a call due to a 410 expired session, dropped link, or seq conflict."""
    if getattr(exc, "status", None) == 410:
        return True
    name = type(exc).__name__.lower()
    if "goneerror" in name or "sessionclosederror" in name:
        return True
    text = str(exc).lower()
    return any(marker in text for marker in SESSION_LOST_MARKERS)


def is_transient_error(exc: BaseException) -> bool:
    """True for an infrastructure failure a retry may fix; everything else is a bug or a refused request.

    Read off the SDK's error shapes without importing it: a deadline, dropped connection or truncated
    generation stream (including ``httpx.TimeoutException`` / ``httpx.TransportError``, SSL unexpected EOF,
    and SDK ``/generate`` premature-EOF errors); an HTTP ``status`` of 408 / 429 / 5xx (any other 4xx is the
    caller's fault); ``retryable`` when there is no status (``APIConnectionError`` carries none):
    ``True`` is transient and an explicit ``False`` is final, whatever else the error carries; a
    ``RequestFailedError`` whose ``category`` is not ``"user"``. An exception with none of these
    (``KeyError``, ``AssertionError``, ``TypeError``, ``ValueError``, a ``RenderError``, or a
    deterministic ``/generate`` score error such as ``incomplete top-k scores``) is not transient.
    """
    import ssl

    if isinstance(exc, TimeoutError | ConnectionError | StreamTruncatedError | ssl.SSLError):
        return True
    httpx = sys.modules.get("httpx")
    if httpx is not None and isinstance(exc, httpx.TimeoutException | httpx.TransportError):
        return True
    status = getattr(exc, "status", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return status in RETRYABLE_HTTP_STATUS or status >= 500
    if getattr(exc, "path", None) == "/generate":
        message = str(getattr(exc, "message", exc))
        if any(marker in message for marker in TRANSIENT_STREAM_ERROR_MARKERS):
            return True
    retryable = getattr(exc, "retryable", None)
    if isinstance(retryable, bool):  # the SDK said so itself: never retry what it marked as final
        return retryable
    lowered = str(exc).lower()
    if any(marker in lowered for marker in TRANSIENT_TRANSPORT_ERROR_MARKERS):
        return True
    if type(exc).__name__ in {"APIConnectionError", "APITimeoutError"}:
        return True
    if hasattr(exc, "category") and hasattr(exc, "request_id"):  # the work failed after the request was accepted
        return exc.category != "user"
    sdk = sys.modules.get("mind_recursive")
    return sdk is not None and isinstance(exc, sdk.FutureTimeoutError)


# ===== Sampling =====


@dataclass
class SampledTokens:
    """One sampled sequence, SDK-independent. Top-k rows keep the SDK's pads; sanitise before training."""

    tokens: list[int]
    logprobs: list[float]
    stop_reason: str  # "stop" (a stop token, included as the last token) or "length"
    topk_token_ids: PackedRows | None = None
    topk_logprobs: PackedRows | None = None
    prompt_cache_hit_tokens: int = 0
    latency_s: float = 0.0
    request_id: str | None = None


def _topk_rows(head: Any, n_tokens: int) -> tuple[PackedRows, PackedRows]:
    """``mind_recursive.TopkLogprobs`` (row-major ``length x k`` lists) as two ``[length, k]`` tables.

    Stored compactly as int32 token ids (``'i'``, falling back to ``'q'`` only if any id exceeds int32)
    and float32 logprobs (``'f'`` — matching the MinT wire dtype), halving top-k memory footprint.
    """
    k, length = int(head.k), int(head.length)
    if length != n_tokens or len(head.token_ids) != length * k or len(head.logprobs) != length * k:
        raise ValueError(f"malformed top-k block: length={length}, k={k}, {len(head.token_ids)} ids, "
                         f"{len(head.logprobs)} logprobs for {n_tokens} sampled tokens")
    try:
        id_arr = array("i", head.token_ids)
        id_code = "i"
    except OverflowError:
        id_arr = array("q", head.token_ids)
        id_code = "q"
    return (PackedRows(id_code, length, k, id_arr),
            PackedRows("f", length, k, array("f", head.logprobs)))


@dataclass
class _StreamSequenceState:
    tokens: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    topk_ids: array | None = None
    topk_lps: array | None = None
    stop_reason: str | None = None
    finished: bool = False
    request_id: str | None = None


def _append_stream_topk(state: _StreamSequenceState, head: Any, *, index: int, n_tokens: int,
                        expected_k: int) -> None:
    if head is None:
        raise ValueError(f"stream sequence {index}: missing topk_logprobs for delta of {n_tokens} tokens")
    k, length = int(head.k), int(head.length)
    if k != expected_k:
        raise ValueError(f"stream sequence {index}: topk_logprobs k={k} does not match requested {expected_k}")
    if length != n_tokens or len(head.token_ids) != length * k or len(head.logprobs) != length * k:
        raise ValueError(f"malformed top-k block: length={length}, k={k}, {len(head.token_ids)} ids, "
                         f"{len(head.logprobs)} logprobs for {n_tokens} sampled tokens")
    if any(type(token) is not int for token in head.token_ids):
        raise ValueError(f"stream sequence {index}: non-integer top-k token id")
    logprobs = [float(value) for value in head.logprobs]
    # Streaming SGLang may emit ``-inf`` for masked/unscored candidates; ``sanitize_topk_head`` turns
    # those into finite pads before training, while ``nan`` and ``+inf`` are always malformed.
    if any(not (-math.inf <= value < math.inf) for value in logprobs):
        raise ValueError(f"stream sequence {index}: invalid top-k logprob (nan or +inf)")
    assert state.topk_ids is not None and state.topk_lps is not None
    try:
        state.topk_ids.extend(head.token_ids)
    except OverflowError:
        state.topk_ids = array("q", state.topk_ids)
        state.topk_ids.extend(head.token_ids)
    state.topk_lps.extend(logprobs)


async def _collect_stream_once_async(
    sampler: Any, model_input: Any, *, num_samples: int, sampling_params: Any, topk_sample_logprobs: int,
    remaining_s: float, total_timeout_s: float, started: float,
) -> list[SampledTokens]:
    states = [
        _StreamSequenceState(
            topk_ids=array("i") if topk_sample_logprobs > 0 else None,
            topk_lps=array("f") if topk_sample_logprobs > 0 else None,
        )
        for _ in range(num_samples)
    ]
    stream_kwargs: dict[str, Any] = {}
    if topk_sample_logprobs > 0:
        stream_kwargs["topk_sample_logprobs"] = topk_sample_logprobs
    raw_stream = sampler.sample_stream_async(
        model_input, num_samples=num_samples, sampling_params=sampling_params, **stream_kwargs
    )
    last_request_id: str | None = None
    try:
        async with asyncio.timeout(remaining_s) as deadline:
            async with contextlib.aclosing(raw_stream):
                async for event in raw_stream:
                    index = getattr(event, "index", None)
                    if type(index) is not int or not 0 <= index < num_samples:
                        raise ValueError(f"invalid stream event index {index!r} for num_samples={num_samples}")
                    state = states[index]
                    req_id = getattr(event, "request_id", None)
                    if req_id:
                        last_request_id = str(req_id)
                        state.request_id = last_request_id
                    offset = getattr(event, "offset", None)
                    if type(offset) is not int or offset != len(state.tokens):
                        raise ValueError(
                            f"stream sequence {index}: expected offset {len(state.tokens)}, got {offset!r}"
                        )
                    ev_type = getattr(event, "type", None)
                    if ev_type == "delta":
                        if state.finished:
                            raise ValueError(f"stream sequence {index}: received delta after finish")
                        ev_tokens = getattr(event, "tokens", None)
                        ev_logprobs = getattr(event, "logprobs", None)
                        if not ev_tokens or ev_logprobs is None or len(ev_tokens) != len(ev_logprobs):
                            raise ValueError(
                                f"stream sequence {index}: malformed delta tokens/logprobs "
                                f"({0 if ev_tokens is None else len(ev_tokens)} tokens, "
                                f"{0 if ev_logprobs is None else len(ev_logprobs)} logprobs)"
                            )
                        chunk_tokens: list[int] = []
                        chunk_logprobs: list[float] = []
                        for token, lp in zip(ev_tokens, ev_logprobs, strict=True):
                            if type(token) is not int:
                                raise ValueError(f"stream sequence {index}: non-integer token id {token!r}")
                            val = float(lp)
                            if not math.isfinite(val):
                                raise ValueError(f"stream sequence {index}: non-finite sampled logprob {lp!r}")
                            chunk_tokens.append(token)
                            chunk_logprobs.append(val)
                        if topk_sample_logprobs > 0:
                            _append_stream_topk(
                                state, getattr(event, "topk_logprobs", None), index=index,
                                n_tokens=len(chunk_tokens), expected_k=topk_sample_logprobs,
                            )
                        state.tokens.extend(chunk_tokens)
                        state.logprobs.extend(chunk_logprobs)
                    elif ev_type == "finish":
                        if state.finished:
                            raise ValueError(f"stream sequence {index}: duplicate finish event")
                        stop_reason = getattr(event, "stop_reason", None)
                        if stop_reason not in ("stop", "length"):
                            raise ValueError(f"stream sequence {index}: invalid stop_reason {stop_reason!r}")
                        state.stop_reason = str(stop_reason)
                        state.finished = True
                    else:
                        raise ValueError(f"stream sequence {index}: unknown event type {ev_type!r}")
    except TimeoutError as exc:
        if deadline.expired():
            raise MintCallTimeoutError(f"sample did not return within {total_timeout_s:g} s") from exc
        raise
    unfinished = [i for i, state in enumerate(states) if not state.finished]
    if unfinished:
        raise StreamTruncatedError(
            f"generation stream ended before finish for sequence(s) {unfinished}",
            request_id=last_request_id,
        )
    latency_s = time.monotonic() - started
    out: list[SampledTokens] = []
    for state in states:
        if topk_sample_logprobs > 0:
            assert state.topk_ids is not None and state.topk_lps is not None
            head_ids: PackedRows | None = PackedRows(
                state.topk_ids.typecode, len(state.tokens), topk_sample_logprobs, state.topk_ids
            )
            head_lps: PackedRows | None = PackedRows(
                state.topk_lps.typecode, len(state.tokens), topk_sample_logprobs, state.topk_lps
            )
        else:
            head_ids, head_lps = None, None
        assert state.stop_reason is not None
        out.append(SampledTokens(
            tokens=state.tokens,
            logprobs=state.logprobs,
            stop_reason=state.stop_reason,
            topk_token_ids=head_ids,
            topk_logprobs=head_lps,
            prompt_cache_hit_tokens=0,
            latency_s=latency_s,
            request_id=state.request_id,
        ))
    return out


async def _sample_stream_sequences_async(
    sampler: Any, model_input: Any, *, num_samples: int, sampling_params: Any, topk_sample_logprobs: int,
    timeout_s: float, stream_retries: int,
) -> list[SampledTokens]:
    started = time.monotonic()
    deadline_at = started + timeout_s
    for attempt in range(stream_retries + 1):
        remaining_s = deadline_at - time.monotonic()
        if remaining_s <= 0:
            raise MintCallTimeoutError(f"sample did not return within {timeout_s:g} s")
        try:
            return await _collect_stream_once_async(
                sampler, model_input, num_samples=num_samples, sampling_params=sampling_params,
                topk_sample_logprobs=topk_sample_logprobs, remaining_s=remaining_s,
                total_timeout_s=timeout_s, started=started,
            )
        except MintCallTimeoutError:
            raise
        except Exception as exc:
            _annotate_sdk_error(exc, what="sample_stream")
            if attempt >= stream_retries or not is_transient_error(exc):
                raise
            retry_after = getattr(exc, "retry_after", None)
            if isinstance(retry_after, int | float) and math.isfinite(retry_after) and retry_after >= 0:
                delay = min(float(retry_after), _STREAM_RETRY_BACKOFF_CAP_S)
            else:
                delay = min(_STREAM_RETRY_BACKOFF_S * (2 ** attempt), _STREAM_RETRY_BACKOFF_CAP_S)
            remaining_s = deadline_at - time.monotonic()
            if remaining_s <= 0:
                raise MintCallTimeoutError(f"sample did not return within {timeout_s:g} s") from exc
            if delay > 0:
                await asyncio.sleep(min(delay, remaining_s * 0.5))
    raise AssertionError("unreachable")  # pragma: no cover


async def sample_tokens_async(sampler: Any, prompt_ids: Sequence[int], sampling_params: Mapping[str, Any], *,
                              topk_sample_logprobs: int = 0,
                              timeout_s: float = DEFAULT_SAMPLE_TIMEOUT_S,
                              stream: bool = True,
                              stream_retries: int = DEFAULT_STREAM_RETRIES) -> SampledTokens:
    """Sample one continuation of ``prompt_ids`` from a ``protocols.Sampler``.

    ``sampling_params`` holds the fields of ``mind_recursive.SamplingParams`` (``max_tokens``,
    ``temperature``, ``top_p``, ``top_k``, ``seed``, ``stop``, ``stop_tokens``); ``None`` values are left
    to the SDK's defaults and an unknown key raises ``TypeError``. On MinT the returned logprobs include
    temperature but not top-k / top-p filtering, so ratio losses need raw sampling (see
    ``rl.algo.offpolicy.check_raw_sampling``).

    With ``stream=True`` (default), sampling runs over native token streaming (``sample_stream_async`` on
    ``/generate``), wrapped in ``contextlib.aclosing`` so timeouts and ``CancelledError`` close the HTTP
    stream and cancel server-side generation. The sampler must expose ``sample_stream_async`` and a
    non-empty ``fleet_model_id``; otherwise a non-transient ``ConfigurationError`` is raised instead of
    silently falling back. Because ``/generate`` bypasses SDK transport retries, transient disconnects
    and 408/429/5xx responses are retried up to ``stream_retries`` times within the single ``timeout_s``
    budget (default 1, balancing in-place resilience with ``rl.rollout.run_rollout``'s own
    ``max_infra_retries=2``). Each active stream holds one connection in the SDK's ``sample-stream``
    ``httpx.AsyncClient`` pool (``max_connections=64`` per ``ServiceClient``): concurrent rollouts above
    64 queue in the pool and pool wait time counts toward ``timeout_s``. Note also that ``/generate``
    does not return ``prompt_cache_hit_tokens`` (recorded as ``0``). Pass ``stream=False`` to use
    ``sampler.sample_async`` (``/asample``).
    """
    if not (isinstance(timeout_s, int | float) and math.isfinite(timeout_s) and timeout_s > 0):
        raise ValueError(f"sample: timeout_s must be a positive, finite number of seconds, got {timeout_s!r}")
    if isinstance(stream_retries, bool) or not isinstance(stream_retries, int) or stream_retries < 0:
        raise ValueError(f"stream_retries must be a non-negative integer, got {stream_retries!r}")
    if isinstance(topk_sample_logprobs, bool) or not isinstance(topk_sample_logprobs, int) or topk_sample_logprobs < 0:
        raise ValueError(f"topk_sample_logprobs must be a non-negative integer, got {topk_sample_logprobs!r}")
    if callable(getattr(sampler, "sample_completions_async", None)):
        return await sampler.sample_completions_async(
            prompt_ids, sampling_params, topk_sample_logprobs=topk_sample_logprobs,
            timeout_s=float(timeout_s), stream=stream, stream_retries=stream_retries,
        )
    sdk = _sdk()
    params = sdk.SamplingParams(**{key: value for key, value in sampling_params.items() if value is not None})
    model_input = sdk.ModelInput.from_ints(list(prompt_ids))
    if stream:
        if not callable(getattr(sampler, "sample_stream_async", None)):
            raise sdk.ConfigurationError(
                "sampler does not support sample_stream_async; recreate the sampler or pass stream=False"
            )
        fleet_model_id = getattr(sampler, "fleet_model_id", None)
        if not (isinstance(fleet_model_id, str) and fleet_model_id.strip()):
            raise sdk.ConfigurationError(
                "streaming requires a non-empty sampler.fleet_model_id; recreate the sampler or pass stream=False"
            )
        return (await _sample_stream_sequences_async(
            sampler, model_input, num_samples=1, sampling_params=params,
            topk_sample_logprobs=topk_sample_logprobs, timeout_s=float(timeout_s),
            stream_retries=stream_retries,
        ))[0]
    started = time.monotonic()
    response = await call_async(
        sampler.sample_async(model_input, num_samples=1, sampling_params=params,
                             topk_sample_logprobs=topk_sample_logprobs),
        timeout_s=timeout_s, what="sample")
    seq = response.sequences[0]
    tokens = [int(t) for t in seq.tokens]
    head = _topk_rows(seq.topk_logprobs, len(tokens)) if seq.topk_logprobs is not None else None
    return SampledTokens(
        tokens=tokens,
        logprobs=[float(v) for v in (seq.logprobs or [])],
        stop_reason=str(seq.stop_reason),
        topk_token_ids=head[0] if head else None,
        topk_logprobs=head[1] if head else None,
        prompt_cache_hit_tokens=int(response.prompt_cache_hit_tokens or 0),
        latency_s=time.monotonic() - started,
    )


# ===== Training =====


@dataclass
class PlainDatum:
    """One training example in plain Python: token ids plus the loss function's per-token inputs
    (lists, or ``PackedRows`` for 2-D heads). ``to_sdk_datum`` turns it into the SDK type on the way out."""

    model_input: list[int]
    loss_fn_inputs: dict[str, Any]


@dataclass
class TrainStepOutput:
    """What ``forward_backward`` / ``forward`` reported, SDK-independent."""

    loss_sum: float
    logprobs: list[list[float]]  # per datum, one trainer logprob per target token
    metrics: dict[str, float]


def to_sdk_datum(datum: Any) -> Any:
    """A plain datum as ``mind_recursive.Datum``, every tensor with an explicit dtype and shape.

    ``target_tokens`` and ``*token_ids`` are int64, everything else float32: the only two dtypes the wire
    has. The SDK would infer the same for keys it knows, but ``sampler_topk_token_ids`` /
    ``sampler_topk_logprobs`` are not in its table and fall back to the array's own kind, which is wrong
    for an empty head (NumPy makes it float64) and silent for a mistyped one.
    """
    import numpy as np

    sdk = _sdk()
    inputs: dict[str, Any] = {}
    for key, value in datum.loss_fn_inputs.items():
        is_int = key == "target_tokens" or key.endswith("token_ids")
        np_dtype = np.int64 if is_int else np.float32
        data = value.to_numpy(np_dtype) if isinstance(value, PackedRows) else np.asarray(value, dtype=np_dtype)
        inputs[key] = sdk.TensorData(data=data, dtype="int64" if is_int else "float32", shape=list(data.shape))
    return sdk.Datum(model_input=sdk.ModelInput.from_ints(list(datum.model_input)), loss_fn_inputs=inputs)


def pack_datums_by_tokens(datums: Sequence[Any], max_tokens: int | None = None,
                          max_datums: int | None = None) -> list[list[Any]]:
    """Cut ``datums`` into consecutive sub-batches of at most ``max_tokens`` tokens and ``max_datums`` datums.

    Greedy and order preserving; ``None`` or 0 turns a limit off. A datum's size is the length of its
    ``model_input`` (prompt included: that is what the trainer runs). A datum longer than ``max_tokens``
    becomes a sub-batch of its own: nothing is dropped or truncated here.
    """
    batches: list[list[Any]] = []
    current: list[Any] = []
    tokens = 0
    for datum in datums:
        size = len(datum.model_input)
        if current and ((max_tokens and tokens + size > max_tokens) or (max_datums and len(current) >= max_datums)):
            batches.append(current)
            current, tokens = [], 0
        current.append(datum)
        tokens += size
    if current:
        batches.append(current)
    return batches


def _merge_metrics(parts: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Recombine per-call metrics the way the SDK recombines its own chunks: ``:sum`` adds up, ``:max`` /
    ``:min`` keep the extreme, ``:mean`` is weighted by each call's ``num_tokens:sum``, anything else is
    averaged over the calls that reported it."""
    merged: dict[str, float] = {}
    weights = [float(part.get("num_tokens:sum") or 0.0) for part in parts]
    for key in dict.fromkeys(key for part in parts for key in part):
        present = [(part[key], weight) for part, weight in zip(parts, weights, strict=True) if key in part]
        values = [value for value, _ in present]
        mass = sum(weight for _, weight in present)
        if key.endswith(":sum"):
            merged[key] = sum(values)
        elif key.endswith(":max"):
            merged[key] = max(values)
        elif key.endswith(":min"):
            merged[key] = min(values)
        elif key.endswith(":mean") and mass > 0:
            merged[key] = sum(value * weight for value, weight in present) / mass
        else:
            merged[key] = sum(values) / len(values)
    return merged


async def forward_backward_async(
    trainer: Any, datums: Sequence[Any], loss_fn: str, loss_fn_config: Mapping[str, float | str] | None = None, *,
    timeout_s: float = DEFAULT_TRAIN_TIMEOUT_S, max_tokens_per_call: int | None = DEFAULT_MAX_TOKENS_PER_CALL,
    max_datums_per_call: int | None = DEFAULT_MAX_DATUMS_PER_CALL, forward_only: bool = False,
) -> TrainStepOutput:
    """``forward_backward`` on plain datums; returns the loss and the per-token trainer logprobs.

    The datums go out as the sub-batches of ``pack_datums_by_tokens``, strictly one after the other: the
    next call is sent only when the previous one has answered. The trainer accumulates gradients until
    ``optim_step`` and the loss is a sum over tokens whose weights the caller fixed for the whole
    mini-batch, so the update is the one a single call would make. Never send them concurrently, and
    never hand the whole mini-batch to the SDK: measured on MinT, the megatron worker merges every
    ``forward_backward`` waiting in its queue into one primitive with no token budget (a 271,892-token
    mini-batch, split into 22 concurrent HTTP chunks, was merged back and ran the worker out of GPU
    memory), and the SDK's own ``_split_batch`` submits its chunks concurrently. A sub-batch larger than
    the budget the server negotiated (1024 datums / 50 MB by default) would still be split by the SDK;
    the defaults here stay far below it.

    ``timeout_s`` bounds each call. A trainer call that runs into it is not re-sent: the caller should
    stop, not retry. ``fb_sub_batches`` in the metrics counts the calls. ``forward_only=True`` runs the
    same path without accumulating gradients (``forward_async``).
    """
    config = dict(loss_fn_config) if loss_fn_config else None
    what = "forward" if forward_only else "forward_backward"
    loss_total, logprobs, parts = 0.0, [], []
    for chunk in pack_datums_by_tokens(datums, max_tokens_per_call, max_datums_per_call):
        tokens = sum(len(datum.model_input) for datum in chunk)
        # Building numpy tensors for a long chunk takes long enough to stall the event loop.
        data = await asyncio.to_thread(_to_sdk_batch, chunk) if tokens >= 16384 else _to_sdk_batch(chunk)
        call = (trainer.forward_async(data, loss_fn, config) if forward_only
                else trainer.forward_backward_async(data, loss_fn, config))
        out = await call_async(call, timeout_s=timeout_s, what=what)
        metrics = {str(key): float(value) for key, value in (out.metrics or {}).items()}
        loss_sum = metrics.get("loss:sum")
        if loss_sum is None:  # some lanes report the token-weighted mean instead
            loss_sum = metrics.get("loss:mean", 0.0) * metrics.get("num_tokens:sum", 1.0)
        loss_total += float(loss_sum)
        logprobs += [[float(v) for v in row["logprobs"].tolist()] for row in out.loss_fn_outputs]
        parts.append(metrics)
    if not parts:
        raise ValueError(f"{what} needs at least one datum")
    return TrainStepOutput(loss_sum=loss_total, logprobs=logprobs,
                           metrics={**_merge_metrics(parts), "fb_sub_batches": float(len(parts))})


def _to_sdk_batch(chunk: Sequence[Any]) -> list[Any]:
    return [to_sdk_datum(datum) for datum in chunk]


async def forward_async(
    trainer: Any, datums: Sequence[Any], loss_fn: str, loss_fn_config: Mapping[str, float | str] | None = None, *,
    timeout_s: float = DEFAULT_TRAIN_TIMEOUT_S, max_tokens_per_call: int | None = DEFAULT_MAX_TOKENS_PER_CALL,
    max_datums_per_call: int | None = DEFAULT_MAX_DATUMS_PER_CALL,
) -> TrainStepOutput:
    """A forward pass without gradients (``LoraTrainer.forward_async``), sub-batched like
    ``forward_backward_async``: reference logprobs for DPO, held-out loss for SFT."""
    return await forward_backward_async(trainer, datums, loss_fn, loss_fn_config, timeout_s=timeout_s,
                                        max_tokens_per_call=max_tokens_per_call,
                                        max_datums_per_call=max_datums_per_call, forward_only=True)


async def optim_step_async(trainer: Any, learning_rate: float, *, beta1: float = 0.9, beta2: float = 0.95,
                           eps: float = 1e-8, weight_decay: float = 0.0, grad_clip_norm: float = 0.0,
                           timeout_s: float = DEFAULT_TRAIN_TIMEOUT_S) -> dict[str, Any]:
    """One Adam step. All six ``mind_recursive.AdamParams`` fields are always sent explicitly.

    The SDK's own defaults (``beta2=0.999``) are never relied on: the values that train are the ones
    written here or passed by the caller. ``beta2=0.95`` is what the megatron lane was measured with.
    The SDK documents that its FSDP2 backend accepts only ``beta1=0.9, beta2=0.999, eps=1e-8`` and fails
    the step otherwise (``UNSUPPORTED: FSDP2 requires ...``): pass ``beta2=0.999`` there. That MinT's
    trainer applies a non-zero ``weight_decay`` / ``grad_clip_norm`` has not been measured.
    """
    params = _sdk().AdamParams(learning_rate=float(learning_rate), beta1=float(beta1), beta2=float(beta2),
                               eps=float(eps), weight_decay=float(weight_decay),
                               grad_clip_norm=float(grad_clip_norm))
    return await call_async(trainer.optim_step_async(params), timeout_s=timeout_s, what="optim_step")


def extract_optim_grad_norm(result: Any) -> float | None:
    """Extract the pre-clip gradient norm from an ``optim_step`` response.

    Prefers ``result["metrics"]["grad_norm"]`` (the native MinT wire shape) and falls back to a
    top-level ``result["grad_norm"]``. Preserves non-finite floats (``NaN`` / ``Inf``) for downstream
    numerical diagnostics, while ignoring booleans and non-numeric values.
    """
    if not isinstance(result, Mapping):
        return None
    metrics = result.get("metrics")
    raw = metrics.get("grad_norm") if isinstance(metrics, Mapping) else None
    if raw is None:
        raw = result.get("grad_norm")
    if isinstance(raw, bool) or not isinstance(raw, numbers.Real):
        return None
    return float(raw)


# ===== Trainers, samplers, saves =====


async def create_trainer(service_client: Any, base_model: str, *, rank: int | None = None, seed: int | None = None,
                         train_mlp: bool = True, train_attn: bool = True, train_unembed: bool = False,
                         state_path: str | None = None, load_optimizer: bool = True,
                         timeout_s: float = DEFAULT_TRAIN_TIMEOUT_S) -> Any:
    """A ``LoraTrainer`` on ``base_model``: fresh, or resumed from ``state_path`` (a ``save_training_state``
    path; ``load_optimizer`` restores Adam's state too). The SDK requires ``base_model`` on a resume as
    well: the server does not infer it from the checkpoint. ``seed`` and ``train_unembed`` apply to a
    fresh trainer only. ``rank=None`` means ``DEFAULT_LORA_RANK`` for a fresh trainer and "the rank the
    checkpoint was saved with" on a resume: a resume never sends a rank the caller did not ask for."""
    if state_path is None:
        call = service_client.create_lora_trainer_async(
            base_model, rank=DEFAULT_LORA_RANK if rank is None else rank, seed=seed, train_mlp=train_mlp,
            train_attn=train_attn, train_unembed=train_unembed)
    else:
        call = service_client.create_lora_trainer_from_state_async(
            state_path, base_model=base_model, rank=rank, train_mlp=train_mlp, train_attn=train_attn,
            load_optimizer=load_optimizer)
    return await call_async(call, timeout_s=timeout_s, what="create_trainer")


async def load_trainer_state(trainer: Any, path: str, *, timeout_s: float = DEFAULT_TRAIN_TIMEOUT_S) -> Any:
    """Load weights and optimizer into a live trainer (``LoraTrainer.load_state_with_optimizer_async``).

    Resume this way after ``create_trainer`` without ``state_path``: the trainer is created first, then the
    checkpoint is loaded. ``create_trainer(state_path=...)`` still uses ``create_model_from_state``.
    """
    if not path:
        raise ValueError("load_trainer_state needs a checkpoint path")
    return await call_async(
        trainer.load_state_with_optimizer_async(path), timeout_s=timeout_s, what="load_state_with_optimizer",
    )


def sampler_model_name(base_model: str) -> str:
    """Return the canonical Model Catalog name used to deploy a sampler for ``base_model``.

    The platform's Model Catalog maps canonical names (including deployment suffixes such as
    ``org/Model:512K`` or ``org/Model:256K``) to the sampling plane's ``fleet_model`` server-side,
    so suffixes are preserved verbatim (only surrounding whitespace is trimmed, and an empty name is
    refused). Loading a Hugging Face tokenizer in ``render.chat.HFChatRenderer`` is a separate
    concern and still strips deployment suffixes. Callers that need a custom deployment name can
    still pass ``sampler_base_model`` explicitly to ``publish_sampler_weights``.
    """
    name = base_model.strip() if isinstance(base_model, str) else ""
    if not name:
        raise ValueError(f"base_model must be a non-empty string, got {base_model!r}")
    return name


async def create_sampler(service_client: Any, *, base_model: str | None = None, model_path: str | None = None,
                         timeout_s: float = DEFAULT_WARMUP_TIMEOUT_S) -> Any:
    """A snapshot ``Sampler``: on ``base_model`` itself, or on the saved weights at ``model_path``
    (a ``save_weights_only`` path), whose base model and temporary deployment lifecycle are resolved
    by the platform when ``base_model`` is omitted.

    When given, ``base_model`` is the canonical Model Catalog name (including any ``:512K`` suffix;
    the server resolves it to the sampling plane's ``fleet_model``).
    """
    return await call_async(
        service_client.create_sampler_async(model_path, base_model=base_model),
        timeout_s=timeout_s, what="create_sampler")


async def save_training_state(trainer: Any, name: str, *, ttl_seconds: int | None = CHECKPOINT_TTL_S,
                              timeout_s: float = DEFAULT_TRAIN_TIMEOUT_S, overwrite: bool = False) -> str:
    """Save weights and optimizer state (``LoraTrainer.save_state_async``) and return the ``mint://`` path
    ``create_trainer(state_path=...)`` resumes from. ``name`` must be new within the training run and
    URL-safe. The checkpoint expires after ``ttl_seconds`` (``None``: the server decides). Like every
    trainer call it is sent once: on ``timeout_s`` it is cancelled, not repeated."""
    save = trainer.save_state_async(name, ttl_seconds, overwrite=True) if overwrite else trainer.save_state_async(
        name, ttl_seconds
    )
    path = await call_async(save, timeout_s=timeout_s, what="save_state")
    if not path:
        raise RuntimeError(f"save_state({name!r}) returned no checkpoint path")
    return str(path)


async def save_weights_only(trainer: Any, name: str, *, ttl_seconds: int | None = None,
                            timeout_s: float = DEFAULT_TRAIN_TIMEOUT_S, overwrite: bool = False) -> str:
    """Save the weights alone (``LoraTrainer.save_weights_only_async``) and return the ``mint://`` path
    to sample (``create_sampler(model_path=...)``) or deploy. The SDK reserves names starting with
    ``ephemeral`` for the throwaway exports of ``publish_sampler_weights``."""
    save = (
        trainer.save_weights_only_async(name, ttl_seconds, overwrite=True)
        if overwrite
        else trainer.save_weights_only_async(name, ttl_seconds)
    )
    path = await call_async(save, timeout_s=timeout_s, what="save_weights_only")
    if not path:
        raise RuntimeError(f"save_weights_only({name!r}) returned no weights path")
    return str(path)


# ===== Publishing sampler snapshots =====


def is_not_ready_error(exc: BaseException) -> bool:
    """True only for MinT's "weights not loaded yet" failure: the one error worth re-sending a warm-up on."""
    return NOT_READY_MARKER in str(exc) and getattr(exc, "status", None) is None


async def publish_sampler_weights(
    trainer: Any, policy_version: int | None = None, *, warmup_prompt_ids: Sequence[int],
    ready_delay_s: float = 20.0, ready_retries: int = 4, ready_backoff_s: float = 0.0,
    save_timeout_s: float = DEFAULT_TRAIN_TIMEOUT_S, warmup_timeout_s: float = DEFAULT_WARMUP_TIMEOUT_S,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    service_client: Any = None, sampler_base_model: str | None = None, save_name: str | None = None,
    existing_weights_path: str | None = None, stream: bool = True,
) -> PublishResult:
    """Export the trainer's weights and return a sampler that is ready to serve them.

    Two phases, deliberately not one retry loop:

    1. ``save_weights_and_get_sampler_async()`` once. It takes neither ``name`` nor ``ttl_seconds`` (the
       SDK names the export ``ephemeral-<seq>`` with a 24 h TTL), and it is a trainer call: an error or a
       timeout (``save_timeout_s``) propagates, the weights are never saved twice. Under the platform's
       Model Catalog, the server maps the trainer's canonical ``base_model`` (including ``:512K``
       suffixes) to the sampling plane's ``fleet_model`` automatically.

       To deploy under an explicit ``sampler_base_model`` (or under a custom ``save_name``), pass
       ``sampler_base_model`` with the run's ``service_client`` and a ``save_name`` that is new for this
       trainer. The export is then two requests, each sent once: ``save_weights_only`` under
       ``save_name`` (24 h TTL, like the SDK's own export), then ``create_sampler`` on that path with
       ``sampler_base_model``; the platform derives the producer training model from ``model_path`` and
       releases the deployment of the previous publish as it does for the one call. ``create_sampler``
       waits for the deployment (``warmup_timeout_s``).

       ``existing_weights_path`` skips the export: pass the path ``save_weights_only`` just returned for
       this trainer, with no ``optim_step`` since, and that save is deployed as it is (``create_sampler``
       with ``sampler_base_model``, the trainer's own canonical name included, through
       ``service_client``). An export is the slow half of a publish (measured on MinT: 598 s of 633 s),
       so a step that has saved its weights under a name anyway should not export them a second time.
       ``save_name`` is not read then, nothing is saved, and ``save_s`` is 0.
    2. Wait ``ready_delay_s``, then send a one-token warm-up sample of ``warmup_prompt_ids`` (using
       ``stream=stream`` with ``stream_retries=0``, so this loop owns the retry schedule). Measured on
       MinT, a sample sent right after the export fails with ``NOT_READY_MARKER`` (on ``/asample``), a
       transient Relay/upstream error such as HTTP 503 ``"upstream rejected streaming generation"`` or a
       dropped stream (on ``/generate``), or is accepted and never answered; ~20 s later it works. The
       warm-up is idempotent, so it alone is re-sent, to the sampler already returned (never re-saving
       weights), on ``is_not_ready_error``, ``MintCallTimeoutError``, or (when ``stream=True``) any
       ``is_transient_error``, at most ``ready_retries`` times, ``ready_backoff_s`` apart. The last
       failure is raised at once, and every non-transient error (e.g. HTTP 400/401/403/404/422)
       propagates on the first attempt.

    ``policy_version`` only labels error messages: it makes
    ``functools.partial(publish_sampler_weights, warmup_prompt_ids=ids)`` a ``protocols.WeightPublisher``.
    ``sleep_fn`` is injectable so tests run in milliseconds.
    """
    if ready_retries < 0:
        raise ValueError(f"ready_retries must be >= 0, got {ready_retries}")
    warmup = list(warmup_prompt_ids)
    if not warmup:
        raise ValueError("warmup_prompt_ids must hold at least one token: readiness is proven by sampling")
    if existing_weights_path is not None:
        if not existing_weights_path or service_client is None or not sampler_base_model:
            raise ValueError("existing_weights_path needs service_client and sampler_base_model: the saved "
                             "weights are deployed under that name through service_client, with no new export")
    elif sampler_base_model is not None and (service_client is None or not save_name):
        raise ValueError("sampler_base_model needs service_client and save_name: the export is then saved under "
                         "save_name and deployed through service_client")
    label = "" if policy_version is None else f" (policy v{policy_version})"
    started = time.monotonic()
    if sampler_base_model is None:
        sampler = await call_async(trainer.save_weights_and_get_sampler_async(), timeout_s=save_timeout_s,
                                   what=f"save_weights_and_get_sampler{label}")
        saved = time.monotonic()
    else:
        path, saved = existing_weights_path, started  # weights that are saved already: no export, save_s is 0
        if path is None:
            path = await save_weights_only(trainer, save_name, ttl_seconds=SAMPLER_EXPORT_TTL_S,
                                           timeout_s=save_timeout_s)
            saved = time.monotonic()
        sampler = await create_sampler(service_client, base_model=sampler_base_model, model_path=path,
                                       timeout_s=warmup_timeout_s)
    if ready_delay_s > 0:
        await sleep_fn(ready_delay_s)
    for attempt in range(ready_retries + 1):
        try:
            await sample_tokens_async(sampler, warmup, {"max_tokens": 1}, timeout_s=warmup_timeout_s,
                                      stream=stream, stream_retries=0)
            break
        except Exception as exc:
            retryable = (
                is_not_ready_error(exc)
                or isinstance(exc, MintCallTimeoutError)
                or (stream and is_transient_error(exc))
            )
            if not retryable or attempt == ready_retries:
                raise
            if ready_backoff_s > 0:
                await sleep_fn(ready_backoff_s)
    return PublishResult(sampler=sampler, save_s=saved - started, ready_s=time.monotonic() - saved,
                         warmup_attempts=attempt + 1)


# ===== Managed deployments & POST /v1/completions =====


def _extract_error_message(raw: bytes, status: int) -> str:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        payload = None
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str) and err:
            return err
        if isinstance(payload.get("message"), str) and payload["message"]:
            return payload["message"]
    text = raw[:300].decode("utf-8", errors="replace").strip()
    return text or f"HTTP {status}"


def _build_completions_payload(model: str, prompt_ids: Sequence[int], sampling_params: Mapping[str, Any], *,
                               stream: bool) -> dict[str, Any]:
    """Build a strict TITO ``POST /v1/completions`` body matching the live-verified Fleet/SGLang contract."""
    unknown = sorted(set(sampling_params) - COMPLETIONS_ALLOWED_PARAMS)
    if unknown:
        raise TypeError(f"unsupported /v1/completions sampling_params key(s): {', '.join(unknown)}")
    prompt = list(prompt_ids)
    if not prompt or any(type(tok) is not int for tok in prompt):
        raise ValueError("prompt_ids must be a non-empty sequence of integer token ids")
    stop_text = sampling_params.get("stop")
    stop_tokens = sampling_params.get("stop_tokens")
    if stop_text and stop_tokens:
        raise ValueError("pass stop or stop_tokens, not both")

    max_tokens_raw = sampling_params.get("max_tokens")
    max_tokens = 512 if max_tokens_raw is None else max_tokens_raw
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError(f"max_tokens must be a positive integer, got {max_tokens!r}")

    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "no_stop_trim": True,
        "logprobs": 0,
        "return_token_ids": True,
        "stream": bool(stream),
    }
    for key in ("temperature", "top_p"):
        value = sampling_params.get(key)
        if value is not None:
            fval = float(value)
            if not math.isfinite(fval):
                raise ValueError(f"{key} must be finite, got {value!r}")
            payload[key] = fval
    top_k = sampling_params.get("top_k")
    if top_k is not None:
        if type(top_k) is not int:
            raise ValueError(f"top_k must be an integer, got {top_k!r}")
        if top_k > 0:
            payload["top_k"] = top_k
    seed = sampling_params.get("seed")
    if seed is not None:
        if type(seed) is not int:
            raise ValueError(f"seed must be an integer, got {seed!r}")
        payload["seed"] = seed
    if stop_tokens:
        stop_ids = list(stop_tokens)
        if any(type(tok) is not int for tok in stop_ids):
            raise ValueError("stop_tokens must hold integer token ids only")
        payload["stop_token_ids"] = stop_ids
    elif stop_text:
        payload["stop"] = list(stop_text) if not isinstance(stop_text, str) else stop_text
    return payload


def _cached_tokens_from_usage(usage: Any) -> int:
    if not isinstance(usage, Mapping):
        return 0
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, Mapping):
        return 0
    val = details.get("cached_tokens")
    return int(val) if isinstance(val, int) and not isinstance(val, bool) and val >= 0 else 0


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        val = float(header_value.strip())
    except ValueError:
        return None
    return val if math.isfinite(val) and val >= 0 else None


def _parse_finite_logprob(lp: Any, *, where: str) -> float:
    if lp is None or isinstance(lp, bool) or not isinstance(lp, int | float):
        raise ValueError(f"{where} contains invalid logprob {lp!r}")
    val = float(lp)
    if not math.isfinite(val):
        raise ValueError(f"{where} contains non-finite logprob {lp!r}")
    return val


def _parse_completions_non_stream(body: Any, *, latency_s: float, request_id: str | None) -> SampledTokens:
    if not isinstance(body, Mapping):
        raise ValueError("completions response must be a JSON object")
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise ValueError("completions response missing choices[0]")
    choice = choices[0]
    raw_ids = choice.get("token_ids")
    if not isinstance(raw_ids, list):
        raise ValueError("completions response missing choices[0].token_ids (return_token_ids=true required)")
    lp_obj = choice.get("logprobs")
    raw_lps = lp_obj.get("token_logprobs") if isinstance(lp_obj, Mapping) else None
    if not isinstance(raw_lps, list) or len(raw_lps) != len(raw_ids):
        raise ValueError(
            f"completions response token_logprobs length mismatch ({len(raw_ids)} tokens, "
            f"{'missing' if not isinstance(raw_lps, list) else len(raw_lps)} logprobs)"
        )
    tokens: list[int] = []
    logprobs: list[float] = []
    for tok, lp in zip(raw_ids, raw_lps, strict=True):
        if type(tok) is not int:
            raise ValueError(f"completions response contains non-integer token id {tok!r}")
        tokens.append(tok)
        logprobs.append(_parse_finite_logprob(lp, where="completions response"))
    finish_reason = choice.get("finish_reason")
    if finish_reason not in ("stop", "length"):
        raise ValueError(f"completions response invalid finish_reason {finish_reason!r}")
    return SampledTokens(
        tokens=tokens,
        logprobs=logprobs,
        stop_reason=str(finish_reason),
        prompt_cache_hit_tokens=_cached_tokens_from_usage(body.get("usage")),
        latency_s=latency_s,
        request_id=request_id,
    )


def _apply_completions_sse_frame(
    frame: Any, tokens: list[int], logprobs: list[float], *, finish_reason: str | None,
    cached_tokens: int, request_id: str | None,
) -> tuple[str | None, int]:
    if not isinstance(frame, Mapping):
        raise ValueError("completions SSE frame must be a JSON object")
    if "error" in frame and not frame.get("choices"):
        err = frame["error"]
        err_type = err.get("type") if isinstance(err, Mapping) else None
        err_msg = str(err.get("message") or err) if isinstance(err, Mapping) else str(err)
        status = 400 if err_type == "invalid_request_error" else 502
        raise CompletionsAPIError(err_msg, status=status, request_id=request_id)
    if isinstance(frame.get("usage"), Mapping):
        cached_tokens = _cached_tokens_from_usage(frame["usage"])
    choices = frame.get("choices")
    if not choices:
        return finish_reason, cached_tokens
    if not isinstance(choices, list) or not isinstance(choices[0], Mapping):
        raise ValueError("completions SSE frame has malformed choices")
    choice = choices[0]
    raw_ids = choice.get("token_ids")
    lp_obj = choice.get("logprobs")
    raw_lps = lp_obj.get("token_logprobs") if isinstance(lp_obj, Mapping) else None
    delta_ids = [] if raw_ids is None else raw_ids
    delta_lps = [] if raw_lps is None else raw_lps
    if not isinstance(delta_ids, list) or not isinstance(delta_lps, list):
        raise ValueError("completions SSE frame has malformed token_ids/token_logprobs")
    if len(delta_ids) != len(delta_lps):
        raise ValueError(
            f"completions SSE chunk mismatch: {len(delta_ids)} token_ids vs {len(delta_lps)} token_logprobs"
        )
    if delta_ids:
        if finish_reason is not None:
            raise ValueError("completions SSE received tokens after finish_reason")
        for tok, lp in zip(delta_ids, delta_lps, strict=True):
            if type(tok) is not int:
                raise ValueError(f"completions SSE non-integer token id {tok!r}")
            tokens.append(tok)
            logprobs.append(_parse_finite_logprob(lp, where="completions SSE"))
    fr = choice.get("finish_reason")
    if fr is not None:
        if finish_reason is not None:
            raise ValueError("completions SSE duplicate finish_reason")
        if fr not in ("stop", "length"):
            raise ValueError(f"completions SSE invalid finish_reason {fr!r}")
        finish_reason = str(fr)
    return finish_reason, cached_tokens


class DeploymentSampler:
    """Strict TITO sampler targeting a managed deployment on ``POST <origin>/v1/completions``.

    Satisfies ``protocols.Sampler`` and dispatches seamlessly through ``sample_tokens_async``.
    Holds its own lazily-created ``httpx.AsyncClient`` connection pool; call ``await aclose()``
    when the deployment is retired.
    """

    def __init__(
        self, *, origin: str, api_key: str, public_model_id: str, deployment_id: str | None = None,
        artifact_id: str | None = None, max_connections: int = DEFAULT_COMPLETIONS_MAX_CONNECTIONS,
        stream_idle_timeout_s: float = DEFAULT_STREAM_IDLE_TIMEOUT_S, http_client: Any = None,
    ):
        if not origin or not origin.strip():
            raise ValueError("DeploymentSampler requires a non-empty origin URL")
        if not api_key or not api_key.strip():
            raise ValueError("DeploymentSampler requires a non-empty api_key")
        if not public_model_id or not public_model_id.strip():
            raise ValueError("DeploymentSampler requires a non-empty public_model_id")
        self.origin = origin.strip().rstrip("/")
        self._api_key = api_key.strip()
        self.public_model_id = public_model_id.strip()
        self.deployment_id = deployment_id
        self.artifact_id = artifact_id
        self.max_connections = max(1, int(max_connections))
        self.stream_idle_timeout_s = float(stream_idle_timeout_s)
        self._http = http_client
        self._owns_http = http_client is None
        self.closed = False

    def __repr__(self) -> str:
        return (
            f"DeploymentSampler(public_model_id={self.public_model_id!r}, "
            f"deployment_id={self.deployment_id!r}, closed={self.closed})"
        )

    def _ensure_http(self) -> Any:
        if self.closed:
            raise RuntimeError(f"DeploymentSampler for {self.public_model_id} is closed")
        if self._http is None:
            import httpx  # lazy: kept out of module import time by test_layering.py

            self._http = httpx.AsyncClient(
                base_url=self.origin,
                limits=httpx.Limits(
                    max_connections=self.max_connections,
                    max_keepalive_connections=min(64, self.max_connections),
                ),
                timeout=httpx.Timeout(connect=30.0, read=self.stream_idle_timeout_s, write=30.0, pool=60.0),
                follow_redirects=False,
                trust_env=False,
            )
            self._owns_http = True
        return self._http

    async def aclose(self) -> None:
        self.closed = True
        http, self._http = self._http, None
        if http is not None and self._owns_http:
            await http.aclose()

    def _headers(self, *, stream: bool) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
            "User-Agent": "mind-recursive-python/mint-cookbook",
        }

    async def _sample_once(self, payload: dict[str, Any], *, stream: bool, remaining_s: float,
                           total_timeout_s: float, started: float) -> SampledTokens:
        http = self._ensure_http()
        headers = self._headers(stream=stream)
        try:
            async with asyncio.timeout(remaining_s) as deadline:
                if not stream:
                    import httpx

                    post_timeout = httpx.Timeout(remaining_s, connect=min(30.0, remaining_s))
                    resp = await http.post("/v1/completions", json=payload, headers=headers, timeout=post_timeout)
                    request_id = resp.headers.get("x-request-id")
                    if resp.status_code != 200:
                        raise CompletionsAPIError(
                            _extract_error_message(resp.content, resp.status_code),
                            status=resp.status_code, request_id=request_id,
                            retry_after=_parse_retry_after(resp.headers.get("retry-after")),
                        )
                    try:
                        body = resp.json()
                    except ValueError as exc:
                        raise ValueError("completions response is not valid JSON") from exc
                    return _parse_completions_non_stream(
                        body, latency_s=time.monotonic() - started, request_id=request_id,
                    )

                tokens: list[int] = []
                logprobs: list[float] = []
                finish_reason: str | None = None
                cached_tokens = 0
                seen_done = False
                async with http.stream("POST", "/v1/completions", json=payload, headers=headers) as resp:
                    request_id = resp.headers.get("x-request-id")
                    if resp.status_code != 200:
                        raw = await resp.aread()
                        raise CompletionsAPIError(
                            _extract_error_message(raw, resp.status_code),
                            status=resp.status_code, request_id=request_id,
                            retry_after=_parse_retry_after(resp.headers.get("retry-after")),
                        )
                    buf: list[str] = []

                    def flush_event() -> bool:
                        nonlocal finish_reason, cached_tokens, seen_done
                        if not buf:
                            return False
                        data = "\n".join(buf).strip()
                        buf.clear()
                        if not data:
                            return False
                        if data == "[DONE]":
                            seen_done = True
                            return True
                        try:
                            frame = json.loads(data)
                        except ValueError as exc:
                            raise ValueError(f"completions SSE chunk is not valid JSON: {data[:120]!r}") from exc
                        finish_reason, cached_tokens = _apply_completions_sse_frame(
                            frame, tokens, logprobs, finish_reason=finish_reason,
                            cached_tokens=cached_tokens, request_id=request_id,
                        )
                        return False

                    async with contextlib.aclosing(resp.aiter_lines()) as lines:
                        async for line in lines:
                            if line == "":
                                if flush_event():
                                    break
                                continue
                            if line.startswith("data:"):
                                piece = line[5:]
                                if piece.startswith(" "):
                                    piece = piece[1:]
                                buf.append(piece)
                    if not seen_done and buf:
                        flush_event()

                if not seen_done:
                    raise StreamTruncatedError(
                        "completions stream ended before [DONE]", request_id=request_id,
                    )
                if finish_reason is None:
                    raise StreamTruncatedError(
                        "completions stream ended without finish_reason", request_id=request_id,
                    )
                return SampledTokens(
                    tokens=tokens,
                    logprobs=logprobs,
                    stop_reason=finish_reason,
                    prompt_cache_hit_tokens=cached_tokens,
                    latency_s=time.monotonic() - started,
                    request_id=request_id,
                )
        except TimeoutError as exc:
            if deadline.expired():
                raise MintCallTimeoutError(f"sample did not return within {total_timeout_s:g} s") from exc
            raise

    async def sample_completions_async(
        self, prompt_ids: Sequence[int], sampling_params: Mapping[str, Any], *,
        topk_sample_logprobs: int = 0, timeout_s: float = DEFAULT_SAMPLE_TIMEOUT_S,
        stream: bool = True, stream_retries: int = DEFAULT_STREAM_RETRIES,
    ) -> SampledTokens:
        if topk_sample_logprobs > 0:
            raise _sdk().ConfigurationError(
                "/v1/completions top_logprobs returns decoded text keys rather than integer token IDs and "
                "cannot supply topk_sample_logprobs (needed by score_centering); use rollout backend 'generate' "
                "or 'asample'"
            )
        payload = _build_completions_payload(self.public_model_id, prompt_ids, sampling_params, stream=stream)
        started = time.monotonic()
        deadline_at = started + timeout_s
        for attempt in range(stream_retries + 1):
            remaining_s = deadline_at - time.monotonic()
            if remaining_s <= 0:
                raise MintCallTimeoutError(f"sample did not return within {timeout_s:g} s")
            try:
                return await self._sample_once(
                    payload, stream=stream, remaining_s=remaining_s,
                    total_timeout_s=timeout_s, started=started,
                )
            except MintCallTimeoutError:
                raise
            except Exception as exc:
                _annotate_sdk_error(exc, what="completions_sample")
                if attempt >= stream_retries or not is_transient_error(exc):
                    raise
                remaining_s = deadline_at - time.monotonic()
                if remaining_s <= 0:
                    raise MintCallTimeoutError(f"sample did not return within {timeout_s:g} s") from exc
                retry_after = getattr(exc, "retry_after", None)
                if isinstance(retry_after, int | float) and math.isfinite(retry_after) and retry_after >= 0:
                    if retry_after >= remaining_s:
                        raise MintCallTimeoutError(f"sample did not return within {timeout_s:g} s") from exc
                    delay = float(retry_after)
                else:
                    delay = min(
                        _STREAM_RETRY_BACKOFF_S * (2 ** attempt),
                        _STREAM_RETRY_BACKOFF_CAP_S,
                        remaining_s * 0.5,
                    )
                if delay > 0:
                    await asyncio.sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    async def sample_async(self, prompt: Any, num_samples: int = 1, sampling_params: Any = None, *,
                           topk_sample_logprobs: int = 0) -> Any:
        """Structural ``protocols.Sampler`` compatibility helper (delegates to ``sample_completions_async``)."""
        if num_samples != 1:
            raise ValueError(f"DeploymentSampler.sample_async supports num_samples=1, got {num_samples}")
        ids = [int(t) for t in (prompt.to_ints() if hasattr(prompt, "to_ints") else prompt)]
        params: dict[str, Any] = {}
        if isinstance(sampling_params, Mapping):
            params = dict(sampling_params)
        elif sampling_params is not None:
            for key in COMPLETIONS_ALLOWED_PARAMS:
                val = getattr(sampling_params, key, None)
                if val is not None:
                    params[key] = val
        sampled = await self.sample_completions_async(
            ids, params, topk_sample_logprobs=topk_sample_logprobs, stream=False,
        )

        @dataclass
        class _Seq:
            tokens: list[int]
            logprobs: list[float]
            stop_reason: str
            topk_logprobs: Any = None

        @dataclass
        class _Resp:
            sequences: list[_Seq]
            prompt_cache_hit_tokens: int

        return _Resp(
            sequences=[_Seq(sampled.tokens, sampled.logprobs, sampled.stop_reason)],
            prompt_cache_hit_tokens=sampled.prompt_cache_hit_tokens,
        )


@dataclass(frozen=True)
class DeploymentHandle:
    """One active managed deployment paired with its ``DeploymentSampler``."""

    deployment_id: str
    artifact_id: str
    public_model_id: str
    sampler: Any
    weights_path: str | None = None
    display_name: str | None = None


def _is_deployment_missing_error(exc: BaseException) -> bool:
    if isinstance(exc, LookupError):
        return True
    status = getattr(exc, "status", None)
    if status == 404:
        return True
    code = getattr(exc, "code", None)
    if code == DEPLOYMENT_NOT_FOUND_CODE or str(code) == str(DEPLOYMENT_NOT_FOUND_CODE):
        return True
    return f"code={DEPLOYMENT_NOT_FOUND_CODE}" in str(exc) or f" {DEPLOYMENT_NOT_FOUND_CODE} " in str(exc)


def _is_cleanup_pending_error(exc: BaseException) -> bool:
    code = getattr(exc, "code", None)
    if code == DEPLOYMENT_CLEANUP_PENDING_CODE or str(code) == str(DEPLOYMENT_CLEANUP_PENDING_CODE):
        return True
    return f"code={DEPLOYMENT_CLEANUP_PENDING_CODE}" in str(exc)


def _retry_save_name(*, save_name: str | None, existing_weights_path: str | None,
                     display_name: str | None, policy_version: int | None) -> str:
    base = (save_name or "").strip()
    if not base and existing_weights_path:
        tail = existing_weights_path.rstrip("/").rsplit("/", 1)[-1].strip()
        if tail and not tail.startswith("ephemeral"):
            base = tail
    if not base and display_name:
        base = display_name.strip()
    if not base:
        base = f"policy-v{policy_version}" if policy_version is not None else "sampler"
    if base.startswith("ephemeral"):
        base = f"reexport-{base}"
    return f"{base}-retry1"


async def find_sampler_artifact_async(
    user_client: Any, *, uri: str, name: str | None = None,
    timeout_s: float = DEFAULT_ARTIFACT_LOOKUP_TIMEOUT_S, poll_interval_s: float = 1.0,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> Any:
    """Resolve the ``kind='sampler'`` ``Artifact`` strictly matching ``save_weights_only``'s ``mint://`` URI."""
    deadline = time.monotonic() + timeout_s
    page_size = 100
    while True:
        page = 1
        seen = 0
        while True:
            if time.monotonic() >= deadline:
                raise MintCallTimeoutError(
                    f"sampler artifact for {uri!r} did not appear in artifacts.list within {timeout_s:g} s"
                )
            list_kwargs: dict[str, Any] = {"kind": "sampler", "page": page, "page_size": page_size}
            if name:
                list_kwargs["keyword"] = name
            result = await asyncio.to_thread(user_client.artifacts.list, **list_kwargs)
            items = list(getattr(result, "items", result) or [])
            for item in items:
                if item.uri == uri:
                    if getattr(item, "expired", False):
                        raise RuntimeError(f"sampler artifact {item.artifact_id} ({uri}) is expired")
                    if not getattr(item, "deployable", True):
                        raise RuntimeError(f"sampler artifact {item.artifact_id} ({uri}) is not deployable")
                    return item
            seen += len(items)
            total_raw = getattr(result, "total", None)
            total = int(total_raw) if isinstance(total_raw, int) and not isinstance(total_raw, bool) else None
            if not items or len(items) < page_size or (total is not None and seen >= total):
                break
            page += 1
        left = deadline - time.monotonic()
        if left <= 0:
            raise MintCallTimeoutError(
                f"sampler artifact for {uri!r} did not appear in artifacts.list within {timeout_s:g} s"
            )
        await sleep_fn(min(poll_interval_s, left))


async def _find_deployment_by_artifact_async(
    user_client: Any, artifact_id: str, *, active_only: bool = False,
) -> Any | None:
    """Find an existing non-deleted deployment for ``artifact_id`` via ``deployments.list``."""
    page = 1
    page_size = 100
    seen = 0
    while True:
        result = await asyncio.to_thread(user_client.deployments.list, page=page, page_size=page_size)
        items = list(getattr(result, "items", result) or [])
        for dep in items:
            state = getattr(dep, "state", None)
            if getattr(dep, "artifact_id", None) != artifact_id or state == "deleting":
                continue
            if active_only and state not in ("pending", "ready"):
                continue
            return dep
        seen += len(items)
        total_raw = getattr(result, "total", None)
        total = int(total_raw) if isinstance(total_raw, int) and not isinstance(total_raw, bool) else None
        if not items or len(items) < page_size or (total is not None and seen >= total):
            return None
        page += 1


async def _wait_deployment_ready_async(
    user_client: Any, deployment_id: str, *, timeout_s: float, poll_interval_s: float,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> Any:
    """Poll ``deployments.get`` until ``state == 'ready'`` (and ``route_ready`` if exposed), failing fast on
    ``failed`` / ``stopped`` / ``deleting`` / ``unknown``."""
    deadline = time.monotonic() + timeout_s
    while True:
        dep = await asyncio.to_thread(user_client.deployments.get, deployment_id)
        state = getattr(dep, "state", None)
        if state in DEPLOYMENT_TERMINAL_FAILURE_STATES:
            raw = getattr(dep, "raw", None)
            fleet_state: str | None = None
            last_error: str | None = None
            details: list[str] = []
            if isinstance(raw, Mapping):
                raw_fleet_state = raw.get("fleet_state")
                if isinstance(raw_fleet_state, str) and raw_fleet_state.strip():
                    fleet_state = raw_fleet_state.strip()
                    details.append(f"fleet_state={fleet_state!r}")
                raw_last_error = raw.get("last_error")
                if isinstance(raw_last_error, str) and raw_last_error.strip():
                    last_error = raw_last_error.strip()
                    details.append(f"last_error={last_error!r}")
            suffix = f" ({', '.join(details)})" if details else ""
            msg = f"deployment {deployment_id} entered terminal state {state!r} while waiting for ready{suffix}"
            if state == "failed":
                raise _DeploymentStartupFailedError(
                    msg, deployment_id=deployment_id, fleet_state=fleet_state, last_error=last_error,
                )
            raise RuntimeError(msg)
        if state == "ready":
            pub = getattr(dep, "public_model_id", None)
            route_ready = getattr(dep, "route_ready", True)
            if isinstance(pub, str) and pub.strip() and route_ready is not False:
                return dep
        left = deadline - time.monotonic()
        if left <= 0:
            raise MintCallTimeoutError(
                f"deployment {deployment_id} did not reach ready within {timeout_s:g} s (last state={state!r})"
            )
        await sleep_fn(min(poll_interval_s, left))


async def _stop_and_delete_deployment_async(
    user_client: Any, deployment_id: str, *, stop_timeout_s: float = DEFAULT_STOP_TIMEOUT_S,
    poll_interval_s: float = DEFAULT_STOP_POLL_INTERVAL_S,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> str:
    """Two-stage deployment cleanup handling ``pending`` / ``ready`` / ``stopped`` / ``failed`` / ``unknown``."""
    try:
        dep = await asyncio.to_thread(user_client.deployments.get, deployment_id)
    except Exception as exc:
        if _is_deployment_missing_error(exc):
            return "already_deleted"
        raise

    state = getattr(dep, "state", None)
    if state == "deleting":
        return "deleting"
    if state not in DEPLOYMENT_DELETE_DIRECT_STATES:
        try:
            stopped = await asyncio.to_thread(user_client.deployments.stop, deployment_id)
        except Exception as exc:
            if _is_deployment_missing_error(exc):
                return "already_deleted"
            raise
        cur_state = getattr(stopped, "state", None)
        if cur_state not in (*DEPLOYMENT_DELETE_DIRECT_STATES, "deleting"):
            deadline = time.monotonic() + stop_timeout_s
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise MintCallTimeoutError(
                        f"deployment {deployment_id} did not stop within {stop_timeout_s:g} s "
                        f"(last state={cur_state!r})"
                    )
                await sleep_fn(min(poll_interval_s, left))
                try:
                    polled = await asyncio.to_thread(user_client.deployments.get, deployment_id)
                except Exception as exc:
                    if _is_deployment_missing_error(exc):
                        return "already_deleted"
                    raise
                cur_state = getattr(polled, "state", None)
                if cur_state == "deleting":
                    return "deleting"
                if cur_state in DEPLOYMENT_DELETE_DIRECT_STATES:
                    break
        elif cur_state == "deleting":
            return "deleting"

    try:
        await asyncio.to_thread(user_client.deployments.delete, deployment_id)
    except Exception as exc:
        if _is_deployment_missing_error(exc):
            return "already_deleted"
        raise
    return "deleted"


def _write_deployment_ledger(
    path: Path, entries: Mapping[str, Mapping[str, Any]],
    pending_artifacts: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    owned_entries = [entry for entry in entries.values() if entry.get("owned", True)]
    pending_list = list((pending_artifacts or {}).values())
    if not owned_entries and not pending_list:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    body: dict[str, Any] = {"deployments": owned_entries}
    if pending_list:
        body["pending_artifacts"] = pending_list
    payload = json.dumps(body, indent=2, sort_keys=True) + "\n"
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def has_orphan_deployments(state_file: str | Path) -> bool:
    """True when ``state_file`` exists and records at least one live deployment or pending create intent."""
    path = Path(state_file)
    if not path.is_file():
        return False
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    if not isinstance(raw, dict):
        return False
    deps = raw.get("deployments") or []
    pending = raw.get("pending_artifacts") or []
    return bool(deps or pending)


class DeploymentLifecycleManager:
    """Tracks every managed deployment a run creates and guarantees uninterruptible teardown on exit.

    Hard anti-leak invariants:
    - Before calling ``deployments.create``, the ``artifact_id`` intent is persisted with ``os.fsync``
      to ``state_file`` (``pending_artifacts``) and the ``create`` call itself runs under
      ``_await_uninterruptible`` so mid-create cancellation or a lost response is reconciled and cleaned up.
    - Teardown polls ``deployments.get`` directly (handling ``failed`` / ``unknown`` terminal states without
      waiting 300 s / 1200 s), runs concurrently under ``_await_uninterruptible``, deletes registered temp
      artifacts before closing ``UserClient``, and raises/annotates ``DeploymentCleanupError`` if any
      deployment cannot be stopped and deleted.
    - Pre-existing deployments already running for the same ``artifact_id`` are marked ``owned=False`` so
      a concurrent ``--eval-only`` run never stops or deletes another run's live deployment.
    """

    def __init__(
        self, user_client: Any, *, endpoint: EndpointConfig | None = None, origin: str | None = None,
        state_file: str | Path | None = None, sampler_factory: Callable[..., Any] | None = None,
        max_connections: int = DEFAULT_COMPLETIONS_MAX_CONNECTIONS,
        poll_interval_s: float = DEFAULT_DEPLOY_POLL_INTERVAL_S,
        stop_timeout_s: float = DEFAULT_STOP_TIMEOUT_S,
        stop_poll_interval_s: float = DEFAULT_STOP_POLL_INTERVAL_S,
        create_retries: int = DEFAULT_DEPLOY_CREATE_RETRIES,
        create_retry_delay_s: float = DEFAULT_DEPLOY_CREATE_RETRY_DELAY_S,
        cleanup_pending_retries: int = DEFAULT_CLEANUP_PENDING_RETRIES,
        cleanup_pending_delay_s: float = DEFAULT_CLEANUP_PENDING_DELAY_S,
        owns_user_client: bool = False,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        if isinstance(create_retries, bool) or not isinstance(create_retries, int) or create_retries < 0:
            raise ValueError(f"create_retries must be a non-negative integer, got {create_retries!r}")
        if (
            isinstance(create_retry_delay_s, bool)
            or not isinstance(create_retry_delay_s, int | float)
            or not math.isfinite(create_retry_delay_s)
            or create_retry_delay_s < 0
        ):
            raise ValueError(f"create_retry_delay_s must be a non-negative finite float, got {create_retry_delay_s!r}")
        if (
            isinstance(cleanup_pending_retries, bool)
            or not isinstance(cleanup_pending_retries, int)
            or cleanup_pending_retries < 0
        ):
            raise ValueError(
                f"cleanup_pending_retries must be a non-negative integer, got {cleanup_pending_retries!r}"
            )
        if (
            isinstance(cleanup_pending_delay_s, bool)
            or not isinstance(cleanup_pending_delay_s, int | float)
            or not math.isfinite(cleanup_pending_delay_s)
            or cleanup_pending_delay_s < 0
        ):
            raise ValueError(
                f"cleanup_pending_delay_s must be a non-negative finite float, got {cleanup_pending_delay_s!r}"
            )
        self.user_client = user_client
        self._endpoint = endpoint
        self._origin = origin
        self.state_file = Path(state_file) if state_file is not None else None
        self._sampler_factory = sampler_factory
        self._max_connections = max_connections
        self._poll_interval_s = poll_interval_s
        self._stop_timeout_s = stop_timeout_s
        self._stop_poll_interval_s = stop_poll_interval_s
        self._create_retries = create_retries
        self._create_retry_delay_s = float(create_retry_delay_s)
        self._cleanup_pending_retries = cleanup_pending_retries
        self._cleanup_pending_delay_s = float(cleanup_pending_delay_s)
        self._owns_user_client = owns_user_client
        self._sleep_fn = sleep_fn
        self._tracked: dict[str, dict[str, Any]] = {}
        self._pending_artifacts: dict[str, dict[str, Any]] = {}
        self._samplers: dict[str, Any] = {}
        self._temp_artifacts: list[str] = []
        self._closed = False

    @property
    def active_deployment_ids(self) -> tuple[str, ...]:
        return tuple(self._tracked)

    def register_temp_artifact(self, artifact_id: str) -> None:
        """Schedule ``artifact_id`` for deletion after deployments stop and before ``UserClient.close()``."""
        if artifact_id and artifact_id not in self._temp_artifacts:
            self._temp_artifacts.append(artifact_id)

    def _flush_ledger(self) -> None:
        if self.state_file is not None:
            _write_deployment_ledger(self.state_file, self._tracked, self._pending_artifacts)

    def _build_sampler(self, *, deployment_id: str, public_model_id: str, artifact_id: str) -> Any:
        if self._sampler_factory is not None:
            return self._sampler_factory(
                deployment_id=deployment_id, public_model_id=public_model_id, artifact_id=artifact_id,
            )
        maker = getattr(self.user_client, "make_deployment_sampler", None)
        if callable(maker):
            return maker(
                deployment_id=deployment_id, public_model_id=public_model_id, artifact_id=artifact_id,
            )
        ep = self._endpoint or EndpointConfig.from_env()
        origin = self._origin or resolve_relay_origin(ep, self.user_client)
        return DeploymentSampler(
            origin=origin, api_key=ep.api_key, public_model_id=public_model_id,
            deployment_id=deployment_id, artifact_id=artifact_id, max_connections=self._max_connections,
        )

    async def __aenter__(self) -> DeploymentLifecycleManager:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        results = await _await_uninterruptible(self._aclose_inner())
        failures = {dep_id: res for dep_id, res in results if isinstance(res, BaseException)}
        if failures:
            err = DeploymentCleanupError(failures, state_file=self.state_file)
            print(f"[mint-cookbook] WARNING: {err}", file=sys.stderr, flush=True)
            if self.state_file is not None:
                print(
                    f"[mint-cookbook] recover with: --cleanup-deployments {self.state_file}",
                    file=sys.stderr, flush=True,
                )
            if exc is None:
                raise err
            exc.add_note(str(err))

    async def _reconcile_pending_artifact(self, artifact_id: str) -> str | None:
        """Check whether a create that failed or was interrupted actually materialized on the server."""
        found = await _find_deployment_by_artifact_async(self.user_client, artifact_id)
        pending = self._pending_artifacts.pop(artifact_id, None)
        if found is None:
            self._flush_ledger()
            return None
        dep_id = str(found.deployment_id)
        if dep_id not in self._tracked:
            self._tracked[dep_id] = {
                "deployment_id": dep_id,
                "artifact_id": artifact_id,
                "display_name": (pending or {}).get("display_name") or getattr(found, "display_name", None),
                "public_model_id": getattr(found, "public_model_id", None),
                "weights_path": (pending or {}).get("weights_path"),
                "status": str(getattr(found, "state", None) or "pending"),
                "owned": True,
                "created_at": time.time(),
            }
        self._flush_ledger()
        return dep_id

    async def deploy_artifact(
        self, artifact_id: str, *, display_name: str | None = None, weights_path: str | None = None,
        ready_timeout_s: float = DEFAULT_WARMUP_TIMEOUT_S, warmup_prompt_ids: Sequence[int] | None = None,
        warmup_timeout_s: float = DEFAULT_WARMUP_TIMEOUT_S, ready_delay_s: float = 0.0,
        ready_retries: int = 4, ready_backoff_s: float = 2.0, stream: bool = True,
        create_retries: int | None = None, create_retry_delay_s: float | None = None,
    ) -> tuple[DeploymentHandle, float, int]:
        if ready_retries < 0:
            raise ValueError(f"ready_retries must be >= 0, got {ready_retries}")
        max_create_retries = self._create_retries if create_retries is None else create_retries
        if isinstance(max_create_retries, bool) or not isinstance(max_create_retries, int) or max_create_retries < 0:
            raise ValueError(f"create_retries must be a non-negative integer, got {max_create_retries!r}")
        raw_retry_delay = self._create_retry_delay_s if create_retry_delay_s is None else create_retry_delay_s
        if (
            isinstance(raw_retry_delay, bool)
            or not isinstance(raw_retry_delay, int | float)
            or not math.isfinite(raw_retry_delay)
            or raw_retry_delay < 0
        ):
            raise ValueError(f"create_retry_delay_s must be a non-negative finite float, got {raw_retry_delay!r}")
        retry_delay_s = float(raw_retry_delay)
        started = time.monotonic()

        async def _create_and_record() -> str:
            created = await asyncio.to_thread(
                self.user_client.deployments.create, artifact_id=artifact_id, display_name=display_name,
            )
            created_id = str(created.deployment_id)
            if not created_id:
                raise RuntimeError(f"deployments.create({artifact_id!r}) returned no deployment_id")
            self._pending_artifacts.pop(artifact_id, None)
            self._tracked[created_id] = {
                "deployment_id": created_id,
                "artifact_id": artifact_id,
                "display_name": display_name,
                "public_model_id": getattr(created, "public_model_id", None),
                "weights_path": weights_path,
                "status": str(getattr(created, "state", None) or "pending"),
                "owned": True,
                "created_at": time.time(),
            }
            self._flush_ledger()
            return created_id

        # P2-7: check if another run already has a live deployment for this artifact so we never stop/delete it.
        preexisting = await _find_deployment_by_artifact_async(self.user_client, artifact_id, active_only=True)
        dep_id: str | None = None
        ready_dep: Any = None
        owned = True

        if preexisting is not None and str(preexisting.deployment_id) not in self._tracked:
            dep_id = str(preexisting.deployment_id)
            owned = False
            self._tracked[dep_id] = {
                "deployment_id": dep_id,
                "artifact_id": artifact_id,
                "display_name": getattr(preexisting, "display_name", None) or display_name,
                "public_model_id": getattr(preexisting, "public_model_id", None),
                "weights_path": weights_path,
                "status": str(getattr(preexisting, "state", None) or "pending"),
                "owned": False,
                "created_at": time.time(),
            }
        else:
            owned = True
            # P0-2: persist create intent BEFORE the POST so mid-create cancel or lost response cannot leak.
            self._pending_artifacts[artifact_id] = {
                "artifact_id": artifact_id,
                "display_name": display_name,
                "weights_path": weights_path,
                "requested_at": time.time(),
            }
            self._flush_ledger()

            for cleanup_attempt in range(self._cleanup_pending_retries + 1):
                try:
                    dep_id = await _await_uninterruptible(_create_and_record())
                    break
                except asyncio.CancelledError:
                    # _create_and_record already completed and registered the deployment (or failed before registering).
                    self._pending_artifacts.pop(artifact_id, None)
                    self._flush_ledger()
                    matched = [
                        k for k, v in self._tracked.items()
                        if v.get("artifact_id") == artifact_id and v.get("owned")
                    ]
                    for mid in matched:
                        with contextlib.suppress(Exception):
                            await _await_uninterruptible(self._retire_inner(mid))
                    raise
                except Exception as exc:
                    if _is_cleanup_pending_error(exc):
                        remaining_s = ready_timeout_s - (time.monotonic() - started)
                        if cleanup_attempt < self._cleanup_pending_retries and remaining_s > 0:
                            wait_s = min(self._cleanup_pending_delay_s, remaining_s)
                            print(
                                f"[mint-cookbook] WARNING: deployments.create blocked by pending cleanup "
                                f"(code={DEPLOYMENT_CLEANUP_PENDING_CODE}, "
                                f"attempt {cleanup_attempt + 1}/{self._cleanup_pending_retries}, "
                                f"artifact_id={artifact_id}); retrying in {wait_s:g}s",
                                file=sys.stderr, flush=True,
                            )
                            try:
                                if wait_s > 0:
                                    await self._sleep_fn(wait_s)
                            except BaseException:
                                self._pending_artifacts.pop(artifact_id, None)
                                self._flush_ledger()
                                raise
                            continue
                        self._pending_artifacts.pop(artifact_id, None)
                        self._flush_ledger()
                        raise
                    # Lost response / timeout: reconcile via deployments.list and retire if server created it.
                    with contextlib.suppress(Exception):
                        found_id = await _await_uninterruptible(self._reconcile_pending_artifact(artifact_id))
                        if found_id is not None:
                            await _await_uninterruptible(self._retire_inner(found_id))
                    raise
                except BaseException:
                    with contextlib.suppress(Exception):
                        found_id = await _await_uninterruptible(self._reconcile_pending_artifact(artifact_id))
                        if found_id is not None:
                            await _await_uninterruptible(self._retire_inner(found_id))
                    raise

        assert dep_id is not None
        for attempt in range(max_create_retries + 1):
            try:
                ready_dep = await _wait_deployment_ready_async(
                    self.user_client, dep_id, timeout_s=ready_timeout_s,
                    poll_interval_s=self._poll_interval_s, sleep_fn=self._sleep_fn,
                )
                break
            except _DeploymentStartupFailedError as exc:
                if not owned or attempt >= max_create_retries:
                    if owned:
                        await _await_uninterruptible(self.retire(dep_id))
                    else:
                        await self._close_unowned(dep_id)
                    raise
                delay = retry_delay_s * (attempt + 1)
                detail_parts = [f"deployment_id={dep_id}"]
                if exc.fleet_state:
                    detail_parts.append(f"fleet_state={exc.fleet_state!r}")
                if exc.last_error:
                    detail_parts.append(f"last_error={exc.last_error!r}")
                print(
                    f"[mint-cookbook] WARNING: deployment startup failed "
                    f"(attempt {attempt + 1}/{max_create_retries + 1}, {', '.join(detail_parts)}); "
                    f"restarting in-place via deployments.start in {delay:g}s",
                    file=sys.stderr, flush=True,
                )
                try:
                    if delay > 0:
                        await self._sleep_fn(delay)
                    restarted = await asyncio.to_thread(self.user_client.deployments.start, dep_id)
                    self._tracked[dep_id]["status"] = str(getattr(restarted, "state", None) or "pending")
                    self._flush_ledger()
                except BaseException:
                    with contextlib.suppress(Exception):
                        await _await_uninterruptible(self._retire_inner(dep_id))
                    raise
            except BaseException:
                if owned:
                    with contextlib.suppress(Exception):
                        await _await_uninterruptible(self._retire_inner(dep_id))
                else:
                    await self._close_unowned(dep_id)
                raise

        assert dep_id is not None and ready_dep is not None
        try:
            public_model_id = getattr(ready_dep, "public_model_id", None)
            if not (isinstance(public_model_id, str) and public_model_id.strip()):
                raise RuntimeError(f"deployment {dep_id} reached ready without a public_model_id")
            self._tracked[dep_id]["public_model_id"] = public_model_id
            self._tracked[dep_id]["status"] = "ready"
            self._flush_ledger()

            sampler = self._build_sampler(
                deployment_id=dep_id, public_model_id=public_model_id, artifact_id=artifact_id,
            )
            self._samplers[dep_id] = sampler

            warmup_attempts = 0
            if warmup_prompt_ids is not None:
                warmup = list(warmup_prompt_ids)
                if not warmup:
                    raise ValueError("warmup_prompt_ids must hold at least one token")
                if ready_delay_s > 0:
                    await self._sleep_fn(ready_delay_s)
                for attempt in range(ready_retries + 1):
                    warmup_attempts = attempt + 1
                    try:
                        await sample_tokens_async(
                            sampler, warmup, {"max_tokens": 1}, timeout_s=warmup_timeout_s,
                            stream=stream, stream_retries=0,
                        )
                        break
                    except Exception as exc:
                        # P2-2: during warmup only, relay route propagation can briefly answer 404 Model not found.
                        route_404 = (
                            isinstance(exc, CompletionsAPIError)
                            and exc.status == 404
                            and "model not found" in exc.message.lower()
                        )
                        retryable = isinstance(exc, MintCallTimeoutError) or is_transient_error(exc) or route_404
                        if not retryable or attempt == ready_retries:
                            raise
                        if ready_backoff_s > 0:
                            await self._sleep_fn(ready_backoff_s)

            handle = DeploymentHandle(
                deployment_id=dep_id, artifact_id=artifact_id, public_model_id=public_model_id,
                sampler=sampler, weights_path=weights_path, display_name=display_name,
            )
            return handle, time.monotonic() - started, warmup_attempts
        except BaseException:
            if owned:
                with contextlib.suppress(Exception):
                    await _await_uninterruptible(self._retire_inner(dep_id))
            else:
                await self._close_unowned(dep_id)
            raise

    def mark_retiring(self, deployment_id: str) -> None:
        """Mark a deployment for deferred teardown after its in-flight async rollouts drain."""
        entry = self._tracked.get(deployment_id)
        if entry is not None:
            entry["status"] = "retiring"
            self._flush_ledger()

    async def _close_unowned(self, deployment_id: str) -> str:
        sampler = self._samplers.pop(deployment_id, None)
        if sampler is not None and callable(getattr(sampler, "aclose", None)):
            with contextlib.suppress(Exception):
                await sampler.aclose()
        self._tracked.pop(deployment_id, None)
        self._flush_ledger()
        return "released_unowned"

    async def _retire_inner(self, deployment_id: str) -> str:
        entry = self._tracked.get(deployment_id)
        if entry is not None and not entry.get("owned", True):
            return await self._close_unowned(deployment_id)
        sampler = self._samplers.pop(deployment_id, None)
        if sampler is not None and callable(getattr(sampler, "aclose", None)):
            with contextlib.suppress(Exception):
                await sampler.aclose()
        status = await _stop_and_delete_deployment_async(
            self.user_client, deployment_id,
            stop_timeout_s=self._stop_timeout_s, poll_interval_s=self._stop_poll_interval_s,
            sleep_fn=self._sleep_fn,
        )
        self._tracked.pop(deployment_id, None)
        self._flush_ledger()
        return status

    async def retire(self, deployment_id: str) -> str:
        """Uninterruptibly close the sampler pool and execute ``stop -> wait(stopped) -> delete``."""
        return await _await_uninterruptible(self._retire_inner(deployment_id))

    async def retire_all_except(self, keep_deployment_id: str | None = None) -> list[tuple[str, str]]:
        results: list[tuple[str, str]] = []
        for dep_id in list(self._tracked):
            if dep_id == keep_deployment_id:
                continue
            results.append((dep_id, await self.retire(dep_id)))
        return results

    async def _aclose_inner(self) -> list[tuple[str, str | BaseException]]:
        results: list[tuple[str, str | BaseException]] = []
        # 1. Reconcile any pending create intents before retiring deployments.
        for art_id in list(self._pending_artifacts):
            try:
                await self._reconcile_pending_artifact(art_id)
            except Exception as exc:
                results.append((f"pending:{art_id}", exc))

        # 2. Close any stray samplers not in _tracked, and release unowned entries without remote stop/delete.
        for dep_id in list(self._samplers):
            if dep_id not in self._tracked:
                sampler = self._samplers.pop(dep_id, None)
                if sampler is not None and callable(getattr(sampler, "aclose", None)):
                    with contextlib.suppress(Exception):
                        await sampler.aclose()

        owned_ids: list[str] = []
        for dep_id, entry in list(self._tracked.items()):
            if entry.get("owned", True):
                owned_ids.append(dep_id)
            else:
                results.append((dep_id, await self._close_unowned(dep_id)))

        # 3. Concurrently stop & delete all owned deployments (P0-1).
        if owned_ids:
            print(
                f"[mint-cookbook] cleaning up {len(owned_ids)} managed deployment(s): {', '.join(owned_ids)}",
                file=sys.stderr, flush=True,
            )
            outcomes = await asyncio.gather(
                *(self._retire_inner(dep_id) for dep_id in owned_ids),
                return_exceptions=True,
            )
            ok_count = 0
            for dep_id, outcome in zip(owned_ids, outcomes, strict=True):
                results.append((dep_id, outcome))
                if not isinstance(outcome, BaseException):
                    ok_count += 1
            print(
                f"[mint-cookbook] deployment cleanup finished ({ok_count}/{len(owned_ids)} cleaned)",
                file=sys.stderr, flush=True,
            )

        # 4. Delete registered temporary artifacts BEFORE closing UserClient (P1-3).
        still_referenced = {e.get("artifact_id") for e in self._tracked.values() if e.get("owned", True)}
        for art_id in list(self._temp_artifacts):
            if art_id in still_referenced:
                continue
            try:
                await asyncio.to_thread(self.user_client.artifacts.delete, art_id)
                self._temp_artifacts.remove(art_id)
            except Exception as exc:
                if _is_deployment_missing_error(exc):
                    self._temp_artifacts.remove(art_id)
                else:
                    print(
                        f"[mint-cookbook] WARNING: failed to delete temporary artifact {art_id}: {exc}",
                        file=sys.stderr, flush=True,
                    )

        # 5. Close owned UserClient last.
        if self._owns_user_client and not self._closed:
            self._closed = True
            close_fn = getattr(self.user_client, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(close_fn)
        else:
            self._closed = True
        return results

    async def aclose(self) -> list[tuple[str, str | BaseException]]:
        """Uninterruptibly teardown every owned deployment, delete temp artifacts, and close owned client."""
        return await _await_uninterruptible(self._aclose_inner())


async def publish_deployment_weights(
    trainer: Any, manager: DeploymentLifecycleManager, policy_version: int | None = None, *,
    save_name: str | None = None, existing_weights_path: str | None = None,
    display_name: str | None = None, warmup_prompt_ids: Sequence[int] | None = None,
    ready_delay_s: float = 0.0, ready_retries: int = 4, ready_backoff_s: float = 2.0,
    save_timeout_s: float = DEFAULT_TRAIN_TIMEOUT_S, warmup_timeout_s: float = DEFAULT_WARMUP_TIMEOUT_S,
    artifact_lookup_timeout_s: float = DEFAULT_ARTIFACT_LOOKUP_TIMEOUT_S, stream: bool = True,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> PublishResult:
    """Export trainer weights (or reuse ``existing_weights_path``), deploy them, and return a ready
    ``DeploymentSampler`` wrapped in ``PublishResult``."""
    if existing_weights_path is None and not save_name:
        raise ValueError("publish_deployment_weights requires save_name or existing_weights_path")
    started = time.monotonic()
    if existing_weights_path is not None:
        path = existing_weights_path
        saved = started
    else:
        assert save_name is not None
        path = await save_weights_only(
            trainer, save_name, ttl_seconds=SAMPLER_EXPORT_TTL_S, timeout_s=save_timeout_s,
        )
        saved = time.monotonic()
    save_elapsed = saved - started
    deploy_started = saved
    artifact = await find_sampler_artifact_async(
        manager.user_client, uri=path, name=save_name,
        timeout_s=artifact_lookup_timeout_s, sleep_fn=sleep_fn,
    )
    label = display_name or save_name or (f"policy-v{policy_version}" if policy_version is not None else None)
    try:
        handle, _, warmup_attempts = await manager.deploy_artifact(
            str(artifact.artifact_id), display_name=label, weights_path=path,
            ready_timeout_s=warmup_timeout_s, warmup_prompt_ids=warmup_prompt_ids,
            warmup_timeout_s=warmup_timeout_s, ready_delay_s=ready_delay_s,
            ready_retries=ready_retries, ready_backoff_s=ready_backoff_s, stream=stream,
        )
    except _DeploymentStartupFailedError as exc:
        if trainer is None:
            raise
        retry_name = _retry_save_name(
            save_name=save_name, existing_weights_path=existing_weights_path,
            display_name=display_name, policy_version=policy_version,
        )
        print(
            f"[mint-cookbook] WARNING: deployment startup failed after in-place retries for "
            f"artifact {artifact.artifact_id} ({exc}); re-exporting fresh sampler weights as {retry_name!r}",
            file=sys.stderr, flush=True,
        )
        reexport_started = time.monotonic()
        retry_path = await save_weights_only(
            trainer, retry_name, ttl_seconds=SAMPLER_EXPORT_TTL_S, timeout_s=save_timeout_s,
        )
        reexport_done = time.monotonic()
        save_elapsed += reexport_done - reexport_started
        deploy_started = reexport_done
        retry_artifact = await find_sampler_artifact_async(
            manager.user_client, uri=retry_path, name=retry_name,
            timeout_s=artifact_lookup_timeout_s, sleep_fn=sleep_fn,
        )
        retry_label = f"{label}-retry1" if label else retry_name
        handle, _, warmup_attempts = await manager.deploy_artifact(
            str(retry_artifact.artifact_id), display_name=retry_label, weights_path=retry_path,
            ready_timeout_s=warmup_timeout_s, warmup_prompt_ids=warmup_prompt_ids,
            warmup_timeout_s=warmup_timeout_s, ready_delay_s=ready_delay_s,
            ready_retries=ready_retries, ready_backoff_s=ready_backoff_s, stream=stream,
        )
    return PublishResult(
        sampler=handle.sampler,
        save_s=save_elapsed,
        ready_s=time.monotonic() - deploy_started,
        warmup_attempts=warmup_attempts,
    )


async def cleanup_orphan_deployments(
    user_client: Any, state_file: str | Path, *,
    stop_timeout_s: float = DEFAULT_STOP_TIMEOUT_S,
    poll_interval_s: float = DEFAULT_STOP_POLL_INTERVAL_S,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict[str, str]:
    """Stop and delete every deployment and pending create intent recorded in ``state_file``."""
    path = Path(state_file)
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    entries = raw.get("deployments") if isinstance(raw.get("deployments"), list) else []
    pending = raw.get("pending_artifacts") if isinstance(raw.get("pending_artifacts"), list) else []

    targets: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if isinstance(entry, dict) and entry.get("deployment_id") and entry.get("owned", True):
            targets[str(entry["deployment_id"])] = entry

    remaining_pending: dict[str, dict[str, Any]] = {}
    outcomes: dict[str, str] = {}
    for p_entry in pending:
        if not isinstance(p_entry, dict) or not p_entry.get("artifact_id"):
            continue
        art_id = str(p_entry["artifact_id"])
        try:
            found = await _find_deployment_by_artifact_async(user_client, art_id)
        except Exception as exc:
            outcomes[f"pending:{art_id}"] = f"error: {type(exc).__name__}: {exc}"
            remaining_pending[art_id] = p_entry
            continue
        if found is not None:
            dep_id = str(found.deployment_id)
            targets.setdefault(dep_id, {
                "deployment_id": dep_id,
                "artifact_id": art_id,
                "display_name": p_entry.get("display_name"),
                "owned": True,
            })

    dep_ids = list(targets)
    remaining: dict[str, dict[str, Any]] = {}
    if dep_ids:
        results = await asyncio.gather(
            *(
                _stop_and_delete_deployment_async(
                    user_client, dep_id, stop_timeout_s=stop_timeout_s,
                    poll_interval_s=poll_interval_s, sleep_fn=sleep_fn,
                )
                for dep_id in dep_ids
            ),
            return_exceptions=True,
        )
        for dep_id, res in zip(dep_ids, results, strict=True):
            if isinstance(res, BaseException):
                outcomes[dep_id] = f"error: {type(res).__name__}: {res}"
                remaining[dep_id] = targets[dep_id]
            else:
                outcomes[dep_id] = res

    _write_deployment_ledger(path, remaining, remaining_pending)
    return outcomes
