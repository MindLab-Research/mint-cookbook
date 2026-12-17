"""Thin MinT client layer over the native ``mind_recursive`` SDK. The only file that imports it.

There is no vendor abstraction here: ``mind_recursive`` is the client, and callers hold its
``ServiceClient`` / ``LoraTrainer`` / ``Sampler`` objects directly. This module only smooths over what
bites in practice, each rule measured on MinT or read from the SDK source (0.2.1):

- The SDK's async calls wait without a deadline, so every call here takes one (``call_async``).
- ``LoraTrainer.forward_backward_async`` submits the chunks of a batch concurrently, and MinT's megatron
  worker merges concurrent calls into one primitive with no token budget. ``forward_backward_async``
  here cuts the batch itself and awaits one bounded call at a time.
- ``loss_fn_inputs`` dtypes are inferred from the key or, for keys the SDK does not know
  (``sampler_topk_*``), from the array: every tensor is built explicitly instead (``to_sdk_datum``).
- A sampler published from fresh weights is not ready at once (``publish_sampler_weights``).
- The training catalog and the sampling plane can know one base model by two names (``sampler_model_name``).

``mind_recursive`` is imported lazily, inside the functions that build its types, so importing this
package stays cheap and the offline fake (``runtime.fake``) needs no session.
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import sys
import time
from array import array
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from ._packed import PackedRows
from .protocols import PublishResult

T = TypeVar("T")

# Measured on MinT (DeepSeek ``:512K``): the optim_step after a publish took 183-198 s, a cold sampler up
# to 283 s to load new weights. The defaults leave room for both.
DEFAULT_TRAIN_TIMEOUT_S = 2400.0
DEFAULT_WARMUP_TIMEOUT_S = 1200.0
DEFAULT_SAMPLE_TIMEOUT_S = 1200.0
DEFAULT_MAX_TOKENS_PER_CALL = 32768
DEFAULT_MAX_DATUMS_PER_CALL = 4
DEFAULT_LORA_RANK = 32  # a fresh trainer only; a resume keeps the checkpoint's rank unless one is passed
CHECKPOINT_TTL_S = 259200  # 72 h, the SDK's own default for ``save_state``; sent explicitly
SAMPLER_EXPORT_TTL_S = 86400  # 24 h, what the SDK gives its own ``ephemeral-<seq>`` sampler export
# A training base model may name a deployment (``org/Model:512K``); see ``sampler_model_name``.
DEPLOYMENT_SUFFIX = re.compile(r":[A-Za-z0-9]+$")
# MinT's scheduler answers this while freshly published sampler weights are still loading.
NOT_READY_MARKER = "input artifact cannot satisfy load options"
SDK_PAD_ID, SDK_PAD_LOGPROB = 0, -99999.0  # an empty cell of ``mind_recursive.TopkLogprobs``
RETRYABLE_HTTP_STATUS = (408, 429)  # request timeout, rate limit
# Credentials of a direct MinT endpoint. Never read as credentials here; named only to say so in an error.
DIRECT_MINT_ENV = ("MINT_API_KEY", "MINT_BASE_URL")


class MissingCredentialsError(RuntimeError):
    """No API key in the environment."""


class MintCallTimeoutError(TimeoutError):
    """A MinT call did not return within its deadline. The request was cancelled, not sent again."""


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


async def close_service_client(service_client: Any, status: str = "success", detail: str | None = None, *,
                               timeout_s: float = 60.0) -> None:
    """Finish the session (``ServiceClient.aclose``): ``status`` is ``success``, ``errored`` or
    ``interrupted`` and lands on the ``session.closing`` event. The SDK keeps a heartbeat alive until the
    session is closed, so whoever created the client closes it."""
    await call_async(service_client.aclose(status, detail), timeout_s=timeout_s, what="aclose")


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
        raise


def is_transient_error(exc: BaseException) -> bool:
    """True for an infrastructure failure a retry may fix; everything else is a bug or a refused request.

    Read off the SDK's error shapes without importing it: a deadline or a dropped connection; an HTTP
    ``status`` of 408 / 429 / 5xx (any other 4xx is the caller's fault); ``retryable`` when there is no
    status (``APIConnectionError`` carries none): ``True`` is transient and an explicit ``False`` is final,
    whatever else the error carries; a ``RequestFailedError`` whose ``category`` is not ``"user"``. An
    exception with none of these (``KeyError``, ``AssertionError``, ``TypeError``, a ``RenderError``) is not transient.
    """
    if isinstance(exc, TimeoutError | ConnectionError):
        return True
    status = getattr(exc, "status", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return status in RETRYABLE_HTTP_STATUS or status >= 500
    retryable = getattr(exc, "retryable", None)
    if isinstance(retryable, bool):  # the SDK said so itself: never retry what it marked as final
        return retryable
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


def _topk_rows(head: Any, n_tokens: int) -> tuple[PackedRows, PackedRows]:
    """``mind_recursive.TopkLogprobs`` (row-major ``length x k`` lists) as two ``[length, k]`` tables."""
    k, length = int(head.k), int(head.length)
    if length != n_tokens or len(head.token_ids) != length * k or len(head.logprobs) != length * k:
        raise ValueError(f"malformed top-k block: length={length}, k={k}, {len(head.token_ids)} ids, "
                         f"{len(head.logprobs)} logprobs for {n_tokens} sampled tokens")
    return (PackedRows("q", length, k, array("q", head.token_ids)),
            PackedRows("d", length, k, array("d", head.logprobs)))


async def sample_tokens_async(sampler: Any, prompt_ids: Sequence[int], sampling_params: Mapping[str, Any], *,
                              topk_sample_logprobs: int = 0,
                              timeout_s: float = DEFAULT_SAMPLE_TIMEOUT_S) -> SampledTokens:
    """Sample one continuation of ``prompt_ids`` from a ``protocols.Sampler``.

    ``sampling_params`` holds the fields of ``mind_recursive.SamplingParams`` (``max_tokens``,
    ``temperature``, ``top_p``, ``top_k``, ``seed``, ``stop``, ``stop_tokens``); ``None`` values are left
    to the SDK's defaults and an unknown key raises ``TypeError``. On MinT the returned logprobs include
    temperature but not top-k / top-p filtering, so ratio losses need raw sampling (see
    ``rl.algo.offpolicy.check_raw_sampling``).
    """
    sdk = _sdk()
    params = sdk.SamplingParams(**{key: value for key, value in sampling_params.items() if value is not None})
    started = time.monotonic()
    response = await call_async(
        sampler.sample_async(sdk.ModelInput.from_ints(list(prompt_ids)), num_samples=1, sampling_params=params,
                             topk_sample_logprobs=int(topk_sample_logprobs)),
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


def sampler_model_name(base_model: str) -> str:
    """The name the sampling plane knows a training base model by: ``base_model`` without its deployment
    suffix (``org/Model:512K`` -> ``org/Model``; a name without one is returned as it is).

    Measured on MinT (DeepSeek): the training catalog lists a model only with the suffix
    (``create_lora_trainer`` answers 404, "not in the training base model catalog", to the bare name),
    while the sampling plane lists it only without (``create_sampler`` answers 422 ``unknown_base_model``
    to the suffixed one). A run therefore holds two names: the trainer's, and this one for every sampler.
    """
    return DEPLOYMENT_SUFFIX.sub("", base_model)


async def create_sampler(service_client: Any, *, base_model: str, model_path: str | None = None,
                         training_model_id: str | None = None,
                         timeout_s: float = DEFAULT_WARMUP_TIMEOUT_S) -> Any:
    """A snapshot ``Sampler``: on ``base_model`` itself, or on the saved weights at ``model_path``
    (a ``save_weights_only`` path), which the platform deploys on top of ``base_model`` first.

    ``base_model`` is the sampling plane's name for the model (``sampler_model_name``), which is not
    always the name its trainer was created with. ``training_model_id`` (a trainer's ``model_id``) goes
    with a ``model_path`` that trainer saved: each new sampler on it releases the temporary deployment
    of the previous one.
    """
    return await call_async(
        service_client.create_sampler_async(model_path, base_model=base_model, training_model_id=training_model_id),
        timeout_s=timeout_s, what="create_sampler")


async def save_training_state(trainer: Any, name: str, *, ttl_seconds: int | None = CHECKPOINT_TTL_S,
                              timeout_s: float = DEFAULT_TRAIN_TIMEOUT_S) -> str:
    """Save weights and optimizer state (``LoraTrainer.save_state_async``) and return the ``mint://`` path
    ``create_trainer(state_path=...)`` resumes from. ``name`` must be new within the training run and
    URL-safe. The checkpoint expires after ``ttl_seconds`` (``None``: the server decides). Like every
    trainer call it is sent once: on ``timeout_s`` it is cancelled, not repeated."""
    path = await call_async(trainer.save_state_async(name, ttl_seconds), timeout_s=timeout_s, what="save_state")
    if not path:
        raise RuntimeError(f"save_state({name!r}) returned no checkpoint path")
    return str(path)


async def save_weights_only(trainer: Any, name: str, *, ttl_seconds: int | None = None,
                            timeout_s: float = DEFAULT_TRAIN_TIMEOUT_S) -> str:
    """Save the weights alone (``LoraTrainer.save_weights_only_async``) and return the ``mint://`` path
    to sample (``create_sampler(model_path=...)``) or deploy. The SDK reserves names starting with
    ``ephemeral`` for the throwaway exports of ``publish_sampler_weights``."""
    path = await call_async(trainer.save_weights_only_async(name, ttl_seconds), timeout_s=timeout_s,
                            what="save_weights_only")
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
    existing_weights_path: str | None = None,
) -> PublishResult:
    """Export the trainer's weights and return a sampler that is ready to serve them.

    Two phases, deliberately not one retry loop:

    1. ``save_weights_and_get_sampler_async()`` once. It takes neither ``name`` nor ``ttl_seconds`` (the
       SDK names the export ``ephemeral-<seq>`` with a 24 h TTL), and it is a trainer call: an error or a
       timeout (``save_timeout_s``) propagates, the weights are never saved twice.

       That one call deploys the export under the name the trainer was created with, and takes no other.
       Measured on MinT: when the sampling plane knows the model by another name (``sampler_model_name``),
       the call exports the weights and then fails with ``unknown_base_model``. Pass the sampling plane's
       name as ``sampler_base_model``, with the run's ``service_client`` and a ``save_name`` that is new
       for this trainer. The export is then the same two requests, sent here: ``save_weights_only`` under
       ``save_name`` (24 h TTL, like the SDK's own export), then ``create_sampler`` on that path with
       ``sampler_base_model`` and the trainer's ``model_id``, so the platform releases the deployment of
       the previous publish as it does for the one call. Each is sent once: neither is repeated when the
       other, or a warm-up, fails. ``create_sampler`` waits for the deployment (``warmup_timeout_s``).

       ``existing_weights_path`` skips the export: pass the path ``save_weights_only`` just returned for
       this trainer, with no ``optim_step`` since, and that save is deployed as it is (``create_sampler``
       with ``sampler_base_model``, the trainer's own name included, through ``service_client``). An
       export is the slow half of a publish (measured on MinT: 598 s of 633 s), so a step that has saved
       its weights under a name anyway should not export them a second time. ``save_name`` is not read
       then, nothing is saved, and ``save_s`` is 0.
    2. Wait ``ready_delay_s``, then send a one-token warm-up sample of ``warmup_prompt_ids``. Measured on
       MinT, a sample sent right after the export fails with ``NOT_READY_MARKER`` or is accepted and
       never answered; ~20 s later it works. The warm-up is idempotent, so it alone is re-sent, to the
       sampler already returned, on that not-ready error or on its own timeout (``warmup_timeout_s``), at
       most ``ready_retries`` times, ``ready_backoff_s`` apart. The last failure is raised at once, and
       every other error propagates on the first attempt.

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
                                       training_model_id=trainer.model_id, timeout_s=warmup_timeout_s)
    if ready_delay_s > 0:
        await sleep_fn(ready_delay_s)
    for attempt in range(ready_retries + 1):
        try:
            await sample_tokens_async(sampler, warmup, {"max_tokens": 1}, timeout_s=warmup_timeout_s)
            break
        except Exception as exc:
            if not (is_not_ready_error(exc) or isinstance(exc, MintCallTimeoutError)) or attempt == ready_retries:
                raise
            if ready_backoff_s > 0:
                await sleep_fn(ready_backoff_s)
    return PublishResult(sampler=sampler, save_s=saved - started, ready_s=time.monotonic() - saved,
                         warmup_attempts=attempt + 1)
