"""Offline fake of the MinT service: deterministic, pure Python, no network.

``FakeServiceClient`` / ``FakeLoraTrainer`` / ``FakeSampler`` carry the method names and signatures of
``mind_recursive.ServiceClient`` / ``LoraTrainer`` / ``Sampler`` (0.3.0), so ``runtime.client`` drives
them with the same SDK objects (``ModelInput``, ``Datum``, ``SamplingParams``, ``AdamParams``) it sends
to the real service. It is not a language model; it is a small tabular policy that behaves like MinT *at
the wire*, so code that passes here does not trip over the constraints measured on the real service
(DeepSeek ``:512K``, megatron trainer) or written into the SDK:

- any non-finite float in a request is refused (the real wire answers HTTP 400), so ``-inf`` pads fail;
- a ``sampler_topk_token_ids`` row that repeats a token id is refused, and so is a ``sampler_topk_logprobs``
  value above 0 or a row whose probability mass exceeds 1;
- ``score_centering=1`` needs explicit ``weights`` and both ``sampler_topk_*`` inputs, and at least one
  supervised token (non-zero weight) in the batch; ``score_centering`` is 0 or 1;
- a loss-config key the loss does not consume is refused, and so is an unknown ``loss_fn_inputs`` key;
- a tensor must carry the wire dtype of its key (int64 for ``target_tokens`` / ``*token_ids``, float32
  otherwise) and one row per input token; an empty batch is refused;
- replies carry ``loss:sum`` and per-token ``logprobs`` but no ``mis_*`` / ``sc_*`` metrics;
- sampled logprobs include temperature but not top-k / top-p filtering; a stop token is returned as the
  last token, with a finite logprob; a top-k head wider than the vocabulary is padded ``(0, -99999.0)``;
- ``FakeSampler`` exposes a read-only ``fleet_model_id`` property and ``sample_stream_async`` yielding
  multi-chunk, interleaved ``FakeSampleStreamEvent`` frames matching ``mind_recursive.SampleStreamEvent``;
- every ``forward_backward`` in flight at once is merged into one primitive with no token budget
  (``max_tokens_per_fb``): concurrent calls run out of memory, sequential ones do not;
- the first sample from freshly published weights can fail not-ready (``not_ready_failures``:
  ``FakeRequestFailedError`` with ``"input artifact cannot satisfy load options"`` on ``sample_async``,
  or ``FakeServerError`` HTTP 503 ``"upstream rejected streaming generation"`` on ``sample_stream_async``
  matching Relay's ``/generate`` rewrite), or be accepted and never answered (``warmup_hangs``);
- a LoRA rank other than 8, 16 or 32 is refused when the trainer is created;
- saving weights after an optimizer step is refused while the adapter is still all zero (every step so
  far had a zero gradient: zero advantages or zero weights);
- ``save_weights_and_get_sampler_async`` takes neither ``name`` nor ``ttl_seconds`` (``TypeError``);
  ``save_weights_only_async`` refuses the reserved ``ephemeral`` prefix; a save name must be URL-safe and
  new unless ``overwrite`` is set;
- ``create_sampler_async(model_path=...)`` and ``create_lora_trainer_from_state_async`` need ``base_model``;
- the unified Model Catalog (``training_models``) governs both trainers and samplers: canonical names
  including deployment suffixes (``org/Model:512K``) are accepted on both planes, and any name absent
  from the catalog is refused with HTTP 404;
- ``optim_step_async`` takes the six ``AdamParams`` fields and nothing else.

The policy: ``logits(context, prev)[tok] = noise(prev, tok) + bias(prev, tok) + theta[context, prev][tok]``
where ``context`` fingerprints the first prompt segment. ``optim_step`` moves ``theta`` along the
accumulated gradient, so every published snapshot samples from a visibly different distribution.
"""

from __future__ import annotations

import asyncio
import math
import random
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Generic, TypeVar

T_Item = TypeVar("T_Item")

NOT_READY_MESSAGE = "input artifact cannot satisfy load options"
STREAM_NOT_READY_MESSAGE = "upstream rejected streaming generation"
LOG_RATIO_CLAMP = 20.0  # MinT clamps log p - log q to +-20 in every ratio loss
LORA_RANKS = (8, 16, 32)  # the only ranks MinT's megatron trainer accepts
HEAD_MASS_TOL = 1e-3  # a top-k head's probability mass may not exceed 1 + this
TOPK_PAD = (0, -99999.0)  # the server's filler for an empty top-k cell
EPHEMERAL_PREFIX = "ephemeral"  # reserved by the SDK for save_weights_and_get_sampler exports
ADAM_FIELDS = {"learning_rate", "beta1", "beta2", "eps", "weight_decay", "grad_clip_norm"}
IS_KEYS = {"mask_low", "mask_high", "truncate_at", "score_centering"}
CLIP_KEYS = {"clip_low_threshold", "clip_high_threshold"}
LOSS_CONFIG_KEYS = {"cross_entropy": set(), "importance_sampling": IS_KEYS, "ppo": CLIP_KEYS, "cispo": CLIP_KEYS}
# MinT's ``LossFnInputs`` denies unknown fields: anything else (``sequence_ratio_mask``, ...) is a 400.
LOSS_INPUT_KEYS = {"target_tokens", "weights", "logprobs", "advantages", "sampler_topk_token_ids",
                   "sampler_topk_logprobs"}
_DEFAULT_FLEET_MODEL_ID = object()


class FakeRequestFailedError(RuntimeError):
    """A request the service accepted and then failed (the shape of ``mind_recursive.RequestFailedError``)."""

    def __init__(self, error: str, *, category: str | None = None, request_id: str | None = None,
                 code: int | None = None):
        super().__init__(error)
        self.error, self.category, self.request_id, self.code = error, category, request_id, code


class FakeBadRequestError(ValueError):
    """A request the wire refused (HTTP 400: the shape of ``mind_recursive.BadRequestError``)."""

    status = 400
    retryable = False


class FakeNotFoundError(LookupError):
    """A name the service does not have (HTTP 404: the shape of ``mind_recursive.NotFoundError``)."""

    status = 404
    retryable = False


class FakeServerError(RuntimeError):
    """An upstream 5xx error (the shape of ``mind_recursive.ServerError``, e.g. Relay ``/generate`` 503)."""

    retryable = True

    def __init__(self, message: str, *, status: int = 503, path: str | None = None,
                 request_id: str | None = None):
        super().__init__(message)
        self.message, self.status, self.path, self.request_id = message, status, path, request_id


class FakeConfigurationError(RuntimeError):
    """Misconfiguration or closed client (the shape of ``mind_recursive.ConfigurationError``)."""

    retryable = False


@dataclass
class FakeTopkLogprobs:
    """``mind_recursive.TopkLogprobs``: a row-major ``length x k`` block."""

    token_ids: list[int]
    logprobs: list[float]
    k: int
    length: int


@dataclass
class FakeSampleStreamEvent:
    """``mind_recursive.SampleStreamEvent``: one delta or finish frame on a token stream."""

    type: str
    index: int
    offset: int
    tokens: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    stop_reason: str | None = None
    request_id: str | None = None
    topk_logprobs: FakeTopkLogprobs | None = None
    topk_prompt_logprobs: FakeTopkLogprobs | None = None
    target_prompt_logprobs: Any = None


@dataclass
class FakeSampledSequence:
    tokens: list[int]
    logprobs: list[float]
    stop_reason: str
    topk_logprobs: FakeTopkLogprobs | None = None


@dataclass
class FakeSampleResponse:
    sequences: list[FakeSampledSequence]
    prompt_cache_hit_tokens: int = 0


@dataclass
class FakeTensor:
    data: list[float]

    def tolist(self) -> list[float]:
        return list(self.data)


@dataclass
class FakeForwardBackwardOutput:
    loss_fn_outputs: list[dict[str, FakeTensor]]
    metrics: dict[str, float] = field(default_factory=dict)
    loss_fn_output_type: str = "ArrayRecord"


def _fingerprint(tokens: Sequence[int]) -> int:
    return zlib.crc32(",".join(str(int(t)) for t in tokens).encode())


def _log_softmax(logits: Sequence[float]) -> list[float]:
    top = max(logits)
    norm = top + math.log(sum(math.exp(v - top) for v in logits))
    return [v - norm for v in logits]


def _ints(model_input: Any) -> list[int]:
    return [int(t) for t in (model_input.to_ints() if hasattr(model_input, "to_ints") else model_input)]


def _save_name(name: Any) -> str:
    if not isinstance(name, str) or not name or name in (".", "..") or not all(
            ch.isascii() and (ch.isalnum() or ch in "-_.") for ch in name):
        raise FakeBadRequestError(f"400: a save name must be URL-safe (letters, digits, '-', '_', '.'), got {name!r}")
    return name


class _Policy:
    """The tabular policy. ``theta`` is the only trainable state; snapshots copy it."""

    def __init__(self, vocab_size: int, seed: int, bias: Mapping[tuple[int, int], float] | None,
                 theta: dict[tuple[int, int], dict[int, float]] | None = None):
        self.vocab_size, self.seed = vocab_size, seed
        self.bias = dict(bias or {})
        self.theta = {key: dict(row) for key, row in (theta or {}).items()}
        self._base_rows: dict[int, list[float]] = {}

    def snapshot(self) -> _Policy:
        clone = _Policy(self.vocab_size, self.seed, self.bias, self.theta)
        clone._base_rows = self._base_rows  # immutable per (seed, prev): safe to share
        return clone

    def _base(self, prev: int) -> list[float]:
        row = self._base_rows.get(prev)
        if row is None:
            rng = random.Random(zlib.crc32(f"{self.seed}:{prev}".encode()))
            row = [rng.uniform(-1.0, 1.0) + self.bias.get((prev, tok), 0.0) for tok in range(self.vocab_size)]
            self._base_rows[prev] = row
        return row

    def logits(self, context: int, prev: int) -> list[float]:
        row = list(self._base(prev))
        for tok, value in self.theta.get((context, prev), {}).items():
            row[tok] += value
        return row


# ===== Sampler =====


class FakeSampler:
    """``mind_recursive.Sampler``: ``sample_async`` and ``sample_stream_async`` over one frozen policy."""

    def __init__(self, service: FakeServiceClient, policy: _Policy, label: str, not_ready_failures: int = 0,
                 hangs: int = 0, *, fleet_model_id: Any = _DEFAULT_FLEET_MODEL_ID, stream_chunk_size: int = 2):
        self._service, self._policy, self.label = service, policy, label
        self._fleet_model_id: str | None = (
            f"fake-fleet-{label}" if fleet_model_id is _DEFAULT_FLEET_MODEL_ID else fleet_model_id
        )
        self._not_ready_left, self._hangs_left = not_ready_failures, hangs
        self.sample_calls = 0  # requests received (streaming or not), answered or not
        self.stream_calls = 0
        self.stream_chunk_size = max(1, int(stream_chunk_size))
        self.stream_topk_pad_logprob: float | None = None  # optional e.g. -inf for streaming top-k pads
        self.stream_faults: list[Any] = []  # optional per-call faults for streaming tests
        self.stream_yield_delay_s: float = 0.0
        self.stream_closes = 0
        self.stream_cancelled = 0
        self._calls: dict[int, int] = {}

    @property
    def fleet_model_id(self) -> str | None:
        """Read-only Fleet model id bound to this sampler for native generation."""
        return self._fleet_model_id

    async def _prepare_sequences(
        self, prompt: Any, num_samples: int, sampling_params: Any, topk_sample_logprobs: int, *,
        pad_logprob: float | None = None, stream: bool = False,
    ) -> tuple[list[int], list[FakeSampledSequence]]:
        self.sample_calls += 1
        if self._hangs_left > 0:  # accepted, never answered: only the caller's deadline ends it
            self._hangs_left -= 1
            await asyncio.Event().wait()
        if self._not_ready_left > 0:
            self._not_ready_left -= 1
            if stream:
                raise FakeServerError(
                    STREAM_NOT_READY_MESSAGE, status=503, path="/generate",
                    request_id=f"fake-req-{self.label}-{self.sample_calls}",
                )
            raise FakeRequestFailedError(NOT_READY_MESSAGE)
        if num_samples < 1:
            raise ValueError("num_samples must be at least 1")
        ids = _ints(prompt)
        if not ids:
            raise FakeBadRequestError("400: empty prompt")
        max_tokens = int(getattr(sampling_params, "max_tokens", 512))
        temperature = float(getattr(sampling_params, "temperature", 1.0))
        top_p = float(getattr(sampling_params, "top_p", 1.0))
        top_k = getattr(sampling_params, "top_k", None)
        stop_text, stop_tokens = getattr(sampling_params, "stop", None), getattr(sampling_params, "stop_tokens", None)
        if stop_text:  # the SDK refuses text and ids together; the fake has no tokenizer for text at all
            raise ValueError("the fake backend takes stop_tokens= (token ids), not stop= (text)")
        _require_finite("sampling_params", [temperature, top_p])
        stop_ids = {self._service.eos_token_id, *(int(t) for t in (stop_tokens or []))}
        context = _fingerprint(ids)
        sequences = []
        for _ in range(num_samples):
            call = self._calls.get(context, 0)  # keyed per prompt: order across prompts cannot change results
            self._calls[context] = call + 1
            seed = zlib.crc32(f"{self._service.seed}:{self.label}:{context}:{call}".encode())
            sequences.append(self._generate(ids[-1], context, random.Random(seed), max_tokens, temperature,
                                            top_p, int(top_k) if top_k is not None else -1, stop_ids,
                                            int(topk_sample_logprobs or 0), pad_logprob=pad_logprob))
        return ids, sequences

    async def sample_async(self, prompt: Any, num_samples: int = 1, sampling_params: Any = None,
                           include_prompt_logprobs: bool | None = None, topk_prompt_logprobs: int = 0,
                           topk_sample_logprobs: int = 0, *, seq_id: int | None = None,
                           prompt_logprobs: bool = False) -> FakeSampleResponse:
        if include_prompt_logprobs or prompt_logprobs or topk_prompt_logprobs:
            raise NotImplementedError("the fake backend scores sampled tokens only, not the prompt")
        ids, sequences = await self._prepare_sequences(prompt, num_samples, sampling_params, topk_sample_logprobs)
        return FakeSampleResponse(sequences, prompt_cache_hit_tokens=self._service._cache_hit(ids))

    async def sample_stream_async(self, prompt: Any, num_samples: int = 1, sampling_params: Any = None, *,
                                  topk_prompt_logprobs: int = 0, topk_sample_logprobs: int = 0,
                                  target_prompt_logprobs: Any = None):
        """Async generator mirroring ``mind_recursive.Sampler.sample_stream_async``."""
        if not self.fleet_model_id:
            raise RuntimeError("streaming requires fleet_model_id; recreate the sampler")
        if topk_prompt_logprobs or target_prompt_logprobs is not None:
            raise NotImplementedError("the fake backend scores sampled tokens only, not the prompt")
        self.stream_calls += 1
        completed = False
        try:
            _, sequences = await self._prepare_sequences(
                prompt, num_samples, sampling_params, topk_sample_logprobs,
                pad_logprob=self.stream_topk_pad_logprob, stream=True,
            )
            fault = self.stream_faults.pop(0) if self.stream_faults else None
            if isinstance(fault, tuple) and len(fault) == 2 and fault[0] == "before_delta":
                raise fault[1]
            request_id = f"fake-req-{self.label}-{self.sample_calls}"
            chunk_size = max(1, int(self.stream_chunk_size))
            topk = int(topk_sample_logprobs or 0)
            cursors = [0] * len(sequences)
            finished = [False] * len(sequences)
            emitted_deltas = 0
            while not all(finished):
                for index, seq in enumerate(sequences):
                    if finished[index]:
                        continue
                    start = cursors[index]
                    end = min(start + chunk_size, len(seq.tokens))
                    if start < end:
                        chunk_tokens = seq.tokens[start:end]
                        chunk_lps = seq.logprobs[start:end]
                        head = None
                        if topk > 0 and seq.topk_logprobs is not None:
                            lo, hi = start * topk, end * topk
                            head = FakeTopkLogprobs(
                                list(seq.topk_logprobs.token_ids[lo:hi]),
                                list(seq.topk_logprobs.logprobs[lo:hi]),
                                k=topk + 1 if fault == "wrong_topk_k" and emitted_deltas == 0 else topk,
                                length=end - start,
                            )
                        if fault == "missing_topk" and emitted_deltas == 0:
                            head = None
                        offset = start + 1 if fault == "bad_offset" and (
                            emitted_deltas == 1 or end == len(seq.tokens)
                        ) else start
                        if self.stream_yield_delay_s > 0:
                            await asyncio.sleep(self.stream_yield_delay_s)
                        yield FakeSampleStreamEvent(
                            type="delta", index=index, offset=offset, tokens=chunk_tokens, logprobs=chunk_lps,
                            request_id=request_id, topk_logprobs=head,
                        )
                        emitted_deltas += 1
                        cursors[index] = end
                        if fault == "truncate":
                            return
                        if isinstance(fault, BaseException):
                            raise fault
                    if cursors[index] >= len(seq.tokens):
                        finished[index] = True
                        if fault == "missing_finish":
                            continue
                        yield FakeSampleStreamEvent(
                            type="finish", index=index, offset=len(seq.tokens), stop_reason=seq.stop_reason,
                            request_id=request_id,
                        )
                        if fault == "duplicate_finish" and index == 0:
                            yield FakeSampleStreamEvent(
                                type="finish", index=index, offset=len(seq.tokens), stop_reason=seq.stop_reason,
                                request_id=request_id,
                            )
                        if fault == "delta_after_finish" and index == 0:
                            yield FakeSampleStreamEvent(
                                type="delta", index=index, offset=len(seq.tokens), tokens=[0], logprobs=[-0.5],
                                request_id=request_id,
                            )
            completed = True
        except (GeneratorExit, asyncio.CancelledError):
            if not completed:
                self.stream_cancelled += 1
            raise
        finally:
            self.stream_closes += 1

    def _generate(self, prev: int, context: int, rng: random.Random, max_tokens: int, temperature: float,
                  top_p: float, top_k: int, stop_ids: set[int], topk: int, *,
                  pad_logprob: float | None = None) -> FakeSampledSequence:
        tokens: list[int] = []
        logprobs: list[float] = []
        head_ids: list[int] = []
        head_lps: list[float] = []
        stop_reason = "length"
        pad_cell = TOPK_PAD if pad_logprob is None else (TOPK_PAD[0], pad_logprob)
        for _ in range(max_tokens):
            scaled = [v / max(temperature, 1e-6) for v in self._policy.logits(context, prev)]
            reported = _log_softmax(scaled)  # temperature applied; top-k / top-p are NOT reflected (as on MinT)
            order = sorted(range(len(reported)), key=lambda t: -reported[t])
            keep = order[:top_k] if top_k > 0 else order
            if top_p < 1.0:
                mass, cut = 0.0, []
                for tok in keep:
                    cut.append(tok)
                    mass += math.exp(reported[tok])
                    if mass >= top_p:
                        break
                keep = cut
            token = rng.choices(keep, weights=[math.exp(reported[t]) for t in keep], k=1)[0]
            tokens.append(token)
            logprobs.append(reported[token])
            if topk:
                row = [(t, reported[t]) for t in order[:topk]]
                row += [pad_cell] * (topk - len(row))  # fewer candidates than k: the server pads
                head_ids += [t for t, _ in row]
                head_lps += [v for _, v in row]
            prev = token
            if token in stop_ids:  # the stop token is part of the sequence, with a finite logprob
                stop_reason = "stop"
                break
        head = FakeTopkLogprobs(head_ids, head_lps, topk, len(tokens)) if topk else None
        return FakeSampledSequence(tokens, logprobs, stop_reason, head)


# ===== Trainer =====


def _rows(key: str, value: Any) -> list[Any]:
    """A ``loss_fn_inputs`` tensor as nested lists. An SDK ``TensorData`` must carry the key's wire dtype."""
    dtype = getattr(value, "dtype", None)
    if isinstance(dtype, str):
        expected = "int64" if key == "target_tokens" or key.endswith("token_ids") else "float32"
        if dtype != expected:
            raise FakeBadRequestError(f"400: {key} must be {expected} on the wire, got {dtype}")
    return list(value.tolist() if hasattr(value, "tolist") else value)


def _require_finite(name: str, values: Sequence[Any]) -> None:
    for value in values:
        if isinstance(value, list | tuple):
            _require_finite(name, value)
        elif isinstance(value, float) and not math.isfinite(value):
            raise FakeBadRequestError(f"400: non-finite float in {name} (the wire accepts finite values only)")


class FakeLoraTrainer:
    """``mind_recursive.LoraTrainer``: the async training and save methods, over the shared policy."""

    def __init__(self, service: FakeServiceClient, policy: _Policy, base_model: str, model_id: str):
        self._service, self._policy = service, policy
        self.base_model, self.model_id = base_model, model_id
        self._grad: dict[tuple[int, int], dict[int, float]] = {}
        self.optim_steps = 0
        self.published = 0  # save_weights_and_get_sampler_async calls that exported
        self.optim_params: list[dict[str, float]] = []  # the hyperparameters of every optim_step, in order
        # forward_backward traffic. A call is in flight from the moment it is sent until it answers. MinT's
        # megatron worker merges every forward_backward in flight into one primitive with no token budget,
        # so ``max_tokens_per_fb`` (None = no limit) is checked against all of them together.
        self.fb_calls: list[dict[str, int]] = []  # per call: datums, tokens, in_flight (itself included)
        self.fb_max_in_flight = 0
        self.max_tokens_per_fb: int | None = None
        self._fb_in_flight: list[int] = []

    def _validate(self, datum: Any, loss_fn: str, config: Mapping[str, Any]) -> dict[str, list[Any]]:
        unknown = sorted(set(datum.loss_fn_inputs) - LOSS_INPUT_KEYS)
        if unknown:
            raise FakeBadRequestError(f"400: unknown loss_fn_inputs field(s): {', '.join(unknown)}")
        inputs = {key: _rows(key, value) for key, value in datum.loss_fn_inputs.items()}
        n = len(_ints(datum.model_input))
        for key, values in inputs.items():
            _require_finite(key, values)
            if len(values) != n:
                raise FakeBadRequestError(f"400: {key} has {len(values)} rows, model_input has {n} tokens")
        if "target_tokens" not in inputs:
            raise FakeBadRequestError("400: target_tokens is required")
        if loss_fn != "cross_entropy" and not {"logprobs", "advantages"} <= inputs.keys():
            raise FakeBadRequestError(f"400: {loss_fn} needs logprobs and advantages")
        head_keys = {"sampler_topk_token_ids", "sampler_topk_logprobs"}
        if config.get("score_centering"):
            missing = sorted(({"weights"} | head_keys) - inputs.keys())
            if missing:
                raise FakeBadRequestError(f"400: score_centering=1 requires {', '.join(missing)}")
        if head_keys <= inputs.keys():
            for ids, lps in zip(inputs["sampler_topk_token_ids"], inputs["sampler_topk_logprobs"], strict=True):
                if len(ids) != len(lps):
                    raise FakeBadRequestError("400: sampler_topk rows differ in width")
                if len(set(ids)) != len(ids):
                    raise FakeBadRequestError("400: duplicate token id in a sampler_topk_token_ids row")
                if any(v > 0.0 for v in lps):
                    raise FakeBadRequestError("400: sampler_topk_logprobs must be <= 0")
                if sum(math.exp(v) for v in lps) > 1.0 + HEAD_MASS_TOL:
                    raise FakeBadRequestError("400: sampler_topk_logprobs row has probability mass above 1")
        return inputs

    def _run(self, data: Sequence[Any], loss_fn: str, loss_fn_config: Any, backward: bool) -> Any:
        config = dict(loss_fn_config or {})
        if loss_fn not in LOSS_CONFIG_KEYS:
            raise FakeBadRequestError(f"400: unknown loss_fn {loss_fn!r}")
        unknown = sorted(set(config) - LOSS_CONFIG_KEYS[loss_fn])
        if unknown:
            raise FakeBadRequestError(f"400: {loss_fn} does not take {', '.join(unknown)}")
        if any(isinstance(value, str) for value in config.values()):
            raise FakeBadRequestError(f"400: {loss_fn} takes numeric config values only")
        _require_finite("loss_fn_config", [float(v) for v in config.values()])
        if config.get("score_centering", 0) not in (0, 1):
            raise FakeBadRequestError("400: score_centering must be 0 or 1")
        checked = [self._validate(datum, loss_fn, config) for datum in data]  # refuse before any side effect
        if config.get("score_centering") and not any(w != 0.0 for inputs in checked for w in inputs["weights"]):
            # On MinT this errors inside the trainer, which leaves that trainer unusable.
            raise FakeBadRequestError("400: score_centering=1 but no token in the batch has a non-zero weight")
        outputs, loss_sum, n_tokens, ratio_sum = [], 0.0, 0.0, 0.0
        for datum, inputs in zip(data, checked, strict=True):
            row_logprobs, loss, tokens, ratios = self._datum(_ints(datum.model_input), inputs, loss_fn, config,
                                                             backward)
            outputs.append({"logprobs": FakeTensor(row_logprobs)})
            loss_sum, n_tokens, ratio_sum = loss_sum + loss, n_tokens + tokens, ratio_sum + ratios
        # No mis_* / sc_* metrics, as on the real service: compute those client side.
        return FakeForwardBackwardOutput(outputs, {"loss:sum": loss_sum, "num_tokens:sum": n_tokens,
                                                   "ratio_moment1:sum": ratio_sum})

    def _datum(self, model_input: list[int], inputs: dict[str, list[Any]], loss_fn: str,
               config: Mapping[str, float], backward: bool) -> tuple[list[float], float, float, float]:
        n = len(model_input)
        targets = [int(t) for t in inputs["target_tokens"]]
        weights = [float(w) for w in inputs.get("weights", [1.0] * n)]
        advantages = [float(a) for a in inputs.get("advantages", [1.0] * n)]
        behavior = [float(v) for v in inputs.get("logprobs", [0.0] * n)]
        first_action = next((i for i, w in enumerate(weights) if w != 0.0), n - 1)
        context = _fingerprint(model_input[: first_action + 1])
        row_logprobs, loss, tokens, ratios = [], 0.0, 0.0, 0.0
        for i in range(n):
            logp_all = _log_softmax(self._policy.logits(context, model_input[i]))
            logp = logp_all[targets[i]]
            row_logprobs.append(logp)
            if weights[i] == 0.0:
                continue
            tokens += weights[i]
            if loss_fn == "cross_entropy":
                coeff, loss = weights[i], loss - weights[i] * logp
            else:
                ratio = math.exp(max(-LOG_RATIO_CLAMP, min(LOG_RATIO_CLAMP, logp - behavior[i])))
                ratios += ratio * weights[i]
                shaped = self._shape(ratio, loss_fn, config)
                coeff, loss = shaped * advantages[i] * weights[i], loss - shaped * advantages[i] * weights[i]
            if backward and coeff != 0.0:
                self._accumulate(context, model_input[i], targets[i], coeff, logp_all, inputs, i,
                                 bool(config.get("score_centering")))
        return row_logprobs, loss, tokens, ratios

    @staticmethod
    def _shape(ratio: float, loss_fn: str, config: Mapping[str, float]) -> float:
        if loss_fn == "importance_sampling":
            low, high = config.get("mask_low"), config.get("mask_high")
            if (low is not None and ratio < low) or (high is not None and ratio > high):
                return 0.0  # MIS: the token is masked out
            cap = config.get("truncate_at")
            return min(ratio, cap) if cap is not None else ratio  # TIS
        low, high = config.get("clip_low_threshold", 0.8), config.get("clip_high_threshold", 1.2)
        return max(low, min(high, ratio))  # ppo / cispo: clipped ratio

    def _accumulate(self, context: int, prev: int, target: int, coeff: float, logp_all: list[float],
                    inputs: dict[str, list[Any]], i: int, centered: bool) -> None:
        """d(loss)/d(logits) for one token: ``-coeff * (onehot(target) - p)``; score centering subtracts
        the sampler-head expectation of the score, an approximation of MinT's variance reduction."""
        row = self._grad.setdefault((context, prev), {})
        scale = 1.0
        row[target] = row.get(target, 0.0) - coeff
        if centered:
            for tok, lq in zip(inputs["sampler_topk_token_ids"][i], inputs["sampler_topk_logprobs"][i],
                               strict=True):
                q = math.exp(lq)
                row[int(tok)] = row.get(int(tok), 0.0) + coeff * q
                scale -= q
        for tok, lp in enumerate(logp_all):
            row[tok] = row.get(tok, 0.0) + coeff * scale * math.exp(lp)

    async def forward_backward_async(self, data: Sequence[Any], loss_fn: str = "cross_entropy",
                                     loss_fn_config: Mapping[str, float | str] | None = None, *,
                                     forward_only: bool = False) -> FakeForwardBackwardOutput:
        batch = list(data)
        if not batch:
            raise ValueError("forward_backward needs at least one datum")  # the SDK refuses this locally
        if forward_only:
            return self._run(batch, loss_fn, loss_fn_config, backward=False)
        tokens = sum(len(_ints(datum.model_input)) for datum in batch)
        self._fb_in_flight.append(tokens)
        self.fb_calls.append({"datums": len(batch), "tokens": tokens, "in_flight": len(self._fb_in_flight)})
        self.fb_max_in_flight = max(self.fb_max_in_flight, len(self._fb_in_flight))
        try:
            await asyncio.sleep(0)  # the request is queued: calls sent concurrently are all in flight now
            merged = sum(self._fb_in_flight)
            if self.max_tokens_per_fb is not None and merged > self.max_tokens_per_fb:
                raise FakeRequestFailedError(
                    f"CUDA out of memory: {merged} tokens in {len(self._fb_in_flight)} forward_backward "
                    f"call(s) in flight were merged into one primitive (limit {self.max_tokens_per_fb})",
                    category="server")
            return self._run(batch, loss_fn, loss_fn_config, backward=True)
        finally:
            self._fb_in_flight.remove(tokens)

    async def forward_async(self, data: Sequence[Any], loss_fn: str = "cross_entropy",
                            loss_fn_config: Mapping[str, float | str] | None = None) -> FakeForwardBackwardOutput:
        return await self.forward_backward_async(data, loss_fn, loss_fn_config, forward_only=True)

    async def optim_step_async(self, optim_params: Any = None, *, adam_params: Any = None) -> dict[str, Any]:
        """Normalised gradient step. The learning-rate *magnitude* is ignored (a real LR would not move a
        tabular toy visibly); only ``learning_rate == 0`` disables the update."""
        if optim_params is not None and adam_params is not None:
            raise ValueError("pass optim_params or adam_params, not both")
        params = adam_params if adam_params is not None else optim_params
        sent = {key: float(value) for key, value in vars(params).items()} if params is not None else {}
        unknown = sorted(set(sent) - ADAM_FIELDS)
        if unknown:
            raise FakeBadRequestError(f"400: AdamParams does not take {', '.join(unknown)}")
        _require_finite("optim_params", list(sent.values()))
        self.optim_params.append(sent)
        grad, self._grad = self._grad, {}
        pre_clip_norm = math.sqrt(sum(v * v for row in grad.values() for v in row.values()))
        grad_clip_norm = sent.get("grad_clip_norm", 0.0)
        if grad_clip_norm > 0.0 and pre_clip_norm > grad_clip_norm:
            scale = grad_clip_norm / (pre_clip_norm + 1e-6)
            grad = {key: {tok: val * scale for tok, val in row.items()} for key, row in grad.items()}
        peak = max((abs(v) for row in grad.values() for v in row.values()), default=0.0)
        if peak > 0.0 and sent.get("learning_rate", 1.0) != 0.0:
            for key, row in grad.items():
                theta = self._policy.theta.setdefault(key, {})
                for tok, value in row.items():
                    theta[tok] = theta.get(tok, 0.0) - self._service.step_size * value / peak
        self.optim_steps += 1
        return {
            "metrics": {"grad_norm": float(pre_clip_norm), "step": float(self.optim_steps)},
            "grad_peak": float(peak),
            "grad_norm": float(pre_clip_norm),
        }

    def _refuse_all_zero_adapter(self) -> None:
        if self.optim_steps and not any(value for row in self._policy.theta.values() for value in row.values()):
            raise FakeRequestFailedError(
                f"ENGINE_ERROR: refusing to write an all-zero adapter: step={self.optim_steps} but the "
                "exported delta is 0 (every optimizer step so far had a zero gradient)", category="server")

    def _save(self, kind: str, name: str, overwrite: bool) -> str:
        path = f"mint://fake/{self.model_id}/{kind}/{_save_name(name)}"
        if path in self._service.saved and not overwrite:
            raise FakeBadRequestError(f"400: {kind} {name!r} already exists (pass overwrite=True to replace it)")
        self._refuse_all_zero_adapter()
        self._service.saved[path] = self._policy.snapshot()
        self._service._register_artifact(
            kind="sampler" if kind == "adapters" else "state",
            uri=path, name=name, base_model=self.base_model, training_model_id=self.model_id,
        )
        return path

    async def load_weights_async(self, path: str, *, optimizer: bool = True) -> dict[str, Any]:
        if "/checkpoints/" not in str(path) or path not in self._service.saved:
            raise FakeRequestFailedError(f"{path!r} is not a saved training state", category="user")
        saved = self._service.saved[path]
        self._policy.theta = {key: dict(row) for key, row in saved.theta.items()}
        return {"path": path, "optimizer": bool(optimizer)}

    async def load_state_with_optimizer_async(self, path: str) -> dict[str, Any]:
        return await self.load_weights_async(path, optimizer=True)

    async def save_state_async(self, name: str, ttl_seconds: Any = None, overwrite: bool = False,
                               user_metadata: dict[str, str] | None = None) -> str:
        return self._save("checkpoints", name, overwrite)

    async def save_weights_only_async(self, name: str, ttl_seconds: int | None = None,
                                      user_metadata: dict[str, str] | None = None, *,
                                      overwrite: bool = False) -> str:
        if isinstance(name, str) and (name == EPHEMERAL_PREFIX or name.startswith(f"{EPHEMERAL_PREFIX}-")):
            raise FakeBadRequestError(f"400: the {EPHEMERAL_PREFIX!r} prefix is reserved for sampler exports")
        return self._save("adapters", name, overwrite)

    async def save_weights_and_get_sampler_async(self, *, record_stability_info: bool = False,
                                                 kind: str = "snapshot") -> FakeSampler:
        """No ``name``, no ``ttl_seconds``: the SDK names the export itself, so passing either raises
        ``TypeError`` here exactly as it does there."""
        if kind != "snapshot":
            raise NotImplementedError("the fake backend publishes snapshot samplers only")
        self._refuse_all_zero_adapter()
        self.published += 1
        self._service._check_catalog(self.base_model)
        return FakeSampler(self._service, self._policy.snapshot(), f"snapshot-{self.published}",
                           not_ready_failures=self._service.not_ready_failures, hangs=self._service.warmup_hangs)


# ===== Service client =====


class FakeServiceClient:
    """``mind_recursive.ServiceClient``, offline.

    - ``transition_bias``: optional ``{(prev_token, next_token): logit}`` prior, so a toy task produces
      task-shaped text instead of noise.
    - ``not_ready_failures``: the first N samples from *each* freshly published sampler fail not-ready.
    - ``warmup_hangs``: the first N samples from *each* freshly published sampler are never answered.
    - ``training_models``: the Model Catalog. When given, both trainers and samplers refuse any other
      base model with HTTP 404.

    ``sampler_requests`` records what every ``create_sampler_async`` call asked for.

    ``reports`` records every ``log`` / ``event`` / ``metric`` / ``artifact`` / ``summary`` call as
    ``(kind, payload)``; like the SDK's reporter, these never raise for a well-formed call.
    """

    def __init__(self, vocab_size: int = 128, seed: int = 0, eos_token_id: int = 2,
                 transition_bias: Mapping[tuple[int, int], float] | None = None, step_size: float = 0.5,
                 not_ready_failures: int = 0, warmup_hangs: int = 0,
                 training_models: Sequence[str] | None = None):
        self.vocab_size, self.seed, self.eos_token_id, self.step_size = vocab_size, seed, eos_token_id, step_size
        self.not_ready_failures, self.warmup_hangs = not_ready_failures, warmup_hangs
        self.training_models = None if training_models is None else tuple(training_models)
        self.sampler_requests: list[dict[str, str | None]] = []
        self.session_id: str | None = "fake-session"
        self._bias = dict(transition_bias or {})
        self._policy = _Policy(vocab_size, seed, self._bias)  # one training model per session
        self._trainers = 0
        self._seen_prompts: list[list[int]] = []
        self.saved: dict[str, _Policy] = {}  # mint:// path -> the weights saved there
        self.artifacts: list[FakeArtifact] = []  # newest appended last; FakeArtifactsAPI lists newest first
        self._artifact_seq = 0
        self.reports: list[tuple[str, dict[str, Any]]] = []
        self.closed: str | None = None  # the status the session was closed with ("" when none was given)

    def _register_artifact(self, *, kind: str, uri: str, name: str, base_model: str,
                           training_model_id: str) -> FakeArtifact:
        self._artifact_seq += 1
        art = FakeArtifact(
            artifact_id=f"fake-art-{self._artifact_seq:04d}",
            kind=kind,
            source="custom",
            uri=uri,
            name=name,
            base_model=base_model,
            service_session_id=self.session_id,
            training_model_id=training_model_id,
            expired=False,
        )
        self.artifacts.append(art)
        return art

    def _cache_hit(self, prompt: list[int]) -> int:
        """Longest prefix shared with an earlier prompt: what an append-only (TITO) client gets for free."""
        best = 0
        for seen in self._seen_prompts:
            shared = 0
            for a, b in zip(seen, prompt, strict=False):
                if a != b:
                    break
                shared += 1
            best = max(best, shared)
        self._seen_prompts = (self._seen_prompts + [prompt])[-64:]
        return best

    def _check_catalog(self, base_model: str) -> None:
        if self.training_models is not None and base_model not in self.training_models:
            raise FakeNotFoundError(f"404: base_model {base_model!r} is not in the model catalog")

    def _new_trainer(self, base_model: str, rank: int | None) -> FakeLoraTrainer:
        self._check_catalog(base_model)
        if rank is not None and rank not in LORA_RANKS:
            raise FakeBadRequestError(f"400: LoRA rank {rank} is not supported (megatron takes {LORA_RANKS})")
        self._trainers += 1
        return FakeLoraTrainer(self, self._policy, base_model, f"fake-model-{self._trainers}")

    async def create_lora_trainer_async(self, base_model: str, rank: int = 32, seed: int | None = None,
                                        train_mlp: bool = True, train_attn: bool = True,
                                        train_unembed: bool = False, user_metadata: dict[str, Any] | None = None,
                                        optimizer: Any | None = None) -> FakeLoraTrainer:
        return self._new_trainer(base_model, rank)

    async def create_lora_trainer_from_state_async(self, path: str, *, base_model: str, rank: int | None = None,
                                                   train_mlp: bool | None = None, train_attn: bool | None = None,
                                                   load_optimizer: bool | None = None,
                                                   user_metadata: dict[str, Any] | None = None) -> FakeLoraTrainer:
        if not isinstance(base_model, str) or not base_model:
            raise FakeBadRequestError("400: create_lora_trainer_from_state requires a non-empty base_model")
        if "/checkpoints/" not in str(path) or path not in self.saved:
            raise FakeRequestFailedError(f"{path!r} is not a saved training state", category="user")
        trainer = self._new_trainer(base_model, rank)
        self._policy.theta = {key: dict(row) for key, row in self.saved[path].theta.items()}
        return trainer

    async def create_sampler_async(self, model_path: str | None = None, *, base_model: str | None = None,
                                   model_id: str | None = None, kind: str = "snapshot",
                                   record_stability_info: bool = False, deploy_base_model: str | None = None,
                                   training_model_id: str | None = None) -> FakeSampler:
        if kind != "snapshot":
            raise NotImplementedError("the fake backend serves snapshot samplers only")
        if not base_model and not model_path:
            raise ValueError("pass base_model or model_path")
        resolved_base = base_model or deploy_base_model
        if model_path is None:
            self.sampler_requests.append({"model_path": None, "base_model": resolved_base})
            if resolved_base:
                self._check_catalog(str(resolved_base))
            return FakeSampler(self, _Policy(self.vocab_size, self.seed, self._bias), "base")  # no trained delta
        if model_path not in self.saved:
            self.sampler_requests.append({"model_path": model_path, "base_model": resolved_base})
            if resolved_base:
                self._check_catalog(str(resolved_base))
            raise FakeRequestFailedError(f"{model_path!r} is not a saved weights path", category="user")
        if not resolved_base:
            resolved_base = next((a.base_model for a in self.artifacts if a.uri == model_path), None)
        self.sampler_requests.append({"model_path": model_path, "base_model": resolved_base})
        if resolved_base:
            self._check_catalog(str(resolved_base))
        # The label seeds what the sampler draws. It is the save's place among the session's saves and not
        # its path: what a run calls its saves (a name with the time in it) must not change what it samples.
        return FakeSampler(self, self.saved[model_path].snapshot(), f"saved-{list(self.saved).index(model_path)}")

    # Reporting: the five methods of ``ServiceClient``, with its signatures, recorded instead of sent.

    def log(self, message: str, *, level: str = "info", step: int | None = None) -> None:
        self.reports.append(("log", {"message": str(message), "level": level, "step": step}))

    def event(self, type: str, *, level: str = "info", code: str | None = None,
              message: str | None = None, data: dict[str, Any] | None = None, step: int | None = None) -> None:
        self.reports.append(("event", {"type": type, "level": level, "code": code, "message": message,
                                       "data": data, "step": step}))

    def metric(self, metrics: dict[str, Any], *, step: int, stage: str | None = None, total: int | None = None,
               timings: dict[str, float] | None = None, counters: dict[str, int] | None = None) -> None:
        self.reports.append(("metric", {"metrics": dict(metrics), "step": int(step), "stage": stage,
                                        "total": total, "timings": timings, "counters": counters}))

    def artifact(self, uri: str, *, type: str, name: str | None = None, version: str | None = None,
                 description: str | None = None, metadata: dict[str, Any] | None = None,
                 training_model_id: str | None = None, base_model: str | None = None,
                 ttl_seconds: int | None = None) -> None:
        self.reports.append(("artifact", {"uri": str(uri), "type": type, "name": name, "metadata": metadata}))

    def summary(self, mapping: dict[str, Any] | None = None, /, **kwargs: Any) -> None:
        self.reports.append(("summary", {**(mapping or {}), **kwargs}))

    async def aclose(self, status: str | None = None, detail: str | None = None) -> None:
        """Finish the session, as ``ServiceClient.aclose`` does. The first close wins."""
        if self.closed is None:
            self.closed, self.session_id = status or "", None

    close_async = aclose


# ===== Managed deployments & /v1/completions fake =====


@dataclass
class FakePage(Generic[T_Item]):
    """Mirrors ``mind_recursive.platform.Page``."""

    items: list[T_Item]
    total: int

    def __iter__(self):
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)


@dataclass
class FakeArtifact:
    """Mirrors ``mind_recursive.platform.Artifact``."""

    artifact_id: str
    owner_uid: str | None = None
    kind: str | None = None
    source: str | None = None
    uri: str | None = None
    name: str | None = None
    base_model: str | None = None
    upstream: str | None = "mint"
    execution_id: str | None = None
    service_session_id: str | None = None
    training_model_id: str | None = None
    training_name: str | None = None
    created_at: int | None = None
    expires_at: int | None = None
    expired: bool = False
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def is_checkpoint(self) -> bool:
        return self.kind == "state"

    @property
    def is_sampler(self) -> bool:
        return self.kind == "sampler"

    @property
    def can_train(self) -> bool:
        return self.is_checkpoint and bool(self.base_model) and not self.expired

    @property
    def deployable(self) -> bool:
        return self.is_sampler and bool(self.base_model) and not self.expired


@dataclass
class FakeDeployment:
    """Mirrors ``mind_recursive.platform.Deployment``."""

    deployment_id: str
    owner_uid: str | None = None
    artifact_id: str | None = None
    artifact_name: str | None = None
    display_name: str | None = None
    public_model_id: str | None = None
    base_model: str | None = None
    source: str | None = None
    train_kind: str | None = None
    desired_state: str | None = None
    state: str | None = None
    loaded: bool = False
    healthy: bool = False
    route_ready: bool = False
    resources_released: bool = False
    route_removed: bool = False
    is_queued: bool = False
    created_at: int | None = None
    updated_at: int | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def ready(self) -> bool:
        return self.state == "ready"


class FakeArtifactsAPI:
    """Offline ``UserClient.artifacts`` mirroring ``mind_recursive.platform.Artifacts``."""

    def __init__(self, user_client: FakeUserClient):
        self._user = user_client

    def _all(self) -> list[FakeArtifact]:
        return list(reversed(self._user._service.artifacts))

    def list(
        self, *, page: int | None = None, page_size: int | None = None, kind: str | None = None,
        source: str | None = None, base_model: str | None = None, training_id: str | None = None,
        keyword: str | None = None,
    ) -> FakePage[FakeArtifact]:
        self._user._check_open()
        items = self._all()
        if kind is not None:
            items = [a for a in items if a.kind == kind]
        if source is not None:
            items = [a for a in items if a.source == source]
        if base_model is not None:
            items = [a for a in items if a.base_model == base_model]
        if training_id is not None:
            items = [a for a in items if a.execution_id == training_id or a.service_session_id == training_id]
        if keyword:
            needle = keyword.lower()
            items = [a for a in items if needle in (a.name or "").lower() or needle in (a.uri or "").lower()]
        total = len(items)
        p = max(1, int(page or 1))
        ps = max(1, int(page_size or 20))
        start = (p - 1) * ps
        return FakePage([replace(a) for a in items[start: start + ps]], total)

    def get(self, artifact_id: str) -> FakeArtifact:
        self._user._check_open()
        for art in self._all():
            if art.artifact_id == artifact_id:
                return replace(art)
        raise FakeNotFoundError(f"404: artifact {artifact_id!r} not found")

    def delete(self, artifact_id: str) -> None:
        self._user._check_open()
        live = [d for d in self._user._deployments.values() if d.artifact_id == artifact_id]
        if live:
            raise FakeBadRequestError(
                f"409: artifact {artifact_id!r} is still referenced by deployment {live[0].deployment_id!r}"
            )
        arts = self._user._service.artifacts
        for idx, art in enumerate(arts):
            if art.artifact_id == artifact_id:
                del arts[idx]
                return
        raise FakeNotFoundError(f"404: artifact {artifact_id!r} not found")


class FakeDeploymentsAPI:
    """Offline ``UserClient.deployments`` mirroring ``mind_recursive.platform.Deployments``.

    Enforces MinT's server constraints:
    - only ``kind='sampler'`` deployable artifacts can be deployed (no pure base model);
    - ``create`` returns ``state='pending'`` with ``public_model_id=None`` (idempotent per ``artifact_id``);
    - ``get`` / ``wait(until='ready')`` assigns a ``public_model_id`` distinct from ``deployment_id``;
    - ``delete`` refuses ``ready`` / ``pending`` deployments while allowing ``stopped`` / ``failed`` / ``unknown``.
    """

    def __init__(self, user_client: FakeUserClient):
        self._user = user_client

    def create(
        self, *, artifact_id: str, display_name: str | None = None, source: str | None = None,
    ) -> FakeDeployment:
        self._user._check_open()
        art = self._user.artifacts.get(artifact_id)
        if not art.deployable:
            raise FakeBadRequestError(f"400: artifact {artifact_id!r} (kind={art.kind!r}) is not a deployable sampler")
        # Idempotent per artifact_id (matches biz_molfleet/biz.go:240-241,298-300).
        for existing in self._user._deployments.values():
            if existing.artifact_id == artifact_id:
                return replace(existing)
        self._user._dep_seq += 1
        seq = self._user._dep_seq
        dep = FakeDeployment(
            deployment_id=f"fake-dep-{seq:04d}",
            artifact_id=artifact_id,
            artifact_name=art.name,
            display_name=display_name or "",
            public_model_id=None,
            base_model=art.base_model,
            source=source,
            desired_state="active",
            state="pending",
        )
        dep.raw.setdefault("run", 1)
        self._user._deployments[dep.deployment_id] = dep
        return replace(dep, raw=dict(dep.raw))

    def list(
        self, *, state: str | None = None, page: int | None = None, page_size: int | None = None,
    ) -> FakePage[FakeDeployment]:
        self._user._check_open()
        items = list(self._user._deployments.values())
        if state is not None:
            items = [d for d in items if d.state == state]
        total = len(items)
        p = max(1, int(page or 1))
        ps = max(1, int(page_size or 20))
        start = (p - 1) * ps
        return FakePage([replace(d) for d in items[start: start + ps]], total)

    def _advance_pending(self, dep: FakeDeployment) -> None:
        if dep.state == "pending" and dep.desired_state == "active":
            if self._user.wait_ready_faults:
                fault = self._user.wait_ready_faults.pop(0)
                if isinstance(fault, BaseException):
                    raise fault
                if isinstance(fault, str):
                    dep.state = fault
                    return
            if dep.public_model_id is None:
                self._user._pub_seq += 1
                dep.public_model_id = f"fake-pub-{self._user._pub_seq:04d}"
            dep.state = "ready"
            dep.loaded = True
            dep.healthy = True
            if self._user.route_ready_delay_polls > 0:
                self._user.route_ready_delay_polls -= 1
                dep.route_ready = False
            else:
                dep.route_ready = True
        elif dep.state == "ready" and not dep.route_ready:
            if self._user.route_ready_delay_polls > 0:
                self._user.route_ready_delay_polls -= 1
            else:
                dep.route_ready = True

    def get(self, deployment_id: str) -> FakeDeployment:
        self._user._check_open()
        dep = self._user._deployments.get(deployment_id)
        if dep is None:
            raise FakeNotFoundError(f"404: deployment {deployment_id!r} not found (code=170001)")
        if self._user.auto_ready_on_get:
            self._advance_pending(dep)
        return replace(dep, raw=dict(dep.raw))

    def stop(self, deployment_id: str, *, expected_run: int | None = None) -> FakeDeployment:
        self._user._check_open()
        dep = self._user._deployments.get(deployment_id)
        if dep is None:
            raise FakeNotFoundError(f"404: deployment {deployment_id!r} not found (code=170001)")
        if expected_run is not None and expected_run != 0:
            current_run = int(dep.raw.get("run", 1))
            if int(expected_run) != current_run:
                err = FakeBadRequestError(
                    f"409: deployment {deployment_id!r} run mismatch "
                    f"(expected_run={expected_run}, current={current_run})"
                )
                err.status = 409
                raise err
        dep.desired_state = "stopped"
        if dep.state != "failed":
            dep.state = "stopped"
        dep.loaded = False
        dep.healthy = False
        dep.route_ready = False
        dep.resources_released = True
        dep.route_removed = True
        return replace(dep, raw=dict(dep.raw))

    def start(self, deployment_id: str) -> FakeDeployment:
        self._user._check_open()
        dep = self._user._deployments.get(deployment_id)
        if dep is None:
            raise FakeNotFoundError(f"404: deployment {deployment_id!r} not found (code=170001)")
        if dep.state in ("stopped", "failed"):
            dep.raw["run"] = int(dep.raw.get("run", 1)) + 1
            dep.desired_state = "active"
            dep.state = "pending"
            dep.loaded = False
            dep.healthy = False
            dep.route_ready = False
            dep.resources_released = False
            dep.route_removed = False
            if isinstance(dep.raw, dict):
                dep.raw.pop("fleet_state", None)
                dep.raw.pop("last_error", None)
        return replace(dep, raw=dict(dep.raw))

    def delete(self, deployment_id: str) -> FakeDeployment:
        self._user._check_open()
        dep = self._user._deployments.get(deployment_id)
        if dep is None:
            raise FakeNotFoundError(f"404: deployment {deployment_id!r} not found (code=170001)")
        if dep.state in ("ready", "pending"):
            raise FakeBadRequestError(
                f"400: 请先停止部署，待部署已停止后再删除 (deployment={deployment_id}, state={dep.state})"
            )
        del self._user._deployments[deployment_id]
        deleted = replace(dep, state="deleting")
        self._user.deleted_deployment_ids.append(deployment_id)
        return deleted

    def wait(
        self, deployment_id: str, *, until: str = "ready", timeout: float | None = 1800.0,
        poll_interval: float = 10.0,
    ) -> FakeDeployment:
        self._user._check_open()
        if until not in ("ready", "stopped"):
            raise ValueError("until must be 'ready' or 'stopped'")
        dep = self._user._deployments.get(deployment_id)
        if dep is None:
            raise FakeNotFoundError(f"404: deployment {deployment_id!r} not found (code=170001)")
        if until == "ready":
            self._advance_pending(dep)
            if dep.state == "ready":
                dep.route_ready = True
        else:
            if dep.state != "failed":
                dep.state = "stopped"
            dep.desired_state = "stopped"
        return replace(dep)


class FakeDeploymentSampler:
    """Offline counterpart of ``DeploymentSampler`` for managed ``POST /v1/completions`` deployments."""

    def __init__(
        self, user_client: FakeUserClient, policy: _Policy, *, deployment_id: str, public_model_id: str,
        artifact_id: str, stream_chunk_size: int = 2, not_ready_failures: int = 0, hangs: int = 0,
    ):
        self._user = user_client
        self._service = user_client._service
        self._policy = policy
        self.deployment_id = deployment_id
        self.public_model_id = public_model_id
        self.artifact_id = artifact_id
        self.stream_chunk_size = max(1, int(stream_chunk_size))
        self._not_ready_left = not_ready_failures
        self._hangs_left = hangs
        self.stream_faults: list[Any] = []
        self.sample_calls = 0
        self.stream_calls = 0
        self.non_stream_calls = 0
        self.closed = False
        self.close_calls = 0
        self._calls: dict[int, int] = {}

    async def aclose(self) -> None:
        self.closed = True
        self.close_calls += 1

    def _check_ready(self) -> None:
        if self.closed:
            raise RuntimeError(f"FakeDeploymentSampler for {self.public_model_id} is closed")
        dep = self._user._deployments.get(self.deployment_id)
        if dep is None or dep.state != "ready" or dep.public_model_id != self.public_model_id:
            raise FakeNotFoundError(f"404: Model not found ({self.public_model_id})")

    async def sample_completions_async(
        self, prompt_ids: Sequence[int], sampling_params: Mapping[str, Any], *,
        topk_sample_logprobs: int = 0, timeout_s: float = 1200.0,
        stream: bool = True, stream_retries: int = 1,
    ) -> Any:
        from .client import (
            COMPLETIONS_ALLOWED_PARAMS,
            CompletionsAPIError,
            MintCallTimeoutError,
            SampledTokens,
            StreamTruncatedError,
            is_transient_error,
        )

        if topk_sample_logprobs > 0:
            raise FakeBadRequestError(
                "/v1/completions top_logprobs returns decoded text keys rather than integer token IDs and "
                "cannot supply topk_sample_logprobs (needed by score_centering)"
            )
        unknown = sorted(set(sampling_params) - COMPLETIONS_ALLOWED_PARAMS)
        if unknown:
            raise TypeError(f"unsupported /v1/completions sampling_params key(s): {', '.join(unknown)}")
        ids = [int(t) for t in prompt_ids]
        if not ids:
            raise FakeBadRequestError("400: empty prompt")
        if sampling_params.get("stop") and sampling_params.get("stop_tokens"):
            raise ValueError("pass stop or stop_tokens, not both")

        max_tokens = int(sampling_params.get("max_tokens") or 512)
        temperature = float(1.0 if sampling_params.get("temperature") is None else sampling_params["temperature"])
        top_p = float(1.0 if sampling_params.get("top_p") is None else sampling_params["top_p"])
        top_k_raw = sampling_params.get("top_k")
        top_k = int(top_k_raw) if top_k_raw is not None else -1
        _require_finite("sampling_params", [temperature, top_p])
        stop_ids = {self._service.eos_token_id, *(int(t) for t in (sampling_params.get("stop_tokens") or []))}

        for attempt in range(stream_retries + 1):
            try:
                async with asyncio.timeout(timeout_s) as deadline:
                    self._check_ready()
                    self.sample_calls += 1
                    if stream:
                        self.stream_calls += 1
                    else:
                        self.non_stream_calls += 1
                    if self._hangs_left > 0:
                        self._hangs_left -= 1
                        await asyncio.Event().wait()
                    if self._not_ready_left > 0:
                        self._not_ready_left -= 1
                        raise CompletionsAPIError(
                            "Deployment upstream request failed", status=503,
                            request_id=f"fake-req-{self.deployment_id}-{self.sample_calls}",
                        )
                    fault = self.stream_faults.pop(0) if self.stream_faults else None
                    if fault == "truncate":
                        raise StreamTruncatedError(
                            "completions stream ended before [DONE]",
                            request_id=f"fake-req-{self.deployment_id}-{self.sample_calls}",
                        )
                    if fault == "missing_finish":
                        raise StreamTruncatedError(
                            "completions stream ended without finish_reason",
                            request_id=f"fake-req-{self.deployment_id}-{self.sample_calls}",
                        )
                    if isinstance(fault, BaseException):
                        raise fault

                    context = _fingerprint(ids)
                    call = self._calls.get(context, 0)
                    self._calls[context] = call + 1
                    seed = zlib.crc32(f"{self._service.seed}:{self.public_model_id}:{context}:{call}".encode())
                    helper = FakeSampler(self._service, self._policy, self.public_model_id)
                    seq = helper._generate(
                        ids[-1], context, random.Random(seed), max_tokens, temperature, top_p, top_k, stop_ids, 0,
                    )
                    # Simulate multi-token SSE chunk assembly when streaming.
                    tokens: list[int] = []
                    logprobs: list[float] = []
                    if stream:
                        for i in range(0, len(seq.tokens), self.stream_chunk_size):
                            tokens.extend(seq.tokens[i: i + self.stream_chunk_size])
                            logprobs.extend(seq.logprobs[i: i + self.stream_chunk_size])
                    else:
                        tokens = list(seq.tokens)
                        logprobs = list(seq.logprobs)
                    return SampledTokens(
                        tokens=tokens,
                        logprobs=logprobs,
                        stop_reason=seq.stop_reason,
                        prompt_cache_hit_tokens=self._service._cache_hit(ids),
                        latency_s=0.0,
                        request_id=f"fake-req-{self.deployment_id}-{self.sample_calls}",
                    )
            except TimeoutError as exc:
                if deadline.expired():
                    raise MintCallTimeoutError(f"sample did not return within {timeout_s:g} s") from exc
                raise
            except Exception as exc:
                if attempt >= stream_retries or not is_transient_error(exc):
                    raise
        raise AssertionError("unreachable")  # pragma: no cover

    async def sample_async(self, prompt: Any, num_samples: int = 1, sampling_params: Any = None, *,
                           topk_sample_logprobs: int = 0) -> FakeSampleResponse:
        if num_samples != 1:
            raise ValueError(f"FakeDeploymentSampler.sample_async supports num_samples=1, got {num_samples}")
        ids = _ints(prompt)
        params: dict[str, Any] = {}
        if isinstance(sampling_params, Mapping):
            params = dict(sampling_params)
        elif sampling_params is not None:
            for key in ("max_tokens", "temperature", "top_p", "top_k", "seed", "stop", "stop_tokens"):
                val = getattr(sampling_params, key, None)
                if val is not None:
                    params[key] = val
        sampled = await self.sample_completions_async(
            ids, params, topk_sample_logprobs=topk_sample_logprobs, stream=False, stream_retries=0,
        )
        return FakeSampleResponse(
            sequences=[FakeSampledSequence(sampled.tokens, sampled.logprobs, sampled.stop_reason)],
            prompt_cache_hit_tokens=sampled.prompt_cache_hit_tokens,
        )


class FakeUserClient:
    """Offline ``mind_recursive.UserClient`` wired to a ``FakeServiceClient``."""

    def __init__(self, service: FakeServiceClient | None = None, *, stream_chunk_size: int = 2,
                 not_ready_failures: int = 0, warmup_hangs: int = 0,
                 auto_ready_on_get: bool = True, route_ready_delay_polls: int = 0):
        self._service = service if service is not None else FakeServiceClient()
        self._stream_chunk_size = max(1, int(stream_chunk_size))
        self._not_ready_failures = not_ready_failures
        self._warmup_hangs = warmup_hangs
        self.auto_ready_on_get = auto_ready_on_get
        self.route_ready_delay_polls = max(0, int(route_ready_delay_polls))
        self._deployments: dict[str, FakeDeployment] = {}
        self._dep_seq = 0
        self._pub_seq = 0
        self.deleted_deployment_ids: list[str] = []
        self.wait_ready_faults: list[BaseException | str] = []
        self.created_samplers: list[FakeDeploymentSampler] = []
        self.closed = False
        self.artifacts = FakeArtifactsAPI(self)
        self.deployments = FakeDeploymentsAPI(self)

    def _check_open(self) -> None:
        if self.closed:
            raise FakeConfigurationError("this UserClient has been closed")

    def make_deployment_sampler(
        self, *, deployment_id: str, public_model_id: str, artifact_id: str,
    ) -> FakeDeploymentSampler:
        art = self.artifacts.get(artifact_id)
        policy = (
            self._service.saved[art.uri]
            if art.uri and art.uri in self._service.saved
            else self._service._policy.snapshot()
        )
        sampler = FakeDeploymentSampler(
            self, policy, deployment_id=deployment_id, public_model_id=public_model_id,
            artifact_id=artifact_id, stream_chunk_size=self._stream_chunk_size,
            not_ready_failures=self._not_ready_failures, hangs=self._warmup_hangs,
        )
        self.created_samplers.append(sampler)
        return sampler

    def close(self) -> None:
        self.closed = True
