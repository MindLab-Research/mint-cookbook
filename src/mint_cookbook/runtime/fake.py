"""Offline fake of the MinT service: deterministic, pure Python, no network.

``FakeServiceClient`` / ``FakeLoraTrainer`` / ``FakeSampler`` carry the method names and signatures of
``mind_recursive.ServiceClient`` / ``LoraTrainer`` / ``Sampler`` (0.2.1), so ``runtime.client`` drives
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
- every ``forward_backward`` in flight at once is merged into one primitive with no token budget
  (``max_tokens_per_fb``): concurrent calls run out of memory, sequential ones do not;
- the first sample from freshly published weights can fail with "input artifact cannot satisfy load
  options" (``not_ready_failures``), or be accepted and never answered (``warmup_hangs``);
- a LoRA rank other than 8, 16 or 32 is refused when the trainer is created;
- saving weights after an optimizer step is refused while the adapter is still all zero (every step so
  far had a zero gradient: zero advantages or zero weights);
- ``save_weights_and_get_sampler_async`` takes neither ``name`` nor ``ttl_seconds`` (``TypeError``);
  ``save_weights_only_async`` refuses the reserved ``ephemeral`` prefix; a save name must be URL-safe and
  new unless ``overwrite`` is set;
- ``create_sampler_async(model_path=...)`` and ``create_lora_trainer_from_state_async`` need ``base_model``;
- the sampling plane does not know a base model by a name with a deployment suffix (``org/Model:512K``):
  ``create_sampler_async`` fails with ``unknown_base_model``, and so does the sampler half of
  ``save_weights_and_get_sampler_async`` on a trainer created with such a name, after its export;
- a training catalog (``training_models``) refuses any other name when a trainer is created (HTTP 404);
- ``optim_step_async`` takes the six ``AdamParams`` fields and nothing else.

The policy: ``logits(context, prev)[tok] = noise(prev, tok) + bias(prev, tok) + theta[context, prev][tok]``
where ``context`` fingerprints the first prompt segment. ``optim_step`` moves ``theta`` along the
accumulated gradient, so every published snapshot samples from a visibly different distribution.
"""

from __future__ import annotations

import asyncio
import math
import random
import re
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

NOT_READY_MESSAGE = "input artifact cannot satisfy load options"
LOG_RATIO_CLAMP = 20.0  # MinT clamps log p - log q to +-20 in every ratio loss
LORA_RANKS = (8, 16, 32)  # the only ranks MinT's megatron trainer accepts
HEAD_MASS_TOL = 1e-3  # a top-k head's probability mass may not exceed 1 + this
TOPK_PAD = (0, -99999.0)  # the server's filler for an empty top-k cell
EPHEMERAL_PREFIX = "ephemeral"  # reserved by the SDK for save_weights_and_get_sampler exports
DEPLOYMENT_SUFFIX = re.compile(r":[A-Za-z0-9]+$")  # ``org/Model:512K``: a training name the sampling plane lacks
ADAM_FIELDS = {"learning_rate", "beta1", "beta2", "eps", "weight_decay", "grad_clip_norm"}
IS_KEYS = {"mask_low", "mask_high", "truncate_at", "score_centering"}
CLIP_KEYS = {"clip_low_threshold", "clip_high_threshold"}
LOSS_CONFIG_KEYS = {"cross_entropy": set(), "importance_sampling": IS_KEYS, "ppo": CLIP_KEYS, "cispo": CLIP_KEYS}
# MinT's ``LossFnInputs`` denies unknown fields: anything else (``sequence_ratio_mask``, ...) is a 400.
LOSS_INPUT_KEYS = {"target_tokens", "weights", "logprobs", "advantages", "sampler_topk_token_ids",
                   "sampler_topk_logprobs"}


class FakeRequestFailedError(RuntimeError):
    """A request the service accepted and then failed (the shape of ``mind_recursive.RequestFailedError``)."""

    def __init__(self, error: str, *, category: str | None = None):
        super().__init__(error)
        self.error, self.category, self.request_id = error, category, None


class FakeBadRequestError(ValueError):
    """A request the wire refused (HTTP 400: the shape of ``mind_recursive.BadRequestError``)."""

    status = 400
    retryable = False


class FakeNotFoundError(LookupError):
    """A name the service does not have (HTTP 404: the shape of ``mind_recursive.NotFoundError``)."""

    status = 404
    retryable = False


@dataclass
class FakeTopkLogprobs:
    """``mind_recursive.TopkLogprobs``: a row-major ``length x k`` block."""

    token_ids: list[int]
    logprobs: list[float]
    k: int
    length: int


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


def _known_to_the_sampling_plane(base_model: str) -> None:
    if DEPLOYMENT_SUFFIX.search(base_model):
        raise FakeRequestFailedError(
            f'molfleet: rejected: 422 {{"detail":{{"base_model":"{base_model}","error":"unknown_base_model"}}}}',
            category="server")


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
    """``mind_recursive.Sampler``: ``sample_async`` over one frozen copy of the policy."""

    def __init__(self, service: FakeServiceClient, policy: _Policy, label: str, not_ready_failures: int = 0,
                 hangs: int = 0):
        self._service, self._policy, self.label = service, policy, label
        self._not_ready_left, self._hangs_left = not_ready_failures, hangs
        self.sample_calls = 0  # requests received, answered or not
        self._calls: dict[int, int] = {}

    async def sample_async(self, prompt: Any, num_samples: int = 1, sampling_params: Any = None,
                           include_prompt_logprobs: bool | None = None, topk_prompt_logprobs: int = 0,
                           topk_sample_logprobs: int = 0, *, seq_id: int | None = None,
                           prompt_logprobs: bool = False) -> FakeSampleResponse:
        self.sample_calls += 1
        if self._hangs_left > 0:  # accepted, never answered: only the caller's deadline ends it
            self._hangs_left -= 1
            await asyncio.Event().wait()
        if self._not_ready_left > 0:
            self._not_ready_left -= 1
            raise FakeRequestFailedError(NOT_READY_MESSAGE)
        if num_samples < 1:
            raise ValueError("num_samples must be at least 1")
        if include_prompt_logprobs or prompt_logprobs or topk_prompt_logprobs:
            raise NotImplementedError("the fake backend scores sampled tokens only, not the prompt")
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
                                            int(topk_sample_logprobs or 0)))
        return FakeSampleResponse(sequences, prompt_cache_hit_tokens=self._service._cache_hit(ids))

    def _generate(self, prev: int, context: int, rng: random.Random, max_tokens: int, temperature: float,
                  top_p: float, top_k: int, stop_ids: set[int], topk: int) -> FakeSampledSequence:
        tokens: list[int] = []
        logprobs: list[float] = []
        head_ids: list[int] = []
        head_lps: list[float] = []
        stop_reason = "length"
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
                row += [TOPK_PAD] * (topk - len(row))  # fewer candidates than k: the server pads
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

    async def optim_step_async(self, optim_params: Any = None, *, adam_params: Any = None) -> dict[str, float]:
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
        peak = max((abs(v) for row in grad.values() for v in row.values()), default=0.0)
        if peak > 0.0 and sent.get("learning_rate", 1.0) != 0.0:
            for key, row in grad.items():
                theta = self._policy.theta.setdefault(key, {})
                for tok, value in row.items():
                    theta[tok] = theta.get(tok, 0.0) - self._service.step_size * value / peak
        self.optim_steps += 1
        return {"grad_peak": peak}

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
        return path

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
        _known_to_the_sampling_plane(self.base_model)  # the SDK deploys under the trainer's own name
        return FakeSampler(self._service, self._policy.snapshot(), f"snapshot-{self.published}",
                           not_ready_failures=self._service.not_ready_failures, hangs=self._service.warmup_hangs)


# ===== Service client =====


class FakeServiceClient:
    """``mind_recursive.ServiceClient``, offline.

    - ``transition_bias``: optional ``{(prev_token, next_token): logit}`` prior, so a toy task produces
      task-shaped text instead of noise.
    - ``not_ready_failures``: the first N samples from *each* freshly published sampler fail not-ready.
    - ``warmup_hangs``: the first N samples from *each* freshly published sampler are never answered.
    - ``training_models``: the training catalog. When given, a trainer on any other base model is refused.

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
        self.reports: list[tuple[str, dict[str, Any]]] = []
        self.closed: str | None = None  # the status the session was closed with ("" when none was given)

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

    def _new_trainer(self, base_model: str, rank: int | None) -> FakeLoraTrainer:
        if self.training_models is not None and base_model not in self.training_models:
            raise FakeNotFoundError("404: base_model is not in the training base model catalog")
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
        self.sampler_requests.append({"model_path": model_path, "base_model": base_model or deploy_base_model,
                                      "training_model_id": training_model_id})
        if base_model or deploy_base_model:
            _known_to_the_sampling_plane(str(base_model or deploy_base_model))
        if model_path is None:
            return FakeSampler(self, _Policy(self.vocab_size, self.seed, self._bias), "base")  # no trained delta
        if not (base_model or deploy_base_model):  # deploying trained weights needs the base they came from
            raise FakeBadRequestError("400: sampling a model_path requires base_model")
        if model_path not in self.saved:
            raise FakeRequestFailedError(f"{model_path!r} is not a saved weights path", category="user")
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
