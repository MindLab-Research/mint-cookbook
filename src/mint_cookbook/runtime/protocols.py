"""The two seams a custom backend plugs into: who samples, and how new weights reach the sampler.

Both are structural: nothing has to inherit from them. ``mind_recursive.Sampler`` and
``client.publish_sampler_weights`` already fit; so does anything with the same shape, such as an external
inference server that hot-swaps adapters.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Sampler(Protocol):
    """What rollouts sample from: the sampling surface of ``mind_recursive.Sampler``.

    ``prompt`` is a ``ModelInput``, ``sampling_params`` a ``SamplingParams``; ``sample_async`` returns a
    response with ``sequences[i].tokens`` / ``.logprobs`` / ``.stop_reason`` / ``.topk_logprobs`` and
    ``prompt_cache_hit_tokens``. Samplers that also expose ``fleet_model_id`` and
    ``sample_stream_async`` are driven over native token streaming by default
    (``client.sample_tokens_async(..., stream=True)``); pass ``stream=False`` for ``sample_async``.
    Rollout code does not call these methods directly: it calls ``client.sample_tokens_async``, which
    builds the SDK types, applies the deadline and returns a ``SampledTokens``.
    """

    async def sample_async(self, prompt: Any, num_samples: int = 1, sampling_params: Any = None, *,
                           topk_sample_logprobs: int = 0) -> Any: ...


@dataclass(frozen=True)
class PublishResult:
    """What publishing a snapshot produced: the sampler that serves it, and how long it took."""

    sampler: Sampler
    save_s: float  # the weights export (first hop)
    ready_s: float  # settle delay, warm-up samples and back-offs together (and the deployment, when the
    # caller names the sampler's base model: see ``publish_sampler_weights``)
    warmup_attempts: int


# ``publisher(trainer, policy_version)``: make the trainer's current weights available for sampling and
# return only once the sampler can serve them. Readiness settings are bound beforehand
# (``functools.partial(publish_sampler_weights, warmup_prompt_ids=...)`` or a closure), never passed
# through the caller.
WeightPublisher = Callable[[Any, int], Awaitable[PublishResult]]
