"""runtime.client: endpoint config, deadlines, SDK type conversion, sequential sub-batching, publishing.

Nothing here opens a session: the SDK is imported for its types and signatures only, and every call runs
against ``runtime.fake`` or a local stub.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import math

import httpx
import mind_recursive as mr
import numpy as np
import pytest
from mind_recursive._proto.encode import encode_datum, encode_forward_backward_request

from mint_cookbook.runtime import client
from mint_cookbook.runtime._packed import PackedRows
from mint_cookbook.runtime.client import (
    DEFAULT_STREAM_RETRIES,
    EndpointConfig,
    MintCallTimeoutError,
    MissingCredentialsError,
    PlainDatum,
    StreamTruncatedError,
    call_async,
    close_service_client,
    create_sampler,
    create_trainer,
    forward_async,
    forward_backward_async,
    is_not_ready_error,
    is_transient_error,
    optim_step_async,
    pack_datums_by_tokens,
    publish_sampler_weights,
    sample_tokens_async,
    sampler_model_name,
    save_training_state,
    save_weights_only,
    to_sdk_datum,
)
from mint_cookbook.runtime.fake import (
    NOT_READY_MESSAGE,
    STREAM_NOT_READY_MESSAGE,
    FakeBadRequestError,
    FakeNotFoundError,
    FakeRequestFailedError,
    FakeServerError,
    FakeServiceClient,
)
from mint_cookbook.runtime.protocols import PublishResult

MODEL = "fake-model"
CATALOG_MODEL, BARE_MODEL = "org/Model:512K", "org/Model"  # canonical catalog name vs stripped HF name


def ce_datum(n: int = 6, start: int = 3) -> PlainDatum:
    tokens = list(range(start, start + n + 1))
    return PlainDatum(tokens[:-1], {"target_tokens": tokens[1:], "weights": [0.0] + [1.0] * (n - 1)})


async def trainer_with_gradient(service: FakeServiceClient | None = None):
    """A trainer that has taken one real step, so its adapter is not all zero and can be saved."""
    service = service or FakeServiceClient()
    trainer = await create_trainer(service, MODEL, rank=8)
    await forward_backward_async(trainer, [ce_datum()], "cross_entropy")
    await optim_step_async(trainer, 1e-4)
    return service, trainer


async def no_sleep(_seconds: float) -> None:
    return None


# ===== Endpoint config =====


def test_endpoint_reads_the_mind_recursive_pair_and_ignores_the_direct_mint_pair():
    env = {"MIND_RECURSIVE_API_KEY": "platform", "MIND_RECURSIVE_BASE_URL": "http://platform.test",
           "MINT_API_KEY": "direct", "MINT_BASE_URL": "http://direct.test"}
    assert EndpointConfig.from_env(env) == EndpointConfig(api_key="platform", base_url="http://platform.test")
    # A platform key never travels to the direct endpoint: without its own URL the SDK origin stands.
    mixed = {"MIND_RECURSIVE_API_KEY": "platform", "MINT_BASE_URL": "http://direct.test"}
    assert EndpointConfig.from_env(mixed) == EndpointConfig(api_key="platform", base_url=None)


def test_endpoint_needs_only_a_key_and_leaves_the_origin_to_the_sdk():
    assert EndpointConfig.from_env({"MIND_RECURSIVE_API_KEY": "k"}).base_url is None
    with pytest.raises(MissingCredentialsError) as error:
        EndpointConfig.from_env({"MIND_RECURSIVE_BASE_URL": "http://only-url.test"})
    assert "MIND_RECURSIVE_API_KEY" in str(error.value) and "only-url" not in str(error.value)
    with pytest.raises(MissingCredentialsError):
        EndpointConfig.from_env({"MIND_RECURSIVE_API_KEY": ""})


@pytest.mark.parametrize(("env", "named"), [
    ({"MINT_API_KEY": "direct-key-value"}, "MINT_API_KEY is set"),
    ({"MINT_BASE_URL": "http://direct.test"}, "MINT_BASE_URL is set"),
    ({"MINT_API_KEY": "direct-key-value", "MINT_BASE_URL": "http://direct.test"},
     "MINT_API_KEY and MINT_BASE_URL are set"),
])
def test_the_direct_mint_pair_is_never_a_fallback_and_the_error_says_not_to_mix_them(env, named):
    """A direct-MinT key is a different credential for a different endpoint: it must not be sent to the
    platform, so its presence is an error with an explanation, never a silent substitute."""
    with pytest.raises(MissingCredentialsError) as error:
        EndpointConfig.from_env(env)
    message = str(error.value)
    assert "missing environment variable MIND_RECURSIVE_API_KEY" in message
    assert named in message and "must not be mixed" in message
    assert "direct-key-value" not in message and "direct.test" not in message  # names only, never values


def test_a_missing_key_without_any_other_variable_gets_no_mixing_hint():
    with pytest.raises(MissingCredentialsError) as error:
        EndpointConfig.from_env({})
    assert "is set" not in str(error.value) and "mint_cookbook.runtime.fake" in str(error.value)


def test_from_env_strips_whitespace_and_treats_a_blank_value_as_not_set():
    env = {"MIND_RECURSIVE_API_KEY": "  platform\n", "MIND_RECURSIVE_BASE_URL": " http://platform.test \n"}
    assert EndpointConfig.from_env(env) == EndpointConfig(api_key="platform", base_url="http://platform.test")
    assert EndpointConfig.from_env({"MIND_RECURSIVE_API_KEY": "k", "MIND_RECURSIVE_BASE_URL": " \t"}).base_url is None
    for blank in ("   ", "\n", "\t \n"):
        with pytest.raises(MissingCredentialsError, match="MIND_RECURSIVE_API_KEY") as caught:
            EndpointConfig.from_env({"MIND_RECURSIVE_API_KEY": blank, "MINT_API_KEY": "  "})
        assert "MINT_API_KEY is set" not in str(caught.value)  # a blank direct-MinT value is not "set" either


def test_from_env_reads_the_process_environment_by_default(monkeypatch):
    monkeypatch.delenv("MIND_RECURSIVE_API_KEY", raising=False)
    monkeypatch.delenv("MIND_RECURSIVE_BASE_URL", raising=False)
    monkeypatch.setenv("MINT_API_KEY", "direct-key-value")
    with pytest.raises(MissingCredentialsError, match="MINT_API_KEY is set"):
        EndpointConfig.from_env()
    monkeypatch.setenv("MIND_RECURSIVE_API_KEY", "platform")
    assert EndpointConfig.from_env() == EndpointConfig(api_key="platform", base_url=None)


def test_endpoint_repr_never_shows_the_key():
    endpoint = EndpointConfig(api_key="very-secret-value", base_url="http://mint.test")
    assert "very-secret-value" not in repr(endpoint) and "very-secret-value" not in str(endpoint)
    assert "mint.test" in repr(endpoint)


def test_the_sdk_reads_only_its_own_variables_and_so_does_this_module():
    from mind_recursive import _config

    assert _config.ENV_API_KEYS == ("MIND_RECURSIVE_API_KEY",) and _config.ENV_BASE_URLS == ("MIND_RECURSIVE_BASE_URL",)


def test_importing_the_package_imports_neither_the_sdk_nor_numpy():
    import subprocess
    import sys

    code = ("import sys, mint_cookbook, mint_cookbook.runtime, mint_cookbook.rl.algo, mint_cookbook.eval, "
            "mint_cookbook.obs, mint_cookbook.render\n"
            "print(sorted(m for m in ('mind_recursive', 'numpy', 'transformers', 'httpx') if m in sys.modules))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


# ===== Deadlines =====


async def test_a_call_past_its_deadline_is_cancelled_and_reported_as_a_mint_timeout():
    cancelled = []

    async def hangs():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    with pytest.raises(MintCallTimeoutError, match="optim_step did not return within 0.01 s"):
        await call_async(hangs(), timeout_s=0.01, what="optim_step")
    assert cancelled == [True]


async def test_a_timeout_raised_by_the_call_itself_is_not_relabelled():
    async def raises():
        raise TimeoutError("from the server")

    with pytest.raises(TimeoutError, match="from the server") as error:
        await call_async(raises(), timeout_s=5.0)
    assert not isinstance(error.value, MintCallTimeoutError)


@pytest.mark.parametrize("timeout_s", [None, 0, -1.0, float("inf"), float("nan"), "5"])
async def test_every_call_needs_a_finite_positive_deadline(timeout_s):
    async def fine():
        return 1

    with pytest.raises(ValueError, match="timeout_s"):
        await call_async(fine(), timeout_s=timeout_s)


def test_default_deadlines_leave_room_for_what_was_measured():
    assert client.DEFAULT_TRAIN_TIMEOUT_S == 2400.0
    assert client.DEFAULT_WARMUP_TIMEOUT_S == 1200.0 and client.DEFAULT_SAMPLE_TIMEOUT_S == 1200.0
    defaults = {name: p.default for name, p in inspect.signature(publish_sampler_weights).parameters.items()}
    assert (defaults["ready_delay_s"], defaults["ready_retries"], defaults["ready_backoff_s"]) == (20.0, 4, 0.0)
    assert (defaults["save_timeout_s"], defaults["warmup_timeout_s"]) == (2400.0, 1200.0)
    fb = inspect.signature(forward_backward_async).parameters
    assert (fb["max_tokens_per_call"].default, fb["max_datums_per_call"].default) == (32768, 4)


# ===== Transient vs fatal =====


@pytest.mark.parametrize("exc", [
    MintCallTimeoutError("deadline"), TimeoutError(), ConnectionResetError(),
    StreamTruncatedError("ended before finish", request_id="req-1"),
    httpx.ReadError("reset"), httpx.ReadTimeout("slow"),
    mr.ServerError("boom", status=503), mr.RateLimitError("slow down", status=429), mr.APIError("t", status=408),
    mr.APIConnectionError("reset"), mr.APITimeoutError("slow"), mr.FutureTimeoutError("req-1", 1.0),
    mr.APIError("stream ended before [DONE]", path="/generate", request_id="req-2"),
    mr.APIError("missing sequence finish before [DONE]", path="/generate", request_id="req-3"),
    mr.RequestFailedError("worker died", category="server"), mr.RequestFailedError(NOT_READY_MESSAGE),
    FakeRequestFailedError("oom", category="server"),
])
def test_infrastructure_failures_are_transient(exc):
    assert is_transient_error(exc)


@pytest.mark.parametrize("exc", [
    KeyError("answer"), AssertionError("bug"), TypeError("bug"), ValueError("bad prompt"), AttributeError("x"),
    RuntimeError("unknown"), mr.BadRequestError("bad", status=400), mr.AuthenticationError("key", status=401),
    mr.PermissionDeniedError("denied", status=403), mr.NotFoundError("gone", status=404),
    mr.APIError("unprocessable", status=422), mr.ConfigurationError("local"), mr.SessionClosedError("closed"),
    mr.APIError("incomplete top-k scores", path="/generate", request_id="req-4"),
    mr.APIError("invalid candidate ID or logprob", path="/generate", request_id="req-5"),
    mr.APIError("generated prefix changed", path="/generate", request_id="req-6"),
    mr.RequestFailedError("UNSUPPORTED: bad config", category="user"), FakeBadRequestError("400: nope"),
])
def test_bugs_and_refused_requests_are_not_transient(exc):
    assert not is_transient_error(exc)


def test_an_error_the_sdk_marks_as_not_retryable_is_final_even_without_a_status():
    """`APIError` carries `category` and `request_id` too: without a status it used to be read as a failed
    request with a non-user category, and retried blindly."""
    refused = mr.APIError("credential rejected", code="credential_rejected", request_id="req-1")
    assert refused.status is None and refused.retryable is False and not is_transient_error(refused)
    assert not is_transient_error(mr.APIError("business error", code=140058, category="server"))
    assert is_transient_error(mr.APIConnectionError("reset")) and is_transient_error(mr.APITimeoutError("slow"))
    # A status still decides first, and a failed request (no `retryable` at all) still goes by its category.
    assert is_transient_error(mr.APIError("unavailable", status=503))
    assert is_transient_error(mr.RequestFailedError("oom", category="server", request_id="req-2"))

    class Marked(Exception):
        retryable = False
        category, request_id = "server", "req-3"

    assert not is_transient_error(Marked("final"))


def test_is_not_ready_error_is_narrow():
    assert is_not_ready_error(FakeRequestFailedError(NOT_READY_MESSAGE))
    assert is_not_ready_error(mr.RequestFailedError(f"scheduler: {NOT_READY_MESSAGE}", category="server"))
    assert not is_not_ready_error(mr.BadRequestError(NOT_READY_MESSAGE, status=400))  # an HTTP refusal is final
    assert not is_not_ready_error(FakeRequestFailedError("CUDA out of memory"))


# ===== The installed SDK: the signatures this module is written against =====


def params(function) -> list[str]:
    return [name for name in inspect.signature(function).parameters if name != "self"]


def test_the_installed_sdk_is_new_enough_and_has_the_native_surface():
    assert tuple(int(part) for part in mr.__version__.split(".")[:3]) >= (0, 3, 0)
    for name in ("ServiceClient", "LoraTrainer", "Sampler", "Datum", "ModelInput", "TensorData", "AdamParams",
                 "SamplingParams", "TopkLogprobs", "SampleStreamEvent", "MindRecursiveError",
                 "RequestFailedError", "ConfigurationError"):
        assert hasattr(mr, name), name
    assert isinstance(mr.Sampler.fleet_model_id, property)
    assert inspect.isasyncgenfunction(mr.Sampler.sample_stream_async)


def test_sdk_trainer_signatures():
    trainer = mr.LoraTrainer
    assert params(trainer.forward_backward_async) == ["data", "loss_fn", "loss_fn_config", "forward_only"]
    assert params(trainer.forward_async) == ["data", "loss_fn", "loss_fn_config"]
    assert params(trainer.optim_step_async) == ["optim_params", "adam_params"]
    assert params(trainer.save_state_async) == ["name", "ttl_seconds", "overwrite", "user_metadata"]
    assert params(trainer.save_weights_only_async) == ["name", "ttl_seconds", "user_metadata", "overwrite"]
    # No ``name`` and no ``ttl_seconds``: passing either is a TypeError, so publishing never sends one.
    assert params(trainer.save_weights_and_get_sampler_async) == ["record_stability_info", "kind"]
    for method in (trainer.forward_backward_async, trainer.forward_async, trainer.optim_step_async,
                   trainer.save_state_async, trainer.save_weights_only_async,
                   trainer.save_weights_and_get_sampler_async):
        assert inspect.iscoroutinefunction(method)


def test_sdk_service_client_signatures():
    sc = mr.ServiceClient
    assert params(sc.create_lora_trainer_async)[:6] == ["base_model", "rank", "seed", "train_mlp", "train_attn",
                                                        "train_unembed"]
    from_state = inspect.signature(sc.create_lora_trainer_from_state_async).parameters
    assert from_state["base_model"].kind is inspect.Parameter.KEYWORD_ONLY
    assert from_state["base_model"].default in (inspect.Parameter.empty, None)
    assert params(sc.create_sampler_async)[:2] == ["model_path", "base_model"]
    assert isinstance(mr.LoraTrainer.model_id, property) and isinstance(mr.LoraTrainer.base_model, property)
    assert sc.aclose is sc.close_async and inspect.iscoroutinefunction(sc.aclose)
    assert params(sc.aclose) == ["status", "detail"]
    assert params(sc.metric) == ["metrics", "step", "stage", "total", "timings", "counters"]
    assert inspect.signature(sc.metric).parameters["step"].default is inspect.Parameter.empty
    assert params(sc.log) == ["message", "level", "step"]
    assert params(sc.event) == ["type", "level", "code", "message", "data", "step"]
    assert params(sc.artifact)[:3] == ["uri", "type", "name"]
    assert params(sc.summary) == ["mapping", "kwargs"]


def test_sdk_sampler_and_data_type_shapes():
    sample = inspect.signature(mr.Sampler.sample_async).parameters
    assert list(sample)[1:4] == ["prompt", "num_samples", "sampling_params"] and "topk_sample_logprobs" in sample
    stream = inspect.signature(mr.Sampler.sample_stream_async).parameters
    assert list(stream)[1:4] == ["prompt", "num_samples", "sampling_params"] and "topk_sample_logprobs" in stream
    assert [f for f in mr.SampleStreamEvent.__dataclass_fields__][:7] == [
        "type", "index", "offset", "tokens", "logprobs", "stop_reason", "request_id"]
    assert "topk_logprobs" in mr.SampleStreamEvent.__dataclass_fields__
    assert [f for f in mr.AdamParams.__dataclass_fields__] == ["learning_rate", "beta1", "beta2", "eps",
                                                               "weight_decay", "grad_clip_norm"]
    assert mr.AdamParams().beta2 == 0.999  # the SDK default this module never relies on
    assert [f for f in mr.TopkLogprobs.__dataclass_fields__] == ["token_ids", "logprobs", "k", "length"]
    head = mr.TopkLogprobs(token_ids=[5, 0, 7, 8], logprobs=[-0.1, -99999.0, -0.2, -3.0], k=2, length=2)
    assert head.row(0) == [(5, -0.1), (0, -99999.0)] and head.to_rows()[1] == [(7, -0.2), (8, -3.0)]
    assert (client.SDK_PAD_ID, client.SDK_PAD_LOGPROB) == (0, -99999.0)
    assert [f for f in mr.SamplingParams.__dataclass_fields__] == ["max_tokens", "temperature", "top_p", "top_k",
                                                                   "seed", "stop", "stop_tokens"]


def test_the_sdk_infers_dtypes_only_for_keys_it_knows():
    """Why ``to_sdk_datum`` is explicit: the top-k inputs are not in the SDK's dtype table, so an empty
    head would be inferred as float32 token ids."""
    from mind_recursive import types as sdk_types

    table = sdk_types._LOSS_FN_INPUT_DTYPE
    assert table["target_tokens"] == "int64" and table["weights"] == table["logprobs"] == "float32"
    assert "sampler_topk_token_ids" not in table and "sampler_topk_logprobs" not in table
    inferred = mr.Datum(model_input=mr.ModelInput.from_ints([1]), loss_fn_inputs={"sampler_topk_token_ids": []})
    assert inferred.loss_fn_inputs["sampler_topk_token_ids"].dtype == "float32"


# ===== Plain datums -> SDK datums =====


def test_to_sdk_datum_sets_every_dtype_and_shape_explicitly():
    ids = PackedRows("q", 3, 2, PackedRows.from_numpy(np.array([[4, 9], [1, 2], [7, 3]]), "q").flat())
    lps = PackedRows.from_numpy(np.array([[-0.1, -2.0], [-0.5, -1.0], [-0.2, -3.0]]), "d")
    datum = PlainDatum([1, 5, 6], {"target_tokens": [5, 6, 2], "weights": [0, 1, 1], "advantages": [0.0, 0.5, 0.5],
                                   "logprobs": [0.0, -0.4, -0.6], "sampler_topk_token_ids": ids,
                                   "sampler_topk_logprobs": lps})
    sdk = to_sdk_datum(datum)
    assert isinstance(sdk, mr.Datum) and sdk.model_input.to_ints() == [1, 5, 6]
    dtypes = {key: (td.dtype, str(td.data.dtype), td.shape) for key, td in sdk.loss_fn_inputs.items()}
    assert dtypes == {
        "target_tokens": ("int64", "int64", [3]), "weights": ("float32", "float32", [3]),
        "advantages": ("float32", "float32", [3]), "logprobs": ("float32", "float32", [3]),
        "sampler_topk_token_ids": ("int64", "int64", [3, 2]), "sampler_topk_logprobs": ("float32", "float32", [3, 2]),
    }
    assert sdk.loss_fn_inputs["sampler_topk_token_ids"].tolist() == [[4, 9], [1, 2], [7, 3]]


def test_an_empty_head_still_goes_out_as_int64():
    datum = PlainDatum([1], {"target_tokens": [2], "sampler_topk_token_ids": PackedRows("q", 1, 0),
                             "sampler_topk_logprobs": PackedRows("d", 1, 0)})
    sdk = to_sdk_datum(datum)
    assert sdk.loss_fn_inputs["sampler_topk_token_ids"].dtype == "int64"
    assert sdk.loss_fn_inputs["sampler_topk_token_ids"].shape == [1, 0]


def test_the_sdk_protobuf_encoder_accepts_what_we_build():
    """Offline: encode the request the SDK would POST. A tensor it cannot serialise fails here."""
    datum = PlainDatum([1, 5, 6], {"target_tokens": [5, 6, 2], "weights": [0.0, 1.0, 1.0],
                                   "advantages": [0.0, 1.0, 1.0], "logprobs": [0.0, -0.4, -0.6],
                                   "sampler_topk_token_ids": [[0, 1], [4, 9], [7, 3]],
                                   "sampler_topk_logprobs": [[-99999.0, -99999.0], [-0.1, -2.0], [-0.2, -3.0]]})
    sdk = to_sdk_datum(datum)
    assert len(encode_datum(sdk)) > 0
    body = encode_forward_backward_request(model_id="m", seq_id=1, data=[sdk], loss_fn="importance_sampling",
                                           loss_fn_config={"mask_low": 0.5, "score_centering": 1.0})
    assert b"score_centering" in body and b"sampler_topk_token_ids" in body


# ===== Sampling =====


async def test_sample_against_the_fake_backend():
    sampler = await create_sampler(FakeServiceClient(), base_model=MODEL)
    sampled = await sample_tokens_async(sampler, [1, 5, 9], {"max_tokens": 6, "temperature": 1.0, "top_k": None},
                                        topk_sample_logprobs=3)
    assert sampler.stream_calls == 1 and sampled.request_id and sampled.prompt_cache_hit_tokens == 0
    assert 1 <= len(sampled.tokens) <= 6 and len(sampled.logprobs) == len(sampled.tokens)
    assert sampled.stop_reason in ("stop", "length") and all(v <= 0.0 for v in sampled.logprobs)
    assert isinstance(sampled.topk_token_ids, PackedRows) and isinstance(sampled.topk_logprobs, PackedRows)
    assert (len(sampled.topk_token_ids), sampled.topk_token_ids.width) == (len(sampled.tokens), 3)
    assert sampled.latency_s >= 0.0
    plain = await sample_tokens_async(sampler, [1, 5, 9], {"max_tokens": 2})
    assert plain.topk_token_ids is None and plain.topk_logprobs is None


class RecordingSampler:
    def __init__(self, response):
        self.response, self.calls = response, []

    async def sample_async(self, prompt, num_samples=1, sampling_params=None, *, topk_sample_logprobs=0):
        self.calls.append((prompt, num_samples, sampling_params, topk_sample_logprobs))
        return self.response


class RecordingStreamSampler:
    fleet_model_id = "fleet-model-1"

    def __init__(self, events):
        self.events, self.calls, self.closed = list(events), [], 0

    async def sample_stream_async(self, prompt, num_samples=1, sampling_params=None, **kwargs):
        self.calls.append((prompt, num_samples, sampling_params, kwargs))
        try:
            for event in self.events:
                yield event
        finally:
            self.closed += 1


async def test_sample_stream_sends_real_sdk_objects_and_assembles_multi_chunk_events():
    head1 = mr.TopkLogprobs(token_ids=[7, 0], logprobs=[-0.1, float("-inf")], k=2, length=1)
    head2 = mr.TopkLogprobs(token_ids=[8, 9, 10, 11], logprobs=[-0.2, -1.5, -0.3, -2.0], k=2, length=2)
    sampler = RecordingStreamSampler([
        mr.SampleStreamEvent("delta", 0, 0, [7], [-0.1], request_id="req-stream-1", topk_logprobs=head1),
        mr.SampleStreamEvent("delta", 0, 1, [8, 10], [-0.2, -0.3], request_id="req-stream-1", topk_logprobs=head2),
        mr.SampleStreamEvent("finish", 0, 3, stop_reason="stop", request_id="req-stream-1"),
    ])
    sampled = await sample_tokens_async(
        sampler, (1, 2), {"max_tokens": 4, "temperature": 0.7, "top_p": 0.9, "stop": ["END"], "seed": 42},
        topk_sample_logprobs=2,
    )
    prompt, num_samples, sampling_params, kwargs = sampler.calls[0]
    assert isinstance(prompt, mr.ModelInput) and prompt.to_ints() == [1, 2]
    assert num_samples == 1 and kwargs == {"topk_sample_logprobs": 2}
    assert isinstance(sampling_params, mr.SamplingParams)
    assert sampling_params.to_wire() == {
        "max_tokens": 4, "temperature": 0.7, "top_p": 0.9, "seed": 42, "stop": ["END"],
    }
    assert (sampled.tokens, sampled.logprobs, sampled.stop_reason) == ([7, 8, 10], [-0.1, -0.2, -0.3], "stop")
    assert sampled.request_id == "req-stream-1" and sampled.prompt_cache_hit_tokens == 0
    assert isinstance(sampled.topk_token_ids, PackedRows) and isinstance(sampled.topk_logprobs, PackedRows)
    assert sampled.topk_token_ids == [[7, 0], [8, 9], [10, 11]]
    assert sampled.topk_logprobs[0][0] == pytest.approx(-0.1) and sampled.topk_logprobs[0][1] == float("-inf")
    assert sampled.topk_logprobs[1] == pytest.approx([-0.2, -1.5], abs=1e-6)
    assert sampled.topk_logprobs[2] == pytest.approx([-0.3, -2.0], abs=1e-6)
    assert sampler.closed == 1

    # topk_sample_logprobs=0 omits topk_sample_logprobs from stream kwargs.
    plain_sampler = RecordingStreamSampler([
        mr.SampleStreamEvent("delta", 0, 0, [5], [-0.4], request_id="req-stream-2"),
        mr.SampleStreamEvent("finish", 0, 1, stop_reason="length", request_id="req-stream-2"),
    ])
    plain = await sample_tokens_async(plain_sampler, [1], {"max_tokens": 1})
    assert plain_sampler.calls[0][3] == {} and plain.topk_token_ids is None and plain.request_id == "req-stream-2"


async def test_sample_non_streaming_fallback_sends_real_sdk_objects_and_reads_response():
    head = mr.TopkLogprobs(token_ids=[7, 0, 8, 9], logprobs=[-0.1, -99999.0, -0.2, -1.5], k=2, length=2)
    response = mr.SampleResponse(sequences=[mr.SampledSequence(tokens=[7, 8], stop_reason="length",
                                                               logprobs=[-0.1, -0.2], topk_logprobs=head)],
                                 prompt_cache_hit_tokens=3)
    sampler = RecordingSampler(response)
    sampled = await sample_tokens_async(sampler, (1, 2), {"max_tokens": 2, "stop_tokens": [5], "seed": None},
                                        topk_sample_logprobs=2, stream=False)
    prompt, num_samples, sampling_params, topk = sampler.calls[0]
    assert isinstance(prompt, mr.ModelInput) and prompt.to_ints() == [1, 2] and (num_samples, topk) == (1, 2)
    assert isinstance(sampling_params, mr.SamplingParams)
    assert sampling_params.to_wire() == {"max_tokens": 2, "temperature": 1.0, "top_p": 1.0, "stop": [5]}
    assert (sampled.tokens, sampled.logprobs, sampled.stop_reason) == ([7, 8], [-0.1, -0.2], "length")
    assert sampled.prompt_cache_hit_tokens == 3
    assert sampled.topk_token_ids == [[7, 0], [8, 9]]  # the SDK's (0, -99999.0) pad is kept: sanitise later
    assert sampled.topk_logprobs[0] == pytest.approx([-0.1, -99999.0], abs=1e-6)
    assert sampled.topk_logprobs[1] == pytest.approx([-0.2, -1.5], abs=1e-6)


async def test_streaming_requires_sample_stream_async_and_fleet_model_id_without_silent_fallback():
    response = mr.SampleResponse(sequences=[mr.SampledSequence(tokens=[7], stop_reason="length", logprobs=[-0.1])])
    legacy = RecordingSampler(response)
    with pytest.raises(mr.ConfigurationError, match="sample_stream_async.*stream=False") as missing_method:
        await sample_tokens_async(legacy, [1], {"max_tokens": 1})
    assert not is_transient_error(missing_method.value) and legacy.calls == []

    fake_sampler = await create_sampler(FakeServiceClient(), base_model=MODEL)
    fake_sampler._fleet_model_id = None
    with pytest.raises(mr.ConfigurationError, match="fleet_model_id.*stream=False") as missing_fleet:
        await sample_tokens_async(fake_sampler, [1], {"max_tokens": 1})
    assert not is_transient_error(missing_fleet.value) and fake_sampler.sample_calls == 0
    # Explicit stream=False works even when fleet_model_id is absent.
    fallback = await sample_tokens_async(fake_sampler, [1], {"max_tokens": 1}, stream=False)
    assert len(fallback.tokens) == 1 and fake_sampler.sample_calls == 1 and fake_sampler.stream_calls == 0


async def test_multi_sequence_interleaved_stream_assembly():
    stream_sampler = await create_sampler(FakeServiceClient(seed=9), base_model=MODEL)
    batch_sampler = await create_sampler(FakeServiceClient(seed=9), base_model=MODEL)
    prompt = mr.ModelInput.from_ints([1, 2, 3])
    params = mr.SamplingParams(max_tokens=5, temperature=1.0)
    assembled = await client._sample_stream_sequences_async(
        stream_sampler, prompt, num_samples=3, sampling_params=params, topk_sample_logprobs=3,
        timeout_s=5.0, stream_retries=0,
    )
    expected = (await batch_sampler.sample_async(prompt, 3, params, topk_sample_logprobs=3)).sequences
    assert len(assembled) == 3
    for got, want in zip(assembled, expected, strict=True):
        assert got.tokens == want.tokens and got.logprobs == want.logprobs and got.stop_reason == want.stop_reason
        assert got.request_id and got.topk_token_ids is not None and got.topk_logprobs is not None
        assert list(got.topk_token_ids.flat()) == want.topk_logprobs.token_ids
        assert list(got.topk_logprobs.flat()) == pytest.approx(want.topk_logprobs.logprobs, abs=1e-5)


@pytest.mark.parametrize(("fault", "pattern"), [
    ("bad_offset", "expected offset"),
    ("duplicate_finish", "duplicate finish"),
    ("delta_after_finish", "delta after finish"),
    ("missing_topk", "missing topk_logprobs"),
    ("wrong_topk_k", "does not match requested"),
    (mr.APIError("incomplete top-k scores", path="/generate", request_id="req-bad"), "incomplete top-k scores"),
    (mr.BadRequestError("bad request", status=400), "bad request"),
    (mr.APIError("unprocessable", status=422), "unprocessable"),
])
async def test_stream_protocol_and_non_transient_errors_fail_fast_without_retrying(fault, pattern):
    sampler = await create_sampler(FakeServiceClient(seed=4), base_model=MODEL)
    sampler.stream_faults = [fault]
    with pytest.raises(Exception, match=pattern):
        await sample_tokens_async(sampler, [1, 2], {"max_tokens": 4}, topk_sample_logprobs=2, stream_retries=2)
    assert sampler.stream_calls == 1 and sampler.stream_closes == 1


@pytest.mark.parametrize(("events", "pattern"), [
    ([mr.SampleStreamEvent("delta", 2, 0, [1], [-0.1])], "invalid stream event index"),
    ([mr.SampleStreamEvent("delta", 0, 0, [1], [float("nan")])], "non-finite sampled logprob"),
    ([mr.SampleStreamEvent("delta", 0, 0, [1], [-0.1],
                           topk_logprobs=mr.TopkLogprobs([1, 2], [-0.1, float("nan")], k=2, length=1))],
     "invalid top-k logprob"),
    ([mr.SampleStreamEvent("delta", 0, 0, [1], [-0.1],
                           topk_logprobs=mr.TopkLogprobs([1, 2], [-0.1, float("inf")], k=2, length=1))],
     "invalid top-k logprob"),
])
async def test_stream_refuses_corrupt_event_fields_without_retrying(events, pattern):
    sampler = RecordingStreamSampler(events)
    with pytest.raises(ValueError, match=pattern):
        await sample_tokens_async(sampler, [1], {"max_tokens": 2}, topk_sample_logprobs=2, stream_retries=2)
    assert len(sampler.calls) == 1 and sampler.closed == 1


@pytest.mark.parametrize("fault", [
    "truncate",
    "missing_finish",
    mr.APIConnectionError("connection reset", path="/generate"),
    mr.APIError("stream ended before [DONE]", path="/generate", request_id="req-eof"),
    mr.ServerError("upstream 503", status=503, path="/generate"),
])
async def test_stream_retries_transient_disconnects_and_recovers(fault, monkeypatch):
    monkeypatch.setattr(client, "_STREAM_RETRY_BACKOFF_S", 0.0)
    sampler = await create_sampler(FakeServiceClient(seed=5), base_model=MODEL)
    sampler.stream_faults = [fault]
    sampled = await sample_tokens_async(sampler, [1, 2], {"max_tokens": 4}, topk_sample_logprobs=2)
    assert DEFAULT_STREAM_RETRIES == 1
    assert sampler.stream_calls == 2 and sampler.stream_closes == 2 and len(sampled.tokens) >= 1


async def test_stream_raises_after_retry_budget_is_exhausted(monkeypatch):
    monkeypatch.setattr(client, "_STREAM_RETRY_BACKOFF_S", 0.0)
    sampler = await create_sampler(FakeServiceClient(seed=6), base_model=MODEL)
    sampler.stream_faults = ["truncate", "truncate"]
    with pytest.raises(StreamTruncatedError, match="ended before finish") as err:
        await sample_tokens_async(sampler, [1, 2], {"max_tokens": 4}, stream_retries=1)
    assert is_transient_error(err.value) and err.value.request_id
    assert sampler.stream_calls == 2 and sampler.stream_closes == 2


async def test_stream_timeout_and_cancellation_close_the_underlying_stream():
    sampler = await create_sampler(FakeServiceClient(seed=7), base_model=MODEL)
    sampler.stream_yield_delay_s = 0.05
    with pytest.raises(MintCallTimeoutError, match="sample did not return"):
        await sample_tokens_async(sampler, [1, 2], {"max_tokens": 6}, timeout_s=0.02, stream_retries=2)
    assert sampler.stream_calls == 1 and sampler.stream_closes == 1 and sampler.stream_cancelled == 1

    sampler2 = await create_sampler(FakeServiceClient(seed=7), base_model=MODEL)
    sampler2.stream_yield_delay_s = 0.1
    task = asyncio.create_task(sample_tokens_async(sampler2, [1, 2], {"max_tokens": 6}, timeout_s=5.0))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sampler2.stream_calls == 1 and sampler2.stream_closes == 1 and sampler2.stream_cancelled == 1


async def test_streaming_topk_with_neg_inf_feeds_score_centering_and_to_sdk_datum_end_to_end():
    from mint_cookbook.rl.algo import OffPolicyConfig, build_loss_fn_config, build_rl_datums
    from mint_cookbook.rl.types import Outcome, TopKHead, Trajectory

    raw = {"temperature": 1.0, "top_p": 1.0}
    # Stream with vocab_size=4 and k=6 forces -inf pad cells in the raw stream, then feeds a vocab_size=8 trainer.
    small_sampler = await create_sampler(FakeServiceClient(vocab_size=4, seed=2), base_model=MODEL)
    small_sampler.stream_topk_pad_logprob = float("-inf")
    sampled = await sample_tokens_async(small_sampler, [1, 3], {"max_tokens": 4, **raw}, topk_sample_logprobs=6)
    assert small_sampler.stream_calls == 1 and any(math.isinf(v) and v < 0 for v in sampled.topk_logprobs.flat())

    service = FakeServiceClient(vocab_size=8, seed=2)
    config = OffPolicyConfig(score_centering=True, topk_sample_logprobs=6, mask_low=0.1, mask_high=10.0)
    trajectory = Trajectory.single_turn(
        "t", "r", prompt_ids=[1, 3], response_ids=sampled.tokens, logprobs=sampled.logprobs,
        outcome=Outcome.verdict(1.0), topk_head=TopKHead(sampled.topk_token_ids, sampled.topk_logprobs),
        sampling_params=raw,
    )
    datums = build_rl_datums(trajectory, 1.0, config, vocab_size=service.vocab_size)
    sdk_datum = to_sdk_datum(datums[0])
    assert sdk_datum.loss_fn_inputs["sampler_topk_token_ids"].dtype == "int64"
    assert sdk_datum.loss_fn_inputs["sampler_topk_logprobs"].dtype == "float32"
    assert np.all(np.isfinite(sdk_datum.loss_fn_inputs["sampler_topk_logprobs"].to_numpy()))

    trainer = await create_trainer(service, MODEL, rank=8)
    out = await forward_backward_async(trainer, datums, config.loss_fn, build_loss_fn_config(config))
    assert out.metrics["num_tokens:sum"] == len(sampled.tokens)


async def test_an_unknown_sampling_parameter_is_an_error_not_silently_dropped():
    sampler = await create_sampler(FakeServiceClient(), base_model=MODEL)
    with pytest.raises(TypeError, match="max_new_tokens"):
        await sample_tokens_async(sampler, [1], {"max_new_tokens": 4})


async def test_a_malformed_topk_block_is_refused():
    head = mr.TopkLogprobs(token_ids=[7, 8, 9], logprobs=[-0.1, -0.2, -0.3], k=2, length=2)
    response = mr.SampleResponse(sequences=[mr.SampledSequence(tokens=[7, 8], logprobs=[-0.1, -0.2],
                                                               topk_logprobs=head)])
    with pytest.raises(ValueError, match="malformed top-k block"):
        await sample_tokens_async(RecordingSampler(response), [1], {"max_tokens": 2}, topk_sample_logprobs=2,
                                  stream=False)


async def test_a_sample_that_is_never_answered_ends_at_its_deadline():
    service = FakeServiceClient(warmup_hangs=1)
    _, trainer = await trainer_with_gradient(service)
    sampler = await trainer.save_weights_and_get_sampler_async()
    with pytest.raises(MintCallTimeoutError, match="sample did not return"):
        await sample_tokens_async(sampler, [1], {"max_tokens": 1}, timeout_s=0.01)
    assert sampler.stream_closes == 1 and sampler.stream_cancelled == 1
    assert (await sample_tokens_async(sampler, [1], {"max_tokens": 1}, timeout_s=5.0)).tokens


# ===== forward_backward: bounded, strictly sequential sub-batches =====


def test_pack_datums_respects_the_token_and_datum_limits_and_keeps_the_order():
    datums = [ce_datum(n) for n in (10, 10, 10, 30, 5, 5)]
    by_tokens = pack_datums_by_tokens(datums, max_tokens=25)
    assert [[len(d.model_input) for d in batch] for batch in by_tokens] == [[10, 10], [10], [30], [5, 5]]
    by_count = pack_datums_by_tokens(datums, max_datums=4)
    assert [len(batch) for batch in by_count] == [4, 2]
    assert [d for batch in by_tokens for d in batch] == datums
    assert pack_datums_by_tokens(datums) == [datums] and pack_datums_by_tokens([]) == []


async def test_a_large_mini_batch_goes_out_one_bounded_call_at_a_time():
    """The failure this guards against: 271,892 tokens sent as concurrent chunks were merged by the worker."""
    trainer = await create_trainer(FakeServiceClient(), MODEL, rank=8)
    trainer.max_tokens_per_fb = 400
    datums = [ce_datum(100, start=3 + i) for i in range(12)]  # 1,200 tokens
    out = await forward_backward_async(trainer, datums, "cross_entropy", max_tokens_per_call=400, max_datums_per_call=4)
    assert trainer.fb_max_in_flight == 1
    assert [call["tokens"] for call in trainer.fb_calls] == [400, 400, 400]
    assert out.metrics["fb_sub_batches"] == 3.0 and len(out.logprobs) == 12
    assert out.metrics["num_tokens:sum"] == 12 * 99


async def test_the_fake_merges_concurrent_forward_backward_calls_and_runs_out_of_memory():
    """What the SDK's own chunking would do: the same sub-batches, submitted at once."""
    trainer = await create_trainer(FakeServiceClient(), MODEL, rank=8)
    trainer.max_tokens_per_fb = 400
    datums = [ce_datum(100, start=3 + i) for i in range(8)]
    calls = [forward_backward_async(trainer, datums[i:i + 4], "cross_entropy") for i in (0, 4)]
    results = await asyncio.gather(*calls, return_exceptions=True)
    assert trainer.fb_max_in_flight == 2
    assert any(isinstance(r, FakeRequestFailedError) and "out of memory" in str(r) for r in results)


async def test_sub_batched_forward_backward_equals_one_call():
    datums = [ce_datum(20, start=3 + i) for i in range(6)]
    one = await create_trainer(FakeServiceClient(), MODEL, rank=8)
    whole = await forward_backward_async(one, datums, "cross_entropy", max_tokens_per_call=None,
                                         max_datums_per_call=None)
    many = await create_trainer(FakeServiceClient(), MODEL, rank=8)
    split = await forward_backward_async(many, datums, "cross_entropy", max_datums_per_call=2)
    assert len(one.fb_calls) == 1 and len(many.fb_calls) == 3
    assert split.loss_sum == pytest.approx(whole.loss_sum) and split.logprobs == whole.logprobs
    assert one._grad.keys() == many._grad.keys()
    for key in one._grad:
        assert many._grad[key] == pytest.approx(one._grad[key])


async def test_an_oversized_datum_is_sent_alone_and_an_empty_batch_is_refused():
    trainer = await create_trainer(FakeServiceClient(), MODEL, rank=8)
    out = await forward_backward_async(trainer, [ce_datum(5), ce_datum(50), ce_datum(5)], "cross_entropy",
                                       max_tokens_per_call=20)
    assert [call["datums"] for call in trainer.fb_calls] == [1, 1, 1] and len(out.logprobs) == 3
    with pytest.raises(ValueError, match="at least one datum"):
        await forward_backward_async(trainer, [], "cross_entropy")


def test_metrics_of_sub_batches_are_merged_by_their_suffix():
    merged = client._merge_metrics([
        {"loss:sum": 2.0, "num_tokens:sum": 10.0, "loss:mean": 0.2, "ratio:max": 3.0, "ratio:min": 0.5, "other": 1.0},
        {"loss:sum": 9.0, "num_tokens:sum": 30.0, "loss:mean": 0.3, "ratio:max": 2.0, "ratio:min": 0.1, "other": 3.0},
    ])
    assert merged == {"loss:sum": 11.0, "num_tokens:sum": 40.0, "loss:mean": pytest.approx(0.275), "ratio:max": 3.0,
                      "ratio:min": 0.1, "other": 2.0}


async def test_a_reply_with_only_a_mean_loss_is_converted_to_a_sum():
    class MeanLossTrainer:
        async def forward_backward_async(self, data, loss_fn, loss_fn_config):
            assert all(isinstance(datum, mr.Datum) for datum in data)
            row = {"logprobs": mr.TensorData(data=np.array([-1.0, -2.0], dtype=np.float32))}
            return mr.ForwardBackwardOutput(loss_fn_outputs=[row], metrics={"loss:mean": 0.5, "num_tokens:sum": 4.0})

    out = await forward_backward_async(MeanLossTrainer(), [ce_datum(2)], "cross_entropy")
    assert out.loss_sum == 2.0 and out.logprobs == [[-1.0, -2.0]]


async def test_forward_async_reports_logprobs_without_accumulating_a_gradient():
    trainer = await create_trainer(FakeServiceClient(), MODEL, rank=8)
    out = await forward_async(trainer, [ce_datum(), ce_datum(8)], "cross_entropy", max_datums_per_call=1)
    assert [len(row) for row in out.logprobs] == [6, 8] and out.metrics["fb_sub_batches"] == 2.0
    assert trainer._grad == {} and trainer.fb_calls == []


async def test_a_trainer_call_past_its_deadline_is_not_sent_again():
    class HangingTrainer:
        calls = 0

        async def forward_backward_async(self, data, loss_fn, loss_fn_config):
            self.calls += 1
            await asyncio.Event().wait()

    trainer = HangingTrainer()
    with pytest.raises(MintCallTimeoutError, match="forward_backward"):
        await forward_backward_async(trainer, [ce_datum(), ce_datum()], "cross_entropy", timeout_s=0.01,
                                     max_datums_per_call=1)
    assert trainer.calls == 1


# ===== optim_step =====


async def test_optim_step_always_sends_all_six_adam_fields_explicitly():
    class RecordingTrainer:
        sent = None

        async def optim_step_async(self, optim_params=None, *, adam_params=None):
            self.sent = optim_params
            return {}

    trainer = RecordingTrainer()
    await optim_step_async(trainer, 3e-5)
    assert isinstance(trainer.sent, mr.AdamParams)
    assert trainer.sent.to_wire() == {"learning_rate": 3e-5, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8,
                                      "weight_decay": 0.0, "grad_clip_norm": 0.0}
    await optim_step_async(trainer, 1e-4, beta2=0.999, weight_decay=0.01, grad_clip_norm=1.0)
    assert trainer.sent.violations() == {} and (trainer.sent.weight_decay, trainer.sent.grad_clip_norm) == (0.01, 1.0)


async def test_optim_step_parameters_reach_the_fake_trainer():
    _, trainer = await trainer_with_gradient()
    assert trainer.optim_params == [{"learning_rate": 1e-4, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8,
                                     "weight_decay": 0.0, "grad_clip_norm": 0.0}]


def test_extract_optim_grad_norm():
    fn = client.extract_optim_grad_norm
    assert fn({"metrics": {"grad_norm": 1.25, "step": 1.0}, "grad_norm": 9.9}) == 1.25
    assert fn({"metrics": {"grad_norm": 0}}) == 0.0
    assert fn({"grad_norm": 2.5}) == 2.5
    assert fn({"metrics": {"grad_norm": None}, "grad_norm": 3.0}) == 3.0
    assert math.isnan(fn({"metrics": {"grad_norm": float("nan")}}))
    assert fn({"metrics": {"grad_norm": float("inf")}}) == float("inf")
    assert fn({"metrics": {"grad_norm": float("-inf")}}) == float("-inf")
    for bad in (
        None,
        [],
        "1.0",
        {},
        {"metrics": {}},
        {"metrics": {"grad_norm": True}},
        {"metrics": {"grad_norm": False}},
        {"metrics": {"grad_norm": "1.25"}},
        {"grad_norm": True},
        {"grad_norm": "2.5"},
    ):
        assert fn(bad) is None


# ===== Trainers, samplers, saves, sessions =====


async def test_create_trainer_refuses_a_rank_mint_does_not_serve():
    with pytest.raises(FakeBadRequestError, match="rank 64"):
        await create_trainer(FakeServiceClient(), MODEL, rank=64)


async def test_rank_defaults_to_32_for_a_fresh_trainer_and_is_left_to_the_checkpoint_on_a_resume():
    class Recording:
        def __init__(self):
            self.calls = []

        async def create_lora_trainer_async(self, base_model, **kwargs):
            self.calls.append(("fresh", kwargs["rank"]))
            return object()

        async def create_lora_trainer_from_state_async(self, path, **kwargs):
            self.calls.append(("resume", kwargs["rank"]))
            return object()

    service = Recording()
    await create_trainer(service, MODEL)
    await create_trainer(service, MODEL, rank=8)
    await create_trainer(service, MODEL, state_path="mint://fake/run/checkpoints/step-1")
    await create_trainer(service, MODEL, rank=16, state_path="mint://fake/run/checkpoints/step-1")
    assert service.calls == [("fresh", 32), ("fresh", 8), ("resume", None), ("resume", 16)]
    assert inspect.signature(create_trainer).parameters["rank"].default is None


async def test_training_state_is_saved_once_and_resumed_with_its_base_model():
    service, trainer = await trainer_with_gradient()
    path = await save_training_state(trainer, "step-1")
    assert path.startswith("mint://") and "/checkpoints/step-1" in path
    with pytest.raises(FakeBadRequestError, match="already exists"):
        await save_training_state(trainer, "step-1")
    resumed = await create_trainer(service, MODEL, rank=8, state_path=path)
    assert resumed is not trainer and resumed.base_model == MODEL
    assert (await create_trainer(service, MODEL, state_path=path)).base_model == MODEL  # no rank: none is sent
    with pytest.raises(FakeRequestFailedError, match="not a saved training state"):
        await create_trainer(service, MODEL, state_path="mint://fake/nowhere/checkpoints/x")


async def test_saved_weights_are_sampled_through_a_snapshot_sampler():
    service, trainer = await trainer_with_gradient()
    path = await save_weights_only(trainer, "final")
    assert "/adapters/final" in path
    sampler = await create_sampler(service, base_model=MODEL, model_path=path)
    assert (await sample_tokens_async(sampler, [1, 2], {"max_tokens": 2})).tokens
    with pytest.raises(FakeBadRequestError, match="reserved"):
        await save_weights_only(trainer, "ephemeral-7")


async def test_a_save_that_returns_no_path_is_an_error():
    class EmptyTrainer:
        async def save_state_async(self, name, ttl_seconds=None):
            return ""

    with pytest.raises(RuntimeError, match="no checkpoint path"):
        await save_training_state(EmptyTrainer(), "x")


async def test_close_service_client_finishes_the_session_with_its_status():
    service = FakeServiceClient()
    await close_service_client(service, "errored", "step 3 failed")
    assert service.closed == "errored" and service.session_id is None
    await close_service_client(service, "success")  # the first close wins
    assert service.closed == "errored"


def test_create_service_client_passes_the_endpoint_to_the_sdk_without_touching_the_environment(monkeypatch):
    seen = {}

    class StubServiceClient:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(mr, "ServiceClient", StubServiceClient)
    made = client.create_service_client(EndpointConfig(api_key="k", base_url="http://mint.test"), name="run 1")
    assert isinstance(made, StubServiceClient)
    assert seen == {"api_key": "k", "base_url": "http://mint.test", "name": "run 1"}


# ===== Publishing sampler snapshots =====


async def test_publish_returns_a_ready_sampler_and_its_timings():
    _, trainer = await trainer_with_gradient()
    result = await publish_sampler_weights(trainer, 1, warmup_prompt_ids=[1, 2], ready_delay_s=0)
    assert isinstance(result, PublishResult) and result.warmup_attempts == 1
    assert result.save_s >= 0.0 and result.ready_s >= 0.0
    assert trainer.published == 1 and result.sampler.sample_calls == 1


async def test_publish_waits_the_settle_delay_before_the_first_warm_up():
    _, trainer = await trainer_with_gradient()
    slept = []

    async def record(seconds):
        slept.append(seconds)

    await publish_sampler_weights(trainer, warmup_prompt_ids=[1], sleep_fn=record)
    assert slept == [20.0]


async def test_a_not_ready_warm_up_is_resent_to_the_same_sampler_and_the_weights_are_saved_once():
    service = FakeServiceClient(not_ready_failures=2)
    _, trainer = await trainer_with_gradient(service)
    slept = []

    async def record(seconds):
        slept.append(seconds)

    result = await publish_sampler_weights(trainer, warmup_prompt_ids=[1], ready_delay_s=0, ready_backoff_s=5.0,
                                           sleep_fn=record)
    assert result.warmup_attempts == 3 and result.sampler.sample_calls == 3
    assert trainer.published == 1 and slept == [5.0, 5.0]


async def test_a_warm_up_that_times_out_is_resent_without_saving_again():
    service = FakeServiceClient(warmup_hangs=1, not_ready_failures=1)  # one budget covers both kinds
    _, trainer = await trainer_with_gradient(service)
    result = await publish_sampler_weights(trainer, warmup_prompt_ids=[1], ready_delay_s=0, warmup_timeout_s=0.01,
                                           sleep_fn=no_sleep)
    assert result.warmup_attempts == 3 and trainer.published == 1


async def test_the_last_failed_warm_up_is_raised_at_once_without_another_back_off():
    service = FakeServiceClient(not_ready_failures=10)
    _, trainer = await trainer_with_gradient(service)
    slept = []

    async def record(seconds):
        slept.append(seconds)

    with pytest.raises(FakeServerError, match=STREAM_NOT_READY_MESSAGE) as stream_err:
        await publish_sampler_weights(trainer, warmup_prompt_ids=[1], ready_delay_s=0, ready_retries=2,
                                      ready_backoff_s=7.0, sleep_fn=record)
    assert stream_err.value.status == 503
    assert slept == [7.0, 7.0]  # two back-offs between three attempts, none after the last
    assert trainer.published == 1

    # Non-streaming warm-up preserves the /asample NOT_READY_MESSAGE retry semantics.
    slept_non_stream = []

    async def record_non_stream(seconds):
        slept_non_stream.append(seconds)

    with pytest.raises(FakeRequestFailedError, match=NOT_READY_MESSAGE):
        await publish_sampler_weights(trainer, warmup_prompt_ids=[1], ready_delay_s=0, ready_retries=2,
                                      ready_backoff_s=3.0, sleep_fn=record_non_stream, stream=False)
    assert slept_non_stream == [3.0, 3.0]
    assert trainer.published == 2


@pytest.mark.parametrize("transient_error", [
    mr.ServerError(STREAM_NOT_READY_MESSAGE, status=503, path="/generate", request_id="req-503"),
    mr.APIError("stream ended before [DONE]", path="/generate", request_id="req-eof"),
    mr.APIConnectionError("connection reset", path="/generate"),
])
async def test_streaming_warm_up_retries_transient_relay_errors_without_re_saving(transient_error):
    class FlakyStreamSampler:
        fleet_model_id = "fleet-flaky"
        calls = 0

        async def sample_stream_async(self, prompt, num_samples=1, sampling_params=None, **kwargs):
            self.calls += 1
            if self.calls < 3:
                raise transient_error
            yield mr.SampleStreamEvent("delta", 0, 0, [1], [-0.1], request_id="req-ok")
            yield mr.SampleStreamEvent("finish", 0, 1, stop_reason="stop", request_id="req-ok")

    class Trainer:
        saves = 0
        sampler = FlakyStreamSampler()

        async def save_weights_and_get_sampler_async(self):
            self.saves += 1
            return self.sampler

    trainer = Trainer()
    slept = []

    async def record(seconds):
        slept.append(seconds)

    result = await publish_sampler_weights(
        trainer, 2, warmup_prompt_ids=[1], ready_delay_s=0, ready_retries=2, ready_backoff_s=1.5, sleep_fn=record
    )
    assert trainer.saves == 1 and result.warmup_attempts == 3 and trainer.sampler.calls == 3
    assert slept == [1.5, 1.5]


@pytest.mark.parametrize("fatal_error", [
    mr.BadRequestError("prompt too long", status=400, path="/generate"),
    mr.NotFoundError("unknown deployment", status=404, path="/generate"),
    mr.APIError("unprocessable entity", status=422, path="/generate"),
])
async def test_streaming_warm_up_fails_fast_on_non_transient_4xx(fatal_error):
    class FatalStreamSampler:
        fleet_model_id = "fleet-fatal"
        calls = 0

        async def sample_stream_async(self, prompt, num_samples=1, sampling_params=None, **kwargs):
            self.calls += 1
            raise fatal_error
            yield  # pragma: no cover

    class Trainer:
        saves = 0
        sampler = FatalStreamSampler()

        async def save_weights_and_get_sampler_async(self):
            self.saves += 1
            return self.sampler

    trainer = Trainer()
    with pytest.raises(type(fatal_error)):
        await publish_sampler_weights(
            trainer, warmup_prompt_ids=[1], ready_delay_s=0, ready_retries=3, sleep_fn=no_sleep
        )
    assert trainer.saves == 1 and trainer.sampler.calls == 1


async def test_non_streaming_warm_up_retries_asample_not_ready_and_propagates_other_errors():
    service = FakeServiceClient(not_ready_failures=2)
    _, trainer = await trainer_with_gradient(service)
    result = await publish_sampler_weights(
        trainer, warmup_prompt_ids=[1], ready_delay_s=0, ready_retries=2, sleep_fn=no_sleep, stream=False
    )
    assert result.warmup_attempts == 3 and result.sampler.sample_calls == 3 and result.sampler.stream_calls == 0
    assert trainer.published == 1

    class NonNotReadyAsyncSampler:
        calls = 0

        async def sample_async(self, prompt, num_samples=1, sampling_params=None, *, topk_sample_logprobs=0):
            self.calls += 1
            raise mr.ServerError("boom", status=503)

    class Trainer:
        sampler = NonNotReadyAsyncSampler()

        async def save_weights_and_get_sampler_async(self):
            return self.sampler

    non_stream_trainer = Trainer()
    with pytest.raises(mr.ServerError):
        await publish_sampler_weights(
            non_stream_trainer, warmup_prompt_ids=[1], ready_delay_s=0, ready_retries=3,
            sleep_fn=no_sleep, stream=False,
        )
    assert non_stream_trainer.sampler.calls == 1


class FailingSaveTrainer:
    """The export itself fails (or hangs): it must be attempted exactly once."""

    def __init__(self, error: BaseException | None):
        self.error, self.saves = error, 0

    async def save_weights_and_get_sampler_async(self):
        self.saves += 1
        if self.error is None:
            await asyncio.Event().wait()
        raise self.error


@pytest.mark.parametrize("error", [FakeRequestFailedError(NOT_READY_MESSAGE), FakeRequestFailedError("ENGINE_ERROR"),
                                   FakeBadRequestError("400")])
async def test_a_failed_save_is_never_repeated_even_when_it_looks_not_ready(error):
    trainer = FailingSaveTrainer(error)
    with pytest.raises(type(error)):
        await publish_sampler_weights(trainer, warmup_prompt_ids=[1], ready_delay_s=0, sleep_fn=no_sleep)
    assert trainer.saves == 1


async def test_a_save_that_times_out_is_not_sent_again():
    trainer = FailingSaveTrainer(None)
    with pytest.raises(MintCallTimeoutError, match=r"save_weights_and_get_sampler \(policy v4\)"):
        await publish_sampler_weights(trainer, 4, warmup_prompt_ids=[1], ready_delay_s=0, save_timeout_s=0.01,
                                      sleep_fn=no_sleep)
    assert trainer.saves == 1


async def test_any_other_warm_up_error_propagates_on_the_first_attempt():
    class BrokenSampler:
        fleet_model_id = "fleet-broken"
        calls = 0

        async def sample_stream_async(self, prompt, num_samples=1, sampling_params=None, **kwargs):
            self.calls += 1
            raise mr.BadRequestError("prompt too long", status=400)
            yield  # pragma: no cover

    class Trainer:
        sampler = BrokenSampler()

        async def save_weights_and_get_sampler_async(self):
            return self.sampler

    trainer = Trainer()
    with pytest.raises(mr.BadRequestError):
        await publish_sampler_weights(trainer, warmup_prompt_ids=[1], ready_delay_s=0, sleep_fn=no_sleep)
    assert trainer.sampler.calls == 1


async def test_publish_refuses_bad_settings_before_it_saves_anything():
    _, trainer = await trainer_with_gradient()
    with pytest.raises(ValueError, match="ready_retries"):
        await publish_sampler_weights(trainer, warmup_prompt_ids=[1], ready_retries=-1)
    with pytest.raises(ValueError, match="warmup_prompt_ids"):
        await publish_sampler_weights(trainer, warmup_prompt_ids=[])
    assert trainer.published == 0


async def test_an_all_zero_adapter_is_refused_by_the_export_and_not_retried():
    trainer = await create_trainer(FakeServiceClient(), MODEL, rank=8)
    zero = PlainDatum([3, 4, 5], {"target_tokens": [4, 5, 6], "weights": [0.0, 1.0, 1.0],
                                  "advantages": [0.0, 0.0, 0.0], "logprobs": [0.0, -1.0, -1.0]})
    await forward_backward_async(trainer, [zero], "importance_sampling")
    await optim_step_async(trainer, 1e-4)
    with pytest.raises(FakeRequestFailedError, match="all-zero adapter"):
        await publish_sampler_weights(trainer, warmup_prompt_ids=[1], ready_delay_s=0, sleep_fn=no_sleep)
    assert trainer.published == 0


async def test_a_partial_of_publish_is_a_weight_publisher():
    _, trainer = await trainer_with_gradient()
    publisher = functools.partial(publish_sampler_weights, warmup_prompt_ids=[1], ready_delay_s=0)
    result = await publisher(trainer, 3)
    assert isinstance(result, PublishResult) and trainer.published == 1


# ===== Unified Model Catalog naming =====


@pytest.mark.parametrize(("raw_name", "canonical_name"), [
    ("org/Model:512K", "org/Model:512K"),
    ("  org/Model:256K \n", "org/Model:256K"),
    ("org/Model-v1.5:1M", "org/Model-v1.5:1M"),
    ("org/Model", "org/Model"),
    ("Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B"),
    ("local:model/name", "local:model/name"),
])
def test_sampler_model_name_preserves_canonical_catalog_name(raw_name, canonical_name):
    assert sampler_model_name(raw_name) == canonical_name


@pytest.mark.parametrize("bad_name", ["", "   ", "\t\n"])
def test_sampler_model_name_refuses_empty_names(bad_name):
    with pytest.raises(ValueError, match="non-empty"):
        sampler_model_name(bad_name)


def test_the_renderer_still_strips_deployment_suffix_for_hf_tokenizers():
    from mint_cookbook.render import chat

    # Only Hugging Face tokenizer loading strips ``:512K``; ``runtime.client`` keeps the canonical name.
    assert chat.DEPLOYMENT_SUFFIX.sub("", CATALOG_MODEL) == BARE_MODEL
    assert sampler_model_name(CATALOG_MODEL) == CATALOG_MODEL


async def catalog_service() -> tuple[FakeServiceClient, object]:
    """A service whose unified Model Catalog holds the canonical suffixed name, and a trained trainer on it."""
    service = FakeServiceClient(training_models=[CATALOG_MODEL])
    trainer = await create_trainer(service, CATALOG_MODEL, rank=8)
    await forward_backward_async(trainer, [ce_datum()], "cross_entropy")
    await optim_step_async(trainer, 1e-4)
    return service, trainer


async def test_unified_catalog_accepts_canonical_name_on_both_planes_and_refuses_stripped_name():
    service, _ = await catalog_service()
    for call in (create_trainer(service, BARE_MODEL, rank=8), create_sampler(service, base_model=BARE_MODEL)):
        with pytest.raises(FakeNotFoundError, match="not in the model catalog") as refused:
            await call
        assert refused.value.status == 404 and not client.is_transient_error(refused.value)
    sampler = await create_sampler(service, base_model=sampler_model_name(CATALOG_MODEL))
    assert (await sample_tokens_async(sampler, [1, 2], {"max_tokens": 2})).tokens


async def test_publish_works_directly_with_canonical_suffixed_model_name():
    _, trainer = await catalog_service()
    result = await publish_sampler_weights(trainer, 1, warmup_prompt_ids=[1], ready_delay_s=0, sleep_fn=no_sleep)
    assert isinstance(result, PublishResult) and trainer.published == 1
    assert result.warmup_attempts == 1 and result.sampler.stream_calls == 1


async def test_publish_with_explicit_sampler_base_model_saves_once_and_deploys_that_path():
    service, trainer = await catalog_service()
    result = await publish_sampler_weights(
        trainer, 1, warmup_prompt_ids=[1, 2], ready_delay_s=0, service_client=service,
        sampler_base_model=CATALOG_MODEL, save_name="run-sampler-v0001")
    assert isinstance(result, PublishResult) and result.warmup_attempts == 1 and result.sampler.sample_calls == 1
    assert trainer.published == 0  # explicit save_weights_only + create_sampler path
    path = f"mint://fake/{trainer.model_id}/adapters/run-sampler-v0001"
    assert list(service.saved) == [path]
    assert service.sampler_requests == [
        {"model_path": path, "base_model": CATALOG_MODEL}]
    assert client.SAMPLER_EXPORT_TTL_S == 24 * 3600  # the lifetime the SDK gives its own export


async def test_the_export_gets_the_ttl_and_the_deadline_of_a_save_and_the_deployment_that_of_a_warm_up():
    seen = {}

    class Trainer:
        model_id = "model-7"

        async def save_weights_only_async(self, name, ttl_seconds=None):
            seen["save"] = (name, ttl_seconds)
            return "mint://m/adapters/x"

    class Sampler:
        fleet_model_id = "fleet-7"

        async def sample_stream_async(self, prompt, num_samples=1, sampling_params=None, **kwargs):
            yield mr.SampleStreamEvent("delta", 0, 0, [1], [-0.1], request_id="req-w1")
            yield mr.SampleStreamEvent("finish", 0, 1, stop_reason="stop", request_id="req-w1")

    class Service:
        async def create_sampler_async(self, model_path=None, *, base_model=None):
            seen["create"] = (model_path, base_model)
            return Sampler()

    await publish_sampler_weights(Trainer(), warmup_prompt_ids=[1], ready_delay_s=0, service_client=Service(),
                                  sampler_base_model=CATALOG_MODEL, save_name="run-sampler-v0003")
    assert seen == {"save": ("run-sampler-v0003", 86400),
                    "create": ("mint://m/adapters/x", CATALOG_MODEL)}


async def test_a_refused_deployment_is_not_followed_by_another_save():
    service, trainer = await catalog_service()
    with pytest.raises(FakeNotFoundError, match="not in the model catalog"):
        await publish_sampler_weights(  # the caller passed a name outside the Model Catalog
            trainer, 2, warmup_prompt_ids=[1], ready_delay_s=0, service_client=service,
            sampler_base_model="org/Model:256K", save_name="run-sampler-v0002", sleep_fn=no_sleep)
    assert len(service.saved) == 1 and len(service.sampler_requests) == 1  # one save, one request, no retry


async def test_a_sampler_name_without_a_service_client_or_a_save_name_is_refused_before_anything_is_saved():
    service, trainer = await catalog_service()
    for missing in ({"service_client": service}, {"save_name": "run-sampler-v0001"}, {}):
        with pytest.raises(ValueError, match="sampler_base_model needs service_client and save_name"):
            await publish_sampler_weights(trainer, warmup_prompt_ids=[1], ready_delay_s=0,
                                          sampler_base_model=CATALOG_MODEL, **missing)
    assert not service.saved and trainer.published == 0


async def test_publish_deploys_weights_that_are_already_saved_without_a_second_export():
    service, trainer = await catalog_service()
    path = await save_weights_only(trainer, "run-weights-step0002")
    saves = []
    export = trainer.save_weights_only_async

    async def counted(name, ttl_seconds=None, **options):
        saves.append(name)
        return await export(name, ttl_seconds, **options)

    trainer.save_weights_only_async = counted
    result = await publish_sampler_weights(
        trainer, 2, warmup_prompt_ids=[1, 2], ready_delay_s=0, service_client=service,
        sampler_base_model=CATALOG_MODEL, existing_weights_path=path)
    assert saves == [] and list(service.saved) == [path] and trainer.published == 0  # no export of either kind
    assert service.sampler_requests == [
        {"model_path": path, "base_model": CATALOG_MODEL}]
    assert isinstance(result, PublishResult) and result.save_s == 0.0 and result.ready_s >= 0.0
    assert result.warmup_attempts == 1 and result.sampler.sample_calls == 1  # the one-token warm-up still runs
    # The sampler serves what the trainer holds: the trainer answers a sampled token with the same logprob.
    sampled = await sample_tokens_async(result.sampler, [3, 4], {"max_tokens": 4, "temperature": 1.0})
    tokens = [3, 4, *sampled.tokens]
    datum = PlainDatum(tokens[:-1], {"target_tokens": tokens[1:], "weights": [0.0] + [1.0] * len(sampled.tokens)})
    reply = await forward_async(trainer, [datum], "cross_entropy")
    assert reply.logprobs[0][1:] == pytest.approx(sampled.logprobs)

    # A save name given with it is not read: nothing is exported under it.
    await publish_sampler_weights(trainer, 3, warmup_prompt_ids=[1], ready_delay_s=0, service_client=service,
                                  sampler_base_model=CATALOG_MODEL, save_name="run-sampler-v0003",
                                  existing_weights_path=path)
    assert saves == [] and list(service.saved) == [path] and len(service.sampler_requests) == 2
    # Without it the export is saved as before.
    await publish_sampler_weights(trainer, 4, warmup_prompt_ids=[1], ready_delay_s=0, service_client=service,
                                  sampler_base_model=CATALOG_MODEL, save_name="run-sampler-v0004")
    assert saves == ["run-sampler-v0004"] and len(service.saved) == 2


async def test_weights_that_are_already_saved_are_deployed_under_a_model_with_one_name_too():
    service, trainer = await trainer_with_gradient()
    path = await save_weights_only(trainer, "final")
    result = await publish_sampler_weights(trainer, 1, warmup_prompt_ids=[1], ready_delay_s=0,
                                           service_client=service, sampler_base_model=MODEL,
                                           existing_weights_path=path)
    assert trainer.published == 0 and list(service.saved) == [path] and result.save_s == 0.0
    assert service.sampler_requests == [
        {"model_path": path, "base_model": MODEL}]


async def test_a_not_ready_warm_up_on_saved_weights_is_resent_without_any_save():
    class Sampler:
        fleet_model_id = "fleet-saved"
        calls = 0

        async def sample_stream_async(self, prompt, num_samples=1, sampling_params=None, **kwargs):
            self.calls += 1
            if self.calls < 3:
                raise mr.ServerError(STREAM_NOT_READY_MESSAGE, status=503, path="/generate", request_id="req-503")
            yield mr.SampleStreamEvent("delta", 0, 0, [1], [-0.1], request_id="req-ready")
            yield mr.SampleStreamEvent("finish", 0, 1, stop_reason="stop", request_id="req-ready")

    class Service:
        created = []

        async def create_sampler_async(self, model_path=None, *, base_model=None):
            self.created.append((model_path, base_model))
            return Sampler()

    class Trainer:  # it has no save method at all: a publish of saved weights never asks for one
        model_id = "model-7"

    service = Service()
    result = await publish_sampler_weights(
        Trainer(), 5, warmup_prompt_ids=[1], ready_delay_s=0, ready_retries=2, service_client=service,
        sampler_base_model=CATALOG_MODEL, existing_weights_path="mint://m/adapters/run-weights-step0004",
        sleep_fn=no_sleep)
    assert service.created == [("mint://m/adapters/run-weights-step0004", CATALOG_MODEL)]
    assert result.warmup_attempts == 3 and result.sampler.calls == 3 and result.save_s == 0.0


async def test_publish_can_warm_up_with_stream_false_on_non_streaming_sampler():
    response = mr.SampleResponse(sequences=[mr.SampledSequence(tokens=[1], logprobs=[-0.1], stop_reason="stop")])
    sampler = RecordingSampler(response)

    class Trainer:
        async def save_weights_and_get_sampler_async(self):
            return sampler

    result = await publish_sampler_weights(Trainer(), 1, warmup_prompt_ids=[1], ready_delay_s=0, stream=False)
    assert result.warmup_attempts == 1 and len(sampler.calls) == 1


async def test_deployment_failures_preserve_sdk_request_id_and_code_context():
    class FailingService:
        async def create_sampler_async(self, model_path=None, *, base_model=None):
            raise mr.RequestFailedError(
                "fleet deployment failed", category="server", request_id="mindrsi-req-99", code=140058
            )

    with pytest.raises(mr.RequestFailedError) as caught:
        await create_sampler(FailingService(), base_model=CATALOG_MODEL)
    assert caught.value.request_id == "mindrsi-req-99" and caught.value.code == 140058
    notes = "\n".join(getattr(caught.value, "__notes__", ()))
    assert "what=create_sampler" in notes and "code=140058" in notes and "request_id=mindrsi-req-99" in notes

    class FailingAPIErrorService:
        async def create_sampler_async(self, model_path=None, *, base_model=None):
            raise mr.NotFoundError(
                "catalog entry not found", status=404, code="catalog_not_found", request_id="req-api-404"
            )

    with pytest.raises(mr.NotFoundError) as api_caught:
        await create_sampler(FailingAPIErrorService(), base_model=BARE_MODEL)
    assert api_caught.value.request_id == "req-api-404" and api_caught.value.code == "catalog_not_found"
    api_notes = "\n".join(getattr(api_caught.value, "__notes__", ()))
    assert "code=catalog_not_found" in api_notes and "request_id=req-api-404" in api_notes


async def test_saved_weights_without_a_service_client_or_a_sampler_name_are_refused_before_any_request():
    service, trainer = await catalog_service()
    path = await save_weights_only(trainer, "run-weights-step0002")
    for given in ({"service_client": service}, {"sampler_base_model": CATALOG_MODEL}, {},
                  {"service_client": service, "sampler_base_model": ""},
                  {"sampler_base_model": CATALOG_MODEL, "save_name": "run-sampler-v0002"}):
        with pytest.raises(ValueError, match="existing_weights_path needs service_client and sampler_base_model"):
            await publish_sampler_weights(trainer, warmup_prompt_ids=[1], ready_delay_s=0,
                                          existing_weights_path=path, **given)
    with pytest.raises(ValueError, match="existing_weights_path needs"):  # an empty path is not "no path"
        await publish_sampler_weights(trainer, warmup_prompt_ids=[1], ready_delay_s=0, service_client=service,
                                      sampler_base_model=CATALOG_MODEL, existing_weights_path="")
    assert list(service.saved) == [path] and trainer.published == 0 and service.sampler_requests == []


async def test_a_sampler_on_saved_weights_resolves_its_base_model_from_the_artifact():
    service, trainer = await trainer_with_gradient()
    path = await save_weights_only(trainer, "final")
    await create_sampler(service, model_path=path)
    await create_sampler(service, base_model=MODEL)
    assert service.sampler_requests == [
        {"model_path": path, "base_model": MODEL},
        {"model_path": None, "base_model": MODEL}]


# ===== Managed deployments & POST /v1/completions =====


async def test_deployment_sampler_non_stream_payload_and_response():
    import json

    import httpx

    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        body = json.loads(request.content.decode("utf-8"))
        seen.append(body)
        return httpx.Response(
            200,
            headers={"x-request-id": "req-nonstream-1"},
            json={
                "id": "cmpl-1",
                "object": "text_completion",
                "model": body["model"],
                "choices": [{
                    "index": 0,
                    "text": " 0",
                    "token_ids": [223, 18],
                    "logprobs": {"tokens": [" ", "0"], "token_logprobs": [-1.5, -2.25], "top_logprobs": []},
                    "finish_reason": "stop",
                    "matched_stop": 18,
                }],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                    "total_tokens": 5,
                    "prompt_tokens_details": {"cached_tokens": 2},
                },
            },
        )

    http = httpx.AsyncClient(base_url="http://mint.test", transport=httpx.MockTransport(handler))
    sampler = client.DeploymentSampler(
        origin="http://mint.test", api_key="test-key", public_model_id="pub-1m-abc",
        deployment_id="dep-1m-xyz", artifact_id="art-1", http_client=http,
    )
    assert isinstance(sampler, client.DeploymentSampler)
    out = await sample_tokens_async(
        sampler, [0, 10, 20],
        {"max_tokens": 4, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "stop_tokens": [18], "seed": 7},
        stream=False,
    )
    assert seen == [{
        "model": "pub-1m-abc",
        "prompt": [0, 10, 20],
        "max_tokens": 4,
        "no_stop_trim": True,
        "logprobs": 0,
        "return_token_ids": True,
        "stream": False,
        "temperature": 1.0,
        "top_p": 1.0,
        "seed": 7,
        "stop_token_ids": [18],
    }]
    assert "sampling_logprobs_mode" not in seen[0] and "top_k" not in seen[0]
    assert out.tokens == [223, 18] and out.logprobs == [-1.5, -2.25]
    assert out.stop_reason == "stop" and out.prompt_cache_hit_tokens == 2 and out.request_id == "req-nonstream-1"
    # Structural Sampler compatibility via sample_async:
    resp = await sampler.sample_async(mr.ModelInput.from_ints([0, 10, 20]), 1, mr.SamplingParams(max_tokens=4))
    assert resp.sequences[0].tokens == [223, 18] and resp.prompt_cache_hit_tokens == 2
    await sampler.aclose()
    await http.aclose()
    with pytest.raises(RuntimeError, match="closed"):
        await sample_tokens_async(sampler, [0], {"max_tokens": 1}, stream=False)


async def test_deployment_sampler_streaming_multi_token_chunks_and_cached_tokens():
    import json

    import httpx

    frames = [
        {"choices": [{"index": 0, "token_ids": [100], "logprobs": {"token_logprobs": [-1.2]}, "finish_reason": None}]},
        {"choices": [{"index": 0, "token_ids": [], "logprobs": {"token_logprobs": []}, "finish_reason": None}]},
        {"choices": [{"index": 0, "token_ids": [32, 21828], "logprobs": {"token_logprobs": [-0.1, -3.5]},
                      "finish_reason": "length"}]},
        {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 3,
                                  "prompt_tokens_details": {"cached_tokens": 7}}},
    ]
    sse = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True and body["logprobs"] == 0 and body["no_stop_trim"] is True
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", "x-request-id": "req-sse-42"},
            content=sse.encode("utf-8"),
        )

    http = httpx.AsyncClient(base_url="http://mint.test", transport=httpx.MockTransport(handler))
    sampler = client.DeploymentSampler(
        origin="http://mint.test", api_key="test-key", public_model_id="pub-1m-sse", http_client=http,
    )
    out = await sample_tokens_async(sampler, [0, 1, 2], {"max_tokens": 3, "top_k": 40}, stream=True)
    assert out.tokens == [100, 32, 21828] and out.logprobs == [-1.2, -0.1, -3.5]
    assert out.stop_reason == "length" and out.prompt_cache_hit_tokens == 7 and out.request_id == "req-sse-42"
    await sampler.aclose()
    await http.aclose()


async def test_deployment_sampler_refuses_topk_and_unknown_params_and_retries_transient_only():
    import json

    import httpx

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                400,
                headers={"x-request-id": "req-bad-400"},
                json={"error": {"message": "Deployment upstream request failed", "type": "invalid_request_error"}},
            )
        if attempts == 2:
            # Truncated stream (missing [DONE]): transient, should retry.
            chunk = {"choices": [{"index": 0, "token_ids": [5], "logprobs": {"token_logprobs": [-0.5]},
                                  "finish_reason": None}]}
            return httpx.Response(200, headers={"x-request-id": "req-trunc"},
                                  content=f"data: {json.dumps(chunk)}\n\n".encode())
        ok_frames = [
            {"choices": [{"index": 0, "token_ids": [9], "logprobs": {"token_logprobs": [-0.2]},
                          "finish_reason": "stop"}]},
        ]
        body = "".join(f"data: {json.dumps(f)}\n\n" for f in ok_frames) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"x-request-id": "req-ok"}, content=body.encode())

    http = httpx.AsyncClient(base_url="http://mint.test", transport=httpx.MockTransport(handler))
    sampler = client.DeploymentSampler(
        origin="http://mint.test", api_key="test-key", public_model_id="pub-1m-err", http_client=http,
    )
    # 1. topk_sample_logprobs > 0 is rejected locally without touching the wire:
    with pytest.raises(mr.ConfigurationError, match="score_centering"):
        await sample_tokens_async(sampler, [1, 2], {"max_tokens": 2}, topk_sample_logprobs=5, stream=True)
    # 2. sampling_logprobs_mode is rejected locally without touching the wire:
    with pytest.raises(TypeError, match="sampling_logprobs_mode"):
        await sample_tokens_async(sampler, [1, 2], {"max_tokens": 2, "sampling_logprobs_mode": "raw"}, stream=True)
    assert attempts == 0
    # 3. HTTP 400 includes x-request-id and is NOT retried:
    with pytest.raises(client.CompletionsAPIError, match="req-bad-400") as err400:
        await sample_tokens_async(sampler, [1, 2], {"max_tokens": 2}, stream=True, stream_retries=2)
    assert err400.value.status == 400 and not is_transient_error(err400.value) and attempts == 1
    # 4. Truncated SSE stream IS retried and succeeds on attempt 2:
    out = await sample_tokens_async(sampler, [1, 2], {"max_tokens": 2}, stream=True, stream_retries=1)
    assert out.tokens == [9] and out.stop_reason == "stop" and attempts == 3
    await sampler.aclose()
    await http.aclose()


async def test_deployment_lifecycle_manager_step0_rotation_and_zero_leak_cleanup(tmp_path):
    import json

    from mint_cookbook.runtime.fake import FakeUserClient

    service = FakeServiceClient(training_models=["org/Model:1M"])
    uc = FakeUserClient(service)
    trainer = await create_trainer(service, "org/Model:1M", rank=8)
    ledger = tmp_path / "active_deployments.json"

    async with client.DeploymentLifecycleManager(
        uc, state_file=ledger, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=no_sleep,
    ) as manager:
        # Step 0 direct export & deploy (0 training steps):
        pub0 = await client.publish_deployment_weights(
            trainer, manager, 0, save_name="run-step0000", warmup_prompt_ids=[1, 2],
            ready_delay_s=0.0, stream=True, sleep_fn=no_sleep,
        )
        dep0 = pub0.sampler.deployment_id
        assert dep0 and pub0.sampler.public_model_id and dep0 != pub0.sampler.public_model_id
        assert uc.deployments.list().total == 1
        recorded = json.loads(ledger.read_text("utf-8"))["deployments"]
        assert len(recorded) == 1 and recorded[0]["deployment_id"] == dep0 and recorded[0]["status"] == "ready"
        sampled0 = await sample_tokens_async(pub0.sampler, [1, 2], {"max_tokens": 3}, stream=True)
        assert sampled0.tokens and pub0.sampler.stream_calls == 2  # 1 warmup + 1 rollout

        # Step 1 update, deploy new, retire old (sync rotation):
        await forward_backward_async(trainer, [ce_datum()], "cross_entropy")
        await optim_step_async(trainer, 1e-4)
        pub1 = await client.publish_deployment_weights(
            trainer, manager, 1, save_name="run-step0001", warmup_prompt_ids=[1, 2],
            ready_delay_s=0.0, stream=True, sleep_fn=no_sleep,
        )
        dep1 = pub1.sampler.deployment_id
        assert dep1 != dep0 and uc.deployments.list().total == 2
        await manager.retire(dep0)
        assert pub0.sampler.closed and uc.deployments.list().total == 1
        assert manager.active_deployment_ids == (dep1,)

    # Context exit tears down remaining deployment and closes all samplers:
    assert uc.deployments.list().total == 0
    assert all(s.closed for s in uc.created_samplers)
    assert not ledger.exists()


async def test_deployment_lifecycle_manager_cleans_up_when_wait_ready_fails_or_cancels(tmp_path):

    from mint_cookbook.runtime.fake import FakeUserClient

    service = FakeServiceClient()
    uc = FakeUserClient(service)
    trainer = await create_trainer(service, MODEL, rank=8)
    path = await save_weights_only(trainer, "run-step0000")
    art = uc.artifacts.list(kind="sampler").items[0]
    assert art.uri == path
    ledger = tmp_path / "active_deployments.json"

    for fault in (TimeoutError("wait ready timed out"), asyncio.CancelledError()):
        uc.wait_ready_faults.append(fault)
        async with client.DeploymentLifecycleManager(
            uc, state_file=ledger, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=no_sleep,
        ) as manager:
            with pytest.raises(type(fault)):
                await manager.deploy_artifact(art.artifact_id, display_name="fail-mid-wait")
            # Failed pending deployment must ALREADY be stopped and deleted:
            assert uc.deployments.list().total == 0
            assert manager.active_deployment_ids == ()
        assert uc.deployments.list().total == 0
        assert not ledger.exists()


async def test_deployment_lifecycle_manager_async_drain_and_orphan_cleanup(tmp_path):
    import json

    from mint_cookbook.runtime.fake import FakeUserClient

    service = FakeServiceClient()
    uc = FakeUserClient(service)
    trainer = await create_trainer(service, MODEL, rank=8)
    ledger = tmp_path / "active_deployments.json"

    # Async drain: mark old deployment retiring while in-flight sample finishes, then retire it:
    async with client.DeploymentLifecycleManager(
        uc, state_file=ledger, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=no_sleep,
    ) as manager:
        pub0 = await client.publish_deployment_weights(
            trainer, manager, 0, save_name="async-v0", warmup_prompt_ids=[1], ready_delay_s=0.0, sleep_fn=no_sleep,
        )
        await forward_backward_async(trainer, [ce_datum()], "cross_entropy")
        await optim_step_async(trainer, 1e-4)
        pub1 = await client.publish_deployment_weights(
            trainer, manager, 1, save_name="async-v1", warmup_prompt_ids=[1], ready_delay_s=0.0, sleep_fn=no_sleep,
        )
        manager.mark_retiring(pub0.sampler.deployment_id)
        # Old deployment still serves in-flight async rollout until drained:
        inflight = await sample_tokens_async(pub0.sampler, [1, 2], {"max_tokens": 2}, stream=True)
        assert inflight.tokens
        entries = {e["deployment_id"]: e["status"] for e in json.loads(ledger.read_text("utf-8"))["deployments"]}
        assert entries == {pub0.sampler.deployment_id: "retiring", pub1.sampler.deployment_id: "ready"}
    # Exiting context cleans BOTH retiring and ready deployments:
    assert uc.deployments.list().total == 0

    # Simulated hard-crash orphan recovery from active_deployments.json:
    art0, art1 = uc.artifacts.list(kind="sampler").items[:2]
    d_pending = uc.deployments.create(artifact_id=art0.artifact_id, display_name="orphan-pending")
    d_ready = uc.deployments.wait(
        uc.deployments.create(artifact_id=art1.artifact_id, display_name="orphan-ready").deployment_id,
        until="ready",
    )
    assert uc.deployments.list().total == 2
    orphan_file = tmp_path / "crashed_deployments.json"
    orphan_file.write_text(json.dumps({
        "deployments": [
            {"deployment_id": d_pending.deployment_id, "status": "pending"},
            {"deployment_id": d_ready.deployment_id, "status": "ready"},
            {"deployment_id": "fake-dep-already-gone", "status": "ready"},
        ],
    }), encoding="utf-8")
    outcomes = await client.cleanup_orphan_deployments(uc, orphan_file, poll_interval_s=0.0)
    assert outcomes == {
        d_pending.deployment_id: "deleted",
        d_ready.deployment_id: "deleted",
        "fake-dep-already-gone": "already_deleted",
    }
    assert uc.deployments.list().total == 0
    assert not orphan_file.exists()


async def test_p0_1_repeated_cancellation_during_cleanup_still_tears_down_concurrently(tmp_path, capsys):
    import time as _time

    from mint_cookbook.runtime.fake import FakeUserClient

    service = FakeServiceClient()
    uc = FakeUserClient(service)
    trainer = await create_trainer(service, MODEL, rank=8)
    ledger = tmp_path / "active_deployments.json"
    stop_calls: list[str] = []
    real_stop = uc.deployments.stop

    def slow_stop(dep_id: str):
        stop_calls.append(dep_id)
        _time.sleep(0.15)
        return real_stop(dep_id)

    uc.deployments.stop = slow_stop
    entered_cleanup = asyncio.Event()
    started_deps = asyncio.Event()

    async def workload():
        async with client.DeploymentLifecycleManager(
            uc, state_file=ledger, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=no_sleep,
        ) as manager:
            await client.publish_deployment_weights(
                trainer, manager, 0, save_name="p01-v0", warmup_prompt_ids=[1], sleep_fn=no_sleep,
            )
            await forward_backward_async(trainer, [ce_datum()], "cross_entropy")
            await optim_step_async(trainer, 1e-4)
            await client.publish_deployment_weights(
                trainer, manager, 1, save_name="p01-v1", warmup_prompt_ids=[1], sleep_fn=no_sleep,
            )
            assert uc.deployments.list().total == 2
            started_deps.set()
            try:
                await asyncio.Event().wait()
            finally:
                entered_cleanup.set()

    task = asyncio.create_task(workload())
    await started_deps.wait()
    task.cancel()  # First cancellation enters __aexit__ cleanup
    await entered_cleanup.wait()
    await asyncio.sleep(0.03)
    task.cancel()  # Second cancellation arrives mid-stop!
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(stop_calls) == 2
    assert uc.deployments.list().total == 0
    assert not ledger.exists()
    assert "cleaning up 2 managed deployment(s)" in capsys.readouterr().err


async def test_p0_2_cancel_and_lost_response_during_create_leave_zero_deployments(tmp_path):
    import json
    import time as _time

    from mint_cookbook.runtime.fake import FakeUserClient

    service = FakeServiceClient()
    uc = FakeUserClient(service)
    trainer = await create_trainer(service, MODEL, rank=8)
    path0 = await save_weights_only(trainer, "p02-v0")
    art0 = await client.find_sampler_artifact_async(uc, uri=path0)
    ledger = tmp_path / "active_deployments.json"

    # Case A: cancellation hits while deployments.create is in flight in a worker thread.
    real_create = uc.deployments.create
    in_create = asyncio.Event()
    loop = asyncio.get_running_loop()

    def slow_create(*, artifact_id: str, display_name: str | None = None, source: str | None = None):
        loop.call_soon_threadsafe(in_create.set)
        _time.sleep(0.15)
        return real_create(artifact_id=artifact_id, display_name=display_name, source=source)

    uc.deployments.create = slow_create

    async def deploy_then_cancel():
        async with client.DeploymentLifecycleManager(
            uc, state_file=ledger, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=no_sleep,
        ) as manager:
            await manager.deploy_artifact(art0.artifact_id, display_name="in-flight-cancel")

    task = asyncio.create_task(deploy_then_cancel())
    await in_create.wait()
    # Intent was already persisted before create returned:
    assert ledger.is_file()
    pending_disk = json.loads(ledger.read_text("utf-8")).get("pending_artifacts", [])
    assert [p["artifact_id"] for p in pending_disk] == [art0.artifact_id]
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert uc.deployments.list().total == 0
    assert not ledger.exists()

    # Case B: create materializes deployment on server then loses the HTTP response (read timeout).
    def lost_response_create(*, artifact_id: str, display_name: str | None = None, source: str | None = None):
        real_create(artifact_id=artifact_id, display_name=display_name, source=source)
        raise TimeoutError("lost response after server created deployment")

    uc.deployments.create = lost_response_create
    async with client.DeploymentLifecycleManager(
        uc, state_file=ledger, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=no_sleep,
    ) as manager:
        with pytest.raises(TimeoutError, match="lost response"):
            await manager.deploy_artifact(art0.artifact_id, display_name="lost-resp")
    assert uc.deployments.list().total == 0
    assert not ledger.exists()

    # Case C: cleanup_orphan_deployments reconciles pending_artifacts left by a hard crash.
    uc.deployments.create = real_create
    d_orphan = uc.deployments.create(artifact_id=art0.artifact_id, display_name="hard-crash")
    orphan_ledger = tmp_path / "pending_orphan.json"
    orphan_ledger.write_text(
        json.dumps({"deployments": [], "pending_artifacts": [{"artifact_id": art0.artifact_id}]}),
        encoding="utf-8",
    )
    outcomes = await client.cleanup_orphan_deployments(uc, orphan_ledger, poll_interval_s=0.0, sleep_fn=no_sleep)
    assert outcomes == {d_orphan.deployment_id: "deleted"}
    assert uc.deployments.list().total == 0 and not orphan_ledger.exists()


async def test_p0_3_teardown_failure_raises_cleanup_error_and_retains_ledger(tmp_path, capsys):
    from mint_cookbook.runtime.fake import FakeUserClient

    service = FakeServiceClient()
    uc = FakeUserClient(service)
    trainer = await create_trainer(service, MODEL, rank=8)
    ledger = tmp_path / "active_deployments.json"
    real_stop = uc.deployments.stop

    def broken_stop(dep_id: str):
        raise RuntimeError("503 stop failed")

    uc.deployments.stop = broken_stop
    with pytest.raises(client.DeploymentCleanupError, match="503 stop failed") as caught:
        async with client.DeploymentLifecycleManager(
            uc, state_file=ledger, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=no_sleep,
        ) as manager:
            await client.publish_deployment_weights(
                trainer, manager, 0, save_name="p03-v0", warmup_prompt_ids=[1], sleep_fn=no_sleep,
            )
    assert ledger.is_file() and caught.value.state_file == ledger
    err_out = capsys.readouterr().err
    assert "--cleanup-deployments" in err_out and "503 stop failed" in err_out

    # When an outer exception is already active, teardown failure attaches a note without masking it.
    uc.deployments.stop = real_stop
    await client.cleanup_orphan_deployments(uc, ledger, poll_interval_s=0.0, sleep_fn=no_sleep)
    uc.deployments.stop = broken_stop
    with pytest.raises(ValueError, match="primary training error") as outer:
        async with client.DeploymentLifecycleManager(
            uc, state_file=ledger, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=no_sleep,
        ) as manager:
            await client.publish_deployment_weights(
                trainer, manager, 0, save_name="p03-v1", warmup_prompt_ids=[1], sleep_fn=no_sleep,
            )
            raise ValueError("primary training error")
    assert any("failed to clean up" in note for note in getattr(outer.value, "__notes__", ()))
    uc.deployments.stop = real_stop
    await client.cleanup_orphan_deployments(uc, ledger, poll_interval_s=0.0, sleep_fn=no_sleep)
    assert uc.deployments.list().total == 0


async def test_p1_2_failed_unknown_and_route_ready_states(tmp_path):
    from mint_cookbook.runtime.fake import FakeUserClient

    service = FakeServiceClient()
    uc = FakeUserClient(service, route_ready_delay_polls=2)
    trainer = await create_trainer(service, MODEL, rank=8)
    path = await save_weights_only(trainer, "p12-v0")
    art = await client.find_sampler_artifact_async(uc, uri=path)

    # 1. route_ready=False delays readiness until route_ready=True:
    async with client.DeploymentLifecycleManager(
        uc, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=no_sleep,
    ) as manager:
        handle, _, _ = await manager.deploy_artifact(art.artifact_id, display_name="route-wait")
        assert handle.public_model_id and uc.route_ready_delay_polls == 0
    assert uc.deployments.list().total == 0

    # 2. state="failed" fails fast on ready wait and deletes directly without calling stop:
    stop_called = False
    real_stop = uc.deployments.stop

    def track_stop(dep_id: str):
        nonlocal stop_called
        stop_called = True
        return real_stop(dep_id)

    uc.deployments.stop = track_stop
    uc.wait_ready_faults.append("failed")
    async with client.DeploymentLifecycleManager(
        uc, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=no_sleep,
    ) as manager:
        with pytest.raises(RuntimeError, match="terminal state 'failed'"):
            await manager.deploy_artifact(
                art.artifact_id, display_name="will-fail", ready_timeout_s=1200.0, create_retries=0,
            )
    assert not stop_called and uc.deployments.list().total == 0

    # 3. state="unknown" also deletes directly without calling stop, and empty raw keeps error message clean:
    uc.wait_ready_faults.append("unknown")
    async with client.DeploymentLifecycleManager(
        uc, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=no_sleep,
    ) as manager:
        with pytest.raises(RuntimeError) as exc_info:
            await manager.deploy_artifact(art.artifact_id, display_name="will-unknown", ready_timeout_s=1200.0)
    assert str(exc_info.value).endswith("entered terminal state 'unknown' while waiting for ready")
    assert not stop_called and uc.deployments.list().total == 0

    # 4. dep.raw carrying fleet_state and last_error appends both diagnostics to the RuntimeError:
    real_get = uc.deployments.get

    def get_with_raw_error(dep_id: str):
        dep = real_get(dep_id)
        dep.raw = {"fleet_state": "failed", "last_error": "no healthy replica in pool"}
        return dep

    uc.deployments.get = get_with_raw_error
    uc.wait_ready_faults.append("failed")
    async with client.DeploymentLifecycleManager(
        uc, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=no_sleep,
    ) as manager:
        with pytest.raises(RuntimeError) as exc_raw:
            await manager.deploy_artifact(
                art.artifact_id, display_name="will-fail-raw", ready_timeout_s=1200.0, create_retries=0,
            )
    msg = str(exc_raw.value)
    assert "fleet_state='failed'" in msg and "last_error='no healthy replica in pool'" in msg
    assert not stop_called and uc.deployments.list().total == 0


async def test_deploy_artifact_startup_failed_inplace_start_reexport_and_170063(tmp_path, capsys):
    from mint_cookbook.runtime.fake import FakeUserClient

    service = FakeServiceClient()
    uc = FakeUserClient(service)
    trainer = await create_trainer(service, MODEL, rank=8)
    path = await save_weights_only(trainer, "startup-retry-v0")
    art = await client.find_sampler_artifact_async(uc, uri=path)
    ledger = tmp_path / "active_deployments.json"

    created_ids: list[str] = []
    start_calls: list[str] = []
    deleted_ids: list[str] = []
    real_create = uc.deployments.create
    real_get = uc.deployments.get
    real_start = uc.deployments.start
    real_delete = uc.deployments.delete

    def track_create(*, artifact_id: str, display_name: str | None = None, source: str | None = None):
        dep = real_create(artifact_id=artifact_id, display_name=display_name, source=source)
        created_ids.append(dep.deployment_id)
        return dep

    def get_with_error(dep_id: str):
        dep = real_get(dep_id)
        if dep.state == "failed":
            dep.raw = {"fleet_state": "failed", "last_error": "lora_download_failed"}
        return dep

    def track_start(dep_id: str):
        start_calls.append(dep_id)
        return real_start(dep_id)

    def track_delete(dep_id: str):
        deleted_ids.append(dep_id)
        return real_delete(dep_id)

    uc.deployments.create = track_create
    uc.deployments.get = get_with_error
    uc.deployments.start = track_start
    uc.deployments.delete = track_delete

    # Case A: Layer 1 in-place deployments.start recovery (2 failed polls -> 3rd ready; 0 delete, 0 second create).
    slept: list[float] = []

    async def record_sleep(sec: float) -> None:
        slept.append(sec)

    uc.wait_ready_faults.extend(["failed", "failed"])
    async with client.DeploymentLifecycleManager(
        uc, state_file=ledger, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=record_sleep,
    ) as manager:
        handle, _, _ = await manager.deploy_artifact(
            art.artifact_id, display_name="inplace-ok", create_retries=2, create_retry_delay_s=10.0,
        )
        assert len(created_ids) == 1
        assert handle.deployment_id == created_ids[0]
        assert start_calls == [created_ids[0], created_ids[0]]
        assert deleted_ids == []  # zero deletes during in-place retry -> never triggers 170063
        assert manager.active_deployment_ids == (created_ids[0],)
        assert uc.deployments.list().total == 1
        assert slept == [10.0, 20.0]
    assert deleted_ids == created_ids
    assert uc.deployments.list().total == 0
    assert not ledger.exists()
    err_text = capsys.readouterr().err
    assert created_ids[0] in err_text
    assert "attempt 1/3" in err_text and "attempt 2/3" in err_text
    assert "deployments.start" in err_text
    assert "fleet_state='failed'" in err_text and "lora_download_failed" in err_text

    # Case B: Layer 1 exhaustion (3 consecutive failed) deletes the failed deployment (0 leak) and raises.
    created_ids.clear()
    start_calls.clear()
    deleted_ids.clear()
    uc.wait_ready_faults.extend(["failed", "failed", "failed"])
    async with client.DeploymentLifecycleManager(
        uc, state_file=ledger, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=no_sleep,
    ) as manager:
        with pytest.raises(RuntimeError, match="lora_download_failed"):
            await manager.deploy_artifact(
                art.artifact_id, display_name="inplace-exhaust", create_retries=2, create_retry_delay_s=0.0,
            )
        assert manager.active_deployment_ids == ()
        assert uc.deployments.list().total == 0
        assert not ledger.exists()
    assert len(created_ids) == 1
    assert start_calls == [created_ids[0], created_ids[0]]
    assert deleted_ids == created_ids

    # Case C: state="unknown" fails fast without calling deployments.start (0 start, 1 delete, 0 leak).
    created_ids.clear()
    start_calls.clear()
    deleted_ids.clear()
    uc.wait_ready_faults.append("unknown")
    async with client.DeploymentLifecycleManager(
        uc, state_file=ledger, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=no_sleep,
    ) as manager:
        with pytest.raises(RuntimeError, match="terminal state 'unknown'"):
            await manager.deploy_artifact(
                art.artifact_id, display_name="no-retry-unknown", create_retries=2, create_retry_delay_s=0.0,
            )
    assert len(created_ids) == 1 and start_calls == [] and deleted_ids == created_ids
    assert uc.deployments.list().total == 0 and not ledger.exists()

    # Case D: Layer 2 publish_deployment_weights re-exports fresh -retry1 artifact after in-place start exhaustion.
    created_ids.clear()
    start_calls.clear()
    deleted_ids.clear()
    uc.wait_ready_faults.extend(["failed", "failed", "failed"])
    async with client.DeploymentLifecycleManager(
        uc, state_file=ledger, poll_interval_s=0.0, stop_poll_interval_s=0.0,
        create_retries=2, create_retry_delay_s=0.0, sleep_fn=no_sleep,
    ) as manager:
        pub = await client.publish_deployment_weights(
            trainer, manager, 5, existing_weights_path=path, display_name="step5",
            warmup_prompt_ids=[1], sleep_fn=no_sleep,
        )
        assert len(created_ids) == 2
        assert start_calls == [created_ids[0], created_ids[0]]
        assert deleted_ids == [created_ids[0]]  # first failed deployment already retired
        assert pub.sampler.deployment_id == created_ids[1]
        assert pub.sampler.artifact_id != art.artifact_id
        reexported = uc.artifacts.get(pub.sampler.artifact_id)
        assert reexported.name == "startup-retry-v0-retry1"
        assert uc.deployments.list().total == 1
        sampled = await sample_tokens_async(pub.sampler, [1, 2], {"max_tokens": 2}, stream=True)
        assert sampled.tokens
    assert uc.deployments.list().total == 0 and not ledger.exists()

    # Case E: deployments.create encountering code=170063 backs off by 15s and succeeds once cleanup finishes.
    class CleanupPendingAPIError(RuntimeError):
        def __init__(self, code: int | str):
            super().__init__(f"上一次删除仍在清理中，请稍后重试 code={code}")
            self.code = code

    slept.clear()
    pending_errors = [CleanupPendingAPIError(170063), CleanupPendingAPIError("170063")]

    def flaky_create(*, artifact_id: str, display_name: str | None = None, source: str | None = None):
        if pending_errors:
            raise pending_errors.pop(0)
        return track_create(artifact_id=artifact_id, display_name=display_name, source=source)

    uc.deployments.create = flaky_create
    async with client.DeploymentLifecycleManager(
        uc, state_file=ledger, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=record_sleep,
    ) as manager:
        handle, _, _ = await manager.deploy_artifact(art.artifact_id, display_name="after-170063")
        assert handle.deployment_id and slept == [15.0, 15.0]
    assert uc.deployments.list().total == 0 and not ledger.exists()

    # Exhausting 170063 retries raises and clears pending_artifacts from the ledger:
    def always_170063(*, artifact_id: str, display_name: str | None = None, source: str | None = None):
        raise CleanupPendingAPIError(170063)

    uc.deployments.create = always_170063
    slept.clear()
    async with client.DeploymentLifecycleManager(
        uc, state_file=ledger, poll_interval_s=0.0, stop_poll_interval_s=0.0,
        cleanup_pending_retries=2, cleanup_pending_delay_s=15.0, sleep_fn=record_sleep,
    ) as manager:
        with pytest.raises(CleanupPendingAPIError):
            await manager.deploy_artifact(art.artifact_id, display_name="stuck-170063")
        assert slept == [15.0, 15.0]
        assert not ledger.exists()
    assert uc.deployments.list().total == 0


async def test_p1_4_non_stream_read_timeout_exceeds_stream_idle_timeout_and_p1_5_trust_env_false(monkeypatch):
    import http.server
    import json
    import threading
    import time as _time

    # P1-5: trust_env=False ignores HTTPS_PROXY.
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:8080")
    s_env = client.DeploymentSampler(origin="https://mint.test", api_key="k", public_model_id="pub-1")
    http_env = s_env._ensure_http()
    assert http_env._trust_env is False and http_env._mounts == {}
    await s_env.aclose()

    # P1-4: real loopback server delaying 0.25s; stream_idle_timeout_s=0.05 must NOT time out stream=False!
    class SlowHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("content-length", "0"))
            _ = self.rfile.read(length)
            _time.sleep(0.25)
            body = json.dumps({
                "choices": [{
                    "index": 0,
                    "token_ids": [7],
                    "logprobs": {"token_logprobs": [-0.3]},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens_details": {"cached_tokens": 1}},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    sampler = client.DeploymentSampler(
        origin=f"http://localhost:{port}", api_key="k", public_model_id="pub-slow",
        stream_idle_timeout_s=0.05,
    )
    try:
        out = await sample_tokens_async(sampler, [1, 2], {"max_tokens": 1}, timeout_s=5.0, stream=False)
        assert out.tokens == [7] and out.stop_reason == "stop" and out.prompt_cache_hit_tokens == 1
    finally:
        await sampler.aclose()
        server.shutdown()
        server.server_close()


async def test_p2_warmup_404_retry_retry_after_bool_null_logprobs_and_unowned_deployment(tmp_path, monkeypatch):
    import json

    import httpx

    from mint_cookbook.runtime.fake import FakeArtifact, FakeUserClient

    # P2-4: None and bool logprobs raise ValueError (not TypeError).
    for bad_lp in (None, True, False):
        bad_body = {"choices": [{"token_ids": [1], "logprobs": {"token_logprobs": [bad_lp]}, "finish_reason": "stop"}]}
        with pytest.raises(ValueError, match="invalid logprob"):
            client._parse_completions_non_stream(bad_body, latency_s=0.0, request_id=None)
        with pytest.raises(ValueError, match="invalid logprob"):
            client._apply_completions_sse_frame(
                bad_body, [], [], finish_reason=None, cached_tokens=0, request_id=None,
            )

    # P2-3: 429 Retry-After header is honored.
    slept: list[float] = []

    async def fake_sleep(sec: float) -> None:
        slept.append(sec)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    calls = 0

    def handler_429(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"retry-after": "2.5", "x-request-id": "req-429"}, text="rate limited")
        return httpx.Response(200, json={
            "choices": [{"token_ids": [3], "logprobs": {"token_logprobs": [-0.5]}, "finish_reason": "stop"}],
        })

    http429 = httpx.AsyncClient(base_url="http://mint.test", transport=httpx.MockTransport(handler_429))
    s429 = client.DeploymentSampler(origin="http://mint.test", api_key="k", public_model_id="p", http_client=http429)
    out = await sample_tokens_async(s429, [1], {"max_tokens": 1}, stream=False, stream_retries=1, timeout_s=30.0)
    assert out.tokens == [3] and slept == [2.5]
    await s429.aclose()
    await http429.aclose()

    # P2-1: find_sampler_artifact_async strictly matches uri (never returns an old artifact with uri=None).
    service = FakeServiceClient()
    uc = FakeUserClient(service)
    service.artifacts.append(FakeArtifact(artifact_id="art-stale", kind="sampler", name="dup-name", uri=None,
                                          base_model=MODEL))
    with pytest.raises(MintCallTimeoutError):
        await client.find_sampler_artifact_async(
            uc, uri="mint://fake/m/adapters/dup-name", name="dup-name", timeout_s=0.01, sleep_fn=no_sleep,
        )

    # P2-2: warmup retries 404 "Model not found" (route propagation delay), while normal rollout 404 fails fast.
    trainer = await create_trainer(service, MODEL, rank=8)
    w_uri = await save_weights_only(trainer, "p22-v0")
    art = await client.find_sampler_artifact_async(uc, uri=w_uri)
    warmup_calls = 0

    def handler_404(request: httpx.Request) -> httpx.Response:
        nonlocal warmup_calls
        warmup_calls += 1
        if warmup_calls == 1:
            return httpx.Response(404, json={"error": {"message": "Model not found"}})
        body = json.dumps({"choices": [{"token_ids": [5], "logprobs": {"token_logprobs": [-0.1]},
                                        "finish_reason": "stop"}]})
        return httpx.Response(200, content=f"data: {body}\n\ndata: [DONE]\n\n".encode())

    http404 = httpx.AsyncClient(base_url="http://mint.test", transport=httpx.MockTransport(handler_404))
    async with client.DeploymentLifecycleManager(
        uc, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=no_sleep,
        sampler_factory=lambda **kw: client.DeploymentSampler(
            origin="http://mint.test", api_key="k", http_client=http404, **kw,
        ),
    ) as manager:
        _, _, attempts = await manager.deploy_artifact(
            art.artifact_id, warmup_prompt_ids=[1], ready_retries=2, ready_backoff_s=0.0, stream=True,
        )
        assert attempts == 2 and warmup_calls == 2
    await http404.aclose()
    assert uc.deployments.list().total == 0

    # P2-7: pre-existing deployment owned by another run is reused without writing to ledger or stopping/deleting it.
    ext_created = uc.deployments.create(artifact_id=art.artifact_id, display_name="external")
    ext_dep = uc.deployments.wait(ext_created.deployment_id)
    ledger = tmp_path / "eval_ledger.json"
    async with client.DeploymentLifecycleManager(
        uc, state_file=ledger, poll_interval_s=0.0, stop_poll_interval_s=0.0, sleep_fn=no_sleep,
    ) as eval_mgr:
        handle, _, _ = await eval_mgr.deploy_artifact(art.artifact_id, warmup_prompt_ids=[1], stream=True)
        assert handle.deployment_id == ext_dep.deployment_id
        assert not ledger.exists()  # unowned deployment is never written to our ledger
    # External deployment MUST still be alive and ready; local sampler MUST be closed!
    assert uc.deployments.get(ext_dep.deployment_id).state == "ready"
    assert handle.sampler.closed
    uc.deployments.stop(ext_dep.deployment_id)
    uc.deployments.delete(ext_dep.deployment_id)
    assert uc.deployments.list().total == 0


def test_fenced_session_lost_and_ssl_eof_error_classifiers():
    import ssl

    class FakeFenced422(Exception):
        status = 422

    class FakeGone410(Exception):
        status = 410

    class APIConnectionError(Exception):
        pass

    assert client.is_fenced_error(FakeFenced422("resource train:0 is fenced (availability=blocked)")) is True
    assert client.is_fenced_error(RuntimeError("work cancelled on worker")) is True
    assert client.is_fenced_error(ValueError("bad input")) is False

    assert client.is_session_lost_error(FakeGone410("gone")) is True
    assert client.is_session_lost_error(RuntimeError("session_not_found")) is True
    assert client.is_session_lost_error(RuntimeError("idempotency conflict: resource sequence already exists")) is True
    assert client.is_session_lost_error(ValueError("bad input")) is False

    assert client.is_transient_error(ssl.SSLError("EOF occurred in violation of protocol")) is True
    assert client.is_transient_error(RuntimeError("[SSL: UNEXPECTED_EOF_WHILE_READING]")) is True
    assert client.is_transient_error(APIConnectionError("connection reset")) is True


def test_circuit_breaker_consecutive_and_window_thresholds():
    cb = client.CircuitBreaker(max_consecutive=2, max_failure_rate=0.5, window_size=4, min_observations=4)
    cb.observe(True)
    cb.observe(False)
    assert cb.consecutive_failures == 0
    cb.observe(True)
    with pytest.raises(client.CircuitBreakerError, match="consecutive infrastructure failures"):
        cb.observe(True)

    cb_rate = client.CircuitBreaker(max_consecutive=5, max_failure_rate=0.5, window_size=4, min_observations=4)
    cb_rate.observe(True)
    cb_rate.observe(False)
    cb_rate.observe(False)
    with pytest.raises(client.CircuitBreakerError, match="infra failure rate"):
        cb_rate.observe(True)
