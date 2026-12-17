"""runtime.client: endpoint config, deadlines, SDK type conversion, sequential sub-batching, publishing.

Nothing here opens a session: the SDK is imported for its types and signatures only, and every call runs
against ``runtime.fake`` or a local stub.
"""

from __future__ import annotations

import asyncio
import functools
import inspect

import mind_recursive as mr
import numpy as np
import pytest
from mind_recursive._proto.encode import encode_datum, encode_forward_backward_request

from mint_cookbook.runtime import client
from mint_cookbook.runtime._packed import PackedRows
from mint_cookbook.runtime.client import (
    EndpointConfig,
    MintCallTimeoutError,
    MissingCredentialsError,
    PlainDatum,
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
    FakeBadRequestError,
    FakeNotFoundError,
    FakeRequestFailedError,
    FakeServiceClient,
)
from mint_cookbook.runtime.protocols import PublishResult

MODEL = "fake-model"
TRAINING_MODEL, SAMPLING_MODEL = "org/Model:512K", "org/Model"  # one model, as each plane names it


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
    mr.ServerError("boom", status=503), mr.RateLimitError("slow down", status=429), mr.APIError("t", status=408),
    mr.APIConnectionError("reset"), mr.APITimeoutError("slow"), mr.FutureTimeoutError("req-1", 1.0),
    mr.RequestFailedError("worker died", category="server"), mr.RequestFailedError(NOT_READY_MESSAGE),
    FakeRequestFailedError("oom", category="server"),
])
def test_infrastructure_failures_are_transient(exc):
    assert is_transient_error(exc)


@pytest.mark.parametrize("exc", [
    KeyError("answer"), AssertionError("bug"), TypeError("bug"), ValueError("bad prompt"), AttributeError("x"),
    RuntimeError("unknown"), mr.BadRequestError("bad", status=400), mr.AuthenticationError("key", status=401),
    mr.NotFoundError("gone", status=404), mr.ConfigurationError("local"), mr.SessionClosedError("closed"),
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
    assert tuple(int(part) for part in mr.__version__.split(".")[:3]) >= (0, 1, 7)
    for name in ("ServiceClient", "LoraTrainer", "Sampler", "Datum", "ModelInput", "TensorData", "AdamParams",
                 "SamplingParams", "TopkLogprobs", "MindRecursiveError", "RequestFailedError", "ConfigurationError"):
        assert hasattr(mr, name), name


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
    assert from_state["base_model"].default is inspect.Parameter.empty  # required on a resume too
    assert params(sc.create_sampler_async)[:2] == ["model_path", "base_model"]
    # What a sampler on saved weights is deployed with when the caller, not the trainer, names its base model.
    assert "training_model_id" in params(sc.create_sampler_async)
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


async def test_sample_sends_real_sdk_objects_and_reads_the_sdk_response_types():
    head = mr.TopkLogprobs(token_ids=[7, 0, 8, 9], logprobs=[-0.1, -99999.0, -0.2, -1.5], k=2, length=2)
    response = mr.SampleResponse(sequences=[mr.SampledSequence(tokens=[7, 8], stop_reason="length",
                                                               logprobs=[-0.1, -0.2], topk_logprobs=head)],
                                 prompt_cache_hit_tokens=3)
    sampler = RecordingSampler(response)
    sampled = await sample_tokens_async(sampler, (1, 2), {"max_tokens": 2, "stop_tokens": [5], "seed": None},
                                        topk_sample_logprobs=2)
    prompt, num_samples, sampling_params, topk = sampler.calls[0]
    assert isinstance(prompt, mr.ModelInput) and prompt.to_ints() == [1, 2] and (num_samples, topk) == (1, 2)
    assert isinstance(sampling_params, mr.SamplingParams)
    assert sampling_params.to_wire() == {"max_tokens": 2, "temperature": 1.0, "top_p": 1.0, "stop": [5]}
    assert (sampled.tokens, sampled.logprobs, sampled.stop_reason) == ([7, 8], [-0.1, -0.2], "length")
    assert sampled.prompt_cache_hit_tokens == 3
    assert sampled.topk_token_ids == [[7, 0], [8, 9]]  # the SDK's (0, -99999.0) pad is kept: sanitise later
    assert sampled.topk_logprobs == [[-0.1, -99999.0], [-0.2, -1.5]]


async def test_an_unknown_sampling_parameter_is_an_error_not_silently_dropped():
    sampler = await create_sampler(FakeServiceClient(), base_model=MODEL)
    with pytest.raises(TypeError, match="max_new_tokens"):
        await sample_tokens_async(sampler, [1], {"max_new_tokens": 4})


async def test_a_malformed_topk_block_is_refused():
    head = mr.TopkLogprobs(token_ids=[7, 8, 9], logprobs=[-0.1, -0.2, -0.3], k=2, length=2)
    response = mr.SampleResponse(sequences=[mr.SampledSequence(tokens=[7, 8], logprobs=[-0.1, -0.2],
                                                               topk_logprobs=head)])
    with pytest.raises(ValueError, match="malformed top-k block"):
        await sample_tokens_async(RecordingSampler(response), [1], {"max_tokens": 2}, topk_sample_logprobs=2)


async def test_a_sample_that_is_never_answered_ends_at_its_deadline():
    service = FakeServiceClient(warmup_hangs=1)
    _, trainer = await trainer_with_gradient(service)
    sampler = await trainer.save_weights_and_get_sampler_async()
    with pytest.raises(MintCallTimeoutError, match="sample did not return"):
        await sample_tokens_async(sampler, [1], {"max_tokens": 1}, timeout_s=0.01)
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

    with pytest.raises(FakeRequestFailedError, match=NOT_READY_MESSAGE):
        await publish_sampler_weights(trainer, warmup_prompt_ids=[1], ready_delay_s=0, ready_retries=2,
                                      ready_backoff_s=7.0, sleep_fn=record)
    assert slept == [7.0, 7.0]  # two back-offs between three attempts, none after the last
    assert trainer.published == 1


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
        calls = 0

        async def sample_async(self, prompt, num_samples=1, sampling_params=None, *, topk_sample_logprobs=0):
            self.calls += 1
            raise mr.BadRequestError("prompt too long", status=400)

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


# ===== One model, two names: the training catalog and the sampling plane =====


@pytest.mark.parametrize(("training_name", "sampling_name"), [
    ("org/Model:512K", "org/Model"), ("org/Model:256K", "org/Model"), ("org/Model-v1.5:1M", "org/Model-v1.5"),
    ("org/Model", "org/Model"), ("Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B"), ("local:model/name", "local:model/name"),
])
def test_the_sampling_plane_names_a_model_without_its_deployment_suffix(training_name, sampling_name):
    assert sampler_model_name(training_name) == sampling_name


def test_the_renderer_and_the_fake_read_the_same_suffix():
    from mint_cookbook.render import chat
    from mint_cookbook.runtime import fake

    # The renderer drops it to find the tokenizer and the fake refuses it on the sampling plane. ``render``
    # and ``runtime`` import nothing from each other, and the fake mirrors the service, not the client:
    # the constant is written three times, and this keeps the three alike.
    assert chat.DEPLOYMENT_SUFFIX.pattern == client.DEPLOYMENT_SUFFIX.pattern == fake.DEPLOYMENT_SUFFIX.pattern


async def split_service() -> tuple[FakeServiceClient, object]:
    """A service whose training catalog holds only the suffixed name, and a trainer on it with a real step."""
    service = FakeServiceClient(training_models=[TRAINING_MODEL])
    trainer = await create_trainer(service, TRAINING_MODEL, rank=8)
    await forward_backward_async(trainer, [ce_datum()], "cross_entropy")
    await optim_step_async(trainer, 1e-4)
    return service, trainer


async def test_each_plane_refuses_the_other_planes_name():
    service, _ = await split_service()
    with pytest.raises(FakeNotFoundError, match="not in the training base model catalog") as refused:
        await create_trainer(service, SAMPLING_MODEL, rank=8)
    assert refused.value.status == 404 and not client.is_transient_error(refused.value)
    with pytest.raises(FakeRequestFailedError, match="unknown_base_model") as unknown:
        await create_sampler(service, base_model=TRAINING_MODEL)
    assert not client.is_not_ready_error(unknown.value)  # nothing a warm-up retry would fix
    sampler = await create_sampler(service, base_model=sampler_model_name(TRAINING_MODEL))
    assert (await sample_tokens_async(sampler, [1, 2], {"max_tokens": 2})).tokens


async def test_the_sdk_export_deploys_under_the_trainers_name_which_the_sampling_plane_refuses():
    _, trainer = await split_service()
    with pytest.raises(FakeRequestFailedError, match="unknown_base_model"):
        await publish_sampler_weights(trainer, 1, warmup_prompt_ids=[1], ready_delay_s=0, sleep_fn=no_sleep)
    assert trainer.published == 1  # the export itself went through: only the sampler was refused


async def test_publish_under_the_sampling_planes_name_saves_once_and_deploys_that_path():
    service, trainer = await split_service()
    result = await publish_sampler_weights(
        trainer, 1, warmup_prompt_ids=[1, 2], ready_delay_s=0, service_client=service,
        sampler_base_model=SAMPLING_MODEL, save_name="run-sampler-v0001")
    assert isinstance(result, PublishResult) and result.warmup_attempts == 1 and result.sampler.sample_calls == 1
    assert trainer.published == 0  # not the SDK's one call: it takes no name for the sampler's base model
    path = f"mint://fake/{trainer.model_id}/adapters/run-sampler-v0001"
    assert list(service.saved) == [path]
    assert service.sampler_requests == [
        {"model_path": path, "base_model": SAMPLING_MODEL, "training_model_id": trainer.model_id}]
    assert client.SAMPLER_EXPORT_TTL_S == 24 * 3600  # the lifetime the SDK gives its own export


async def test_the_export_gets_the_ttl_and_the_deadline_of_a_save_and_the_deployment_that_of_a_warm_up():
    seen = {}

    class Trainer:
        model_id = "model-7"

        async def save_weights_only_async(self, name, ttl_seconds=None):
            seen["save"] = (name, ttl_seconds)
            return "mint://m/adapters/x"

    class Sampler:
        async def sample_async(self, prompt, num_samples=1, sampling_params=None, *, topk_sample_logprobs=0):
            return mr.SampleResponse(sequences=[mr.SampledSequence(tokens=[1], logprobs=[-0.1], stop_reason="stop")])

    class Service:
        async def create_sampler_async(self, model_path=None, *, base_model=None, training_model_id=None):
            seen["create"] = (model_path, base_model, training_model_id)
            return Sampler()

    await publish_sampler_weights(Trainer(), warmup_prompt_ids=[1], ready_delay_s=0, service_client=Service(),
                                  sampler_base_model=SAMPLING_MODEL, save_name="run-sampler-v0003")
    assert seen == {"save": ("run-sampler-v0003", 86400),
                    "create": ("mint://m/adapters/x", SAMPLING_MODEL, "model-7")}


async def test_a_refused_deployment_is_not_followed_by_another_save():
    service, trainer = await split_service()
    with pytest.raises(FakeRequestFailedError, match="unknown_base_model"):
        await publish_sampler_weights(  # the caller passed a name the sampling plane does not have either
            trainer, 2, warmup_prompt_ids=[1], ready_delay_s=0, service_client=service,
            sampler_base_model="org/Model:256K", save_name="run-sampler-v0002", sleep_fn=no_sleep)
    assert len(service.saved) == 1 and len(service.sampler_requests) == 1  # one save, one request, no retry


async def test_a_sampler_name_without_a_service_client_or_a_save_name_is_refused_before_anything_is_saved():
    service, trainer = await split_service()
    for missing in ({"service_client": service}, {"save_name": "run-sampler-v0001"}, {}):
        with pytest.raises(ValueError, match="sampler_base_model needs service_client and save_name"):
            await publish_sampler_weights(trainer, warmup_prompt_ids=[1], ready_delay_s=0,
                                          sampler_base_model=SAMPLING_MODEL, **missing)
    assert not service.saved and trainer.published == 0


async def test_publish_deploys_weights_that_are_already_saved_without_a_second_export():
    service, trainer = await split_service()
    path = await save_weights_only(trainer, "run-weights-step0002")
    saves = []
    export = trainer.save_weights_only_async

    async def counted(name, ttl_seconds=None, **options):
        saves.append(name)
        return await export(name, ttl_seconds, **options)

    trainer.save_weights_only_async = counted
    result = await publish_sampler_weights(
        trainer, 2, warmup_prompt_ids=[1, 2], ready_delay_s=0, service_client=service,
        sampler_base_model=SAMPLING_MODEL, existing_weights_path=path)
    assert saves == [] and list(service.saved) == [path] and trainer.published == 0  # no export of either kind
    assert service.sampler_requests == [
        {"model_path": path, "base_model": SAMPLING_MODEL, "training_model_id": trainer.model_id}]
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
                                  sampler_base_model=SAMPLING_MODEL, save_name="run-sampler-v0003",
                                  existing_weights_path=path)
    assert saves == [] and list(service.saved) == [path] and len(service.sampler_requests) == 2
    # Without it the export is saved as before.
    await publish_sampler_weights(trainer, 4, warmup_prompt_ids=[1], ready_delay_s=0, service_client=service,
                                  sampler_base_model=SAMPLING_MODEL, save_name="run-sampler-v0004")
    assert saves == ["run-sampler-v0004"] and len(service.saved) == 2


async def test_weights_that_are_already_saved_are_deployed_under_a_model_with_one_name_too():
    service, trainer = await trainer_with_gradient()
    path = await save_weights_only(trainer, "final")
    result = await publish_sampler_weights(trainer, 1, warmup_prompt_ids=[1], ready_delay_s=0,
                                           service_client=service, sampler_base_model=MODEL,
                                           existing_weights_path=path)
    assert trainer.published == 0 and list(service.saved) == [path] and result.save_s == 0.0
    assert service.sampler_requests == [
        {"model_path": path, "base_model": MODEL, "training_model_id": trainer.model_id}]


async def test_a_not_ready_warm_up_on_saved_weights_is_resent_without_any_save():
    class Sampler:
        calls = 0

        async def sample_async(self, prompt, num_samples=1, sampling_params=None, *, topk_sample_logprobs=0):
            self.calls += 1
            if self.calls < 3:
                raise RuntimeError(NOT_READY_MESSAGE)
            return mr.SampleResponse(sequences=[mr.SampledSequence(tokens=[1], logprobs=[-0.1], stop_reason="stop")])

    class Service:
        created = []

        async def create_sampler_async(self, model_path=None, *, base_model=None, training_model_id=None):
            self.created.append((model_path, base_model, training_model_id))
            return Sampler()

    class Trainer:  # it has no save method at all: a publish of saved weights never asks for one
        model_id = "model-7"

    service = Service()
    result = await publish_sampler_weights(
        Trainer(), 5, warmup_prompt_ids=[1], ready_delay_s=0, ready_retries=2, service_client=service,
        sampler_base_model=SAMPLING_MODEL, existing_weights_path="mint://m/adapters/run-weights-step0004",
        sleep_fn=no_sleep)
    assert service.created == [("mint://m/adapters/run-weights-step0004", SAMPLING_MODEL, "model-7")]
    assert result.warmup_attempts == 3 and result.sampler.calls == 3 and result.save_s == 0.0


async def test_saved_weights_without_a_service_client_or_a_sampler_name_are_refused_before_any_request():
    service, trainer = await split_service()
    path = await save_weights_only(trainer, "run-weights-step0002")
    for given in ({"service_client": service}, {"sampler_base_model": SAMPLING_MODEL}, {},
                  {"service_client": service, "sampler_base_model": ""},
                  {"sampler_base_model": SAMPLING_MODEL, "save_name": "run-sampler-v0002"}):
        with pytest.raises(ValueError, match="existing_weights_path needs service_client and sampler_base_model"):
            await publish_sampler_weights(trainer, warmup_prompt_ids=[1], ready_delay_s=0,
                                          existing_weights_path=path, **given)
    with pytest.raises(ValueError, match="existing_weights_path needs"):  # an empty path is not "no path"
        await publish_sampler_weights(trainer, warmup_prompt_ids=[1], ready_delay_s=0, service_client=service,
                                      sampler_base_model=SAMPLING_MODEL, existing_weights_path="")
    assert list(service.saved) == [path] and trainer.published == 0 and service.sampler_requests == []


async def test_a_sampler_on_saved_weights_carries_the_training_model_id_when_one_is_given():
    service, trainer = await trainer_with_gradient()
    path = await save_weights_only(trainer, "final")
    await create_sampler(service, base_model=MODEL, model_path=path, training_model_id=trainer.model_id)
    await create_sampler(service, base_model=MODEL)
    assert service.sampler_requests == [
        {"model_path": path, "base_model": MODEL, "training_model_id": trainer.model_id},
        {"model_path": None, "base_model": MODEL, "training_model_id": None}]
