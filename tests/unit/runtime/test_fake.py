"""runtime.fake: the offline backend keeps the native SDK's names and MinT's measured wire constraints.

Each refusal below was first hit on a real machine. The fake exists so the same mistake fails offline.
"""

from __future__ import annotations

import inspect
import math
from types import SimpleNamespace

import mind_recursive as mr
import pytest

from mint_cookbook.runtime import fake
from mint_cookbook.runtime.client import PlainDatum, to_sdk_datum
from mint_cookbook.runtime.fake import (
    FakeBadRequestError,
    FakeLoraTrainer,
    FakeNotFoundError,
    FakeRequestFailedError,
    FakeSampler,
    FakeServerError,
    FakeServiceClient,
)

MODEL = "fake-model"


def datum(**overrides) -> PlainDatum:
    inputs = {"target_tokens": [4, 5, 6], "weights": [0.0, 1.0, 1.0], "advantages": [0.0, 1.0, 1.0],
              "logprobs": [0.0, -1.0, -1.0]}
    inputs.update(overrides)
    return PlainDatum([3, 4, 5], {key: value for key, value in inputs.items() if value is not None})


def head_datum(ids=None, lps=None) -> PlainDatum:
    return datum(sampler_topk_token_ids=ids or [[0, 1], [5, 9], [6, 9]],
                 sampler_topk_logprobs=lps or [[-1.0, -2.0], [-0.7, -1.2], [-0.7, -1.2]])


async def new_trainer(**service_kwargs) -> FakeLoraTrainer:
    return await FakeServiceClient(**service_kwargs).create_lora_trainer_async(MODEL, rank=8)


async def fb(trainer, datums, loss_fn="importance_sampling", config=None):
    return await trainer.forward_backward_async([to_sdk_datum(d) for d in datums], loss_fn, config)


async def stepped_trainer(**service_kwargs) -> FakeLoraTrainer:
    trainer = await new_trainer(**service_kwargs)
    await fb(trainer, [datum()])
    await trainer.optim_step_async(mr.AdamParams(learning_rate=1e-4))
    return trainer


# ===== Names and signatures: one to one with the SDK =====


@pytest.mark.parametrize(("fake_cls", "sdk_cls", "methods"), [
    (FakeLoraTrainer, mr.LoraTrainer, ["forward_backward_async", "forward_async", "optim_step_async",
                                       "save_state_async", "save_weights_only_async",
                                       "save_weights_and_get_sampler_async"]),
    (FakeServiceClient, mr.ServiceClient, ["create_lora_trainer_async", "create_lora_trainer_from_state_async",
                                           "create_sampler_async", "log", "event", "metric", "artifact", "summary",
                                           "aclose", "close_async"]),
    (FakeSampler, mr.Sampler, ["sample_async", "sample_stream_async"]),
])
def test_every_fake_method_exists_on_the_sdk_and_accepts_only_sdk_parameters(fake_cls, sdk_cls, methods):
    for name in methods:
        sdk_method, fake_method = getattr(sdk_cls, name), getattr(fake_cls, name)
        assert inspect.iscoroutinefunction(fake_method) == inspect.iscoroutinefunction(sdk_method), name
        assert inspect.isasyncgenfunction(fake_method) == inspect.isasyncgenfunction(sdk_method), name
        sdk_params, fake_params = inspect.signature(sdk_method).parameters, inspect.signature(fake_method).parameters
        assert set(fake_params) <= set(sdk_params), (name, set(fake_params) - set(sdk_params))
        for param_name, param in fake_params.items():
            assert param.kind == sdk_params[param_name].kind, (name, param_name)


def test_fake_sampler_fleet_model_id_is_a_readonly_property_like_the_sdk():
    assert isinstance(FakeSampler.fleet_model_id, property) and isinstance(mr.Sampler.fleet_model_id, property)
    assert FakeSampler.fleet_model_id.fset is None and mr.Sampler.fleet_model_id.fset is None
    assert list(fake.FakeSampleStreamEvent.__dataclass_fields__) == list(mr.SampleStreamEvent.__dataclass_fields__)


def test_the_fake_has_no_method_the_sdk_lacks():
    for fake_cls, sdk_cls in ((FakeLoraTrainer, mr.LoraTrainer), (FakeServiceClient, mr.ServiceClient),
                              (FakeSampler, mr.Sampler)):
        public = [name for name, member in vars(fake_cls).items() if callable(member) and not name.startswith("_")]
        assert [name for name in public if not hasattr(sdk_cls, name)] == []


def test_the_fake_never_imports_the_sdk():
    source = inspect.getsource(fake)
    assert "import mind_recursive" not in source and "from mind_recursive" not in source


async def test_the_sampler_export_takes_no_name_and_no_ttl():
    trainer = await stepped_trainer()
    with pytest.raises(TypeError):
        await trainer.save_weights_and_get_sampler_async(name="step-1")
    with pytest.raises(TypeError):
        await trainer.save_weights_and_get_sampler_async(ttl_seconds=60)


# ===== Sampling =====


async def test_sampling_is_reproducible_and_independent_of_the_order_across_prompts():
    async def run(order):
        sampler = await FakeServiceClient(seed=7).create_sampler_async(base_model=MODEL)
        out = {}
        for prompt in order:
            response = await sampler.sample_async(mr.ModelInput.from_ints(prompt), 1, mr.SamplingParams(max_tokens=5))
            out[tuple(prompt)] = response.sequences[0].tokens
        return out

    assert await run([[1, 2], [3, 4]]) == await run([[3, 4], [1, 2]])


async def test_the_stop_token_is_part_of_the_sequence_with_a_finite_logprob():
    service = FakeServiceClient(transition_bias={(prev, 9): 50.0 for prev in range(128)})
    sampler = await service.create_sampler_async(base_model=MODEL)
    params = mr.SamplingParams(max_tokens=8, stop_tokens=[9])
    sequence = (await sampler.sample_async(mr.ModelInput.from_ints([1]), 1, params)).sequences[0]
    assert sequence.tokens == [9] and sequence.stop_reason == "stop" and math.isfinite(sequence.logprobs[0])
    assert (await sampler.sample_async(mr.ModelInput.from_ints([1]), 1, mr.SamplingParams(max_tokens=3))
            ).sequences[0].stop_reason == "length"


async def test_reported_logprobs_ignore_top_k_and_top_p():
    """As on MinT: a truncated sampler still reports the untruncated distribution, so ratios are biased."""
    service = FakeServiceClient(seed=3)
    sampler = await service.create_sampler_async(base_model=MODEL)
    greedy = mr.SamplingParams(max_tokens=1, top_k=1)
    sequence = (await sampler.sample_async(mr.ModelInput.from_ints([1, 2]), 1, greedy, topk_sample_logprobs=2)
                ).sequences[0]
    assert sequence.topk_logprobs.token_ids[0] == sequence.tokens[0]  # top_k=1 picked the mode ...
    assert sequence.logprobs[0] < -0.1  # ... yet its reported logprob is nowhere near log(1)


async def test_a_topk_head_wider_than_the_vocabulary_is_padded_like_the_server_pads():
    sampler = await FakeServiceClient(vocab_size=4).create_sampler_async(base_model=MODEL)
    head = (await sampler.sample_async(mr.ModelInput.from_ints([1]), 1, mr.SamplingParams(max_tokens=1),
                                       topk_sample_logprobs=6)).sequences[0].topk_logprobs
    assert (head.k, head.length) == (6, 1)
    assert list(zip(head.token_ids, head.logprobs, strict=True))[4:] == [fake.TOPK_PAD, fake.TOPK_PAD]


async def test_sampling_refuses_what_the_fake_cannot_honour():
    sampler = await FakeServiceClient().create_sampler_async(base_model=MODEL)
    prompt = mr.ModelInput.from_ints([1])
    with pytest.raises(ValueError, match="stop_tokens="):
        await sampler.sample_async(prompt, 1, mr.SamplingParams(stop=["\n"]))
    with pytest.raises(FakeBadRequestError, match="empty prompt"):
        await sampler.sample_async(mr.ModelInput.from_ints([]), 1, mr.SamplingParams())
    with pytest.raises(NotImplementedError):
        await sampler.sample_async(prompt, 1, mr.SamplingParams(), include_prompt_logprobs=True)
    with pytest.raises(FakeBadRequestError, match="non-finite"):
        await sampler.sample_async(prompt, 1, SimpleNamespace(max_tokens=1, temperature=float("nan"), top_p=1.0))


async def test_an_append_only_prompt_reports_its_shared_prefix_as_a_cache_hit():
    sampler = await FakeServiceClient().create_sampler_async(base_model=MODEL)
    params = mr.SamplingParams(max_tokens=1)
    first = await sampler.sample_async(mr.ModelInput.from_ints([1, 2, 3]), 1, params)
    second = await sampler.sample_async(mr.ModelInput.from_ints([1, 2, 3, 9, 9]), 1, params)
    assert (first.prompt_cache_hit_tokens, second.prompt_cache_hit_tokens) == (0, 3)


async def test_sample_stream_async_matches_sample_async_and_interleaves_multiple_sequences():
    prompt = mr.ModelInput.from_ints([1, 2, 3])
    params = mr.SamplingParams(max_tokens=5, temperature=1.0)
    batch_sampler = await FakeServiceClient(seed=11).create_sampler_async(base_model=MODEL)
    stream_sampler = await FakeServiceClient(seed=11).create_sampler_async(base_model=MODEL)
    assert stream_sampler.fleet_model_id and stream_sampler.fleet_model_id.startswith("fake-fleet-")

    expected = (await batch_sampler.sample_async(prompt, 3, params, topk_sample_logprobs=4)).sequences
    events = [ev async for ev in stream_sampler.sample_stream_async(prompt, 3, params, topk_sample_logprobs=4)]
    assert (stream_sampler.stream_calls, stream_sampler.stream_closes, stream_sampler.stream_cancelled) == (1, 1, 0)
    # Chunked (size 2) and interleaved across indices 0, 1, 2:
    delta_indices = [ev.index for ev in events if ev.type == "delta"]
    assert delta_indices[:3] == [0, 1, 2]
    assert all(ev.request_id for ev in events)
    for idx, seq in enumerate(expected):
        seq_deltas = [ev for ev in events if ev.index == idx and ev.type == "delta"]
        seq_finishes = [ev for ev in events if ev.index == idx and ev.type == "finish"]
        assert len(seq_finishes) == 1 and seq_finishes[0].stop_reason == seq.stop_reason
        assert [t for ev in seq_deltas for t in ev.tokens] == seq.tokens
        assert [lp for ev in seq_deltas for lp in ev.logprobs] == seq.logprobs
        assert [t for ev in seq_deltas for t in ev.topk_logprobs.token_ids] == seq.topk_logprobs.token_ids
        assert [lp for ev in seq_deltas for lp in ev.topk_logprobs.logprobs] == seq.topk_logprobs.logprobs


async def test_fake_sampler_stream_requires_fleet_model_id_and_tracks_early_close():
    service = FakeServiceClient(seed=3)
    sampler = await service.create_sampler_async(base_model=MODEL)
    sampler._fleet_model_id = None
    assert sampler.fleet_model_id is None
    with pytest.raises(RuntimeError, match="fleet_model_id"):
        async for _ in sampler.sample_stream_async(mr.ModelInput.from_ints([1]), 1, mr.SamplingParams(max_tokens=2)):
            pass

    sampler2 = await service.create_sampler_async(base_model=MODEL)
    gen = sampler2.sample_stream_async(mr.ModelInput.from_ints([1]), 1, mr.SamplingParams(max_tokens=6))
    first = await anext(gen)
    assert first.type == "delta"
    await gen.aclose()
    assert sampler2.stream_closes == 1 and sampler2.stream_cancelled == 1


# ===== forward_backward: wire constraints =====


async def test_unknown_loss_inputs_are_refused_including_one_the_sdk_dtype_table_lists():
    trainer = await new_trainer()
    with pytest.raises(FakeBadRequestError, match="unknown loss_fn_inputs field.*sequence_ratio_mask"):
        await fb(trainer, [datum(sequence_ratio_mask=[1.0, 1.0, 1.0])])
    with pytest.raises(FakeBadRequestError, match="unknown loss_fn_inputs"):
        await fb(trainer, [datum(mask=[1.0, 1.0, 1.0])])


@pytest.mark.parametrize(("loss_fn", "config", "message"), [
    ("reinforce", None, "unknown loss_fn"),
    ("cross_entropy", {"mask_low": 0.5}, "cross_entropy does not take mask_low"),
    ("importance_sampling", {"clip_low_threshold": 0.8}, "importance_sampling does not take clip_low_threshold"),
    ("ppo", {"mask_low": 0.5}, "ppo does not take mask_low"),
    ("importance_sampling", {"mask_low": "0.5"}, "numeric config values only"),
    ("importance_sampling", {"mask_low": float("inf")}, "non-finite float in loss_fn_config"),
    ("importance_sampling", {"score_centering": 0.5}, "score_centering must be 0 or 1"),
])
async def test_loss_function_and_config_keys_are_checked(loss_fn, config, message):
    trainer = await new_trainer()
    with pytest.raises(FakeBadRequestError, match=message):
        await fb(trainer, [datum()], loss_fn, config)
    assert trainer._grad == {}  # refused before any side effect


async def test_tensors_must_carry_the_dtype_of_their_key():
    trainer = await new_trainer()
    bad_targets = mr.Datum(model_input=mr.ModelInput.from_ints([3, 4]),
                           loss_fn_inputs={"target_tokens": mr.TensorData(data=[4.0, 5.0], dtype="float32")})
    with pytest.raises(FakeBadRequestError, match="target_tokens must be int64"):
        await trainer.forward_backward_async([bad_targets], "cross_entropy")
    bad_weights = mr.Datum(model_input=mr.ModelInput.from_ints([3, 4]), loss_fn_inputs={
        "target_tokens": mr.TensorData(data=[4, 5], dtype="int64"),
        "weights": mr.TensorData(data=[1, 1], dtype="int64")})
    with pytest.raises(FakeBadRequestError, match="weights must be float32"):
        await trainer.forward_backward_async([bad_weights], "cross_entropy")


async def test_every_tensor_has_one_row_per_input_token_and_only_finite_values():
    trainer = await new_trainer()
    with pytest.raises(FakeBadRequestError, match="weights has 2 rows, model_input has 3 tokens"):
        await fb(trainer, [datum(weights=[1.0, 1.0])])
    with pytest.raises(FakeBadRequestError, match="non-finite float in logprobs"):
        await fb(trainer, [datum(logprobs=[0.0, float("-inf"), -1.0])])
    with pytest.raises(FakeBadRequestError, match="non-finite float in advantages"):
        await fb(trainer, [datum(advantages=[0.0, float("nan"), 1.0])])


async def test_required_inputs_per_loss_function():
    trainer = await new_trainer()
    with pytest.raises(FakeBadRequestError, match="target_tokens is required"):
        await fb(trainer, [datum(target_tokens=None)], "cross_entropy")
    with pytest.raises(FakeBadRequestError, match="ppo needs logprobs and advantages"):
        await fb(trainer, [datum(advantages=None)], "ppo")
    out = await fb(trainer, [datum(advantages=None, logprobs=None)], "cross_entropy")
    assert out.metrics["num_tokens:sum"] == 2.0


@pytest.mark.parametrize(("ids", "lps", "message"), [
    ([[0, 1], [5, 5], [6, 9]], None, "duplicate token id"),
    (None, [[-1.0, -2.0], [0.2, -1.2], [-0.7, -1.2]], "must be <= 0"),
    (None, [[-1.0, -2.0], [-0.1, -0.1], [-0.7, -1.2]], "probability mass above 1"),
    ([[0, 1], [5, 0], [6, 0]], [[-1.0, -2.0], [-0.7, -99999.0], [-0.7, -99999.0]], None),  # padded rows pass
])
async def test_topk_head_rows_are_validated(ids, lps, message):
    trainer = await new_trainer()
    if message is None:
        await fb(trainer, [head_datum(ids, lps)], config={"score_centering": 1.0})
        return
    with pytest.raises(FakeBadRequestError, match=message):
        await fb(trainer, [head_datum(ids, lps)])


async def test_score_centering_needs_weights_and_a_head_and_one_active_token():
    trainer = await new_trainer()
    with pytest.raises(FakeBadRequestError, match="score_centering=1 requires sampler_topk_logprobs"):
        await fb(trainer, [datum()], config={"score_centering": 1.0})
    with pytest.raises(FakeBadRequestError, match="score_centering=1 requires weights"):
        await fb(trainer, [PlainDatum([3, 4, 5], {k: v for k, v in head_datum().loss_fn_inputs.items()
                                                  if k != "weights"})], config={"score_centering": 1.0})
    inactive = head_datum()
    inactive.loss_fn_inputs["weights"] = [0.0, 0.0, 0.0]
    with pytest.raises(FakeBadRequestError, match="no token in the batch has a non-zero weight"):
        await fb(trainer, [inactive], config={"score_centering": 1.0})


async def test_the_log_ratio_is_clamped_and_masking_drops_tokens_outside_the_band():
    trainer = await new_trainer()
    far = datum(logprobs=[0.0, -1000.0, -1000.0])
    out = await fb(trainer, [far])
    assert out.metrics["ratio_moment1:sum"] == pytest.approx(2 * math.exp(fake.LOG_RATIO_CLAMP))
    masked = await new_trainer()
    await fb(masked, [far], config={"mask_low": 0.5, "mask_high": 2.0})
    assert masked._grad == {}  # every token's ratio is outside the band: no gradient at all
    truncated = await fb(await new_trainer(), [far], config={"truncate_at": 1.0})
    assert truncated.metrics["loss:sum"] == pytest.approx(-2.0)


async def test_no_server_side_mis_or_sc_metrics():
    out = await fb(await new_trainer(), [head_datum()], config={"score_centering": 1.0, "mask_low": 0.5})
    assert sorted(out.metrics) == ["loss:sum", "num_tokens:sum", "ratio_moment1:sum"]


async def test_forward_only_accumulates_nothing():
    trainer = await new_trainer()
    out = await trainer.forward_async([to_sdk_datum(datum())], "cross_entropy")
    assert len(out.loss_fn_outputs[0]["logprobs"].tolist()) == 3 and trainer._grad == {} and trainer.fb_calls == []
    with pytest.raises(ValueError, match="at least one datum"):
        await trainer.forward_backward_async([])


# ===== Optimizer, saves, sessions =====


async def test_optim_step_takes_the_six_adam_fields_and_nothing_else():
    trainer = await new_trainer()
    await fb(trainer, [datum()])
    with pytest.raises(FakeBadRequestError, match="AdamParams does not take momentum"):
        await trainer.optim_step_async(SimpleNamespace(learning_rate=1e-4, momentum=0.9))
    with pytest.raises(FakeBadRequestError, match="non-finite float in optim_params"):
        await trainer.optim_step_async(SimpleNamespace(learning_rate=float("nan")))
    with pytest.raises(ValueError, match="not both"):
        await trainer.optim_step_async(mr.AdamParams(), adam_params=mr.AdamParams())
    assert trainer.optim_steps == 0
    res = await trainer.optim_step_async(mr.AdamParams(learning_rate=1e-4, beta2=0.95))
    assert trainer.optim_steps == 1 and set(trainer.optim_params[0]) == fake.ADAM_FIELDS
    assert res["metrics"]["step"] == 1.0 and res["metrics"]["grad_norm"] > 0.0 and res["grad_peak"] > 0.0


async def test_optim_step_reports_pre_clip_l2_grad_norm_and_clips_gradients():
    trainer = await new_trainer()
    # Set deterministic gradient vector (3.0, 4.0) -> pre-clip L2 norm = 5.0, pre-clip peak = 4.0
    trainer._grad = {(1,): {2: 3.0, 3: -4.0}}
    res_clipped = await trainer.optim_step_async(mr.AdamParams(learning_rate=1e-4, grad_clip_norm=1.0))
    expected_scale = 1.0 / (5.0 + 1e-6)
    assert res_clipped["metrics"]["grad_norm"] == pytest.approx(5.0)
    assert res_clipped["metrics"]["step"] == 1.0
    assert res_clipped["grad_peak"] == pytest.approx(4.0 * expected_scale)

    # Without clipping (grad_clip_norm=0.0), peak is unscaled and pre-clip L2 norm is still reported:
    trainer._grad = {(1,): {2: 3.0, 3: -4.0}}
    res_unclipped = await trainer.optim_step_async(mr.AdamParams(learning_rate=1e-4, grad_clip_norm=0.0))
    assert res_unclipped["metrics"]["grad_norm"] == pytest.approx(5.0)
    assert res_unclipped["metrics"]["step"] == 2.0
    assert res_unclipped["grad_peak"] == pytest.approx(4.0)


async def test_a_step_moves_the_policy_towards_positive_advantage_and_zero_learning_rate_does_not():
    trainer = await new_trainer()
    before = (await trainer.forward_async([to_sdk_datum(datum())])).loss_fn_outputs[0]["logprobs"].tolist()
    await fb(trainer, [datum()])
    await trainer.optim_step_async(mr.AdamParams(learning_rate=0.0))
    frozen = (await trainer.forward_async([to_sdk_datum(datum())])).loss_fn_outputs[0]["logprobs"].tolist()
    assert frozen == before
    await fb(trainer, [datum()])
    await trainer.optim_step_async(mr.AdamParams(learning_rate=1e-4))
    after = (await trainer.forward_async([to_sdk_datum(datum())])).loss_fn_outputs[0]["logprobs"].tolist()
    assert after[1] > before[1] and after[2] > before[2]


@pytest.mark.parametrize("rank", [4, 64, 128])
async def test_only_three_lora_ranks_exist(rank):
    with pytest.raises(FakeBadRequestError, match=f"rank {rank} is not supported"):
        await FakeServiceClient().create_lora_trainer_async(MODEL, rank=rank)


async def test_an_all_zero_adapter_cannot_be_exported_or_saved():
    trainer = await new_trainer()
    await fb(trainer, [datum(advantages=[0.0, 0.0, 0.0])])
    await trainer.optim_step_async(mr.AdamParams(learning_rate=1e-4))
    for save in (trainer.save_weights_and_get_sampler_async(), trainer.save_state_async("s"),
                 trainer.save_weights_only_async("w")):
        with pytest.raises(FakeRequestFailedError, match="all-zero adapter") as error:
            await save
        assert error.value.category == "server"


async def test_save_names_are_url_safe_unique_and_never_ephemeral():
    trainer = await stepped_trainer()
    path = await trainer.save_state_async("run-1.step_2")
    assert path == f"mint://fake/{trainer.model_id}/checkpoints/run-1.step_2"
    with pytest.raises(FakeBadRequestError, match="URL-safe"):
        await trainer.save_state_async("run 1/step")
    with pytest.raises(FakeBadRequestError, match="already exists"):
        await trainer.save_state_async("run-1.step_2")
    assert await trainer.save_state_async("run-1.step_2", overwrite=True) == path
    with pytest.raises(FakeBadRequestError, match="reserved for sampler exports"):
        await trainer.save_weights_only_async("ephemeral-3")


async def test_resume_and_saved_weight_sampling_need_the_base_model_and_a_real_path():
    service = FakeServiceClient()
    trainer = await service.create_lora_trainer_async(MODEL, rank=8)
    await fb(trainer, [datum()])
    await trainer.optim_step_async(mr.AdamParams(learning_rate=1e-4))
    state, weights = await trainer.save_state_async("s"), await trainer.save_weights_only_async("w")
    with pytest.raises(TypeError):
        await service.create_lora_trainer_from_state_async(state)
    with pytest.raises(FakeBadRequestError, match="non-empty base_model"):
        await service.create_lora_trainer_from_state_async(state, base_model="")
    with pytest.raises(FakeRequestFailedError, match="not a saved training state"):
        await service.create_lora_trainer_from_state_async(weights, base_model=MODEL)  # weights are not a state
    assert isinstance(await service.create_sampler_async(weights), FakeSampler)
    with pytest.raises(FakeRequestFailedError, match="not a saved weights path"):
        await service.create_sampler_async("mint://fake/x/adapters/none", base_model=MODEL)
    with pytest.raises(ValueError, match="base_model or model_path"):
        await service.create_sampler_async()
    assert isinstance(await service.create_sampler_async(weights, base_model=MODEL), FakeSampler)


async def test_what_a_sampler_on_saved_weights_draws_does_not_depend_on_the_name_of_the_save():
    """A run names its saves after itself, and by default after the time it started: two runs that differ
    in nothing else must sample the same answers."""
    async def drawn(name: str) -> list[list[int]]:
        service = FakeServiceClient(seed=7)
        trainer = await service.create_lora_trainer_async(MODEL, rank=8)
        await fb(trainer, [datum()])
        await trainer.optim_step_async(mr.AdamParams(learning_rate=1e-4))
        sampler = await service.create_sampler_async(await trainer.save_weights_only_async(name), base_model=MODEL)
        reply = await sampler.sample_async(mr.ModelInput.from_ints([3, 4]), 6, mr.SamplingParams(max_tokens=8))
        return [sequence.tokens for sequence in reply.sequences]

    first = await drawn("arc-sync-20261215-221504-weights-step0002")
    assert first == await drawn("arc-sync-20261215-221505-weights-step0002") == await drawn("other")
    assert len({tuple(tokens) for tokens in first}) > 1  # six draws, not one answer six times


async def test_a_published_sampler_is_a_frozen_snapshot():
    trainer = await stepped_trainer()
    snapshot = await trainer.save_weights_and_get_sampler_async()
    prompt, params = mr.ModelInput.from_ints([3, 4]), mr.SamplingParams(max_tokens=1)
    before = (await snapshot.sample_async(prompt, 1, params, topk_sample_logprobs=3)).sequences[0].topk_logprobs
    for _ in range(3):
        await fb(trainer, [datum()])
        await trainer.optim_step_async(mr.AdamParams(learning_rate=1e-4))
    snapshot._calls.clear()
    after = (await snapshot.sample_async(prompt, 1, params, topk_sample_logprobs=3)).sequences[0].topk_logprobs
    assert after.logprobs == before.logprobs


async def test_each_published_sampler_starts_with_its_own_not_ready_budget():
    trainer = await stepped_trainer(not_ready_failures=1)
    prompt = mr.ModelInput.from_ints([1])
    for _ in range(2):
        sampler = await trainer.save_weights_and_get_sampler_async()
        with pytest.raises(FakeRequestFailedError, match=fake.NOT_READY_MESSAGE):
            await sampler.sample_async(prompt, 1, mr.SamplingParams(max_tokens=1))
        assert (await sampler.sample_async(prompt, 1, mr.SamplingParams(max_tokens=1))).sequences

    # Streaming /generate emits Relay's rewritten 503 shape, not the /asample future marker.
    stream_sampler = await trainer.save_weights_and_get_sampler_async()
    with pytest.raises(FakeServerError, match=fake.STREAM_NOT_READY_MESSAGE) as stream_err:
        async for _ in stream_sampler.sample_stream_async(prompt, 1, mr.SamplingParams(max_tokens=1)):
            pass
    assert (stream_err.value.status, stream_err.value.retryable, stream_err.value.path) == (503, True, "/generate")
    assert fake.NOT_READY_MESSAGE not in str(stream_err.value)
    events = [ev async for ev in stream_sampler.sample_stream_async(prompt, 1, mr.SamplingParams(max_tokens=1))]
    assert any(ev.type == "finish" for ev in events)


def test_error_shapes_match_what_the_client_classifies():
    failed = FakeRequestFailedError("boom", category="server")
    assert (failed.error, failed.category, failed.request_id) == ("boom", "server", None)
    refused = FakeBadRequestError("400: no")
    assert (refused.status, refused.retryable) == (400, False)
    server = FakeServerError(fake.STREAM_NOT_READY_MESSAGE, status=503, path="/generate")
    assert (server.status, server.retryable, server.path) == (503, True, "/generate")


async def test_reports_are_recorded_with_the_sdk_shapes_and_close_is_idempotent():
    service = FakeServiceClient()
    service.log("hello", level="warn", step=2)
    service.event("rollout.dropped", data={"group": "g"})
    service.metric({"loss": 1.0}, step=3, stage="training")
    service.artifact("mint://fake/m/checkpoints/s", type="checkpoint", name="s")
    service.summary({"best": 1.0}, final_step=3)
    assert [kind for kind, _ in service.reports] == ["log", "event", "metric", "artifact", "summary"]
    assert service.reports[2][1]["step"] == 3 and service.reports[4][1] == {"best": 1.0, "final_step": 3}
    with pytest.raises(TypeError):
        service.metric({"loss": 1.0})  # step is required, as in the SDK
    await service.aclose("success")
    await service.close_async("errored")
    assert service.closed == "success" and service.session_id is None


# ===== Unified Model Catalog =====


async def test_unified_model_catalog_accepts_suffixed_names_on_both_planes():
    service = FakeServiceClient(training_models=["org/Model:512K"])
    trainer = await service.create_lora_trainer_async("org/Model:512K", rank=8)
    await fb(trainer, [datum()])
    await trainer.optim_step_async(mr.AdamParams(learning_rate=1e-4))
    weights = await trainer.save_weights_only_async("w")
    # Base sampler, saved-weights sampler (with or without base_model), and save_weights_and_get_sampler accept :512K.
    for request in ({"base_model": "org/Model:512K"}, {"model_path": weights, "base_model": "org/Model:512K"},
                    {"model_path": weights}):
        sampler = await service.create_sampler_async(**request)
        assert isinstance(sampler, FakeSampler) and sampler.fleet_model_id
    published = await trainer.save_weights_and_get_sampler_async()
    assert isinstance(published, FakeSampler) and published.fleet_model_id and trainer.published == 1
    # Stripped or unlisted names are refused with 404 on the sampling plane too.
    for bad in ("org/Model", "org/Model:256K"):
        with pytest.raises(FakeNotFoundError, match="not in the model catalog") as refused:
            await service.create_sampler_async(base_model=bad)
        assert (refused.value.status, refused.value.retryable) == (404, False)


async def test_a_training_catalog_refuses_every_other_name():
    service = FakeServiceClient(training_models=["org/Model:256K", "org/Model:512K"])
    for name in ("org/Model", "other/Model", "org/Model:1M"):
        with pytest.raises(FakeNotFoundError, match="not in the model catalog") as refused:
            await service.create_lora_trainer_async(name, rank=8)
        assert (refused.value.status, refused.value.retryable) == (404, False)
        with pytest.raises(FakeNotFoundError, match="not in the model catalog") as refused_sampler:
            await service.create_sampler_async(base_model=name)
        assert (refused_sampler.value.status, refused_sampler.value.retryable) == (404, False)
    trainer = await service.create_lora_trainer_async("org/Model:512K", rank=8)
    await fb(trainer, [datum()])
    await trainer.optim_step_async(mr.AdamParams(learning_rate=1e-4))
    state = await trainer.save_state_async("s")
    with pytest.raises(FakeNotFoundError):
        await service.create_lora_trainer_from_state_async(state, base_model="org/Model")
    assert (await service.create_lora_trainer_from_state_async(state, base_model="org/Model:512K")).base_model
    assert (await FakeServiceClient().create_lora_trainer_async("any/name", rank=8)).base_model == "any/name"


# ===== Managed deployments & /v1/completions fake =====


def test_fake_artifacts_and_deployments_match_sdk_signatures():
    from mind_recursive import platform as mr_platform

    from mint_cookbook.runtime.fake import FakeArtifactsAPI, FakeDeploymentsAPI

    for fake_cls, sdk_cls, methods in (
        (FakeArtifactsAPI, mr_platform.Artifacts, ["list", "get", "delete"]),
        (FakeDeploymentsAPI, mr_platform.Deployments, ["create", "list", "get", "stop", "start", "delete", "wait"]),
    ):
        for name in methods:
            sdk_params = inspect.signature(getattr(sdk_cls, name)).parameters
            fake_params = inspect.signature(getattr(fake_cls, name)).parameters
            assert set(fake_params) <= set(sdk_params), (fake_cls.__name__, name, set(fake_params) - set(sdk_params))
            for param_name, param in fake_params.items():
                assert param.kind == sdk_params[param_name].kind, (fake_cls.__name__, name, param_name)
    stop_sdk = inspect.signature(mr_platform.Deployments.stop).parameters
    stop_fake = inspect.signature(FakeDeploymentsAPI.stop).parameters
    assert set(stop_fake) == set(stop_sdk)
    assert stop_fake["expected_run"].kind == inspect.Parameter.KEYWORD_ONLY


async def test_fake_deployments_enforce_two_stage_delete_and_sampler_constraints():
    from mint_cookbook.runtime.fake import FakeUserClient

    service = FakeServiceClient(seed=5)
    uc = FakeUserClient(service)
    trainer = await service.create_lora_trainer_async(MODEL, rank=8)

    # State checkpoint cannot be deployed as a sampler:
    state_path = await trainer.save_state_async("ckpt-0")
    state_art = next(a for a in uc.artifacts.list(kind="state") if a.uri == state_path)
    with pytest.raises(FakeBadRequestError, match="not a deployable sampler"):
        uc.deployments.create(artifact_id=state_art.artifact_id)

    # Step 0 sampler export registers a deployable sampler artifact:
    weights_path = await trainer.save_weights_only_async("v0")
    sampler_art = next(a for a in uc.artifacts.list(kind="sampler") if a.uri == weights_path)
    assert sampler_art.deployable and sampler_art.name == "v0"

    # create -> pending (public_model_id is None), idempotent per artifact_id:
    dep = uc.deployments.create(artifact_id=sampler_art.artifact_id, display_name="v0")
    assert dep.state == "pending" and dep.public_model_id is None
    assert uc.deployments.create(artifact_id=sampler_art.artifact_id).deployment_id == dep.deployment_id

    # Deleting while pending or ready is refused (mirrors biz_molfleet/biz.go:1625):
    with pytest.raises(FakeBadRequestError, match="请先停止部署"):
        uc.deployments.delete(dep.deployment_id)
    ready = uc.deployments.wait(dep.deployment_id, until="ready")
    assert ready.state == "ready" and ready.public_model_id and ready.public_model_id != dep.deployment_id
    with pytest.raises(FakeBadRequestError, match="请先停止部署"):
        uc.deployments.delete(dep.deployment_id)
    with pytest.raises(FakeBadRequestError, match="still referenced"):
        uc.artifacts.delete(sampler_art.artifact_id)

    # FakeDeploymentSampler works while ready, enforces TITO & rejects topk > 0:
    sampler = uc.make_deployment_sampler(
        deployment_id=dep.deployment_id, public_model_id=ready.public_model_id, artifact_id=sampler_art.artifact_id,
    )
    out = await sampler.sample_completions_async([1, 2, 3], {"max_tokens": 4, "stop_tokens": [2]}, stream=True)
    assert out.tokens and len(out.tokens) == len(out.logprobs)
    out2 = await sampler.sample_completions_async([1, 2, 3, 4], {"max_tokens": 2}, stream=False)
    assert out2.prompt_cache_hit_tokens == 3
    with pytest.raises(FakeBadRequestError, match="score_centering"):
        await sampler.sample_completions_async([1, 2], {"max_tokens": 2}, topk_sample_logprobs=5)

    # Two-stage stop -> wait(stopped) -> delete succeeds and revokes sampler:
    stopped = uc.deployments.stop(dep.deployment_id)
    assert stopped.state == "stopped"
    with pytest.raises(FakeNotFoundError, match="Model not found"):
        await sampler.sample_completions_async([1, 2], {"max_tokens": 2})
    uc.deployments.wait(dep.deployment_id, until="stopped")
    deleted = uc.deployments.delete(dep.deployment_id)
    assert deleted.state == "deleting" and uc.deployments.list().total == 0
    uc.artifacts.delete(sampler_art.artifact_id)
    await sampler.aclose()
    assert sampler.closed and sampler.close_calls == 1

    # failed / unknown states can be deleted directly without calling stop (P1-2);
    # failed / stopped deployments can also be restarted in-place via start() under the same id:
    weights2 = await trainer.save_weights_only_async("v1")
    art2 = next(a for a in uc.artifacts.list(kind="sampler") if a.uri == weights2)
    uc.wait_ready_faults.append("failed")
    d_restart = uc.deployments.create(artifact_id=art2.artifact_id, display_name="restart-failed")
    assert uc.deployments.get(d_restart.deployment_id).state == "failed"
    restarted = uc.deployments.start(d_restart.deployment_id)
    assert restarted.deployment_id == d_restart.deployment_id and restarted.state == "pending"
    assert uc.deployments.get(d_restart.deployment_id).state == "ready"
    assert uc.deployments.stop(d_restart.deployment_id).state == "stopped"
    assert uc.deployments.start(d_restart.deployment_id).state == "pending"
    assert uc.deployments.get(d_restart.deployment_id).state == "ready"
    assert uc.deployments.stop(d_restart.deployment_id).state == "stopped"
    assert uc.deployments.delete(d_restart.deployment_id).state == "deleting"

    for bad_state in ("failed", "unknown"):
        uc.wait_ready_faults.append(bad_state)
        d = uc.deployments.create(artifact_id=art2.artifact_id, display_name=bad_state)
        assert uc.deployments.get(d.deployment_id).state == bad_state
        assert uc.deployments.delete(d.deployment_id).state == "deleting"

    # After uc.close(), all artifacts/deployments calls raise FakeConfigurationError (P1-3):
    from mint_cookbook.runtime.fake import FakeConfigurationError

    uc.close()
    for call in (
        lambda: uc.artifacts.list(),
        lambda: uc.artifacts.get(art2.artifact_id),
        lambda: uc.artifacts.delete(art2.artifact_id),
        lambda: uc.deployments.list(),
        lambda: uc.deployments.create(artifact_id=art2.artifact_id),
        lambda: uc.deployments.start("fake-dep-0001"),
    ):
        with pytest.raises(FakeConfigurationError, match="closed"):
            call()


async def test_fake_deployments_stop_does_not_advance_pending_on_auto_ready():
    from mint_cookbook.runtime.fake import FakeUserClient

    service = FakeServiceClient(seed=6)
    uc = FakeUserClient(service, auto_ready_on_get=True)
    trainer = await service.create_lora_trainer_async(MODEL, rank=8)
    weights_path = await trainer.save_weights_only_async("v-pending")
    art = next(a for a in uc.artifacts.list(kind="sampler") if a.uri == weights_path)

    dep = uc.deployments.create(artifact_id=art.artifact_id, display_name="v-pending")
    assert dep.state == "pending" and dep.public_model_id is None
    uc.wait_ready_faults.append("failed")

    stopped = uc.deployments.stop(dep.deployment_id)
    assert stopped.state == "stopped"
    assert stopped.public_model_id is None
    assert uc.wait_ready_faults == ["failed"]


async def test_fake_deployments_run_counter_initializes_and_increments_on_start():
    from mint_cookbook.runtime.fake import FakeUserClient

    service = FakeServiceClient(seed=7)
    uc = FakeUserClient(service)
    trainer = await service.create_lora_trainer_async(MODEL, rank=8)
    weights_path = await trainer.save_weights_only_async("v-run")
    art = next(a for a in uc.artifacts.list(kind="sampler") if a.uri == weights_path)

    dep = uc.deployments.create(artifact_id=art.artifact_id, display_name="v-run")
    assert dep.raw["run"] == 1
    uc.deployments.stop(dep.deployment_id)
    restarted = uc.deployments.start(dep.deployment_id)
    assert restarted.raw["run"] == 2
    assert dep.raw["run"] == 1
    assert uc.deployments.get(dep.deployment_id).raw["run"] == 2


async def test_fake_deployments_stop_expected_run_conflict_and_match():
    from mint_cookbook.runtime.fake import FakeUserClient

    service = FakeServiceClient(seed=8)
    uc = FakeUserClient(service)
    trainer = await service.create_lora_trainer_async(MODEL, rank=8)
    weights_path = await trainer.save_weights_only_async("v-exp-run")
    art = next(a for a in uc.artifacts.list(kind="sampler") if a.uri == weights_path)

    dep = uc.deployments.create(artifact_id=art.artifact_id, display_name="v-exp-run")
    # expected_run=0 preserves legacy stop behavior without conflict.
    assert uc.deployments.stop(dep.deployment_id, expected_run=0).state == "stopped"
    restarted = uc.deployments.start(dep.deployment_id)
    assert restarted.raw["run"] == 2
    ready = uc.deployments.wait(dep.deployment_id, until="ready")
    assert ready.state == "ready"

    with pytest.raises(FakeBadRequestError, match="409") as conflict:
        uc.deployments.stop(dep.deployment_id, expected_run=1)
    assert conflict.value.status == 409
    assert uc.deployments.get(dep.deployment_id).state == "ready"

    stopped = uc.deployments.stop(dep.deployment_id, expected_run=2)
    assert stopped.state == "stopped"
