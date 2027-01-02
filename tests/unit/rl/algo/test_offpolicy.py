"""rl.algo.offpolicy: ratio-loss datums per TITO segment, top-k sanitising, raw-sampling checks."""

from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

from mint_cookbook.rl import algo, rollout, types
from mint_cookbook.rl.algo import (
    OffPolicyConfig,
    RatioStats,
    RLDatum,
    build_loss_fn_config,
    build_rl_datums,
    check_raw_sampling,
    sanitize_topk_head,
)
from mint_cookbook.rl.types import ModelCall, Outcome, TopKHead, Trajectory, Turn
from mint_cookbook.runtime._packed import PackedRows
from mint_cookbook.runtime.client import PlainDatum, create_trainer, forward_backward_async
from mint_cookbook.runtime.fake import FakeServiceClient

RAW = {"temperature": 1.0, "top_p": 1.0}
SC = OffPolicyConfig(score_centering=True, topk_sample_logprobs=2)


def single(**kwargs) -> Trajectory:
    kwargs.setdefault("sampling_params", RAW)
    return Trajectory.single_turn("t", "r", prompt_ids=[1, 2, 3], response_ids=[7, 8], logprobs=[-0.5, -0.25],
                                  outcome=Outcome.verdict(1.0), **kwargs)


def two_segments() -> Trajectory:
    calls = [ModelCall([1, 2], [7, 8], [-0.1, -0.2]), ModelCall([1, 2, 7, 8, 4], [9], [-0.3]),
             ModelCall([1, 6], [5, 5, 5], [-0.4, -0.5, -0.6])]
    return Trajectory.from_calls(calls, rollout_id="r", task_id="t", outcome=Outcome.verdict(1.0),
                                 sampling_params=RAW)


# ===== OffPolicyConfig =====


def test_default_config_is_plain_importance_sampling():
    config = OffPolicyConfig()
    assert config.loss_fn == "importance_sampling" and build_loss_fn_config(config) == {}
    assert config.enforce_raw_sampling_for_ratio and config.pad_logprob == -99999.0


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"loss_fn": "cross_entropy"}, "loss_fn must be one of"),
    ({"loss_fn": "ppo", "mask_low": 0.5}, "apply to importance_sampling only"),
    ({"loss_fn": "cispo", "score_centering": True, "topk_sample_logprobs": 4}, "apply to importance_sampling only"),
    ({"mask_low": 1.0}, r"mask_low must be in \[0, 1\)"),
    ({"mask_low": -0.1}, r"mask_low must be in \[0, 1\)"),
    ({"mask_high": 1.0}, "mask_high must be finite and above 1"),
    ({"mask_high": float("inf")}, "mask_high must be finite and above 1"),
    ({"mask_high": float("nan")}, "mask_high must be finite and above 1"),
    ({"truncate_at": 0.9}, "truncate_at must be finite and above 1"),
    ({"truncate_at": float("inf")}, "truncate_at must be finite and above 1"),
    ({"mask_low": float("nan")}, r"mask_low must be in \[0, 1\)"),
    ({"loss_fn": "ppo", "clip_low_threshold": 1.1}, "clip thresholds"),
    ({"loss_fn": "ppo", "clip_high_threshold": 0.9}, "clip thresholds"),
    ({"loss_fn": "ppo", "clip_high_threshold": float("inf")}, "clip thresholds"),
    ({"loss_fn": "cispo", "clip_low_threshold": float("nan")}, "clip thresholds"),
    ({"topk_sample_logprobs": 0}, "topk_sample_logprobs must be positive"),
    ({"score_centering": True}, "score_centering needs topk_sample_logprobs"),
    ({"pad_logprob": float("-inf")}, "pad_logprob must be finite"),
])
def test_config_values_mint_would_refuse_are_refused_locally(kwargs, message):
    with pytest.raises(ValueError, match=message):
        OffPolicyConfig(**kwargs)


def test_loss_fn_config_holds_only_the_keys_the_loss_consumes_as_numbers():
    mis = OffPolicyConfig(mask_low=0.5, mask_high=2.0, truncate_at=3, score_centering=True, topk_sample_logprobs=8)
    assert build_loss_fn_config(mis) == {"mask_low": 0.5, "mask_high": 2.0, "truncate_at": 3.0,
                                         "score_centering": 1.0}
    assert all(type(value) is float for value in build_loss_fn_config(mis).values())
    ppo = OffPolicyConfig(loss_fn="ppo", clip_low_threshold=0.7, clip_high_threshold=1.3)
    assert build_loss_fn_config(ppo) == {"clip_low_threshold": 0.7, "clip_high_threshold": 1.3}


# ===== Raw sampling =====


@pytest.mark.parametrize("sampling_params", [{}, RAW, {"temperature": 1, "top_p": 1.0, "top_k": None},
                                             {"top_k": 0}, {"top_k": -1}, {"max_tokens": 8, "seed": 3}])
def test_raw_sampling_passes(sampling_params):
    check_raw_sampling(OffPolicyConfig(), sampling_params)


@pytest.mark.parametrize("sampling_params", [{"temperature": 0.7}, {"top_p": 0.95}, {"top_k": 50},
                                             {"temperature": 1.0, "top_p": 1.0, "top_k": 1}])
def test_filtered_or_tempered_sampling_is_refused_for_ratio_losses(sampling_params):
    with pytest.raises(ValueError, match="needs raw sampling"):
        check_raw_sampling(OffPolicyConfig(), sampling_params)
    check_raw_sampling(OffPolicyConfig(enforce_raw_sampling_for_ratio=False), sampling_params)


def test_unknown_sampling_parameters_are_refused_not_assumed_raw():
    with pytest.raises(ValueError, match="does not record its sampling_params"):
        check_raw_sampling(OffPolicyConfig(), None)
    with pytest.raises(ValueError, match="does not record its sampling_params"):
        build_rl_datums(single(sampling_params=None), 1.0, OffPolicyConfig())
    opted_out = OffPolicyConfig(enforce_raw_sampling_for_ratio=False)
    assert len(build_rl_datums(single(sampling_params=None), 1.0, opted_out)) == 1


# ===== build_rl_datums =====


def test_a_single_turn_episode_is_one_next_token_datum():
    (datum,) = build_rl_datums(single(), 0.5, OffPolicyConfig())
    assert isinstance(datum, RLDatum) and isinstance(datum, PlainDatum)
    assert (datum.rollout_id, datum.segment_idx) == ("r", 0)
    assert datum.model_input == [1, 2, 3, 7] and datum.loss_fn_inputs["target_tokens"] == [2, 3, 7, 8]
    assert datum.loss_fn_inputs["weights"] == [0.0, 0.0, 1.0, 1.0]
    assert datum.loss_fn_inputs["advantages"] == [0.0, 0.0, 0.5, 0.5]
    assert datum.loss_fn_inputs["logprobs"] == [0.0, 0.0, -0.5, -0.25]
    assert set(datum.loss_fn_inputs) == {"target_tokens", "weights", "advantages", "logprobs"}


def test_each_segment_is_its_own_datum_sharing_the_episode_advantage():
    first, second = build_rl_datums(two_segments(), -2.0, OffPolicyConfig(), token_weight=0.5)
    assert [(d.rollout_id, d.segment_idx) for d in (first, second)] == [("r", 0), ("r", 1)]
    assert first.model_input == [1, 2, 7, 8, 4] and first.loss_fn_inputs["target_tokens"] == [2, 7, 8, 4, 9]
    assert first.loss_fn_inputs["weights"] == [0.0, 0.5, 0.5, 0.0, 0.5]  # the observation token 4 is not trained
    assert first.loss_fn_inputs["advantages"] == [0.0, -2.0, -2.0, 0.0, -2.0]
    assert second.model_input == [1, 6, 5, 5] and second.loss_fn_inputs["weights"] == [0.0, 0.5, 0.5, 0.5]
    assert second.loss_fn_inputs["logprobs"] == [0.0, -0.4, -0.5, -0.6]


def test_a_stale_turn_trains_with_weight_zero_and_an_all_stale_segment_sends_nothing():
    trajectory = two_segments()
    trajectory.turns[0].stale_masked = True
    first, second = build_rl_datums(trajectory, 1.0, OffPolicyConfig())
    assert first.loss_fn_inputs["weights"] == [0.0, 0.0, 0.0, 0.0, 1.0]
    assert first.loss_fn_inputs["advantages"] == [0.0, 0.0, 0.0, 0.0, 1.0]
    assert first.loss_fn_inputs["logprobs"] == [0.0, -0.1, -0.2, 0.0, -0.3]  # tokens stay, behaviour logprobs too
    trajectory.turns[1].stale_masked = True
    (only,) = build_rl_datums(trajectory, 1.0, OffPolicyConfig())
    assert only.segment_idx == 1  # segment 0 has no supervised token left: no all-zero datum is built
    trajectory.turns[2].stale_masked = True
    assert build_rl_datums(trajectory, 1.0, OffPolicyConfig()) == []


def test_an_episode_without_turns_yields_no_datum():
    assert build_rl_datums(Trajectory("t", "r", [], Outcome.verdict(1.0), sampling_params=RAW), 1.0,
                           OffPolicyConfig()) == []


@pytest.mark.parametrize(("mutate", "message"), [
    (lambda t: t.turns[0].logprobs.__setitem__(0, float("-inf")), "non-finite behaviour logprob"),
    (lambda t: t.turns[0].prompt_ids.clear(), "must start with at least one prompt token"),
])
def test_segments_the_wire_would_refuse_are_refused_locally(mutate, message):
    trajectory = single()
    mutate(trajectory)
    with pytest.raises(ValueError, match=message):
        build_rl_datums(trajectory, 1.0, OffPolicyConfig())


@pytest.mark.parametrize("kwargs", [{"advantage": float("nan")}, {"advantage": 1.0, "token_weight": float("inf")}])
def test_advantage_and_token_weight_must_be_finite(kwargs):
    advantage = kwargs.pop("advantage")
    with pytest.raises(ValueError, match="must be finite"):
        build_rl_datums(single(), advantage, OffPolicyConfig(), **kwargs)


# ===== Score centering heads =====


def test_score_centering_adds_one_head_row_per_target_with_pads_at_prompt_positions():
    head = TopKHead([[7, 0], [8, 9]], [[-0.5, -99999.0], [-0.25, -2.0]])  # the first row carries an SDK pad
    (datum,) = build_rl_datums(single(topk_head=head), 1.0, SC, vocab_size=64)
    ids, lps = datum.loss_fn_inputs["sampler_topk_token_ids"], datum.loss_fn_inputs["sampler_topk_logprobs"]
    assert isinstance(ids, PackedRows) and isinstance(lps, PackedRows) and (len(ids), ids.width) == (4, 2)
    assert list(ids) == [[0, 1], [0, 1], [7, 0], [8, 9]]
    assert list(lps) == [[-99999.0, -99999.0], [-99999.0, -99999.0], [-0.5, -99999.0], [-0.25, -2.0]]
    assert all(len(set(row)) == len(row) for row in ids)


def test_multi_segment_heads_line_up_with_each_segments_own_positions():
    trajectory = two_segments()
    heads = [TopKHead([[7, 1], [8, 1]], [[-0.1, -3.0], [-0.2, -3.0]]), TopKHead([[9, 1]], [[-0.3, -3.0]]),
             TopKHead([[5, 1]] * 3, [[-0.4, -3.0]] * 3)]
    for turn, head in zip(trajectory.turns, heads, strict=True):
        turn.topk_head = head
    first, second = build_rl_datums(trajectory, 1.0, SC, vocab_size=64)
    assert list(first.loss_fn_inputs["sampler_topk_token_ids"]) == [[0, 1], [7, 1], [8, 1], [0, 1], [9, 1]]
    assert list(second.loss_fn_inputs["sampler_topk_token_ids"]) == [[0, 1], [5, 1], [5, 1], [5, 1]]
    assert second.loss_fn_inputs["sampler_topk_logprobs"][1] == [-0.4, -3.0]


def test_a_stale_turn_needs_no_head():
    trajectory = two_segments()
    trajectory.turns[0].stale_masked = True
    trajectory.turns[1].topk_head = TopKHead([[9, 1]], [[-0.3, -3.0]])
    trajectory.turns[2].topk_head = TopKHead([[5, 1]] * 3, [[-0.4, -3.0]] * 3)
    first, _ = build_rl_datums(trajectory, 1.0, SC, vocab_size=64)
    assert list(first.loss_fn_inputs["sampler_topk_token_ids"]) == [[0, 1], [0, 1], [0, 1], [0, 1], [9, 1]]


@pytest.mark.parametrize(("head", "vocab_size", "message"), [
    (None, 64, "score_centering needs a top-k head"),
    (TopKHead([[7, 1]], [[-0.5, -3.0]]), 64, "top-k head rows do not match response tokens"),
    (TopKHead([[7, 1], [8, 1]], [[-0.5, -3.0], [-0.2, -3.0]]), None, "score_centering needs vocab_size"),
    (TopKHead([[7, 1], [8, 1]], [[-0.5, -3.0], [-0.2, -3.0]]), 1, "exceeds vocab_size"),
])
def test_score_centering_refuses_a_missing_or_misaligned_head(head, vocab_size, message):
    with pytest.raises(ValueError, match=message):
        build_rl_datums(single(topk_head=head), 1.0, SC, vocab_size=vocab_size)


async def test_score_centred_datums_from_a_real_sample_are_accepted_by_the_backend():
    """End to end against the fake's wire checks: sampled head (with pads) -> sanitised datum -> trainer."""
    from mint_cookbook.runtime.client import create_sampler, sample_tokens_async

    service = FakeServiceClient(vocab_size=6)  # narrower than k=8: the sampler pads every row
    config = OffPolicyConfig(score_centering=True, topk_sample_logprobs=6, mask_low=0.1, mask_high=10.0)
    sampler = await create_sampler(service, base_model="fake-model")
    sampled = await sample_tokens_async(sampler, [1, 3], {"max_tokens": 4, **RAW}, topk_sample_logprobs=6)
    trajectory = Trajectory.single_turn(
        "t", "r", prompt_ids=[1, 3], response_ids=sampled.tokens, logprobs=sampled.logprobs,
        outcome=Outcome.verdict(1.0), topk_head=TopKHead(sampled.topk_token_ids, sampled.topk_logprobs),
        sampling_params=RAW)
    datums = build_rl_datums(trajectory, 1.0, config, vocab_size=service.vocab_size)
    trainer = await create_trainer(service, "fake-model", rank=8)
    out = await forward_backward_async(trainer, datums, config.loss_fn, build_loss_fn_config(config))
    assert out.metrics["num_tokens:sum"] == len(sampled.tokens)


# ===== sanitize_topk_head =====


def test_pads_become_distinct_unused_ids_with_a_finite_logprob():
    ids, lps = sanitize_topk_head([[5, 0, 0], [0, 1, 2]], [[-0.1, -99999.0, -99999.0], [-1.0, -1.5, -2.0]], 100)
    assert list(ids) == [[5, 0, 1], [0, 1, 2]]
    assert list(lps) == [[-0.1, -99999.0, -99999.0], [-1.0, -1.5, -2.0]]


@pytest.mark.parametrize(("id_row", "lp_row", "expected_ids", "expected_lps"), [
    ([4, 4, 9], [-0.1, -0.2, -3.0], [4, 9, 0], [-0.1, -3.0, -50.0]),  # a repeated id keeps its first slot
    ([4, -1, 9], [-0.1, -0.2, -3.0], [4, 9, 0], [-0.1, -3.0, -50.0]),  # a negative id is a pad
    ([4, 7, 9], [-0.1, float("-inf"), float("nan")], [4, 0, 1], [-0.1, -50.0, -50.0]),  # non-finite is a pad
    ([0, 1, 2], [-0.1, -60.0, -3.0], [0, 2, 1], [-0.1, -3.0, -50.0]),  # at or below the pad value is a pad
    ([4], [-0.1], [4, 0, 1], [-0.1, -50.0, -50.0]),  # a short row is filled
    ([], [], [0, 1, 2], [-50.0, -50.0, -50.0]),
    ([4, 7, 9], [3e-6, -1.0, -2.0], [4, 7, 9], [0.0, -1.0, -2.0]),  # float rounding above 0 is clamped
])
def test_sanitize_rows(id_row, lp_row, expected_ids, expected_lps):
    ids, lps = sanitize_topk_head([id_row], [lp_row], 100, pad_logprob=-50.0, k=3)
    assert list(ids) == [expected_ids] and list(lps) == [expected_lps]
    assert len(set(ids[0])) == 3 and all(math.isfinite(v) for v in lps[0])


def test_a_live_candidate_above_vocab_size_is_kept():
    ids, _ = sanitize_topk_head([[500, 0]], [[-0.1, -99999.0]], vocab_size=10)
    assert list(ids) == [[500, 0]]


@pytest.mark.parametrize(("args", "kwargs", "message"), [
    (([[4, 7]], [[0.5, -1.0]], 100), {}, "is positive: not a log-probability"),
    (([[4, 7]], [[-0.1]], 100), {}, "malformed top-k row"),
    (([[4, 7]], [[-0.1, -1.0], [-0.1, -1.0]], 100), {}, "malformed top-k head"),
    (([[4, 7, 9]], [[-0.1, -1.0, -2.0]], 100), {"k": 2}, "malformed top-k row"),
    (([[4, 7, 9]], [[-0.1, -1.0, -2.0]], 2), {}, "exceeds vocab_size"),
    (([[4]], [[-0.1]], 100), {"pad_logprob": float("-inf")}, "pad_logprob must be finite"),
])
def test_sanitize_refuses_malformed_heads(args, kwargs, message):
    with pytest.raises(ValueError, match=message):
        sanitize_topk_head(*args, **kwargs)


def test_the_packed_path_matches_the_row_path():
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 50, size=(64, 5))
    lps = -rng.random((64, 5)) * 5
    ids[::7, 3:] = 0  # SDK pads: repeated id 0 with the sentinel logprob
    lps[::7, 3:] = -99999.0
    ids[5, 1] = ids[5, 0]  # a repeated live id
    lps[9, 2] = 2e-6  # rounding noise
    by_rows = sanitize_topk_head(ids.tolist(), lps.tolist(), 1000)
    packed = sanitize_topk_head(PackedRows.from_numpy(ids, "q"), PackedRows.from_numpy(lps, "d"), 1000)
    assert packed[0] == by_rows[0] and packed[1] == by_rows[1]
    widened = sanitize_topk_head(PackedRows.from_numpy(ids, "q"), PackedRows.from_numpy(lps, "d"), 1000, k=7)
    assert widened[0].width == 7 and widened[0] == sanitize_topk_head(ids.tolist(), lps.tolist(), 1000, k=7)[0]
    assert all(len(set(row)) == 7 for row in widened[0])
    with pytest.raises(ValueError, match="is positive"):
        sanitize_topk_head(PackedRows.from_numpy(np.array([[1, 2]]), "q"),
                           PackedRows.from_numpy(np.array([[0.3, -1.0]]), "d"), 10)
    empty = sanitize_topk_head(PackedRows("q", 0, 0), PackedRows("d", 0, 0), 10, k=4)
    assert (len(empty[0]), empty[0].width) == (0, 4)


# ===== RatioStats =====


def test_ratio_stats_of_on_policy_tokens():
    stats = RatioStats(mask_low=0.5, mask_high=2.0)
    assert [stats.observe(0.0) for _ in range(4)] == [(1.0, False)] * 4
    out = stats.aggregate()
    assert out["n_tokens"] == 4.0 and out["ess"] == pytest.approx(4.0) and out["ess_frac"] == pytest.approx(1.0)
    assert out["kl_sample_train"] == 0.0 and out["ratio_mean"] == 1.0 and out["mis_masked_frac"] == 0.0


def test_ratio_stats_mask_clamp_and_empty():
    stats = RatioStats(mask_low=0.5, mask_high=2.0)
    assert stats.observe(math.log(4.0)) == (pytest.approx(4.0), True)
    assert stats.observe(math.log(0.25)) == (pytest.approx(0.25), True)
    ratio, masked = stats.observe(0.1)
    assert not masked and ratio == pytest.approx(math.exp(0.1))
    out = stats.aggregate()
    assert out["mis_masked_frac"] == pytest.approx(2 / 3) and out["ratio_max"] == pytest.approx(4.0)
    assert out["abs_logprob_diff_max"] == pytest.approx(math.log(4.0))
    assert RatioStats().observe(1000.0)[0] == pytest.approx(math.exp(20.0))  # clamped like the service
    assert RatioStats().aggregate()["ess"] == 0.0 and RatioStats().aggregate()["n_tokens"] == 0.0


def test_resolve_loss_config_defaults_and_validation():
    from mint_cookbook.rl.algo import resolve_loss_config

    cfg, w = resolve_loss_config()
    assert w == "mis" and cfg.mask_low == 0.5 and cfg.mask_high == 5.0 and not cfg.score_centering
    cfg_sc, w_sc = resolve_loss_config(score_centering=True, sc_k=20)
    assert w_sc == "none" and cfg_sc.score_centering and cfg_sc.topk_sample_logprobs == 20
    cfg_sc_mis, w_sc_mis = resolve_loss_config(weighting="mis", mask_low=0.5, mask_high=2.0, score_centering=True)
    assert w_sc_mis == "mis" and cfg_sc_mis.mask_high == 2.0 and cfg_sc_mis.topk_sample_logprobs == 20
    cfg_tis, w_tis = resolve_loss_config(weighting="tis")
    assert w_tis == "tis" and cfg_tis.truncate_at == 2.0
    cfg_ppo, w_ppo = resolve_loss_config(loss_fn="ppo", clip_low=0.8, clip_high=1.2)
    assert w_ppo == "none" and cfg_ppo.loss_fn == "ppo"
    with pytest.raises(ValueError, match="importance_sampling only"):
        resolve_loss_config(loss_fn="cispo", score_centering=True)
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_loss_config(weighting="none", mask_low=0.5)


def test_check_pre_optim_gate_blocks_nan_zero_mis_and_kl_spike():
    from mint_cookbook.rl.algo import check_pre_optim_gate

    d = build_rl_datums(single(), 1.0, OffPolicyConfig())[0]
    ok = check_pre_optim_gate([d], [[0.0, 0.0, -0.5, -0.25]], mask_low=0.5, mask_high=2.0, max_kl=0.025)
    assert ok.ok and ok.unmasked_tokens == 2 and ok.kl == pytest.approx(0.0)

    nan_res = check_pre_optim_gate(
        [d], [[0.0, 0.0, float("nan"), -0.25]], mask_low=0.5, mask_high=2.0, max_kl=0.025,
    )
    assert not nan_res.ok and "non-finite" in (nan_res.reason or "") and nan_res.non_finite_count == 1

    zero_mis = check_pre_optim_gate(
        [d], [[0.0, 0.0, -5.0, -5.0]], mask_low=0.5, mask_high=2.0, max_kl=100.0,
    )
    assert not zero_mis.ok and "zero unmasked MIS tokens" in (zero_mis.reason or "")

    high_kl = check_pre_optim_gate(
        [d], [[0.0, 0.0, -0.65, -0.40]], mask_low=0.5, mask_high=2.0, max_kl=0.025, check_kl=True,
    )
    assert not high_kl.ok and "KL" in (high_kl.reason or "")
    # Off-policy mini-batch (check_kl=False) skips KL gate while still enforcing finite & unmasked tokens.
    off_ok = check_pre_optim_gate(
        [d], [[0.0, 0.0, -0.65, -0.40]], mask_low=0.5, mask_high=2.0, max_kl=0.025, check_kl=False,
    )
    assert off_ok.ok


# ===== Iron rule 3: no hidden channel =====


def test_no_rl_function_reads_trajectory_tags():
    """``tags`` is observation only. What training needs is a typed field (``stale_masked``, ``sampling_params``)."""
    for module in (algo.advantage, algo.minibatch, algo.offpolicy, rollout):
        source = inspect.getsource(module)
        assert ".tags" not in source and "tags[" not in source, module.__name__
        assert "getattr(trajectory" not in source and "getattr(turn" not in source, module.__name__
    assert "tags" in {f for f in Trajectory.__dataclass_fields__}  # it exists, for observation
    assert "tags" not in Turn.__dataclass_fields__ and not hasattr(types, "ToolCall")
