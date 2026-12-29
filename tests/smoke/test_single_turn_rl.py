"""Offline single-turn RL smoke: dry-run and one fake training step on a synthetic table."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path

import httpx
import pytest

EXPERIMENT = Path(__file__).resolve().parents[2] / "experiments" / "single-turn-rl"
sys.path.insert(0, str(EXPERIMENT))

import train as single_turn_train  # noqa: E402

from mint_cookbook.rl.types import Outcome, RolloutTask, Trajectory  # noqa: E402
from mint_cookbook.runtime.client import SampledTokens  # noqa: E402
from mint_cookbook.runtime.fake import FakeArtifact, FakeServiceClient, FakeUserClient  # noqa: E402


def write_fixture(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "prompt.txt").write_text(
        "Write one answer and end with FINAL: ITEM_A-1_B-1_C-1_D-1\n",
        encoding="utf-8",
    )
    (data_dir / "items.csv").write_text(
        "id,charge\n"
        "A-1,0\n"
        "B-1,0\n"
        "C-1,0\n"
        "D-1,-1\n",
        encoding="utf-8",
    )
    (data_dir / "table.csv").write_text(
        "p1,p2,p3,p4,score\n"
        "A-1,B-1,C-1,D-1,3.5\n",
        encoding="utf-8",
    )


def test_dry_run_and_one_offline_smoke_step(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_fixture(data_dir)
    assert single_turn_train.main(["--data-dir", str(data_dir), "--dry-run"]) == 0

    output_dir = tmp_path / "run"
    assert single_turn_train.main([
        "--data-dir", str(data_dir), "--smoke-test", "--output-dir", str(output_dir),
    ]) == 0
    config = json.loads((output_dir / "run.json").read_text(encoding="utf-8"))["config"]
    assert config["offline"] is True
    assert config["score_centering"] is False
    assert config["token_reduction"] == "batch_token_mean"
    assert config["truncated_policy"] == "drop"
    assert config["mini_batch"] == 4  # default 0 uses full group (1 optim_step per publish)
    metrics = (output_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(metrics) == 1
    row = json.loads(metrics[0])
    assert "task/strict_mean_score" in row
    assert "train_infer_mismatch/kl" in row
    assert "rollout_corr/kl" in row
    assert row["timing_s/step"] >= row["timing_s/rollout"]
    assert (output_dir / "events.jsonl").is_file()
    assert (output_dir / "rollouts.jsonl").is_file()


def test_offline_async_overlap_records_one_step_of_staleness(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_fixture(data_dir)
    output_dir = tmp_path / "run-async"
    args = single_turn_train.build_parser().parse_args([
        "--data-dir", str(data_dir), "--output-dir", str(output_dir),
        "--async", "--sampling-steps-ahead", "1", "--steps", "2",
        "--group-size", "4", "--mini-batch", "2", "--max-tokens", "32",
    ])
    args.offline = True
    args.overwrite = True
    asyncio.run(single_turn_train.train(args))
    assert not hasattr(args, "sample_semaphore")
    config = json.loads((output_dir / "run.json").read_text(encoding="utf-8"))["config"]
    assert config["async"] is True
    assert config["sampling_steps_ahead"] == 1
    rows = [json.loads(line) for line in (output_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["step"] for row in rows] == [1, 2]
    assert rows[0]["async/staleness_mean"] == 0.0
    assert rows[1]["async/staleness_mean"] == 1.0
    assert rows[1]["async/staleness_max"] == 1.0
    # 2 mini-batches per step: step 1 has optim lag [0, 1]; step 2 (staleness 1) has [2, 3].
    assert rows[0]["async/optim_lag_mean"] == pytest.approx(0.5)
    assert rows[0]["async/optim_lag_max"] == 1.0
    assert rows[1]["async/optim_lag_mean"] == pytest.approx(2.5)
    assert rows[1]["async/optim_lag_max"] == 3.0
    # Same-weight train_infer_mismatch/* only when staleness == 0; rollout_corr/* on every trained step.
    assert "train_infer_mismatch/kl" in rows[0]
    assert "train_infer_mismatch/kl" not in rows[1]
    assert "rollout_corr/kl" in rows[0]
    assert "rollout_corr/kl" in rows[1]
    assert "timing_s/buffer_wait" in rows[1]
    assert "timing_s/rollout_wall" in rows[1]


def test_offline_async_ahead_two_can_lag_two_versions(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_fixture(data_dir)
    output_dir = tmp_path / "run-async2"
    args = single_turn_train.build_parser().parse_args([
        "--data-dir", str(data_dir), "--output-dir", str(output_dir),
        "--async", "--sampling-steps-ahead", "2", "--max-concurrency", "4",
        "--steps", "4", "--group-size", "4", "--mini-batch", "2", "--max-tokens", "32",
    ])
    args.offline = True
    args.overwrite = True
    asyncio.run(single_turn_train.train(args))
    config = json.loads((output_dir / "run.json").read_text(encoding="utf-8"))["config"]
    assert config["sampling_steps_ahead"] == 2
    assert config["max_concurrency"] == 4
    rows = [json.loads(line) for line in (output_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["step"] for row in rows] == [1, 2, 3, 4]
    assert rows[0]["async/staleness_mean"] == 0.0
    assert rows[1]["async/staleness_mean"] == 1.0
    assert rows[2]["async/staleness_mean"] == 2.0
    assert rows[3]["async/staleness_mean"] == 2.0
    assert rows[3]["async/staleness_max"] == 2.0
    assert rows[2]["async/optim_lag_mean"] == pytest.approx(4.5)
    assert rows[2]["async/optim_lag_max"] == 5.0
    assert "train_infer_mismatch/kl" not in rows[2]
    assert "rollout_corr/kl" in rows[2]


def test_max_staleness_drops_and_resamples_expired_groups(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_fixture(data_dir)
    output_dir = tmp_path / "run-max-stale"
    args = single_turn_train.build_parser().parse_args([
        "--data-dir", str(data_dir), "--output-dir", str(output_dir),
        "--async", "--sampling-steps-ahead", "2", "--max-staleness", "1",
        "--steps", "4", "--group-size", "4", "--mini-batch", "2", "--max-tokens", "32",
    ])
    args.offline = True
    args.overwrite = True
    asyncio.run(single_turn_train.train(args))
    rows = [json.loads(line) for line in (output_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["step"] for row in rows] == [1, 2, 3, 4]
    assert all(row["async/staleness_max"] <= 1.0 for row in rows)
    assert rows[-1]["async/stale_group_drops"] >= 1.0


def test_truncated_rollouts_are_dropped_from_loss_and_gradients(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    write_fixture(data_dir)
    captured_datums: list = []
    real_fb = single_turn_train.forward_backward_async

    async def spy_fb(trainer, datums, loss_fn, loss_fn_config=None, **kwargs):
        captured_datums.extend(datums)
        return await real_fb(trainer, datums, loss_fn, loss_fn_config=loss_fn_config, **kwargs)

    call_idx = 0
    real_sample = single_turn_train.sample_tokens_async

    async def fake_sample(sampler, prompt, params, **kwargs):
        nonlocal call_idx
        idx = call_idx
        call_idx += 1
        sampled = await real_sample(sampler, prompt, params, **kwargs)
        # Half clean completions, half length-truncated completions.
        reason = "stop" if idx % 2 == 0 else "length"
        return SampledTokens(tokens=sampled.tokens, logprobs=sampled.logprobs, stop_reason=reason)

    class TwoChoiceRenderer(single_turn_train.OfflineRenderer):
        def parse_response(self, token_ids: list[int]) -> tuple[str, bool]:
            self.calls += 1
            return ("FINAL: A-1_B-1_C-1_D-1" if self.calls == 1 else ""), True

    monkeypatch.setattr(single_turn_train, "forward_backward_async", spy_fb)
    monkeypatch.setattr(single_turn_train, "sample_tokens_async", fake_sample)

    output_dir = tmp_path / "run-drop-trunc"
    args = single_turn_train.build_parser().parse_args([
        "--data-dir", str(data_dir), "--output-dir", str(output_dir),
        "--steps", "1", "--group-size", "4", "--mini-batch", "4", "--max-tokens", "4",
        "--overlong-buffer", "0", "--truncated-policy", "drop",
        "--token-reduction", "batch_token_mean", "--truncate-at", "2.0",
    ])
    args.offline = True
    args.overwrite = True
    asyncio.run(single_turn_train.train(args, renderer=TwoChoiceRenderer()))
    row = json.loads((output_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["rollout/truncated_dropped"] == 2.0
    assert row["rollout/graded_count"] == 2.0
    assert row["response_length/clip_ratio"] == pytest.approx(0.5)
    # Only the 2 non-truncated rollouts become training datums; batch_token_mean sums weights to 1.0.
    assert len(captured_datums) == 2
    total_weight = sum(sum(d.loss_fn_inputs["weights"]) for d in captured_datums)
    assert total_weight == pytest.approx(1.0)


def test_zero_variance_resample_uses_latest_published_policy(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_fixture(data_dir)
    task = single_turn_train.SingleTurnTask(data_dir)
    args = single_turn_train.build_parser().parse_args([
        "--data-dir", str(data_dir), "--group-size", "2", "--max-resample-rounds", "1",
        "--max-tokens", "16", "--overlong-buffer", "0",
    ])
    seen_versions: list[int] = []

    class FakeRunner:
        async def run(self, rollout_task, sampler, policy_version: int, rollout_idx: int) -> Trajectory:
            seen_versions.append(policy_version)
            # Round 0 (v0): both empty -> zero variance; Round 1 (v2): one valid, one empty -> non-zero.
            answer = "FINAL: A-1_B-1_C-1_D-1" if (policy_version == 2 and rollout_idx == 0) else ""
            return Trajectory.single_turn(
                rollout_task.task_id, f"{rollout_task.task_id}/{rollout_idx}",
                prompt_ids=[1, 2], response_ids=[3, 4], logprobs=[-0.5, -0.5],
                outcome=Outcome.verdict(1.0 if answer else 0.0, "ok"),
                stop_reason="stop", policy_version=policy_version,
                sampling_params={"temperature": 1.0, "top_p": 1.0}, tags={"answer": answer},
            )

    collected = asyncio.run(single_turn_train.collect_group(
        FakeRunner(), RolloutTask("single-turn", {"prompt": task.prompt_text}),
        object(), 0, task, args, step=1, get_policy=lambda: (object(), 2),
    ))
    assert seen_versions == [0, 0, 2, 2]
    assert collected.sample_version == 2
    assert collected.zero_variance is False


def test_expand_sample_stream_pool_preserves_client_options() -> None:
    class ModernTransport:
        def __init__(self) -> None:
            self._closed = False
            self._clients: dict[str, httpx.AsyncClient] = {}
            self._config = types.SimpleNamespace(
                timeout=30.0, connect_timeout=5.0, stream_read_timeout=180.0, trust_env=False, http2=False,
            )

        def _client_options(self, pool: str, *, asynchronous: bool = False) -> dict:
            assert pool == "sample-stream" and asynchronous is True
            return {
                "limits": httpx.Limits(max_connections=64, max_keepalive_connections=16),
                "http2": False,
                "trust_env": False,
                "timeout": httpx.Timeout(30.0, connect=5.0, read=180.0),
            }

        def _client(self, pool: str, base_url: str) -> httpx.AsyncClient:
            raise AssertionError(f"unexpected fallback for {pool}:{base_url}")

    transport = ModernTransport()
    service = types.SimpleNamespace(async_transport=lambda: transport)
    single_turn_train.expand_sample_stream_pool(service, 256)
    client = transport._client("sample-stream", "https://example.invalid")
    try:
        assert client.timeout.read == 180.0
        assert client.timeout.connect == 5.0
        assert client._transport._pool._max_connections == 256
    finally:
        asyncio.run(client.aclose())


def test_resolve_loss_config_fireworks_defaults(tmp_path: Path) -> None:
    parser = single_turn_train.build_parser()
    base = ["--data-dir", str(tmp_path)]

    cfg, weighting = single_turn_train.resolve_loss_config(parser.parse_args(base))
    assert cfg.loss_fn == "importance_sampling" and weighting == "mis"
    assert cfg.mask_low == 0.5 and cfg.mask_high == 5.0 and cfg.truncate_at is None

    # Fireworks: score centering defaults to weighting="none".
    cfg, weighting = single_turn_train.resolve_loss_config(parser.parse_args([*base, "--score-centering"]))
    assert cfg.score_centering is True and weighting == "none"
    assert cfg.mask_low is None and cfg.mask_high is None and cfg.truncate_at is None

    cfg, weighting = single_turn_train.resolve_loss_config(parser.parse_args([*base, "--weighting", "tis"]))
    assert weighting == "tis" and cfg.truncate_at == 2.0

    cfg, weighting = single_turn_train.resolve_loss_config(
        parser.parse_args([*base, "--loss-fn", "ppo", "--clip-low", "0.8", "--clip-high", "1.28"])
    )
    assert cfg.loss_fn == "ppo" and weighting == "none"
    assert cfg.clip_low_threshold == 0.8 and cfg.clip_high_threshold == 1.28

    cfg, _ = single_turn_train.resolve_loss_config(parser.parse_args([*base, "--loss-fn", "cispo"]))
    assert cfg.loss_fn == "cispo"

    with pytest.raises(ValueError, match="importance_sampling only"):
        single_turn_train.resolve_loss_config(parser.parse_args([*base, "--loss-fn", "ppo", "--score-centering"]))
    with pytest.raises(ValueError, match="cannot be combined"):
        single_turn_train.resolve_loss_config(
            parser.parse_args([*base, "--weighting", "none", "--mask-low", "0.5"])
        )


def test_lr_schedule_warmup_and_decay() -> None:
    assert single_turn_train.compute_learning_rate(
        1e-4, 1, 10, schedule="linear", warmup_steps=2, min_ratio=0.1,
    ) == pytest.approx(5e-5)
    assert single_turn_train.compute_learning_rate(
        1e-4, 2, 10, schedule="linear", warmup_steps=2, min_ratio=0.1,
    ) == pytest.approx(1e-4)
    assert single_turn_train.compute_learning_rate(
        1e-4, 10, 10, schedule="linear", warmup_steps=2, min_ratio=0.1,
    ) == pytest.approx(1e-5)
    assert single_turn_train.compute_learning_rate(
        1e-4, 6, 10, schedule="cosine", warmup_steps=2, min_ratio=0.0,
    ) == pytest.approx(5e-5)


def test_truncated_policy_mask_keeps_reward_and_zeros_loss(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    write_fixture(data_dir)
    captured_datums: list = []
    real_fb = single_turn_train.forward_backward_async
    real_sample = single_turn_train.sample_tokens_async
    call_idx = 0

    async def spy_fb(trainer, datums, loss_fn, loss_fn_config=None, **kwargs):
        captured_datums.extend(datums)
        return await real_fb(trainer, datums, loss_fn, loss_fn_config=loss_fn_config, **kwargs)

    async def fake_sample(sampler, prompt, params, **kwargs):
        nonlocal call_idx
        idx = call_idx
        call_idx += 1
        sampled = await real_sample(sampler, prompt, params, **kwargs)
        reason = "stop" if idx % 2 == 0 else "length"
        return SampledTokens(tokens=sampled.tokens, logprobs=sampled.logprobs, stop_reason=reason)

    class TwoChoiceRenderer(single_turn_train.OfflineRenderer):
        def parse_response(self, token_ids: list[int]) -> tuple[str, bool]:
            self.calls += 1
            return ("FINAL: A-1_B-1_C-1_D-1" if self.calls == 1 else ""), True

    monkeypatch.setattr(single_turn_train, "forward_backward_async", spy_fb)
    monkeypatch.setattr(single_turn_train, "sample_tokens_async", fake_sample)

    output_dir = tmp_path / "run-mask-trunc"
    args = single_turn_train.build_parser().parse_args([
        "--data-dir", str(data_dir), "--output-dir", str(output_dir),
        "--steps", "1", "--group-size", "4", "--mini-batch", "4", "--max-tokens", "4",
        "--overlong-buffer", "0", "--truncated-policy", "mask",
    ])
    args.offline = True
    args.overwrite = True
    asyncio.run(single_turn_train.train(args, renderer=TwoChoiceRenderer()))
    row = json.loads((output_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["rollout/graded_count"] == 4.0
    assert row["rollout/truncated_masked"] == 2.0
    assert row["rollout/truncated_dropped"] == 0.0
    # Masked truncated rollouts stay in reward baseline, but emit zero datums (0 loss / 0 grad).
    assert len(captured_datums) == 2


def test_circuit_breaker_trips_on_consecutive_and_window_failures() -> None:
    cb = single_turn_train.CircuitBreaker(max_consecutive=3, window_size=10, max_failure_rate=0.5, min_observations=6)
    cb.observe(True)
    cb.observe(True)
    cb.observe(False)  # resets consecutive count
    assert cb.consecutive_failures == 0
    cb.observe(True)
    cb.observe(True)
    with pytest.raises(single_turn_train.CircuitBreakerError, match="consecutive"):
        cb.observe(True)

    cb2 = single_turn_train.CircuitBreaker(max_consecutive=5, window_size=10, max_failure_rate=0.5, min_observations=6)
    for failed in (True, False, True, False, False):
        cb2.observe(failed)
    with pytest.raises(single_turn_train.CircuitBreakerError, match="failure rate"):
        cb2.observe(True)  # 3/6 = 50%


def test_completion_order_async_pool_avoids_head_of_line_blocking() -> None:
    async def run() -> list[int]:
        def admit(admit_id: int, _sampler, version: int):
            async def work():
                await asyncio.sleep(0.05 if admit_id == 1 else 0.0)
                return single_turn_train.CollectedGroup(
                    group=None, observed=[], scores=[], advantages=[], zero_variance=True,
                    sample_version=version, rollout_wall_s=0.0, admit_id=admit_id,
                )
            return asyncio.create_task(work())

        pool = single_turn_train.AsyncGroupPool(
            admit_fn=admit, get_policy=lambda: (object(), 0), ahead=1, total_steps=2, start_step=1,
        )
        pool.start()
        try:
            first = await pool.next_group(0)
            second = await pool.next_group(0)
            return [first.admit_id, second.admit_id]
        finally:
            await pool.aclose()

    assert asyncio.run(run()) == [2, 1]


def test_random_buffer_overlapped_eval_ppo_and_token_audit(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_fixture(data_dir)
    output_dir = tmp_path / "run-full-fw"
    args = single_turn_train.build_parser().parse_args([
        "--data-dir", str(data_dir), "--output-dir", str(output_dir),
        "--loss-fn", "ppo", "--clip-high", "1.28",
        "--lr-schedule", "cosine", "--lr-warmup-steps", "1", "--lr-min-ratio", "0.1",
        "--async", "--sampling-steps-ahead", "1", "--random-rollout-buffer",
        "--eval-every", "1", "--eval-samples", "2", "--eval-concurrency", "2",
        "--token-audit-limit", "2",
        "--steps", "2", "--group-size", "4", "--mini-batch", "0", "--max-tokens", "32",
    ])
    args.offline = True
    args.overwrite = True
    asyncio.run(single_turn_train.train(args))

    metrics = [json.loads(line) for line in (output_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(metrics) == 2
    assert metrics[0]["train/mini_batches"] == 1.0  # 1 optim_step per publish
    assert metrics[1]["async/staleness_max"] <= 1.0
    assert (output_dir / "events.jsonl").is_file()
    assert (output_dir / "rollouts.jsonl").is_file()
    assert (output_dir / "token_audit.jsonl").is_file()
    eval_rows = [json.loads(line) for line in (output_dir / "eval.jsonl").read_text(encoding="utf-8").splitlines()]
    # Initial step 0 + step 1 + final step 2 (deduplicated).
    assert sorted(row["step"] for row in eval_rows) == [0, 1, 2]
    assert all(row["eval/failed"] == 0.0 for row in eval_rows)
    ckpts = [json.loads(line) for line in (output_dir / "checkpoints.jsonl").read_text(encoding="utf-8").splitlines()]
    assert ckpts[-1]["version"] == 2 and ckpts[-1]["updates"] == 2


def test_overlapped_evaluator_is_fail_open(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    write_fixture(data_dir)
    output_dir = tmp_path / "run-eval-fail"

    async def boom(*_args, **_kwargs):
        raise RuntimeError("eval boom")

    monkeypatch.setattr(single_turn_train, "evaluate_tasks", boom)
    args = single_turn_train.build_parser().parse_args([
        "--data-dir", str(data_dir), "--output-dir", str(output_dir),
        "--eval-every", "1", "--eval-samples", "2",
        "--steps", "1", "--group-size", "4", "--max-tokens", "32",
    ])
    args.offline = True
    args.overwrite = True
    asyncio.run(single_turn_train.train(args))
    eval_rows = [json.loads(line) for line in (output_dir / "eval.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(eval_rows) == 2
    assert all(row["eval/failed"] == 1.0 for row in eval_rows)


def test_offline_score_centering_smoke_step(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_fixture(data_dir)
    output_dir = tmp_path / "run-sc"
    args = single_turn_train.build_parser().parse_args([
        "--data-dir", str(data_dir), "--smoke-test", "--output-dir", str(output_dir),
        "--score-centering", "--sc-k", "8",
    ])
    args.steps = 1
    args.group_size = 4
    args.max_tokens = 32
    args.offline = True
    args.overwrite = True
    asyncio.run(single_turn_train.train(args))
    config = json.loads((output_dir / "run.json").read_text(encoding="utf-8"))["config"]
    assert config["score_centering"] is True
    assert config["sc_k"] == 8


def test_find_saved_path_ignores_another_session_with_the_same_name() -> None:
    service = FakeServiceClient()
    service.artifacts.append(FakeArtifact(
        artifact_id="other-session",
        kind="state",
        name="step-000001",
        uri="mint://other/checkpoints/step-000001",
        base_model="deepseek-ai/DeepSeek-V4.1-Flash-1214:1M",
        service_session_id="other-session",
        training_model_id="other-model",
    ))
    service.artifacts.append(FakeArtifact(
        artifact_id="this-session",
        kind="state",
        name="step-000001",
        uri="mint://fake/checkpoints/step-000001",
        base_model="deepseek-ai/DeepSeek-V4.1-Flash-1214:1M",
        service_session_id=service.session_id,
        training_model_id="this-model",
    ))
    found = asyncio.run(single_turn_train.find_saved_path(
        service, FakeUserClient(service), kind="state", name="step-000001",
    ))
    assert found == "mint://fake/checkpoints/step-000001"

    service.artifacts = [service.artifacts[0]]
    missing = asyncio.run(single_turn_train.find_saved_path(
        service, FakeUserClient(service), kind="state", name="step-000001",
    ))
    assert missing is None


def _live_args(tmp_path: Path):
    data_dir = tmp_path / "data"
    write_fixture(data_dir)
    args = single_turn_train.build_parser().parse_args([
        "--data-dir", str(data_dir), "--output-dir", str(tmp_path / "run"), "--overwrite",
    ])
    args.offline = False
    return args


def test_live_setup_failure_closes_the_session_as_errored(tmp_path: Path, monkeypatch) -> None:
    service = FakeServiceClient()
    monkeypatch.setattr(single_turn_train, "create_service_client", lambda name=None: service)

    def boom(*_args, **_kwargs):
        raise RuntimeError("renderer failed")

    monkeypatch.setattr(single_turn_train, "MintRenderChat", boom)
    try:
        asyncio.run(single_turn_train.train(_live_args(tmp_path)))
    except RuntimeError as exc:
        assert "renderer failed" in str(exc)
    else:
        raise AssertionError("expected renderer failure")
    assert service.closed == "errored"


def test_keyboard_interrupt_closes_the_session_as_interrupted(tmp_path: Path, monkeypatch) -> None:
    service = FakeServiceClient()
    monkeypatch.setattr(single_turn_train, "create_service_client", lambda name=None: service)

    def boom(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(single_turn_train, "MintRenderChat", boom)
    try:
        asyncio.run(single_turn_train.train(_live_args(tmp_path)))
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("expected KeyboardInterrupt")
    assert service.closed == "interrupted"


def test_expand_sample_stream_pool_supports_property_async_transport() -> None:
    import httpx

    class FakeConfig:
        timeout = 60.0
        connect_timeout = 10.0
        stream_read_timeout = 300.0
        trust_env = True

    class FakeTransport:
        def __init__(self) -> None:
            self._closed = False
            self._clients: dict = {}
            self._config = FakeConfig()

        def _client(self, pool: str, base_url: str):
            return ("orig", pool, base_url)

    class FakeClientWithProperty:
        def __init__(self) -> None:
            self._transport = FakeTransport()

        @property
        def async_transport(self):
            return self._transport

    client = FakeClientWithProperty()
    single_turn_train.expand_sample_stream_pool(client, 192)
    stream_client = client.async_transport._client("sample-stream", "https://example.invalid")
    assert isinstance(stream_client, httpx.AsyncClient)
    asyncio.run(stream_client.aclose())
    assert client.async_transport._client("train", "https://example.invalid") == (
        "orig", "train", "https://example.invalid",
    )


def test_sampling_410_gone_recovers_by_redeploying_sampler(tmp_path: Path, monkeypatch) -> None:
    class FakeGoneError(Exception):
        status = 410

    data_dir = tmp_path / "data"
    write_fixture(data_dir)
    (data_dir / "prompt.txt").write_text("Write one answer:\nFINAL: A-1_B-1_C-1_D-1\n", encoding="utf-8")
    args = single_turn_train.build_parser().parse_args([
        "--data-dir", str(data_dir),
        "--output-dir", str(tmp_path / "run"),
        "--steps", "1",
        "--group-size", "4",
        "--mini-batch", "4",
        "--offline",
        "--overwrite",
    ])
    real_sample = single_turn_train.sample_tokens_async
    attempts = {"count": 0}

    async def flaky_sample(sampler, prompt, sampling, **kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise FakeGoneError("upstream rejected streaming generation status=410 path=/generate")
        return await real_sample(sampler, prompt, sampling, **kwargs)

    monkeypatch.setattr(single_turn_train, "sample_tokens_async", flaky_sample)
    result = asyncio.run(single_turn_train.train(args))
    assert result["updates"] >= 1
    assert attempts["count"] >= 5


def test_save_retryable_does_not_retry_422_idempotency_conflict() -> None:
    class FakeConflict422(Exception):
        status = 422

    exc = FakeConflict422(
        "conflict: submit_sampler_export_task: idempotency conflict: "
        "resource sequence already exists with different input status=422"
    )
    assert single_turn_train.save_retryable(exc) is False
    assert single_turn_train.is_lost_connection(exc) is True
    assert single_turn_train.is_lost_connection(
        RuntimeError("idempotency conflict: resource sequence already exists")
    ) is True
    assert single_turn_train.is_gone_error(RuntimeError("session is finished or lost")) is True
