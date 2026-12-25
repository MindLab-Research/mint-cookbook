"""Offline single-turn RL smoke: dry-run and one fake training step on a synthetic table."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[2] / "experiments" / "single-turn-rl"
sys.path.insert(0, str(EXPERIMENT))

import train as single_turn_train  # noqa: E402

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
    metrics = (output_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(metrics) == 1
    row = json.loads(metrics[0])
    assert "task/strict_mean_score" in row
    assert row["timing_s/step"] >= row["timing_s/rollout"]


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
