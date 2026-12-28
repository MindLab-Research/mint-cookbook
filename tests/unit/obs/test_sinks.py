"""obs.sinks: opt-in WandbSink and TensorBoardSink (lazy imports, multi-backend integration, fault isolation)."""

from __future__ import annotations

import importlib as real_importlib
import sys
import time
import types

import pytest

from mint_cookbook.obs import ObsSink, RunWriter, TensorBoardSink, WandbSink

# ===== Protocol & lazy loading =====


def test_importing_sinks_loads_no_third_party_visualizers():
    for mod in ("wandb", "tensorboard", "tensorboardX"):
        assert mod not in sys.modules
    assert isinstance(WandbSink("proj"), ObsSink)
    assert isinstance(TensorBoardSink("/tmp/tb"), ObsSink)


# ===== WandbSink =====


def _install_fake_wandb(monkeypatch, *, fail_on_log: bool = False):
    state: dict = {"init_calls": [], "runs": []}

    class FakeConfig:
        def __init__(self, data):
            self.data = dict(data)
            self.updates = []

        def update(self, values, *, allow_val_change=False):
            self.updates.append((dict(values), allow_val_change))
            self.data.update(values)

    class FakeRun:
        def __init__(self, kwargs):
            self.kwargs = kwargs
            self.config = FakeConfig(kwargs.get("config") or {})
            self.defined = []
            self.logs = []
            self.summary = {}
            self.finish_calls = []

        def define_metric(self, name, **kwargs):
            self.defined.append((name, kwargs))

        def log(self, payload, *, step=None):
            if fail_on_log:
                raise RuntimeError("wandb offline site=secret.test")
            self.logs.append((dict(payload), step))

        def finish(self, *, exit_code=0):
            self.finish_calls.append(exit_code)

    mod = types.ModuleType("wandb")

    def fake_init(**kwargs):
        state["init_calls"].append(kwargs)
        run = FakeRun(kwargs)
        state["runs"].append(run)
        return run

    mod.init = fake_init
    monkeypatch.setitem(sys.modules, "wandb", mod)
    return state


def test_wandb_sink_lazy_init_resume_event_steps_and_idempotent_finish(tmp_path, monkeypatch):
    state = _install_fake_wandb(monkeypatch)
    sink = WandbSink(
        "rl-proj",
        name="exp-1",
        entity="team",
        run_id="run-42",
        resume="allow",
        tags=("grpo", "async"),
        dir=tmp_path / "wb",
        mode="offline",
        event_steps=True,
    )
    assert state["init_calls"] == []  # lazy: not initialized at construction

    with RunWriter(tmp_path / "run", sinks=[sink], argv=["train.py", "--api-key", "secret"]) as writer:
        writer.write_run(config={"lr": 1e-4, "api_key": "secret"})
        writer.log_metrics({"loss": 0.5, "flag": True, "nan_val": float("nan"), "note": "hi"}, step=3)
        writer.log_eval({"pass_at_1": 0.75}, step=3)
        writer.log_rollout({"rollout_id": "r1", "reward": 1.0})
        writer.log_token_audit({"segment_index": 0})
        writer.write_summary(best=0.75)

    assert len(state["init_calls"]) == 1
    init_kw = state["init_calls"][0]
    assert init_kw["project"] == "rl-proj" and init_kw["id"] == "run-42" and init_kw["resume"] == "allow"
    assert init_kw["entity"] == "team" and init_kw["tags"] == ["grpo", "async"] and init_kw["mode"] == "offline"
    run = state["runs"][0]
    assert run.defined == [
        ("training/step", {}),
        ("*", {"step_metric": "training/step", "step_sync": False}),
    ]
    assert run.config.data["lr"] == 1e-4 and run.config.data["api_key"] == "***"
    assert run.config.data["argv"] == ["train.py", "--api-key", "***"]
    assert run.logs == [
        ({"loss": 0.5, "training/step": 3}, None),
        ({"eval/pass_at_1": 0.75, "training/step": 3}, None),
    ]
    assert run.summary == {"best": 0.75}
    assert run.finish_calls == [0]
    sink.finish(status="failed")  # idempotent
    assert run.finish_calls == [0]


def test_wandb_sink_standard_step_mode_and_fault_isolation(tmp_path, monkeypatch, capsys):
    state = _install_fake_wandb(monkeypatch)
    sink = WandbSink("proj", event_steps=False)
    sink.on_metrics({"loss": 1.25}, step=7)
    sink.on_eval({"acc": 0.5}, step=7)
    sink.finish(status="failed")
    run = state["runs"][0]
    assert run.defined == []
    assert run.logs == [({"loss": 1.25}, 7), ({"eval/acc": 0.5}, 7)]
    assert run.finish_calls == [1]

    # Fault isolation inside RunWriter
    _install_fake_wandb(monkeypatch, fail_on_log=True)
    broken = WandbSink("proj")
    with RunWriter(tmp_path / "iso", sinks=[broken]) as writer:
        writer.log_metrics({"loss": 0.4}, step=1)
        writer.log_metrics({"loss": 0.3}, step=2)
    lines = (tmp_path / "iso" / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 2
    err = capsys.readouterr().err
    assert err.count("sink 'wandb' failed") == 1 and "secret.test" not in err and "site=***" in err


# ===== TensorBoardSink =====


def _make_fake_summary_writer_cls(*, fail_on_scalar: bool = False):
    instances = []

    class FakeSummaryWriter:
        def __init__(self, *, log_dir, purge_step=None, flush_secs=30):
            self.log_dir = log_dir
            self.purge_step = purge_step
            self.flush_secs = flush_secs
            self.scalars = []
            self.texts = []
            self.flush_count = 0
            self.close_count = 0
            instances.append(self)

        def add_scalar(self, tag, value, *, global_step=None):
            if fail_on_scalar:
                raise OSError("disk full site=secret.test")
            self.scalars.append((tag, value, global_step))

        def add_text(self, tag, text, step=0):
            self.texts.append((tag, text, step))

        def flush(self):
            self.flush_count += 1

        def close(self):
            self.close_count += 1

    return FakeSummaryWriter, instances


def _install_fake_torch_tb(monkeypatch, *, fail_on_scalar: bool = False):
    writer_cls, instances = _make_fake_summary_writer_cls(fail_on_scalar=fail_on_scalar)
    torch_mod = types.ModuleType("torch")
    utils_mod = types.ModuleType("torch.utils")
    tb_mod = types.ModuleType("torch.utils.tensorboard")
    tb_mod.SummaryWriter = writer_cls
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "torch.utils", utils_mod)
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", tb_mod)
    return instances


def test_tensorboard_sink_uses_torch_first_with_purge_step_and_idempotent_close(tmp_path, monkeypatch):
    instances = _install_fake_torch_tb(monkeypatch)
    sink = TensorBoardSink(tmp_path / "tb", purge_step=10, flush_secs=15)
    assert instances == []  # lazy

    with RunWriter(tmp_path / "run", sinks=[sink]) as writer:
        writer.write_run(config={"rank": 16, "api_key": "secret"})
        writer.log_metrics({"loss": 0.9, "bad": float("inf"), "flag": False}, step=11)
        writer.log_eval({"pass_at_1": 0.5}, step=11)

    assert len(instances) == 1
    tb = instances[0]
    assert tb.log_dir == str(tmp_path / "tb") and tb.purge_step == 10 and tb.flush_secs == 15
    assert tb.scalars == [("loss", 0.9, 11), ("eval/pass_at_1", 0.5, 11)]
    assert len(tb.texts) == 1 and tb.texts[0][0] == "run/config"
    assert '"api_key": "***"' in tb.texts[0][1]
    assert tb.close_count == 1
    sink.finish()  # idempotent
    assert tb.close_count == 1


def test_tensorboard_sink_falls_back_to_tensorboardx_and_handles_missing_both(tmp_path, monkeypatch):
    writer_cls, instances = _make_fake_summary_writer_cls()
    tbx_mod = types.ModuleType("tensorboardX")
    tbx_mod.SummaryWriter = writer_cls

    orig_import = real_importlib.import_module

    def fake_import(name, package=None):
        if name == "torch.utils.tensorboard":
            raise ImportError("no torch")
        if name == "tensorboardX":
            return tbx_mod
        return orig_import(name, package)

    monkeypatch.setattr("mint_cookbook.obs.sinks.importlib.import_module", fake_import)
    sink = TensorBoardSink(tmp_path / "tbx")
    sink.on_metrics({"loss": 0.2}, step=1)
    sink.flush()
    sink.finish()
    assert len(instances) == 1 and instances[0].scalars == [("loss", 0.2, 1)] and instances[0].close_count == 1

    # Neither available -> raises ImportError (and RunWriter isolates it)
    def missing_both(name, package=None):
        if name in ("torch.utils.tensorboard", "tensorboardX"):
            raise ImportError(f"missing {name}")
        return orig_import(name, package)

    monkeypatch.setattr("mint_cookbook.obs.sinks.importlib.import_module", missing_both)
    with pytest.raises(ImportError, match="tensorboardX"):
        TensorBoardSink(tmp_path / "none").on_metrics({"loss": 0.1}, step=1)


# ===== RunWriter multi-backend integration, fault isolation & timeout budget =====


def test_multi_backend_integration_isolates_failing_sink_and_delivers_to_healthy_sibling(
    tmp_path, monkeypatch, capsys
):
    wb_state = _install_fake_wandb(monkeypatch)
    _install_fake_torch_tb(monkeypatch, fail_on_scalar=True)

    wb_sink = WandbSink("proj", run_id="multi-1")
    tb_sink = TensorBoardSink(tmp_path / "tb")
    with RunWriter(tmp_path / "run", sinks=[tb_sink, wb_sink]) as writer:
        writer.write_run(config={"lr": 1e-4, "service_token": "secret"})
        writer.log_metrics({"loss": 0.6}, step=1)
        writer.log_metrics({"loss": 0.4}, step=2)
        writer.write_summary(best=0.4)

    assert len((tmp_path / "run" / "metrics.jsonl").read_text().splitlines()) == 2
    wb_run = wb_state["runs"][0]
    assert wb_run.config.data["service_token"] == "***"
    assert wb_run.logs == [({"loss": 0.6}, 1), ({"loss": 0.4}, 2)]
    assert wb_run.summary == {"best": 0.4}
    assert wb_run.finish_calls == [0]
    err = capsys.readouterr().err
    assert err.count("sink 'tensorboard' failed") == 1
    assert "secret.test" not in err and "site=***" in err


def test_custom_sinks_share_finish_timeout_budget_and_preserve_two_arg_finish(tmp_path):
    class _BudgetSink:
        name = "budget"

        def __init__(self):
            self.flush_timeout: float | None = None
            self.finish_timeout: float | None = None

        def flush(self, timeout_s: float = 5.0):
            self.flush_timeout = timeout_s
            time.sleep(0.1)

        def finish(self, *, status: str = "finished", error: str | None = None, timeout_s: float = 5.0):
            del status, error
            self.finish_timeout = timeout_s

    class _TwoArgCustomSink:
        name = "two_arg"

        def __init__(self):
            self.finished: tuple[str, str | None] | None = None

        def flush(self, timeout_s: float = 5.0):
            del timeout_s

        def finish(self, *, status: str = "finished", error: str | None = None):
            self.finished = (status, error)

    budget = _BudgetSink()
    two_arg = _TwoArgCustomSink()
    writer = RunWriter(tmp_path / "budget", sinks=[budget, two_arg])
    writer._finish_sinks(status="finished", timeout_s=0.25)
    assert budget.flush_timeout is not None and budget.flush_timeout <= 0.25
    assert budget.finish_timeout is not None and budget.finish_timeout < 0.20
    assert two_arg.finished == ("finished", None)
