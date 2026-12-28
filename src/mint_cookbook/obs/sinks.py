"""Opt-in multi-backend observation sinks: ``ObsSink``, ``WandbSink`` and ``TensorBoardSink``.

Nothing third-party is imported at module load time:

- ``WandbSink`` loads ``wandb`` lazily via ``importlib.import_module``.
- ``TensorBoardSink`` probes ``torch.utils.tensorboard.SummaryWriter`` and falls back to
  ``tensorboardX.SummaryWriter`` lazily via ``importlib.import_module``.

All sinks are opt-in and fault-isolated by ``RunWriter``: local JSONL stays the authoritative default.
"""

from __future__ import annotations

import importlib
import json
import math
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .run import scrub

__all__ = ["ObsSink", "TensorBoardSink", "WandbSink"]


def _finite_scalars(row: Mapping[str, Any], *, skip: Collection[str] = ("step",)) -> dict[str, float | int]:
    return {
        str(k): v
        for k, v in row.items()
        if str(k) not in skip and isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
    }


@runtime_checkable
class ObsSink(Protocol):
    """Structural protocol for opt-in observation backends attached to ``RunWriter``."""

    name: str

    def on_run(self, run_meta: Mapping[str, Any]) -> None: ...
    def on_metrics(self, row: Mapping[str, Any], *, step: int, stage: str = "training") -> None: ...
    def on_eval(self, row: Mapping[str, Any], *, step: int, stage: str = "evaling") -> None: ...
    def on_rollout(self, row: Mapping[str, Any]) -> None: ...
    def on_token_audit(self, row: Mapping[str, Any]) -> None: ...
    def on_checkpoint(self, row: Mapping[str, Any], *, artifact_type: str | None = None) -> None: ...
    def on_summary(self, scalars: Mapping[str, Any]) -> None: ...
    def on_log(self, message: str, *, level: str = "info", step: int | None = None) -> None: ...
    def flush(self, timeout_s: float = 5.0) -> None: ...
    def finish(self, *, status: str = "finished", error: str | None = None) -> None: ...


class WandbSink:
    """Weights & Biases sink with lazy ``wandb`` import, ``resume="allow"`` and optional async ``event_steps``."""

    name = "wandb"

    def __init__(
        self,
        project: str,
        *,
        name: str | None = None,
        entity: str | None = None,
        run_id: str | None = None,
        resume: str = "allow",
        tags: Sequence[str] = (),
        dir: str | Path | None = None,
        mode: str | None = None,
        event_steps: bool = False,
    ) -> None:
        self._project = project
        self._name = name
        self._entity = entity
        self._run_id = run_id
        self._resume = resume
        self._tags = tuple(tags)
        self._dir = None if dir is None else Path(dir)
        self._mode = mode
        self._event_steps = event_steps
        self._run: Any = None
        self._finished = False

    def _ensure_run(self, initial_config: Mapping[str, Any] | None = None) -> Any:
        if self._run is not None:
            return self._run
        wandb = importlib.import_module("wandb")
        kwargs: dict[str, Any] = {"project": self._project, "resume": self._resume}
        if self._name is not None:
            kwargs["name"] = self._name
        if self._entity is not None:
            kwargs["entity"] = self._entity
        if self._run_id is not None:
            kwargs["id"] = self._run_id
        if self._tags:
            kwargs["tags"] = list(self._tags)
        if self._dir is not None:
            kwargs["dir"] = str(self._dir)
        if self._mode is not None:
            kwargs["mode"] = self._mode
        if initial_config:
            kwargs["config"] = dict(initial_config)
        run = wandb.init(**kwargs)
        if self._event_steps and hasattr(run, "define_metric"):
            run.define_metric("training/step")
            run.define_metric("*", step_metric="training/step", step_sync=False)
        self._run = run
        self._finished = False
        return run

    def on_run(self, run_meta: Mapping[str, Any]) -> None:
        if self._run_id is None and isinstance(run_meta.get("wandb_run_id"), str) and run_meta["wandb_run_id"]:
            self._run_id = run_meta["wandb_run_id"]
        cfg: dict[str, Any] = {}
        if isinstance(run_meta.get("config"), Mapping):
            cfg.update(scrub(dict(run_meta["config"])))
        if "argv" in run_meta and isinstance(run_meta["argv"], Sequence) and not isinstance(run_meta["argv"], str):
            cfg["argv"] = list(run_meta["argv"])
        if self._run is None:
            self._ensure_run(initial_config=cfg or None)
        elif cfg and hasattr(self._run, "config") and hasattr(self._run.config, "update"):
            self._run.config.update(cfg, allow_val_change=True)

    def on_metrics(self, row: Mapping[str, Any], *, step: int, stage: str = "training") -> None:
        del stage
        scalars = _finite_scalars(row)
        if not scalars:
            return
        run = self._ensure_run()
        if self._event_steps:
            run.log({**scalars, "training/step": step})
        else:
            run.log(scalars, step=step)

    def on_eval(self, row: Mapping[str, Any], *, step: int, stage: str = "evaling") -> None:
        del stage
        scalars = {f"eval/{k}": v for k, v in _finite_scalars(row).items()}
        if not scalars:
            return
        run = self._ensure_run()
        if self._event_steps:
            run.log({**scalars, "training/step": step})
        else:
            run.log(scalars, step=step)

    def on_rollout(self, row: Mapping[str, Any]) -> None:
        del row

    def on_token_audit(self, row: Mapping[str, Any]) -> None:
        del row

    def on_checkpoint(self, row: Mapping[str, Any], *, artifact_type: str | None = None) -> None:
        del row, artifact_type

    def on_summary(self, scalars: Mapping[str, Any]) -> None:
        clean = {
            str(k): v
            for k, v in scrub(dict(scalars)).items()
            if not isinstance(v, float) or math.isfinite(v)
        }
        if not clean:
            return
        run = self._ensure_run()
        run.summary.update(clean)

    def on_log(self, message: str, *, level: str = "info", step: int | None = None) -> None:
        del message, level, step

    def flush(self, timeout_s: float = 5.0) -> None:
        del timeout_s

    def finish(self, *, status: str = "finished", error: str | None = None) -> None:
        del error
        if self._finished:
            return
        self._finished = True
        run = self._run
        self._run = None
        if run is not None:
            run.finish(exit_code=0 if status == "finished" else 1)


def _load_summary_writer_cls() -> Any:
    for module_name in ("torch.utils.tensorboard", "tensorboardX"):
        try:
            module = importlib.import_module(module_name)
            writer_cls = getattr(module, "SummaryWriter", None)
            if writer_cls is not None:
                return writer_cls
        except ImportError:
            continue
    raise ImportError("TensorBoardSink requires torch (torch.utils.tensorboard) or tensorboardX")


class TensorBoardSink:
    """TensorBoard sink lazily probing ``torch.utils.tensorboard`` then ``tensorboardX``."""

    name = "tensorboard"

    def __init__(
        self,
        log_dir: str | Path,
        *,
        purge_step: int | None = None,
        flush_secs: int = 30,
    ) -> None:
        self._log_dir = Path(log_dir)
        self._purge_step = purge_step
        self._flush_secs = flush_secs
        self._writer: Any = None
        self._closed = False
        self._last_config_text: str | None = None

    def _ensure_writer(self) -> Any:
        if self._writer is not None:
            return self._writer
        writer_cls = _load_summary_writer_cls()
        self._writer = writer_cls(
            log_dir=str(self._log_dir),
            purge_step=self._purge_step,
            flush_secs=self._flush_secs,
        )
        self._closed = False
        return self._writer

    def on_run(self, run_meta: Mapping[str, Any]) -> None:
        payload: dict[str, Any] = {}
        if isinstance(run_meta.get("config"), Mapping):
            payload["config"] = scrub(dict(run_meta["config"]))
        if "argv" in run_meta and isinstance(run_meta["argv"], Sequence) and not isinstance(run_meta["argv"], str):
            payload["argv"] = list(run_meta["argv"])
        if not payload:
            return
        serialized = json.dumps(payload, indent=2, sort_keys=True, default=str)
        if serialized == self._last_config_text:
            return
        self._last_config_text = serialized
        writer = self._ensure_writer()
        writer.add_text("run/config", serialized, 0)

    def on_metrics(self, row: Mapping[str, Any], *, step: int, stage: str = "training") -> None:
        del stage
        scalars = _finite_scalars(row)
        if not scalars:
            return
        writer = self._ensure_writer()
        for key, value in scalars.items():
            writer.add_scalar(key, value, global_step=step)

    def on_eval(self, row: Mapping[str, Any], *, step: int, stage: str = "evaling") -> None:
        del stage
        scalars = _finite_scalars(row)
        if not scalars:
            return
        writer = self._ensure_writer()
        for key, value in scalars.items():
            writer.add_scalar(f"eval/{key}", value, global_step=step)

    def on_rollout(self, row: Mapping[str, Any]) -> None:
        del row

    def on_token_audit(self, row: Mapping[str, Any]) -> None:
        del row

    def on_checkpoint(self, row: Mapping[str, Any], *, artifact_type: str | None = None) -> None:
        del row, artifact_type

    def on_summary(self, scalars: Mapping[str, Any]) -> None:
        del scalars

    def on_log(self, message: str, *, level: str = "info", step: int | None = None) -> None:
        del message, level, step

    def flush(self, timeout_s: float = 5.0) -> None:
        del timeout_s
        if self._writer is not None and not self._closed:
            self._writer.flush()

    def finish(self, *, status: str = "finished", error: str | None = None) -> None:
        del status, error
        if self._closed:
            return
        self._closed = True
        writer = self._writer
        self._writer = None
        if writer is not None:
            writer.flush()
            writer.close()
