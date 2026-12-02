"""Domain-neutral helpers for synthesis pipelines.

Holds the parallel-execution scaffolding that the per-domain pipelines use:
progress reporting, checkpoint append, and a SIGUSR1 emergency-flush handler
that snapshots in-flight worker results when an external operator wants to
pause a long generation run without losing work in progress.

Domain-specific code (delivery / OTA / cross) is expected to call these helpers
from its own pipeline module.
"""

from __future__ import annotations

import gc
import json
import signal
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

_emergency_output_dir: list[Path | None] = [None]


class _NullProgress:
    def __enter__(self) -> "_NullProgress":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    def update(self, _: int = 1) -> None:
        return None


def make_progress(*, total: int, enabled: bool, desc: str) -> Any:
    if not enabled or total <= 0 or not sys.stderr.isatty():
        return _NullProgress()
    try:
        from tqdm import tqdm  # type: ignore
    except Exception:
        return _NullProgress()
    return tqdm(total=total, desc=desc, unit="task", dynamic_ncols=True)


def append_synthetic_task_checkpoint(
    *,
    output_dir: Path,
    task: dict[str, Any],
    domain: str,
    completed: int,
    total: int,
) -> None:
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = checkpoint_dir / "synthetic_tasks.jsonl"
    with jsonl_path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(task, ensure_ascii=False) + "\n")

    progress_path = checkpoint_dir / "progress.json"
    progress_payload = {
        "domain": domain,
        "completed": completed,
        "total": total,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_jsonl": str(jsonl_path),
    }
    progress_path.write_text(json.dumps(progress_payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _looks_like_synth_worker_item(obj: Any) -> bool:
    return isinstance(obj, dict) and "idx" in obj and "task" in obj and isinstance(obj.get("task"), dict)


def _looks_like_synth_item_list(obj: list[Any]) -> bool:
    sample = obj[: min(8, len(obj))]
    return all(_looks_like_synth_worker_item(x) for x in sample)


def _harvest_results_from_frame(
    frame: types.FrameType | None,
    *,
    target_co_names: tuple[str, ...],
) -> list[dict[str, Any]] | None:
    while frame is not None:
        if frame.f_code.co_name in target_co_names:
            raw = frame.f_locals.get("results")
            if isinstance(raw, list) and (not raw or _looks_like_synth_worker_item(raw[0])):
                return raw  # type: ignore[return-value]
        frame = frame.f_back
    return None


def _gc_fallback_worker_results() -> list[dict[str, Any]] | None:
    best: list[dict[str, Any]] | None = None
    best_n = 0
    for obj in gc.get_objects():
        if not isinstance(obj, list) or len(obj) <= best_n:
            continue
        if not obj or not _looks_like_synth_item_list(obj):
            continue
        best = obj  # type: ignore[assignment]
        best_n = len(obj)
    return best


def make_emergency_flush_handler(*, target_co_names: tuple[str, ...]) -> Callable[[int, types.FrameType | None], None]:
    def handler(signum: int, frame: types.FrameType | None) -> None:
        try:
            items = _harvest_results_from_frame(frame, target_co_names=target_co_names)
            if not items:
                items = _gc_fallback_worker_results()
            if not items:
                print("[vitabench] SIGUSR1: could not find partial results (wrong thread phase?)", flush=True)
                return
            out_root = _emergency_output_dir[0] or Path("/tmp")
            out_root.mkdir(parents=True, exist_ok=True)
            ckpt = out_root / "checkpoints"
            ckpt.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            dump_path = ckpt / f"emergency_parallel_sigusr1_{ts}.json"
            ordered = sorted(items, key=lambda x: int(x.get("idx", 0)))
            tasks_only = [x["task"] for x in ordered]
            payload: dict[str, Any] = {
                "reason": "SIGUSR1 emergency flush (partial parallel synthesis)",
                "n_tasks": len(tasks_only),
                "tasks": tasks_only,
                "worker_items": ordered,
            }
            dump_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            prog_path = ckpt / "progress_emergency_sigusr1.json"
            prog_path.write_text(
                json.dumps(
                    {
                        "completed": len(tasks_only),
                        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                        "emergency_dump": str(dump_path),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[vitabench] SIGUSR1: wrote {len(tasks_only)} tasks -> {dump_path}", flush=True)
        except Exception as exc:
            print(f"[vitabench] SIGUSR1 emergency dump failed: {exc}", flush=True)

    return handler


def install_emergency_flush(
    *,
    output_dir: Path,
    target_co_names: tuple[str, ...],
) -> tuple[bool, Any]:
    if not hasattr(signal, "SIGUSR1"):
        return False, signal.SIG_DFL
    _emergency_output_dir[0] = output_dir
    handler = make_emergency_flush_handler(target_co_names=target_co_names)
    prev = signal.signal(signal.SIGUSR1, handler)
    return True, prev


def restore_emergency_flush(installed: bool, prev: Any) -> None:
    _emergency_output_dir[0] = None
    if installed and hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, prev)
