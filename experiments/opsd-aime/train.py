#!/usr/bin/env python3
"""opsd-aime - eval-first OPSD on AIME 2024/2025/2026 plus HMMT25 with MinT."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import inspect
import json
import math
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

# ===== Paths and constants =====

EXPERIMENT_DIR = Path(__file__).resolve().parent
DATA_DIR = EXPERIMENT_DIR / "data"
DEFAULT_LOG_PATH = EXPERIMENT_DIR / "artifacts" / "latest"
DEFAULT_HF_HOME = str(Path.home() / ".cache" / "huggingface")
DEFAULT_BASE_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
DEFAULT_TRAIN_DATA_PATH = DATA_DIR / "train" / "full.jsonl"
DEFAULT_TRAIN_EVAL_DATA_PATH = DATA_DIR / "eval" / "train_eval_30.jsonl"
DEFAULT_EVAL_DATA = ",".join(
    [
        "data/eval/aime2024.jsonl",
        "data/eval/aime2025.jsonl",
        "data/eval/aime2026.jsonl",
        "data/eval/hmmt25.jsonl",
    ]
)
LOCAL_ENV_KEYS = {"MINT_API_KEY", "MINT_BASE_URL"}
STOP_TOKEN_RE = re.compile(r"<\|[^>]+\|>")
ANSWER_LINE_RE = re.compile(r"(?im)^\s*answer\s*:\s*([^\n<]+)")
BOXED_RE = re.compile(r"\\boxed\s*{")
WHITESPACE_RE = re.compile(r"\s+")
LATEX_TEXT_WRAPPER_RE = re.compile(r"\\(?:text|mathrm)\{([^{}]*)\}")
PERIODIC_EVAL_SAMPLE_COUNT = 3
DEFAULT_BATCH_PROMPT_RECORD_LIMIT = 4
SAMPLER_EXPORT_MAX_ATTEMPTS = 3
SAMPLER_EXPORT_RETRY_DELAY_SECONDS = 5.0
SAMPLE_REQUEST_MAX_ATTEMPTS = 5
SAMPLE_REQUEST_RETRY_DELAY_SECONDS = 3.0
VERL_NORMALIZE_SUBSTITUTIONS = [
    ("an ", ""),
    ("a ", ""),
    (".$", "$"),
    ("\\$", ""),
    (r"\ ", ""),
    (" ", ""),
    ("mbox", "text"),
    (",\\text{and}", ","),
    ("\\text{and}", ","),
    ("\\text{m}", "\\text{}"),
]
VERL_NORMALIZE_REMOVED_EXPRESSIONS = [
    "square",
    "ways",
    "integers",
    "dollars",
    "mph",
    "inches",
    "hours",
    "km",
    "units",
    "\\ldots",
    "points",
    "feet",
    "minutes",
    "digits",
    "cents",
    "degrees",
    "cm",
    "gm",
    "pounds",
    "meters",
    "students",
    "multiples",
    "\\text{s}",
    "\\text{.}",
    "\\text{\ns}",
    "\\text{}^2",
    "\\text{}^3",
    "\\text{\n}",
    "\\text{}",
    r"\mathrm{th}",
    r"^\circ",
    r"^{\circ}",
    r"\;",
    r",\!",
    "{,}",
    '"',
    "\\dots",
]
STUDENT_PROMPT_TEMPLATE = (
    "Problem: {problem}\n\n"
    "Please reason step by step, and put your final answer within \\boxed{{}}"
)
TEACHER_REASON_FIRST_PROMPT = (
    "\n\nThe reference reasoning above arrives at the correct answer. "
    "Please analyze this solution and explain the key reasoning steps and problem-solving strategies employed. "
    "Do NOT use <think> tags. Do NOT derive your own solution. "
    "Simply analyze and explain the reference solution provided above.\n"
)
TEACHER_PROMPT_TEMPLATE = (
    "Problem: {problem}\n\n"
    "Here is a reference solution to this problem:\n"
    "=== Reference Solution Begin ===\n"
    "{solution}\n"
    "=== Reference Solution End ===\n"
    "\n\nAfter reading the reference solution above, make sure you truly understand "
    "the reasoning behind each step - do not copy or paraphrase it. Now, using your "
    "own words and independent reasoning, derive the same final answer to the problem above. "
    "Think step by step, explore different approaches, and don't be afraid to backtrack "
    "or reconsider if something doesn't work out:\n\n"
    "Please reason step by step, and put your final answer within \\boxed{{}}."
)
TEACHER_TRANSITION_PROMPT = (
    "\nAfter reading the reference solution above, make sure you truly understand "
    "the reasoning behind each step - do not copy or paraphrase it. Now, using your "
    "own words and independent reasoning, derive the same final answer to the problem above. "
    "Think step by step, explore different approaches, and don't be afraid to backtrack "
    "or reconsider if something doesn't work out:\n"
)


# ===== Local env loading =====


def load_local_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        if "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        if key not in LOCAL_ENV_KEYS or key in os.environ:
            continue
        os.environ[key] = value.strip().strip('"').strip("'")


def apply_offline_env_defaults() -> None:
    os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


load_local_env(EXPERIMENT_DIR / ".env")
apply_offline_env_defaults()


# ===== Runtime backend compatibility =====

from transformers import AutoTokenizer

import mint
from mint import types


def create_service_client(*, timeout: float | None = None) -> Any:
    return mint.ServiceClient(
        base_url=os.environ.get("MINT_BASE_URL"),
        timeout=timeout,
    )


def close_service_client_quietly(service_client: Any | None) -> None:
    if service_client is None:
        return
    close_fn = getattr(service_client, "close", None)
    if callable(close_fn):
        with contextlib.suppress(Exception):
            close_fn()


def is_sampler_model_path(model_ref: str) -> bool:
    return model_ref.startswith(("tinker://", "mint://")) and "/sampler_weights/" in model_ref


def resolve_api_result(maybe_result: Any) -> Any:
    if hasattr(maybe_result, "result") and callable(maybe_result.result):
        return resolve_api_result(maybe_result.result())
    return maybe_result


async def resolve_api_result_async(maybe_result: Any) -> Any:
    if hasattr(maybe_result, "result_async") and callable(maybe_result.result_async):
        return await resolve_api_result_async(await maybe_result.result_async())
    if asyncio.isfuture(maybe_result):
        return await resolve_api_result_async(await maybe_result)
    if hasattr(maybe_result, "__await__"):
        return await resolve_api_result_async(await maybe_result)
    if hasattr(maybe_result, "result") and callable(maybe_result.result):
        return await resolve_api_result_async(await asyncio.to_thread(maybe_result.result))
    return maybe_result


def require_async_method(obj: Any, attr_name: str, owner_name: str) -> Callable[..., Any]:
    method = getattr(obj, attr_name, None)
    if callable(method):
        return method
    raise RuntimeError(f"{owner_name} must expose async method `{attr_name}`")


def is_retryable_sampler_export_error(error: BaseException) -> bool:
    text = str(error)
    return "add_lora_from_path" in text and "engine not ready" in text.lower()


def is_retryable_sampler_sample_error(error: BaseException) -> bool:
    text = str(error).lower()
    return any(
        needle in text
        for needle in (
            "rate_limited",
            "too many requests",
            "status code 429",
            "status_code=429",
            "429",
        )
    )


def build_adam_params(*, learning_rate: float, grad_clip_norm: float) -> Any:
    kwargs: dict[str, Any] = {"learning_rate": learning_rate}
    if grad_clip_norm > 0:
        supported_fields = getattr(types.AdamParams, "model_fields", None)
        if isinstance(supported_fields, dict):
            if "grad_clip_norm" in supported_fields:
                kwargs["grad_clip_norm"] = grad_clip_norm
        else:
            with contextlib.suppress(TypeError, ValueError):
                if "grad_clip_norm" in inspect.signature(types.AdamParams).parameters:
                    kwargs["grad_clip_norm"] = grad_clip_norm
    return types.AdamParams(**kwargs)


def extract_api_path(payload: Any) -> str | None:
    if isinstance(payload, str) and payload.strip():
        return payload.strip()
    if isinstance(payload, dict):
        for key in ("path", "state_path", "sampler_path"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None
    for attr_name in ("path", "state_path", "sampler_path"):
        value = getattr(payload, attr_name, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def compact_text(text: str, limit: int) -> str:
    text = text.strip()
    if limit <= 0 or len(text) <= limit:
        return text
    return text[: max(limit - 3, 1)] + "..."


async def create_sampling_client(service_client: Any, base_model: str) -> Any:
    client_kwargs = {"model_path": base_model} if is_sampler_model_path(base_model) else {"base_model": base_model}
    create_fn = getattr(service_client, "create_sampling_client_async", None)
    if callable(create_fn):
        return await resolve_api_result_async(create_fn(**client_kwargs))
    create_fn = getattr(service_client, "create_sampling_client", None)
    if callable(create_fn):
        return resolve_api_result(create_fn(**client_kwargs))
    raise RuntimeError("Service client must expose create_sampling_client")


async def create_training_client(
    service_client: Any,
    args: argparse.Namespace,
    *,
    resume_state_path: str | None,
) -> Any:
    create_fn = getattr(service_client, "create_lora_training_client_async", None)
    client_kwargs = {
        "base_model": args.base_model,
        "rank": int(args.rank),
        "train_mlp": True,
        "train_attn": True,
        "train_unembed": True,
    }
    if callable(create_fn):
        training_client = await resolve_api_result_async(create_fn(**client_kwargs))
    else:
        create_fn = getattr(service_client, "create_lora_training_client", None)
        if not callable(create_fn):
            raise RuntimeError("Service client must expose create_lora_training_client")
        training_client = resolve_api_result(create_fn(**client_kwargs))
    if resume_state_path:
        print(f"Resuming from saved state: {resume_state_path}")
        await load_training_state_with_optimizer(training_client, resume_state_path)
    elif str(args.load_checkpoint_path).strip():
        print(f"Loading weights from checkpoint: {args.load_checkpoint_path}")
        await load_training_state(training_client, str(args.load_checkpoint_path).strip())
    return training_client


async def load_training_state(training_client: Any, state_path: str) -> None:
    load_fn = getattr(training_client, "load_state_async", None)
    if callable(load_fn):
        await resolve_api_result_async(load_fn(state_path))
        return
    load_fn = getattr(training_client, "load_state", None)
    if not callable(load_fn):
        raise RuntimeError("Training client must expose load_state")
    resolve_api_result(load_fn(state_path))


async def load_training_state_with_optimizer(training_client: Any, state_path: str) -> None:
    load_fn = getattr(training_client, "load_state_with_optimizer_async", None)
    if callable(load_fn):
        await resolve_api_result_async(load_fn(state_path))
        return
    load_fn = getattr(training_client, "load_state_with_optimizer", None)
    if not callable(load_fn):
        raise RuntimeError("Training client must expose load_state_with_optimizer")
    resolve_api_result(load_fn(state_path))


async def save_training_state(training_client: Any, save_name: str) -> str | None:
    save_fn = getattr(training_client, "save_state_async", None)
    if callable(save_fn):
        return extract_api_path(await resolve_api_result_async(save_fn(name=save_name)))
    save_fn = getattr(training_client, "save_state", None)
    if callable(save_fn):
        return extract_api_path(resolve_api_result(save_fn(name=save_name)))
    return None


async def save_sampler_checkpoint(training_client: Any, save_name: str) -> str | None:
    save_fn = getattr(training_client, "save_weights_for_sampler_async", None)
    if callable(save_fn):
        return extract_api_path(await resolve_api_result_async(save_fn(name=save_name)))
    save_fn = getattr(training_client, "save_weights_for_sampler", None)
    if callable(save_fn):
        return extract_api_path(resolve_api_result(save_fn(name=save_name)))
    return None


async def save_weights_and_get_sampling_client(training_client: Any, name: str) -> Any:
    save_fn = getattr(training_client, "save_weights_and_get_sampling_client_async", None)
    sync_save_fn = None
    if not callable(save_fn):
        sync_save_fn = getattr(training_client, "save_weights_and_get_sampling_client", None)
        if not callable(sync_save_fn):
            raise RuntimeError("Training client must expose save_weights_and_get_sampling_client")
    for attempt in range(1, SAMPLER_EXPORT_MAX_ATTEMPTS + 1):
        try:
            if callable(save_fn):
                return await resolve_api_result_async(save_fn(name=name))
            return resolve_api_result(sync_save_fn(name=name))
        except Exception as exc:
            if attempt >= SAMPLER_EXPORT_MAX_ATTEMPTS or not is_retryable_sampler_export_error(exc):
                raise
            print(
                f">> sampler_export_retry name={name} attempt={attempt}/{SAMPLER_EXPORT_MAX_ATTEMPTS} "
                f"wait_seconds={SAMPLER_EXPORT_RETRY_DELAY_SECONDS:.1f}",
                flush=True,
            )
            await asyncio.sleep(SAMPLER_EXPORT_RETRY_DELAY_SECONDS)


# ===== CLI =====


@dataclass(frozen=True)
class EvalConfig:
    num_samples: int
    temperature: float
    top_p: float
    top_k: int
    max_tokens: int


# Qwen/Qwen3-30B-A3B-Instruct-2507 on this harness advertises a 32768 token context limit.
EVAL_MAX_MODEL_LEN = 32768


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run eval-first OPSD-AIME on MinT.")
    parser.add_argument("--train-data", default=str(DEFAULT_TRAIN_DATA_PATH))
    parser.add_argument("--eval-data", default="")
    parser.add_argument("--train-eval-data", default=str(DEFAULT_TRAIN_EVAL_DATA_PATH))
    parser.add_argument("--log-path", default=str(DEFAULT_LOG_PATH))
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--teacher-model", default="")
    parser.add_argument(
        "--teacher-strategy",
        choices=("fixed", "dynamic"),
        default="fixed",
        help="Teacher policy source. `fixed` uses --teacher-model or --base-model for the whole run; "
        "`dynamic` reuses the step-local exported student sampler as teacher.",
    )
    parser.add_argument("--teacher-reason-first", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--teacher-reason-max-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--eval-num-samples", type=int, default=32)
    parser.add_argument("--train-eval-num-samples", type=int, default=16)
    parser.add_argument("--eval-temperature", type=float, default=0.6)
    parser.add_argument("--eval-top-p", type=float, default=0.95)
    parser.add_argument("--eval-top-k", type=int, default=-1)
    parser.add_argument("--eval-max-tokens", type=int, default=32768)
    parser.add_argument("--max-concurrent-requests", type=int, default=128)
    parser.add_argument("--mint-timeout", type=float, default=180.0)
    parser.add_argument("--client-create-timeout", type=float, default=180.0)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--grad-clip", type=float, default=0.1)
    parser.add_argument("--train-steps", type=int, default=100)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--train-max-tokens", type=int, default=1024)
    parser.add_argument("--train-temperature", type=float, default=1.1)
    parser.add_argument("--train-top-p", type=float, default=0.95)
    parser.add_argument("--train-top-k", type=int, default=20)
    parser.add_argument(
        "--rollout-filter-mode",
        choices=("none", "correct_only"),
        default="none",
        help="Optional sequence-level filter applied after grading the sampled final answer. "
        "`none` keeps vanilla OPSD behavior; `correct_only` drops incorrect sampled rollouts before the optimizer step.",
    )
    parser.add_argument(
        "--advantage-neg-scale",
        type=float,
        default=1.0,
        help="Scale factor applied to negative per-token advantages before the optimizer step. "
        "1.0 keeps vanilla OPSD; values < 1.0 reduce gradient variance from teacher-student disagreement tokens "
        "(soft AOPD approximation).",
    )
    parser.add_argument(
        "--incorrect-advantage-scale",
        type=float,
        default=1.0,
        help="Scale factor applied to all per-token advantages for rollouts whose final answer is incorrect. "
        "1.0 keeps vanilla OPSD; 0.0 is equivalent to --rollout-filter-mode correct_only; "
        "intermediate values (e.g. 0.3) implement OGLS-style outcome-guided advantage scaling.",
    )
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument(
        "--adaptive-lr-mode",
        choices=["none", "batch_size_aware"],
        default="none",
        help="Per-step learning-rate adaptation. 'none' keeps the fixed --learning-rate every step. "
        "'batch_size_aware' scales the per-step lr by the retained-datum fraction (kept/full batch) "
        "after rollout filtering, so steps that keep few datums take a proportionally smaller step. "
        "The scale is clamped to [--adaptive-lr-min-scale, 1.0], so it only ever reduces lr on thin steps.",
    )
    parser.add_argument(
        "--adaptive-lr-min-scale",
        type=float,
        default=0.5,
        help="Lower clamp for --adaptive-lr-mode batch_size_aware. The per-step lr scale is "
        "max(min_scale, kept/full); 0.5 means lr never drops below half of --learning-rate.",
    )
    parser.add_argument("--train-metrics-every", type=int, default=1)
    parser.add_argument("--train-print-every", type=int, default=1)
    parser.add_argument("--load-checkpoint-path", default="")
    return parser.parse_args(argv)


def require_eval_data_arg(raw: str, *, dry_run: bool) -> str:
    eval_data_arg = str(raw).strip()
    if eval_data_arg:
        return eval_data_arg
    if dry_run:
        raise RuntimeError("--eval-data is required for --dry-run")
    raise RuntimeError("--eval-data is required")


def parse_eval_data_arg(raw: str) -> list[tuple[str, Path]]:
    if not raw.strip():
        return []
    sources: list[tuple[str, Path]] = []
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" in entry:
            name, path_str = entry.split(":", 1)
            name = name.strip()
            path_str = path_str.strip()
        else:
            path_str = entry
            name = Path(path_str).stem
        path = Path(path_str)
        if not path.exists():
            raise RuntimeError(f"eval data not found at {path}")
        sources.append((name, path))
    if not sources:
        raise RuntimeError("--eval-data did not contain any usable entries")
    seen: set[str] = set()
    for name, _ in sources:
        if name in seen:
            raise RuntimeError(f"Duplicate eval dataset name in --eval-data: {name}")
        seen.add(name)
    return sources


def build_eval_config(args: argparse.Namespace, *, for_train_eval: bool) -> EvalConfig:
    num_samples = int(args.train_eval_num_samples) if for_train_eval and int(args.train_eval_num_samples) > 0 else int(args.eval_num_samples)
    if num_samples <= 0:
        raise RuntimeError(f"eval num_samples must be positive, got {num_samples}")
    return EvalConfig(
        num_samples=num_samples,
        temperature=float(args.eval_temperature),
        top_p=float(args.eval_top_p),
        top_k=int(args.eval_top_k),
        max_tokens=max(int(args.eval_max_tokens), 1),
    )


# ===== Infrastructure helpers =====


class TeeStream:
    def __init__(self, *streams: Any) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()

    def isatty(self) -> bool:
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)


def prepare_run_dir(log_path: Path) -> Path:
    """Create run directory; symlink artifacts/smoke/latest for smoke runs only."""
    log_path.mkdir(parents=True, exist_ok=True)
    if "smoke" in log_path.name:
        smoke_dir = log_path.resolve().parent
        if smoke_dir.name != "smoke":
            smoke_dir = EXPERIMENT_DIR / "artifacts" / "smoke"
            smoke_dir.mkdir(parents=True, exist_ok=True)
        latest = smoke_dir / "latest"
        try:
            if latest.is_symlink() or latest.is_file():
                latest.unlink()
            elif latest.exists():
                shutil.rmtree(latest)
            latest.symlink_to(log_path.resolve(), target_is_directory=True)
        except FileNotFoundError:
            pass
    return log_path


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise RuntimeError(f"Missing JSONL file: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise RuntimeError(f"Expected object at {path}:{line_no}")
            rows.append(obj)
    return rows


def load_existing_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    return load_jsonl(path)


def load_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() != ".jsonl":
        raise RuntimeError(f"Unsupported data format for {path}; expected .jsonl")
    return load_jsonl(path)


def scalar_metric_items(metrics: dict[str, Any]) -> dict[str, float]:
    scalars: dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, bool):
            continue
        try:
            scalars[key] = float(value)
        except (TypeError, ValueError):
            continue
    return scalars


def emit_metric_lines(metrics: dict[str, Any], *, marker: str = "METRIC") -> None:
    for name, value in scalar_metric_items(metrics).items():
        print(f"{marker} {name}={value:.4f}")


def eval_metric_prefix(name: str) -> str:
    prefix = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if not prefix:
        raise RuntimeError(f"Eval dataset name must contain letters or digits: {name!r}")
    return prefix


def emit_named_eval_metric_lines(metrics_by_name: dict[str, dict[str, Any]], *, skip_name: str | None = None) -> None:
    for eval_name, metrics in metrics_by_name.items():
        if skip_name is not None and eval_name == skip_name:
            continue
        prefix = eval_metric_prefix(eval_name)
        emit_metric_lines({f"{prefix}_{k}": v for k, v in scalar_metric_items(metrics).items()})


def pick_first(row: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = row.get(key)
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return None


def extract_row_id(row: dict[str, Any], *, fallback: str = "") -> str:
    value = pick_first(row, "id", "ID", "example_id")
    if value is None:
        return fallback
    return str(value).strip()


def audit_overlap(train_ids: list[str] | None, eval_ids: list[str]) -> dict[str, Any]:
    if train_ids is None:
        return {
            "train_status": "missing",
            "train_rows": 0,
            "eval_rows": len(eval_ids),
            "overlap_count": 0,
            "overlap_preview": [],
        }
    overlap = sorted(set(train_ids) & set(eval_ids))
    return {
        "train_status": "ok",
        "train_rows": len(train_ids),
        "eval_rows": len(eval_ids),
        "overlap_count": len(overlap),
        "overlap_preview": overlap[:10],
    }


def optional_git_provenance(repo_subdir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        head = subprocess.run(
            ["git", "-C", str(repo_subdir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if head.returncode == 0 and head.stdout.strip():
            out["git_commit"] = head.stdout.strip()
        st = subprocess.run(
            ["git", "-C", str(repo_subdir), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if st.returncode == 0:
            out["git_worktree_dirty"] = bool(st.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def collect_run_artifacts(
    log_path: Path,
    *,
    include_append_streams: bool,
) -> dict[str, dict[str, str]]:
    artifacts: dict[str, dict[str, str]] = {}
    eval_artifacts: dict[str, str] = {}
    train_artifacts: dict[str, str] = {}
    eval_dir = log_path / "eval"
    train_dir = log_path / "train"

    for artifact_name, path in (
        ("examples", eval_dir / "examples.jsonl"),
        ("predictions", eval_dir / "predictions.jsonl"),
        ("metrics", eval_dir / "metrics.json"),
    ):
        if path.is_file():
            eval_artifacts[artifact_name] = str(path)

    if include_append_streams:
        for artifact_name, path, target in (
            ("periodic", eval_dir / "periodic.jsonl", eval_artifacts),
            ("metrics", train_dir / "metrics.jsonl", train_artifacts),
            ("checkpoints", train_dir / "checkpoints.jsonl", train_artifacts),
            ("batches", train_dir / "batches.jsonl", train_artifacts),
        ):
            if path.is_file() and path.stat().st_size > 0:
                target[artifact_name] = str(path)

    if eval_artifacts:
        artifacts["eval"] = eval_artifacts
    if train_artifacts:
        artifacts["train"] = train_artifacts
    return artifacts


def write_run_metadata(
    log_path: Path,
    args: argparse.Namespace,
    *,
    status: str,
    started_at: float,
    ended_at: float | None = None,
    error: str | None = None,
    include_append_streams: bool = True,
    extra_payload: dict[str, Any] | None = None,
) -> None:
    run_json_path = log_path / "run.json"
    if run_json_path.exists():
        payload = json.loads(run_json_path.read_text(encoding="utf-8"))
    else:
        payload = {}
    payload.update(
        {
            "experiment": EXPERIMENT_DIR.name,
            "status": status,
            "argv": list(sys.argv),
            "command": shlex.join(sys.argv),
            "started_at_unix": started_at,
            "ended_at_unix": ended_at,
            "duration_seconds": round(ended_at - started_at, 1) if ended_at is not None else None,
            "args": vars(args),
            "env": {key: os.environ.get(key) for key in ("MINT_BASE_URL",) if os.environ.get(key)},
            "error": error,
        }
    )
    artifacts = collect_run_artifacts(log_path, include_append_streams=include_append_streams)
    if artifacts:
        payload["artifacts"] = artifacts
    else:
        payload.pop("artifacts", None)
    if extra_payload:
        payload.update(extra_payload)
    payload.update(optional_git_provenance(EXPERIMENT_DIR))
    write_json(run_json_path, payload)


def cached_tokenizer_dir(model_name: str) -> Path | None:
    if "/" not in model_name:
        return None
    hf_home = Path(os.environ.get("HF_HOME", DEFAULT_HF_HOME)).expanduser()
    hub_roots = [hf_home if hf_home.name == "hub" else hf_home / "hub"]
    if hf_home.name != "hub" and not (hf_home.name == "huggingface" and hf_home.parent.name == ".cache"):
        hub_roots.append(hf_home / ".cache" / "huggingface" / "hub")
    org, repo = model_name.split("/", 1)

    def has_tokenizer_files(path: Path) -> bool:
        if not path.is_dir():
            return False
        files = {f.name for f in path.iterdir() if f.is_file()}
        if "tokenizer_config.json" not in files:
            return False
        return "tokenizer.json" in files or {"vocab.json", "merges.txt"}.issubset(files)

    seen_roots: set[Path] = set()
    for hub_root in hub_roots:
        if hub_root in seen_roots:
            continue
        seen_roots.add(hub_root)
        repo_dir = hub_root / f"models--{org.replace('/', '--')}--{repo.replace('/', '--')}"
        snapshots_dir = repo_dir / "snapshots"
        if not snapshots_dir.exists():
            continue
        candidates = sorted((p for p in snapshots_dir.iterdir() if has_tokenizer_files(p)), reverse=True)
        if candidates:
            return candidates[0]
    return None


def get_tokenizer(client: Any | None, model_name: str) -> Any:
    if is_sampler_model_path(model_name) and client is not None:
        fn = getattr(client, "get_tokenizer", None)
        if callable(fn):
            return fn()
    cache_dir = cached_tokenizer_dir(model_name)
    if cache_dir is not None:
        print(f"@@ tokenizer_cache model={model_name} path={cache_dir}")
        return AutoTokenizer.from_pretrained(str(cache_dir), fast=True, local_files_only=True)
    if client is not None:
        fn = getattr(client, "get_tokenizer", None)
        if callable(fn):
            return fn()
    return AutoTokenizer.from_pretrained(model_name, fast=True)


def preview_text(text: str | None, limit: int = 72) -> str:
    if text is None:
        return "<none>"
    compact = WHITESPACE_RE.sub(" ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[: max(limit - 3, 1)] + "..."


def prepare_run_artifact_streams(log_path: Path, *, resume_checkpoint: dict[str, Any] | None) -> None:
    if resume_checkpoint is not None:
        return
    log_path.mkdir(parents=True, exist_ok=True)
    for relative_path in (
        Path("eval/periodic.jsonl"),
        Path("train/checkpoints.jsonl"),
        Path("train/metrics.jsonl"),
        Path("train/batches.jsonl"),
    ):
        path = log_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    for relative_path in (
        Path("eval/examples.jsonl"),
        Path("eval/predictions.jsonl"),
        Path("eval/metrics.json"),
    ):
        path = log_path / relative_path
        if path.exists():
            path.unlink()


# ===== Training helpers =====


def get_last_resumable_checkpoint(log_path: Path) -> dict[str, Any] | None:
    checkpoint_rows = load_existing_jsonl(log_path / "train" / "checkpoints.jsonl")
    resumable_rows = [row for row in checkpoint_rows if str(row.get("state_path") or "").strip()]
    if not resumable_rows:
        return None
    return resumable_rows[-1]


def validate_resume_contract(
    log_path: Path,
    args: argparse.Namespace,
    *,
    resume_checkpoint: dict[str, Any] | None,
) -> None:
    if resume_checkpoint is None:
        return
    run_json_path = log_path / "run.json"
    if not run_json_path.is_file():
        return
    try:
        run_payload = json.loads(run_json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON in {run_json_path}: {exc}") from exc
    prior_args = run_payload.get("args")
    if not isinstance(prior_args, dict):
        return
    current_args = {
        "base_model": args.base_model,
        "teacher_model": args.teacher_model,
        "teacher_strategy": args.teacher_strategy,
        "teacher_reason_first": args.teacher_reason_first,
        "teacher_reason_max_tokens": args.teacher_reason_max_tokens,
        "train_data": args.train_data,
        "eval_data": args.eval_data,
        "train_eval_data": args.train_eval_data,
        "seed": args.seed,
        "rank": args.rank,
        "learning_rate": args.learning_rate,
        "train_steps": args.train_steps,
        "train_batch_size": args.train_batch_size,
        "train_max_tokens": args.train_max_tokens,
        "train_temperature": args.train_temperature,
        "train_top_p": args.train_top_p,
        "train_top_k": args.train_top_k,
        "rollout_filter_mode": args.rollout_filter_mode,
        "advantage_neg_scale": args.advantage_neg_scale,
        "incorrect_advantage_scale": args.incorrect_advantage_scale,
        "adaptive_lr_mode": args.adaptive_lr_mode,
        "adaptive_lr_min_scale": args.adaptive_lr_min_scale,
        "eval_every": args.eval_every,
        "save_every": args.save_every,
    }
    mismatches: list[str] = []
    for key, current_value in current_args.items():
        if key not in prior_args:
            continue
        if prior_args[key] != current_value:
            mismatches.append(f"{key}: expected {prior_args[key]!r}, got {current_value!r}")
    if mismatches:
        raise RuntimeError(
            "Automatic same-run resume requires the same run-defining args recorded in "
            f"{run_json_path}: " + "; ".join(mismatches)
        )


def checkpoint_record_completed_steps(record: dict[str, Any]) -> int | None:
    value = record.get("step")
    if isinstance(value, int) and value >= 0:
        return value
    if isinstance(value, float) and value.is_integer() and value >= 0:
        return int(value)
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def keep_sample_for_rollout_filter(sample_record: dict[str, Any], *, mode: str) -> bool:
    if mode == "none":
        return True
    if mode == "correct_only":
        return bool(sample_record.get("correct"))
    raise RuntimeError(f"Unsupported rollout filter mode: {mode}")


def build_state_save_name(base_model: str, log_path: Path) -> str:
    model_slug = re.sub(r"[^a-z0-9]+", "-", base_model.lower()).strip("-")
    output_slug = re.sub(r"[^a-z0-9]+", "-", log_path.name.lower()).strip("-") or "latest"
    return f"{EXPERIMENT_DIR.name}-{output_slug}-{model_slug}-opsd"


def checkpoint_save_names(base_name: str) -> tuple[str, str]:
    return f"{base_name}-state", f"{base_name}-sampler"


def resolve_resume_state(
    resume_checkpoint: dict[str, Any] | None,
    *,
    total_steps: int,
) -> int:
    if resume_checkpoint is None:
        return 0
    start_step = checkpoint_record_completed_steps(resume_checkpoint)
    if start_step is None:
        raise RuntimeError("Resume checkpoint row is missing integer `step`")
    if start_step >= total_steps:
        raise RuntimeError("The latest resumable checkpoint already reached this run's configured total_steps")
    return start_step


def should_record_train_metrics_row(step: int, total_steps: int, every: int, *, has_merged_eval: bool) -> bool:
    if has_merged_eval:
        return True
    cadence = every if every > 0 else 1
    if step == 1:
        return True
    if total_steps > 0 and step == total_steps:
        return True
    return step % cadence == 0


def should_print_train_step(step: int, total_steps: int, every: int) -> bool:
    if every <= 0:
        return False
    if every == 1:
        return True
    if step == 1 or (total_steps > 0 and step == total_steps):
        return True
    return step % every == 0


async def compute_logprobs(client: Any, model_input: Any) -> list[float]:
    fn = getattr(client, "compute_logprobs_async", None)
    if callable(fn):
        payload = await resolve_api_result_async(fn(model_input))
    else:
        fn = getattr(client, "compute_logprobs", None)
        if not callable(fn):
            raise RuntimeError("Client must expose compute_logprobs or compute_logprobs_async")
        payload = await asyncio.to_thread(lambda: resolve_api_result(fn(model_input)))
    if hasattr(payload, "tolist"):
        payload = payload.tolist()
    if isinstance(payload, dict) and "logprobs" in payload:
        payload = payload["logprobs"]
    if not isinstance(payload, list):
        raise RuntimeError(f"Unexpected logprob payload type: {type(payload).__name__}")
    values: list[float] = []
    for index, value in enumerate(payload):
        if value is None:
            if index == 0:
                continue
            raise RuntimeError(f"Unexpected null logprob at position {index}")
        values.append(float(value))
    return values


def align_logprob_sequence(logprobs: list[float], *, target_length: int) -> list[float]:
    if target_length <= 0:
        return []
    if len(logprobs) == target_length:
        return logprobs
    if len(logprobs) == target_length + 1:
        return logprobs[1:]
    if len(logprobs) > target_length:
        return logprobs[-target_length:]
    raise RuntimeError(f"Logprob sequence shorter than target length: got {len(logprobs)}, need {target_length}")


def extract_sequence_tokens_and_logprobs(sample_result: Any) -> tuple[list[int], list[float]]:
    sequences = getattr(sample_result, "sequences", None)
    if isinstance(sequences, list) and sequences:
        seq = sequences[0]
        tokens = getattr(seq, "tokens", None)
        logprobs = getattr(seq, "logprobs", None)
        if tokens is None and isinstance(seq, dict):
            tokens = seq.get("tokens")
        if logprobs is None and isinstance(seq, dict):
            logprobs = seq.get("logprobs")
        if hasattr(tokens, "tolist"):
            tokens = tokens.tolist()
        if hasattr(logprobs, "tolist"):
            logprobs = logprobs.tolist()
        if not isinstance(tokens, list):
            raise RuntimeError(f"Unexpected token container: {type(tokens).__name__}")
        if not isinstance(logprobs, list):
            raise RuntimeError(f"Unexpected logprob container: {type(logprobs).__name__}")
        return [int(token) for token in tokens], [float(lp) for lp in logprobs[: len(tokens)]]
    completion_tokens = getattr(sample_result, "completion_tokens", None)
    raw_logprobs = getattr(sample_result, "logprobs", None)
    if isinstance(completion_tokens, list) and completion_tokens:
        tokens = completion_tokens[0]
        logprobs = raw_logprobs[0] if isinstance(raw_logprobs, list) and raw_logprobs else []
        return [int(token) for token in tokens], [float(lp) for lp in logprobs[: len(tokens)]]
    raise RuntimeError("Sampling result has no usable token/logprob sequences")


# ===== Task-specific helpers =====


def normalize_answer(text: str | int | float | None) -> str:
    value = str(text or "").strip().lower()
    value = STOP_TOKEN_RE.sub("", value)
    value = value.replace("\n", " ")
    for old, new in VERL_NORMALIZE_SUBSTITUTIONS:
        value = value.replace(old, new)
    for expr in VERL_NORMALIZE_REMOVED_EXPRESSIONS:
        value = value.replace(expr, "")
    value = value.replace(",", "")
    value = value.replace(" ", "")
    value = value.strip(".")
    while value.startswith("{") and value.endswith("}") and len(value) >= 2:
        value = value[1:-1].strip()
    return value


def normalize_latex_math_answer(text: str | int | float | None) -> str:
    value = str(text or "").strip()
    value = STOP_TOKEN_RE.sub("", value)
    value = value.replace("$", "")
    value = LATEX_TEXT_WRAPPER_RE.sub(r"\1", value)
    value = value.replace("\\left", "").replace("\\right", "")
    value = re.sub(r"(?i)\b(?:and|or)\b", ",", value)
    value = WHITESPACE_RE.sub("", value)
    value = value.rstrip(".")
    while value.startswith("{") and value.endswith("}") and len(value) >= 2:
        value = value[1:-1].strip()
    return value


def split_top_level_math_parts(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(text):
        if char in "({":
            depth += 1
        elif char in ")}":
            depth = max(depth - 1, 0)
        elif char == "," and depth == 0:
            parts.append(text[start:index].strip())
            start = index + 1
    parts.append(text[start:].strip())
    return [part for part in parts if part]


def looks_like_multi_answer(text: str | int | float | None) -> bool:
    parts = split_top_level_math_parts(normalize_latex_math_answer(text))
    if len(parts) <= 1:
        return False
    return not all(part.lstrip("+-").isdigit() for part in parts)


class LatexMathParser:
    def __init__(self, text: str):
        self.tokens = self._tokenize(text)
        self.index = 0

    @staticmethod
    def _tokenize(text: str) -> list[tuple[str, str]]:
        tokens: list[tuple[str, str]] = []
        index = 0
        while index < len(text):
            char = text[index]
            if char.isspace():
                index += 1
                continue
            if text.startswith("\\frac", index):
                tokens.append(("FRAC", "\\frac"))
                index += len("\\frac")
                continue
            if text.startswith("\\sqrt", index):
                tokens.append(("SQRT", "\\sqrt"))
                index += len("\\sqrt")
                continue
            if text.startswith("\\pi", index):
                tokens.append(("PI", "pi"))
                index += len("\\pi")
                continue
            if text.startswith("\\cdot", index):
                tokens.append(("MUL", "*"))
                index += len("\\cdot")
                continue
            if text.startswith("\\times", index):
                tokens.append(("MUL", "*"))
                index += len("\\times")
                continue
            if char == "π":
                tokens.append(("PI", "pi"))
                index += 1
                continue
            if char.isdigit() or (char == "." and index + 1 < len(text) and text[index + 1].isdigit()):
                start = index
                index += 1
                while index < len(text) and (text[index].isdigit() or text[index] == "."):
                    index += 1
                tokens.append(("NUMBER", text[start:index]))
                continue
            if char.isalpha():
                start = index
                index += 1
                while index < len(text) and text[index].isalpha():
                    index += 1
                tokens.append(("NAME", text[start:index].lower()))
                continue
            token_map = {
                "+": ("PLUS", char),
                "-": ("MINUS", char),
                "*": ("MUL", char),
                "/": ("DIV", char),
                "^": ("POW", char),
                "!": ("FACT", char),
                "(": ("LPAREN", char),
                ")": ("RPAREN", char),
                "{": ("LBRACE", char),
                "}": ("RBRACE", char),
                ",": ("COMMA", char),
            }
            mapped = token_map.get(char)
            if mapped is None:
                raise ValueError(f"Unsupported math token: {char!r}")
            tokens.append(mapped)
            index += 1
        tokens.append(("EOF", ""))
        return tokens

    def _current(self) -> tuple[str, str]:
        return self.tokens[self.index]

    def _advance(self) -> tuple[str, str]:
        token = self.tokens[self.index]
        self.index += 1
        return token

    def _consume(self, kind: str) -> tuple[str, str]:
        token = self._current()
        if token[0] != kind:
            raise ValueError(f"Expected {kind}, got {token[0]}")
        return self._advance()

    def _starts_atom(self) -> bool:
        return self._current()[0] in {"NUMBER", "PI", "NAME", "FRAC", "SQRT", "LPAREN", "LBRACE"}

    def parse(self) -> float | int:
        value = self._parse_expression()
        if self._current()[0] != "EOF":
            raise ValueError(f"Unexpected trailing token: {self._current()[0]}")
        return value

    def _parse_expression(self) -> float | int:
        value = self._parse_term()
        while self._current()[0] in {"PLUS", "MINUS"}:
            op = self._advance()[0]
            rhs = self._parse_term()
            value = value + rhs if op == "PLUS" else value - rhs
        return value

    def _parse_term(self) -> float | int:
        value = self._parse_power()
        while True:
            kind = self._current()[0]
            if kind == "MUL":
                self._advance()
                value *= self._parse_power()
                continue
            if kind == "DIV":
                self._advance()
                denominator = self._parse_power()
                value /= denominator
                continue
            if self._starts_atom():
                value *= self._parse_power()
                continue
            return value

    def _parse_power(self) -> float | int:
        value = self._parse_unary()
        if self._current()[0] == "POW":
            self._advance()
            exponent = self._parse_power()
            value = value**exponent
        return value

    def _parse_unary(self) -> float | int:
        kind = self._current()[0]
        if kind == "PLUS":
            self._advance()
            return self._parse_unary()
        if kind == "MINUS":
            self._advance()
            return -self._parse_unary()
        return self._parse_postfix()

    def _parse_postfix(self) -> float | int:
        value = self._parse_atom()
        while self._current()[0] == "FACT":
            self._advance()
            rounded = int(round(value))
            if rounded < 0 or not math.isclose(float(value), float(rounded), rel_tol=0.0, abs_tol=1e-9):
                raise ValueError("Factorial requires a non-negative integer")
            value = math.factorial(rounded)
        return value

    def _parse_group(self) -> float | int:
        opening = self._current()[0]
        if opening == "LPAREN":
            closing = "RPAREN"
        elif opening == "LBRACE":
            closing = "RBRACE"
        else:
            raise ValueError(f"Expected group start, got {opening}")
        self._advance()
        value = self._parse_expression()
        self._consume(closing)
        return value

    def _parse_atom(self) -> float | int:
        kind, value = self._current()
        if kind == "NUMBER":
            self._advance()
            return float(value) if "." in value else int(value)
        if kind == "PI":
            self._advance()
            return math.pi
        if kind == "NAME":
            if value == "pi":
                self._advance()
                return math.pi
            if value == "sqrt":
                self._advance()
                return math.sqrt(self._parse_group())
            raise ValueError(f"Unsupported math name: {value}")
        if kind == "FRAC":
            self._advance()
            numerator = self._parse_group()
            denominator = self._parse_group()
            return numerator / denominator
        if kind == "SQRT":
            self._advance()
            return math.sqrt(self._parse_group())
        if kind in {"LPAREN", "LBRACE"}:
            return self._parse_group()
        raise ValueError(f"Unexpected math token: {kind}")


def try_parse_latex_math_expression(text: str | int | float | None) -> float | int | None:
    normalized = normalize_latex_math_answer(text)
    if not normalized:
        return None
    try:
        return LatexMathParser(normalized).parse()
    except Exception:
        return None


def math_values_equal(left: float | int, right: float | int) -> bool:
    if isinstance(left, int) and isinstance(right, int):
        return left == right
    return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-9)


def math_expression_part_equal(left: str, right: str) -> bool:
    if normalize_latex_math_answer(left) == normalize_latex_math_answer(right):
        return True
    left_value = try_parse_latex_math_expression(left)
    right_value = try_parse_latex_math_expression(right)
    if left_value is None or right_value is None:
        return False
    return math_values_equal(left_value, right_value)


def math_expression_answers_equal(predicted: str | int | float | None, ground_truth: str | int | float | None) -> bool:
    predicted_text = normalize_latex_math_answer(predicted)
    ground_truth_text = normalize_latex_math_answer(ground_truth)
    if not predicted_text or not ground_truth_text:
        return False
    predicted_parts = split_top_level_math_parts(predicted_text)
    ground_truth_parts = split_top_level_math_parts(ground_truth_text)
    if len(predicted_parts) != len(ground_truth_parts):
        return False
    if len(predicted_parts) == 1:
        return math_expression_part_equal(predicted_parts[0], ground_truth_parts[0])
    remaining = list(ground_truth_parts)
    for predicted_part in predicted_parts:
        for index, expected_part in enumerate(remaining):
            if math_expression_part_equal(predicted_part, expected_part):
                remaining.pop(index)
                break
        else:
            return False
    return not remaining


def extract_boxed_answer(text: str) -> str | None:
    last_start = text.rfind("\\boxed")
    if last_start < 0:
        return None
    brace_start = text.find("{", last_start)
    if brace_start < 0:
        return None
    depth = 0
    for index in range(brace_start, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start + 1 : index].strip()
    return None


def parse_final_answer(text: str) -> str | None:
    boxed = extract_boxed_answer(text)
    if boxed:
        return boxed
    line_matches = ANSWER_LINE_RE.findall(text)
    if line_matches:
        return line_matches[-1].strip()
    cleaned = STOP_TOKEN_RE.sub("", text).strip()
    if not cleaned:
        return None
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if not lines:
        return None
    tail = lines[-1]
    if tail.startswith("\\(") and tail.endswith("\\)"):
        tail = tail[2:-2].strip()
    return tail or None


def grade_math_answer(predicted: str | None, ground_truth: str | int | float | None) -> bool:
    if predicted is None:
        return False
    if math_expression_answers_equal(predicted, ground_truth):
        return True
    if looks_like_multi_answer(predicted) or looks_like_multi_answer(ground_truth):
        return False
    return normalize_answer(predicted) == normalize_answer(ground_truth)


def build_student_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    problem = str(pick_first(row, "question", "Problem") or "").strip()
    if not problem:
        raise RuntimeError("Missing problem/question text")
    return [{"role": "user", "content": STUDENT_PROMPT_TEMPLATE.format(problem=problem)}]


def build_teacher_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    problem = str(pick_first(row, "question", "Problem") or "").strip()
    solution = str(pick_first(row, "solution", "Solution") or "").strip()
    if not problem:
        raise RuntimeError("Missing problem/question text")
    if not solution:
        raise RuntimeError("OPSD train row is missing reference solution")
    return [
        {
            "role": "user",
            "content": TEACHER_PROMPT_TEMPLATE.format(problem=problem, solution=solution),
        }
    ]


def build_teacher_reasoning_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    problem = str(pick_first(row, "question", "Problem") or "").strip()
    solution = str(pick_first(row, "solution", "Solution") or "").strip()
    if not problem:
        raise RuntimeError("Missing problem/question text")
    if not solution:
        raise RuntimeError("OPSD train row is missing reference solution")
    return [
        {
            "role": "user",
            "content": (
                f"Problem: {problem}\n\n"
                f"Here is a correct reasoning to this problem:"
                f"=== Reference Reasoning Start ===\n"
                f"{solution}\n"
                f"=== Reference Reasoning End ===\n\n"
                f"{TEACHER_REASON_FIRST_PROMPT}"
            ),
        }
    ]


def build_generation_prompt_tokens(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    enable_thinking: bool | None = None,
) -> list[int]:
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn):
        try:
            kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
            if enable_thinking is not None:
                kwargs["enable_thinking"] = enable_thinking
            tokens = apply_fn(messages, **kwargs)
        except TypeError:
            tokens = apply_fn(messages, tokenize=True, add_generation_prompt=True)
        if hasattr(tokens, "input_ids"):
            tokens = tokens.input_ids
        elif isinstance(tokens, dict) and "input_ids" in tokens:
            tokens = tokens["input_ids"]
        if hasattr(tokens, "tolist"):
            tokens = tokens.tolist()
        if isinstance(tokens, list) and tokens and isinstance(tokens[0], list):
            tokens = tokens[0]
        if isinstance(tokens, list):
            return [int(token) for token in tokens]
        raise RuntimeError(f"Unexpected chat template output: {type(tokens).__name__}")
    rendered = "\n\n".join(f"{message['role']}:\n{message['content']}" for message in messages)
    return [int(token) for token in tokenizer.encode(rendered + "\n\nassistant:", add_special_tokens=True)]


def encode_plain_text_tokens(tokenizer: Any, text: str) -> list[int]:
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if hasattr(tokens, "tolist"):
        tokens = tokens.tolist()
    if not isinstance(tokens, list):
        raise RuntimeError(f"Unexpected encode output: {type(tokens).__name__}")
    return [int(token) for token in tokens]


def build_teacher_transition_tokens(tokenizer: Any) -> list[int]:
    transition_text = f"{TEACHER_TRANSITION_PROMPT}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    return encode_plain_text_tokens(tokenizer, transition_text)


def build_eval_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    return build_student_messages(row)


def build_eval_uid(*, eval_name: str, dataset_name: str, example_id: str) -> str:
    return f"{eval_name}:{dataset_name}:{example_id}"


def eval_example_artifact_row(
    row: dict[str, Any],
    *,
    messages: list[dict[str, str]],
    example_id: str,
    eval_name: str = "final",
) -> dict[str, Any]:
    dataset_name = str(row.get("_dataset_name") or "eval")
    return {
        "eval_uid": build_eval_uid(eval_name=eval_name, dataset_name=dataset_name, example_id=example_id),
        "eval_name": eval_name,
        "dataset_name": dataset_name,
        "example_id": example_id,
        "source_eval_data": str(row.get("_source_eval_data") or ""),
        "source_index": int(row.get("_source_index") or 0),
        "messages": messages,
        "eval_row": {key: value for key, value in row.items() if not str(key).startswith("_")},
    }


def prediction_artifact_rows(predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: value for key, value in prediction.items() if not str(key).startswith("_")} for prediction in predictions]


def build_train_batch_trace_record(batch_rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "num_rows": len(batch_rows),
        "rows": [
            {
                "id": extract_row_id(row),
                "question_preview": preview_text(str(pick_first(row, "question", "Problem") or ""), 120),
                "answer": str(pick_first(row, "answer", "Answer") or ""),
            }
            for row in batch_rows[:DEFAULT_BATCH_PROMPT_RECORD_LIMIT]
        ],
    }


def split_eval_metric_name(dataset_name: str) -> str:
    normalized = dataset_name.lower()
    if normalized.startswith("aime"):
        return f"eval_mean_{normalized}"
    return f"eval_mean_{eval_metric_prefix(dataset_name)}"


def is_aime_eval_dataset(dataset_name: str) -> bool:
    return dataset_name.strip().lower().startswith("aime")


def aggregate_eval_metrics(
    metrics_by_name: dict[str, dict[str, Any]],
    *,
    eval_config: EvalConfig,
) -> dict[str, Any]:
    pass_metric_name = pass_metric_name_for(int(eval_config.num_samples))
    cons_metric_name = cons_metric_name_for(int(eval_config.num_samples))
    mean_metric_name = mean_metric_name_for(int(eval_config.num_samples))
    total_selected_examples = sum(int(item.get("eval_num_examples", 0)) for item in metrics_by_name.values())
    aime_metric_items = [
        (name, item) for name, item in metrics_by_name.items() if is_aime_eval_dataset(name)
    ]
    aggregate_items = aime_metric_items or list(metrics_by_name.items())
    total_examples = sum(int(item.get("eval_num_examples", 0)) for _, item in aggregate_items)
    correct_total = sum(
        float(item.get("eval_accuracy", 0.0)) * float(item.get("eval_num_examples", 0))
        for _, item in aggregate_items
    )
    format_total = sum(
        float(item.get("final_answer_format_success", 0.0)) * float(item.get("eval_num_examples", 0))
        for _, item in aggregate_items
    )
    metrics: dict[str, Any] = {
        "eval_accuracy": correct_total / total_examples if total_examples else 0.0,
        "final_answer_format_success": format_total / total_examples if total_examples else 0.0,
        "eval_num_examples": total_examples,
        "eval_total_num_examples": total_selected_examples,
        "eval_num_samples": int(eval_config.num_samples),
    }
    for name in (pass_metric_name, cons_metric_name, mean_metric_name):
        metrics[name] = (
            sum(
                float(item.get(name, 0.0)) * float(item.get("eval_num_examples", 0.0))
                for _, item in aggregate_items
            )
            / total_examples
            if total_examples
            else 0.0
        )
    for dataset_name, dataset_metrics in metrics_by_name.items():
        metrics[split_eval_metric_name(dataset_name)] = float(dataset_metrics[mean_metric_name])
    if aime_metric_items and len(aime_metric_items) != len(metrics_by_name):
        metrics["eval_aggregate_scope"] = "aime_only"
    elif aime_metric_items:
        metrics["eval_aggregate_scope"] = "aime"
    else:
        metrics["eval_aggregate_scope"] = "all_selected_datasets"
    return metrics


def final_answer_vote_key(answer: str | None) -> str:
    if answer is None:
        return "__missing__"
    normalized = normalize_answer(answer)
    return normalized if normalized else "__missing__"


def consensus_answer(parsed_answers: list[str | None]) -> str | None:
    if not parsed_answers:
        return None
    counts: dict[str, int] = {}
    representative: dict[str, str | None] = {}
    order: list[str] = []
    for answer in parsed_answers:
        key = final_answer_vote_key(answer)
        if key not in counts:
            counts[key] = 0
            representative[key] = answer
            order.append(key)
        counts[key] += 1
    best_key = max(order, key=lambda key: counts[key])
    return representative[best_key]


def pass_metric_name_for(num_samples: int) -> str:
    return f"pass@{num_samples}"


def cons_metric_name_for(num_samples: int) -> str:
    return f"cons@{num_samples}"


def mean_metric_name_for(num_samples: int) -> str:
    return f"mean@{num_samples}"


# ===== Task-specific adapters =====


def normalize_train_rows(path: Path) -> list[dict[str, Any]]:
    rows = load_rows(path)
    normalized: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        item = dict(row)
        item["id"] = extract_row_id(item, fallback=f"{path.stem}-{index:06d}")
        item["question"] = str(pick_first(item, "question", "Problem") or "").strip()
        item["answer"] = str(pick_first(item, "answer", "Answer") or "").strip()
        item["solution"] = str(pick_first(item, "solution", "Solution") or "").strip()
        if not item["question"]:
            raise RuntimeError(f"Train row {index} in {path} is missing question text")
        if not item["answer"]:
            raise RuntimeError(f"Train row {index} in {path} is missing answer")
        if not item["solution"]:
            raise RuntimeError(f"Train row {index} in {path} is missing solution")
        normalized.append(item)
    if not normalized:
        raise RuntimeError(f"Empty train data: {path}")
    return normalized


def normalize_eval_rows(eval_specs: list[tuple[str, Path]], *, eval_limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset_name, path in eval_specs:
        dataset_rows = load_rows(path)
        if eval_limit > 0:
            dataset_rows = dataset_rows[:eval_limit]
        for index, row in enumerate(dataset_rows, start=1):
            item = dict(row)
            item["ID"] = extract_row_id(item, fallback=f"{dataset_name}-{index:06d}")
            item["_dataset_name"] = dataset_name
            item["_source_eval_data"] = str(path)
            item["_source_index"] = index
            rows.append(item)
    if not rows:
        raise RuntimeError("No eval rows selected")
    return rows


def shuffled_train_rows_for_step(train_rows: list[dict[str, Any]], *, seed: int, step: int) -> list[dict[str, Any]]:
    shuffled = list(train_rows)
    random.Random(seed + step).shuffle(shuffled)
    return shuffled


def merge_eval_metrics_into_step_record(step_record: dict[str, Any], metrics: dict[str, Any]) -> None:
    for key, value in scalar_metric_items(metrics).items():
        step_record[f"test/{key}"] = value


# ===== Runtime entrypoints =====


def run_dry_run(args: argparse.Namespace, *, eval_rows: list[dict[str, Any]], overlap: dict[str, Any]) -> int:
    preview = build_eval_messages(eval_rows[0])
    print(f"dry_run: eval_rows={len(eval_rows)} train_status={overlap['train_status']}")
    print(f"dry_run: overlap_count={overlap['overlap_count']}")
    print(
        "dry_run: opsd_logging="
        f"train_metrics_every={int(args.train_metrics_every)} "
        f"train_print_every={int(args.train_print_every)} "
        f"batch_prompt_rows_per_step={DEFAULT_BATCH_PROMPT_RECORD_LIMIT} "
        "step_input_trace=train/batches.jsonl"
    )
    print("dry_run: prompt_preview_start")
    print(json.dumps(preview, indent=2, ensure_ascii=False))
    print("dry_run: prompt_preview_end")
    print(f"dry_run: expected_answer={pick_first(eval_rows[0], 'Answer', 'answer')}")
    return 0


async def sample_one_async(
    sampler: Any,
    *,
    prompt_tokens: list[int],
    num_samples: int,
    sampling_params: Any,
) -> Any:
    sample_fn = require_async_method(sampler, "sample_async", "MinT sampling client")
    prompt = types.ModelInput.from_ints(tokens=prompt_tokens)
    for attempt in range(1, SAMPLE_REQUEST_MAX_ATTEMPTS + 1):
        try:
            return await resolve_api_result_async(
                await sample_fn(
                    prompt=prompt,
                    num_samples=num_samples,
                    sampling_params=sampling_params,
                )
            )
        except Exception as exc:
            if attempt >= SAMPLE_REQUEST_MAX_ATTEMPTS or not is_retryable_sampler_sample_error(exc):
                raise
            wait_seconds = SAMPLE_REQUEST_RETRY_DELAY_SECONDS * attempt
            print(
                f">> sampler_sample_retry attempt={attempt}/{SAMPLE_REQUEST_MAX_ATTEMPTS} "
                f"wait_seconds={wait_seconds:.1f} error={compact_text(str(exc), 240)}",
                flush=True,
            )
            await asyncio.sleep(wait_seconds)


async def sample_many_with_semaphore_async(
    sampler: Any,
    sampling_requests: list[tuple[list[int], int, Any]],
    max_concurrent_requests: int,
) -> list[Any]:
    if not sampling_requests:
        return []
    semaphore = asyncio.Semaphore(max(max_concurrent_requests, 1))
    results: list[Any | None] = [None] * len(sampling_requests)

    async def _run(index: int, prompt_tokens: list[int], num_samples: int, sampling_params: Any) -> None:
        async with semaphore:
            results[index] = await sample_one_async(
                sampler,
                prompt_tokens=prompt_tokens,
                num_samples=num_samples,
                sampling_params=sampling_params,
            )

    tasks = [
        asyncio.create_task(_run(index, *request), name=f"opsd_eval_{index}")
        for index, request in enumerate(sampling_requests)
    ]
    try:
        await asyncio.gather(*tasks)
    finally:
        pending = [task for task in tasks if not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
    ordered: list[Any] = []
    for result in results:
        if result is None:
            raise RuntimeError("sample_many_with_semaphore_async completed without a result")
        ordered.append(result)
    return ordered


def _parse_sample_result(
    sample_result: Any,
    tokenizer: Any,
) -> list[tuple[str, str | None]]:
    raw_completions: list[tuple[str, str | None]] = []
    sequences = getattr(sample_result, "sequences", None)
    if isinstance(sequences, list) and sequences:
        for seq in sequences:
            tokens = getattr(seq, "tokens", None)
            if tokens is None and isinstance(seq, dict):
                tokens = seq.get("tokens")
            if hasattr(tokens, "tolist"):
                tokens = tokens.tolist()
            if not isinstance(tokens, list):
                raise RuntimeError(f"Unexpected token container: {type(tokens).__name__}")
            assistant_text = tokenizer.decode([int(token) for token in tokens]).strip()
            raw_completions.append((assistant_text, parse_final_answer(assistant_text)))
    else:
        response_tokens, _ = extract_sequence_tokens_and_logprobs(sample_result)
        assistant_text = tokenizer.decode(response_tokens).strip()
        raw_completions.append((assistant_text, parse_final_answer(assistant_text)))
    return raw_completions


def _build_prediction_row(
    row: dict[str, Any],
    raw_completions: list[tuple[str, str | None]],
    eval_config: EvalConfig,
    index: int,
) -> dict[str, Any]:
    parsed_answers = [parsed for _, parsed in raw_completions]
    expected = pick_first(row, "Answer", "answer")
    correct_counts = sum(1 for parsed in parsed_answers if grade_math_answer(parsed, expected))
    pass_correct = correct_counts > 0
    mean_correct = correct_counts / max(len(parsed_answers), 1)
    consensus = consensus_answer(parsed_answers)
    consensus_correct = grade_math_answer(consensus, expected)
    format_success_count = sum(1 for parsed in parsed_answers if parsed is not None)
    p_name = pass_metric_name_for(int(eval_config.num_samples))
    c_name = cons_metric_name_for(int(eval_config.num_samples))
    m_name = mean_metric_name_for(int(eval_config.num_samples))
    return {
        "id": extract_row_id(row, fallback=f"example-{index}"),
        "dataset_name": str(row.get("_dataset_name") or "eval"),
        "prediction": consensus,
        "assistant_text": raw_completions[0][0],
        "expected": str(expected or ""),
        "correct": consensus_correct,
        "format_success": consensus is not None,
        "num_samples": int(eval_config.num_samples),
        p_name: pass_correct,
        c_name: consensus_correct,
        m_name: mean_correct,
        "sample_predictions": [parsed for _, parsed in raw_completions],
        "sample_texts": [text for text, _ in raw_completions],
        "format_success_count": format_success_count,
        "_raw_assistant_text": raw_completions[0][0],
    }


def compute_eval_metrics(
    predictions: list[dict[str, Any]],
    eval_config: EvalConfig,
) -> dict[str, Any]:
    p_name = pass_metric_name_for(int(eval_config.num_samples))
    c_name = cons_metric_name_for(int(eval_config.num_samples))
    m_name = mean_metric_name_for(int(eval_config.num_samples))
    n = len(predictions)
    return {
        "eval_accuracy": (sum(1 for row in predictions if row.get("correct")) / n) if n else 0.0,
        "final_answer_format_success": (
            sum((row.get("format_success_count", 0) / max(int(row.get("num_samples", 1)), 1)) for row in predictions) / n
        ) if n else 0.0,
        "eval_num_examples": n,
        "eval_num_samples": int(eval_config.num_samples),
        p_name: (sum(1 for row in predictions if row.get(p_name)) / n) if n else 0.0,
        c_name: (sum(1 for row in predictions if row.get(c_name)) / n) if n else 0.0,
        m_name: (sum(float(row.get(m_name, 0.0)) for row in predictions) / n) if n else 0.0,
    }


async def run_eval_single_dataset(
    sampler: Any,
    tokenizer: Any,
    eval_rows: list[dict[str, Any]],
    eval_config: EvalConfig,
    *,
    seed: int,
    max_concurrent_requests: int,
    log_path: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    total = len(eval_rows)
    num_samples = int(eval_config.num_samples)
    semaphore = asyncio.Semaphore(max(max_concurrent_requests, 1))
    sample_results: list[list[Any | None]] = [[None] * num_samples for _ in range(total)]
    sample_done: list[int] = [0] * total
    eval_examples_by_idx: list[dict[str, Any] | None] = [None] * total
    predictions_by_idx: list[dict[str, Any] | None] = [None] * total

    def build_sampling_params(prompt_tokens: list[int], *, row_idx: int, sample_idx: int) -> Any:
        max_tokens = min(int(eval_config.max_tokens), max(EVAL_MAX_MODEL_LEN - len(prompt_tokens), 1))
        return types.SamplingParams(
            max_tokens=max_tokens,
            seed=int(seed) + row_idx * 1000 + sample_idx,
            temperature=float(eval_config.temperature),
            top_p=float(eval_config.top_p),
            top_k=int(eval_config.top_k),
        )

    async def _sample(row_idx: int, sample_idx: int, prompt_tokens: list[int]) -> tuple[int, int]:
        async with semaphore:
            sample_results[row_idx][sample_idx] = await sample_one_async(
                sampler,
                prompt_tokens=prompt_tokens,
                num_samples=1,
                sampling_params=build_sampling_params(prompt_tokens, row_idx=row_idx, sample_idx=sample_idx),
            )
        return row_idx, sample_idx

    tasks = []
    for idx, row in enumerate(eval_rows):
        prompt_tokens = build_generation_prompt_tokens(
            tokenizer,
            build_eval_messages(row),
            enable_thinking=False,
        )
        for s in range(num_samples):
            tasks.append(
                asyncio.create_task(
                    _sample(
                        idx,
                        s,
                        prompt_tokens,
                    ),
                    name=f"opsd_eval_{idx}_s{s}",
                )
            )

    done_rows: set[int] = set()
    completed_row_count = 0
    try:
        for coro in asyncio.as_completed(tasks):
            row_idx, _ = await coro
            sample_done[row_idx] += 1
            if sample_done[row_idx] < num_samples or row_idx in done_rows:
                continue
            done_rows.add(row_idx)
            completed_row_count += 1
            row = eval_rows[row_idx]
            raw_completions: list[tuple[str, str | None]] = []
            for sr in sample_results[row_idx]:
                raw_completions.extend(_parse_sample_result(sr, tokenizer))
            example = eval_example_artifact_row(
                row,
                messages=build_eval_messages(row),
                example_id=extract_row_id(row, fallback=f"example-{row_idx + 1}"),
            )
            pred = _build_prediction_row(row, raw_completions, eval_config, row_idx + 1)
            eval_examples_by_idx[row_idx] = example
            predictions_by_idx[row_idx] = pred
            artifact_pred = {k: v for k, v in pred.items() if not str(k).startswith("_")}
            if log_path is not None:
                eval_dir = log_path / "eval"
                append_jsonl(eval_dir / "examples.jsonl", example)
                append_jsonl(eval_dir / "predictions.jsonl", artifact_pred)
            correct_mark = "Y" if pred.get("correct") else "N"
            dataset = str(row.get("_dataset_name") or "eval")
            print(
                f">> eval {completed_row_count}/{total} id={pred['id']} dataset={dataset} "
                f"correct={correct_mark} prediction={pred.get('prediction')} expected={pred.get('expected')}"
            )
            sys.stdout.flush()
    finally:
        pending = [t for t in tasks if not t.done()]
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    eval_examples = [example for example in eval_examples_by_idx if example is not None]
    predictions = [prediction for prediction in predictions_by_idx if prediction is not None]
    metrics = compute_eval_metrics(predictions, eval_config)
    return eval_examples, prediction_artifact_rows(predictions), metrics


async def run_eval(
    sampler: Any,
    tokenizer: Any,
    eval_rows: list[dict[str, Any]],
    args: argparse.Namespace,
    *,
    eval_config: EvalConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in eval_rows:
        grouped.setdefault(str(row.get("_dataset_name") or "eval"), []).append(row)

    eval_examples: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    metrics_by_name: dict[str, dict[str, Any]] = {}
    for dataset_name, rows in grouped.items():
        dataset_examples, dataset_predictions, dataset_metrics = await run_eval_single_dataset(
            sampler,
            tokenizer,
            rows,
            eval_config,
            seed=int(args.seed),
            max_concurrent_requests=int(args.max_concurrent_requests),
            log_path=None,
        )
        eval_examples.extend(dataset_examples)
        predictions.extend(dataset_predictions)
        metrics_by_name[dataset_name] = dataset_metrics
        key = split_eval_metric_name(dataset_name)
        dataset_metrics = dict(dataset_metrics)
        dataset_metrics[key] = dataset_metrics[mean_metric_name_for(int(eval_config.num_samples))]
        metrics_by_name[dataset_name] = dataset_metrics
    metrics = aggregate_eval_metrics(metrics_by_name, eval_config=eval_config)
    return eval_examples, predictions, metrics, metrics_by_name


def build_eval_progress_payload(
    *,
    eval_name: str,
    completed_datasets: list[str],
    total_datasets: int,
    metrics: dict[str, Any],
    metrics_by_name: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    return {
        "eval_progress": {
            "eval_name": eval_name,
            "completed_datasets": completed_datasets,
            "completed_count": len(completed_datasets),
            "total_datasets": total_datasets,
            "metrics": metrics,
            "metrics_by_name": metrics_by_name,
        }
    }


async def run_eval_with_incremental_updates(
    sampler: Any,
    tokenizer: Any,
    eval_rows: list[dict[str, Any]],
    args: argparse.Namespace,
    *,
    eval_config: EvalConfig,
    log_path: Path,
    started_at: float,
    metadata_status: str,
    include_append_streams: bool,
    eval_name: str,
    metadata_extra_payload: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in eval_rows:
        grouped.setdefault(str(row.get("_dataset_name") or "eval"), []).append(row)

    total_datasets = len(grouped)
    eval_examples: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    metrics_by_name: dict[str, dict[str, Any]] = {}
    completed_datasets: list[str] = []
    final_metrics: dict[str, Any] = {}

    eval_dir = log_path / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("examples.jsonl", "predictions.jsonl"):
        (eval_dir / fname).write_text("", encoding="utf-8")

    for dataset_name, rows in grouped.items():
        dataset_examples, dataset_predictions, dataset_metrics = await run_eval_single_dataset(
            sampler,
            tokenizer,
            rows,
            eval_config,
            seed=int(args.seed),
            max_concurrent_requests=int(args.max_concurrent_requests),
            log_path=log_path,
        )
        eval_examples.extend(dataset_examples)
        predictions.extend(dataset_predictions)
        dataset_metrics = dict(dataset_metrics)
        dataset_metrics[split_eval_metric_name(dataset_name)] = dataset_metrics[mean_metric_name_for(int(eval_config.num_samples))]
        metrics_by_name[dataset_name] = dataset_metrics
        completed_datasets.append(dataset_name)

        metrics = aggregate_eval_metrics(metrics_by_name, eval_config=eval_config)
        final_metrics = metrics

        write_outputs(
            log_path,
            args=args,
            eval_examples=eval_examples,
            predictions=predictions,
            metrics=metrics,
            include_existing_artifacts=include_append_streams,
            extra_payload={
                **metadata_extra_payload,
                **build_eval_progress_payload(
                    eval_name=eval_name,
                    completed_datasets=completed_datasets,
                    total_datasets=total_datasets,
                    metrics=metrics,
                    metrics_by_name=metrics_by_name,
                ),
            },
        )
        write_run_metadata(
            log_path,
            args,
            status=metadata_status,
            started_at=started_at,
            include_append_streams=include_append_streams,
            extra_payload={
                **metadata_extra_payload,
                **build_eval_progress_payload(
                    eval_name=eval_name,
                    completed_datasets=completed_datasets,
                    total_datasets=total_datasets,
                    metrics=metrics,
                    metrics_by_name=metrics_by_name,
                ),
            },
        )

    return eval_examples, predictions, final_metrics, metrics_by_name


async def build_opsd_datum(
    *,
    student_sampling_client: Any,
    teacher_sampling_client: Any,
    tokenizer: Any,
    row: dict[str, Any],
    args: argparse.Namespace,
    sample_seed: int,
) -> tuple[types.Datum, dict[str, Any]] | None:
    student_messages = build_student_messages(row)
    student_prompt_tokens = build_generation_prompt_tokens(
        tokenizer,
        student_messages,
        enable_thinking=False,
    )
    teacher_reasoning_preview = ""
    teacher_reasoning_tokens = 0
    if bool(args.teacher_reason_first):
        teacher_reasoning_messages = build_teacher_reasoning_messages(row)
        teacher_reasoning_prompt_tokens = build_generation_prompt_tokens(
            tokenizer,
            teacher_reasoning_messages,
        )
        teacher_reasoning_result = await sample_one_async(
            teacher_sampling_client,
            prompt_tokens=teacher_reasoning_prompt_tokens,
            num_samples=1,
            sampling_params=types.SamplingParams(
                max_tokens=max(int(args.teacher_reason_max_tokens), 1),
                seed=int(sample_seed),
                temperature=float(args.train_temperature),
                top_p=float(args.train_top_p),
                top_k=int(args.train_top_k),
            ),
        )
        teacher_reasoning_token_ids, _ = extract_sequence_tokens_and_logprobs(teacher_reasoning_result)
        teacher_reasoning_tokens = len(teacher_reasoning_token_ids)
        if teacher_reasoning_token_ids:
            teacher_reasoning_preview = preview_text(tokenizer.decode(teacher_reasoning_token_ids).strip(), 120)
        transition_tokens = build_teacher_transition_tokens(tokenizer)
        teacher_prompt_tokens = teacher_reasoning_prompt_tokens + teacher_reasoning_token_ids + transition_tokens
    else:
        teacher_messages = build_teacher_messages(row)
        teacher_prompt_tokens = build_generation_prompt_tokens(
            tokenizer,
            teacher_messages,
            enable_thinking=True,
        )
    sampling_params = types.SamplingParams(
        max_tokens=max(int(args.train_max_tokens), 1),
        seed=int(sample_seed) + 1,
        temperature=float(args.train_temperature),
        top_p=float(args.train_top_p),
        top_k=int(args.train_top_k),
    )
    sample_result = await sample_one_async(
        student_sampling_client,
        prompt_tokens=student_prompt_tokens,
        num_samples=1,
        sampling_params=sampling_params,
    )
    response_tokens, student_response_logprobs = extract_sequence_tokens_and_logprobs(sample_result)
    if not response_tokens:
        return None
    teacher_full_tokens = teacher_prompt_tokens + response_tokens
    teacher_logprobs = await compute_logprobs(
        teacher_sampling_client,
        types.ModelInput.from_ints(tokens=teacher_full_tokens),
    )
    teacher_response_logprobs = align_logprob_sequence(teacher_logprobs, target_length=len(response_tokens))
    student_response_logprobs = align_logprob_sequence(student_response_logprobs, target_length=len(response_tokens))
    full_student_tokens = student_prompt_tokens + response_tokens
    prefix_len = len(student_prompt_tokens) - 1
    if prefix_len < 0:
        raise RuntimeError("Prompt token prefix is unexpectedly empty")
    padded_logprobs = [0.0] * prefix_len + student_response_logprobs
    neg_scale = float(args.advantage_neg_scale)
    raw_advantages = [
        float(teacher_lp - student_lp)
        for teacher_lp, student_lp in zip(teacher_response_logprobs, student_response_logprobs, strict=True)
    ]
    if neg_scale < 1.0:
        raw_advantages = [a * neg_scale if a < 0.0 else a for a in raw_advantages]
    response_text = tokenizer.decode(response_tokens).strip()
    parsed_answer = parse_final_answer(response_text)
    correct = grade_math_answer(parsed_answer, row["answer"])
    incorrect_scale = float(args.incorrect_advantage_scale)
    if incorrect_scale < 1.0 and not correct:
        raw_advantages = [a * incorrect_scale for a in raw_advantages]
    advantages = [0.0] * prefix_len + raw_advantages
    target_tokens = [0] * prefix_len + response_tokens
    datum = types.Datum(
        model_input=types.ModelInput.from_ints(tokens=full_student_tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": types.TensorData(
                data=[int(value) for value in target_tokens],
                dtype="int64",
                shape=[len(target_tokens)],
            ),
            "logprobs": types.TensorData(
                data=[float(value) for value in padded_logprobs],
                dtype="float32",
                shape=[len(padded_logprobs)],
            ),
            "advantages": types.TensorData(
                data=[float(value) for value in advantages],
                dtype="float32",
                shape=[len(advantages)],
            ),
        },
    )
    mean_advantage = sum(advantages[prefix_len:]) / len(response_tokens)
    return datum, {
        "id": row["id"],
        "teacher_strategy": str(args.teacher_strategy),
        "teacher_reason_first": bool(args.teacher_reason_first),
        "teacher_reasoning_tokens": teacher_reasoning_tokens,
        "teacher_reasoning_preview": teacher_reasoning_preview,
        "question_preview": preview_text(row["question"], 120),
        "prediction": parsed_answer,
        "correct": correct,
        "response_tokens": len(response_tokens),
        "mean_advantage": mean_advantage,
        "assistant_text": response_text,
    }


async def run_train(
    training_client: Any,
    teacher_sampling_client: Any | None,
    tokenizer: Any,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    train_eval_config: EvalConfig,
    args: argparse.Namespace,
    log_path: Path,
) -> dict[str, Any]:
    total_steps = int(args.train_steps)
    batch_size = int(args.train_batch_size)
    if batch_size <= 0:
        raise RuntimeError(f"--train-batch-size must be positive, got {batch_size}")
    if total_steps <= 0:
        raise RuntimeError(f"--train-steps must be positive, got {total_steps}")
    eval_every = int(args.eval_every)
    save_every = int(args.save_every)
    train_metrics_every = int(args.train_metrics_every)
    train_print_every = int(args.train_print_every)
    base_lr = float(args.learning_rate)
    rank = int(args.rank)
    resume_checkpoint = get_last_resumable_checkpoint(log_path)
    start_step = resolve_resume_state(resume_checkpoint, total_steps=total_steps)
    print(
        f"Training: {len(train_rows)} examples, total_steps={total_steps}, batch_size={batch_size}, "
        f"lr={base_lr}, rank={rank}, periodic_eval_rows={len(eval_rows)}, "
        f"train_metrics_every={train_metrics_every}, train_print_every={train_print_every}, "
        f"batch_prompt_rows_per_step={DEFAULT_BATCH_PROMPT_RECORD_LIMIT}"
    )
    if start_step > 0:
        print(f"Resume bookkeeping: start_step={start_step} total_steps={total_steps}")
    if str(args.adaptive_lr_mode) != "none":
        print(
            f"Adaptive lr: mode={args.adaptive_lr_mode} base_lr={base_lr} "
            f"min_scale={float(args.adaptive_lr_min_scale)} (scale = clamp(kept/full, min_scale, 1.0))"
        )

    state_name_prefix = build_state_save_name(args.base_model, log_path)
    train_metrics_path = log_path / "train" / "metrics.jsonl"
    train_batches_path = log_path / "train" / "batches.jsonl"
    train_start = time.time()
    final_train_metrics: dict[str, Any] = {}
    latest_periodic_eval_metrics: dict[str, Any] = {}
    pending_periodic_eval_spec: tuple[int, Any] | None = None
    background_periodic_eval_task: asyncio.Task[tuple[int, dict[str, Any], list[dict[str, Any]]]] | None = None

    async def run_background_periodic_eval(
        step: int,
        periodic_sampler: Any,
    ) -> tuple[int, dict[str, Any], list[dict[str, Any]]]:
        _, periodic_predictions, periodic_eval_metrics, _ = await run_eval(
            periodic_sampler,
            tokenizer,
            eval_rows,
            args,
            eval_config=train_eval_config,
        )
        sample_preds = [
            {
                key: value
                for key, value in prediction.items()
                if key in ("id", "prediction", "correct", "expected", "assistant_text", "dataset_name")
            }
            for prediction in periodic_predictions[:PERIODIC_EVAL_SAMPLE_COUNT]
        ]
        return step, periodic_eval_metrics, sample_preds

    async def start_next_background_periodic_eval_if_idle() -> None:
        nonlocal background_periodic_eval_task, pending_periodic_eval_spec
        if background_periodic_eval_task is not None or pending_periodic_eval_spec is None:
            return
        next_step, next_sampler = pending_periodic_eval_spec
        pending_periodic_eval_spec = None
        print(
            f">> periodic_eval_start step={next_step}/{total_steps} queued_remaining={int(pending_periodic_eval_spec is not None)}",
            flush=True,
        )
        background_periodic_eval_task = asyncio.create_task(
            run_background_periodic_eval(next_step, next_sampler),
            name=f"opsd_periodic_eval_step_{next_step}",
        )

    async def collect_background_periodic_eval_if_done() -> None:
        nonlocal background_periodic_eval_task, latest_periodic_eval_metrics
        if background_periodic_eval_task is None:
            await start_next_background_periodic_eval_if_idle()
            return
        if not background_periodic_eval_task.done():
            return
        finished_step, periodic_eval_metrics, sample_preds = await background_periodic_eval_task
        background_periodic_eval_task = None
        latest_periodic_eval_metrics = periodic_eval_metrics
        proxy_metric_name = mean_metric_name_for(int(periodic_eval_metrics.get("eval_num_samples", 1)))
        append_jsonl(
            log_path / "eval" / "periodic.jsonl",
            {"step": finished_step, **scalar_metric_items(periodic_eval_metrics), "samples": sample_preds},
        )
        emit_metric_lines(periodic_eval_metrics, marker="PROXY_METRIC")
        print(
            f"  Periodic eval at step {finished_step}: {proxy_metric_name}={periodic_eval_metrics.get(proxy_metric_name, 0.0):.4f}",
            flush=True,
        )
        await start_next_background_periodic_eval_if_idle()

    for step in range(start_step + 1, total_steps + 1):
        await collect_background_periodic_eval_if_done()
        if should_print_train_step(step, total_steps, train_print_every):
            print(f">> train_step_start step={step}/{total_steps}", flush=True)
        step_start = time.time()
        shuffled = shuffled_train_rows_for_step(train_rows, seed=int(args.seed), step=step)
        batch_rows = shuffled[:batch_size]
        append_jsonl(train_batches_path, {"step": step, **build_train_batch_trace_record(batch_rows)})
        student_sampling_client = await save_weights_and_get_sampling_client(training_client, name=f"step-{step:06d}")
        step_teacher_sampling_client = (
            student_sampling_client if str(args.teacher_strategy) == "dynamic" else teacher_sampling_client
        )
        if step_teacher_sampling_client is None:
            raise RuntimeError("Teacher sampling client is unexpectedly unavailable")
        max_concurrent = max(int(args.max_concurrent_requests), 1)
        datum_semaphore = asyncio.Semaphore(max_concurrent)
        datum_results: list[tuple[types.Datum, dict[str, Any]] | None] = [None] * len(batch_rows)

        async def _build_one(index: int, row: dict[str, Any]) -> None:
            async with datum_semaphore:
                datum_results[index] = await build_opsd_datum(
                    student_sampling_client=student_sampling_client,
                    teacher_sampling_client=step_teacher_sampling_client,
                    tokenizer=tokenizer,
                    row=row,
                    args=args,
                    sample_seed=int(args.seed) + step * 1000 + index,
                )

        datum_tasks = [
            asyncio.create_task(_build_one(i, row), name=f"opsd_datum_{i}")
            for i, row in enumerate(batch_rows)
        ]
        try:
            await asyncio.gather(*datum_tasks)
        finally:
            pending = [t for t in datum_tasks if not t.done()]
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

        datums: list[types.Datum] = []
        step_samples: list[dict[str, Any]] = []
        filtered_out_samples = 0
        for result in datum_results:
            if result is None:
                continue
            datum, sample_record = result
            step_samples.append(sample_record)
            if keep_sample_for_rollout_filter(sample_record, mode=str(args.rollout_filter_mode)):
                datums.append(datum)
            else:
                filtered_out_samples += 1
        if not datums:
            raise RuntimeError(
                "No valid OPSD datums remained for this training step after applying "
                f"rollout_filter_mode={args.rollout_filter_mode!r}"
            )

        forward_backward_async = require_async_method(training_client, "forward_backward_async", "LoRA training client")
        await resolve_api_result_async(
            await forward_backward_async(datums, loss_fn="importance_sampling")
        )
        optim_step_async = require_async_method(training_client, "optim_step_async", "LoRA training client")
        retained_fraction = len(datums) / len(step_samples)
        if str(args.adaptive_lr_mode) == "batch_size_aware":
            adaptive_lr_scale = max(float(args.adaptive_lr_min_scale), min(1.0, retained_fraction))
        else:
            adaptive_lr_scale = 1.0
        effective_lr = base_lr * adaptive_lr_scale
        optim_step_result = await resolve_api_result_async(
            await optim_step_async(
                build_adam_params(
                    learning_rate=effective_lr,
                    grad_clip_norm=float(args.grad_clip),
                )
            )
        )
        mean_advantage = sum(sample["mean_advantage"] for sample in step_samples) / len(step_samples)
        mean_correct = sum(1.0 for sample in step_samples if sample["correct"]) / len(step_samples)
        mean_response_tokens = sum(sample["response_tokens"] for sample in step_samples) / len(step_samples)
        step_time = time.time() - step_start
        step_record: dict[str, Any] = {
            "step": step,
            "learning_rate": effective_lr,
            "base_learning_rate": base_lr,
            "adaptive_lr_mode": str(args.adaptive_lr_mode),
            "adaptive_lr_scale": round(adaptive_lr_scale, 4),
            "num_sequences": len(datums),
            "rollout_filter_mode": str(args.rollout_filter_mode),
            "advantage_neg_scale": float(args.advantage_neg_scale),
            "incorrect_advantage_scale": float(args.incorrect_advantage_scale),
            "filtered_out_sequences": filtered_out_samples,
            "filtered_out_fraction": filtered_out_samples / len(step_samples),
            "train_mean_advantage": mean_advantage,
            "train_rollout_accuracy": mean_correct,
            "train_mean_response_tokens": mean_response_tokens,
            "step_time_seconds": round(step_time, 3),
            "progress": round(step / total_steps, 4),
            "lora_rank": rank,
        }
        optim_metrics = getattr(optim_step_result, "metrics", None)
        if isinstance(optim_metrics, dict):
            for key, value in optim_metrics.items():
                try:
                    step_record[f"optim/{key}"] = float(value)
                except (TypeError, ValueError):
                    continue

        periodic_eval_triggered = False
        if eval_every > 0 and step % eval_every == 0:
            periodic_sampler = await save_weights_and_get_sampling_client(
                training_client,
                name=f"periodic-eval-{step:06d}",
            )
            periodic_eval_triggered = True
            step_record["periodic_eval_pending"] = 1.0
            replaced_pending = pending_periodic_eval_spec is not None
            pending_periodic_eval_spec = (step, periodic_sampler)
            if replaced_pending:
                step_record["periodic_eval_replaced_pending"] = 1.0
            print(
                f">> periodic_eval_queued step={step}/{total_steps} queued_total="
                f"{int(pending_periodic_eval_spec is not None) + (1 if background_periodic_eval_task is not None else 0)}",
                flush=True,
            )
            await start_next_background_periodic_eval_if_idle()
        if should_record_train_metrics_row(
            step,
            total_steps,
            train_metrics_every,
            has_merged_eval=periodic_eval_triggered,
        ):
            append_jsonl(train_metrics_path, step_record)
        final_train_metrics = step_record

        if save_every > 0 and step % save_every == 0:
            checkpoint_name = f"{state_name_prefix}-step-{step:06d}"
            state_save_name, sampler_save_name = checkpoint_save_names(checkpoint_name)
            state_path = await save_training_state(training_client, state_save_name)
            sampler_path = await save_sampler_checkpoint(training_client, sampler_save_name)
            checkpoint_row = {
                "step": step,
                "completed_steps": step,
                "next_step": min(step + 1, total_steps + 1),
                "name": checkpoint_name,
                "final": False,
            }
            if state_path:
                checkpoint_row["state_path"] = state_path
            if sampler_path:
                checkpoint_row["sampler_path"] = sampler_path
            append_jsonl(log_path / "train" / "checkpoints.jsonl", checkpoint_row)
            print(
                "  Checkpoint at step "
                f"{step}: state_path={checkpoint_row.get('state_path', '')} sampler_path={checkpoint_row.get('sampler_path', '')}"
            )
        await collect_background_periodic_eval_if_done()

    await collect_background_periodic_eval_if_done()
    while background_periodic_eval_task is not None or pending_periodic_eval_spec is not None:
        if background_periodic_eval_task is not None and not background_periodic_eval_task.done():
            await asyncio.wait([background_periodic_eval_task], timeout=60.0)
        await collect_background_periodic_eval_if_done()

    final_state_name, final_sampler_name = checkpoint_save_names(f"{state_name_prefix}-final")
    final_state_path = await save_training_state(training_client, final_state_name)
    final_sampler_path = await save_sampler_checkpoint(training_client, final_sampler_name)
    append_jsonl(
        log_path / "train" / "checkpoints.jsonl",
        {
            "step": total_steps,
            "completed_steps": total_steps,
            "next_step": total_steps + 1,
            "name": f"{state_name_prefix}-final",
            "final": True,
            "state_path": final_state_path or "",
            "sampler_path": final_sampler_path or "",
        },
    )
    return {
        "train_duration_seconds": time.time() - train_start,
        "train_steps": total_steps,
        "train_total_steps": total_steps,
        "final_train_metrics": final_train_metrics,
        "latest_periodic_eval_metrics": latest_periodic_eval_metrics,
        "final_state_path": final_state_path or "",
        "final_sampler_path": final_sampler_path or "",
    }


# ===== Artifact writing =====


def write_outputs(
    log_path: Path,
    *,
    args: argparse.Namespace,
    eval_examples: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    metrics: dict[str, Any],
    extra_payload: dict[str, Any],
    include_existing_artifacts: bool = True,
) -> None:
    eval_dir = log_path / "eval"
    write_jsonl(eval_dir / "examples.jsonl", eval_examples)
    write_jsonl(eval_dir / "predictions.jsonl", predictions)
    write_json(eval_dir / "metrics.json", metrics)
    artifacts = {
        "eval": {
            "examples_path": str(eval_dir / "examples.jsonl"),
            "predictions_path": str(eval_dir / "predictions.jsonl"),
            "metrics_path": str(eval_dir / "metrics.json"),
        }
    }
    if include_existing_artifacts:
        train_dir = log_path / "train"
        if train_dir.exists():
            artifacts["train"] = {
                "metrics_path": str(train_dir / "metrics.jsonl"),
                "checkpoints_path": str(train_dir / "checkpoints.jsonl"),
                "batches_path": str(train_dir / "batches.jsonl"),
            }
    payload = {
        "args": vars(args),
        "base_model": args.base_model,
        "artifacts": artifacts,
        **extra_payload,
    }
    payload.update(optional_git_provenance(EXPERIMENT_DIR))
    write_json(log_path / "run.json", payload)


# ===== Entry point =====


async def main_async(args: argparse.Namespace) -> int:
    if not args.eval_data:
        args.eval_data = DEFAULT_EVAL_DATA
    eval_data_arg = require_eval_data_arg(args.eval_data, dry_run=bool(args.dry_run))
    eval_specs = parse_eval_data_arg(eval_data_arg)
    eval_rows = normalize_eval_rows(eval_specs, eval_limit=int(args.eval_limit))
    final_eval_config = build_eval_config(args, for_train_eval=False)

    train_rows: list[dict[str, Any]] | None = None
    if not args.eval_only:
        train_rows = normalize_train_rows(Path(args.train_data))
    overlap = audit_overlap(
        None if train_rows is None else [row["id"] for row in train_rows],
        [extract_row_id(row) for row in eval_rows],
    )
    if overlap["overlap_count"] > 0:
        raise RuntimeError(f"train/eval overlap detected: {overlap['overlap_preview']}")

    if args.dry_run:
        return run_dry_run(args, eval_rows=eval_rows, overlap=overlap)

    started_at = time.time()
    log_path = prepare_run_dir(Path(args.log_path))
    resume_checkpoint = None if args.eval_only else get_last_resumable_checkpoint(log_path)
    if not args.eval_only:
        validate_resume_contract(log_path, args, resume_checkpoint=resume_checkpoint)
    prepare_run_artifact_streams(log_path, resume_checkpoint=resume_checkpoint)

    console_path = log_path / "console.log"
    console_path.parent.mkdir(parents=True, exist_ok=True)
    with console_path.open("a", encoding="utf-8") as console_handle:
        tee = TeeStream(sys.stdout, console_handle)
        with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
            service_client: Any | None = None
            try:
                metadata_extra_payload: dict[str, Any] = {"overlap": overlap}
                if args.eval_only:
                    metadata_extra_payload["eval_data"] = eval_data_arg
                else:
                    metadata_extra_payload.update(
                        {
                            "train_data": str(args.train_data),
                            "eval_data": eval_data_arg,
                            "train_eval_data": str(args.train_eval_data),
                        }
                    )
                write_run_metadata(
                    log_path,
                    args,
                    status="running",
                    started_at=started_at,
                    include_append_streams=not args.eval_only,
                    extra_payload=metadata_extra_payload,
                )
                service_client = create_service_client(timeout=float(args.mint_timeout))
                tokenizer_client: Any | None = None
                if args.eval_only and is_sampler_model_path(args.base_model):
                    tokenizer_client = await create_sampling_client(service_client, args.base_model)
                tokenizer = get_tokenizer(tokenizer_client, args.base_model)

                if args.eval_only:
                    sampler = await create_sampling_client(service_client, args.base_model)
                    eval_examples, predictions, metrics, metrics_by_name = await run_eval_with_incremental_updates(
                        sampler,
                        tokenizer,
                        eval_rows,
                        args,
                        eval_config=final_eval_config,
                        log_path=log_path,
                        started_at=started_at,
                        metadata_status="running",
                        include_append_streams=False,
                        eval_name="final",
                        metadata_extra_payload=metadata_extra_payload,
                    )
                    emit_metric_lines(metrics)
                    emit_named_eval_metric_lines(metrics_by_name)
                    write_run_metadata(
                        log_path,
                        args,
                        status="completed",
                        started_at=started_at,
                        ended_at=time.time(),
                        include_append_streams=False,
                        extra_payload=metadata_extra_payload,
                    )
                    return 0

                if train_rows is None:
                    raise RuntimeError("Training requires --train-data")
                train_eval_specs = parse_eval_data_arg(str(args.train_eval_data))
                train_eval_rows = normalize_eval_rows(train_eval_specs, eval_limit=0)
                train_eval_config = build_eval_config(args, for_train_eval=True)
                teacher_sampling_client: Any | None = None
                if str(args.teacher_strategy) == "fixed":
                    teacher_model = str(args.teacher_model or args.base_model).strip()
                    teacher_sampling_client = await create_sampling_client(service_client, teacher_model)
                training_client = await asyncio.wait_for(
                    create_training_client(
                        service_client,
                        args,
                        resume_state_path=(str(resume_checkpoint.get("state_path") or "").strip() if resume_checkpoint else None),
                    ),
                    timeout=max(float(args.client_create_timeout), 1.0),
                )
                train_result = await run_train(
                    training_client,
                    teacher_sampling_client,
                    tokenizer,
                    train_rows,
                    train_eval_rows,
                    train_eval_config,
                    args,
                    log_path,
                )
                final_sampler_model = train_result.get("final_sampler_path") or args.base_model
                final_sampler = await create_sampling_client(service_client, str(final_sampler_model))
                final_eval_examples, final_predictions, final_metrics, final_metrics_by_name = await run_eval_with_incremental_updates(
                    final_sampler,
                    tokenizer,
                    eval_rows,
                    args,
                    eval_config=final_eval_config,
                    log_path=log_path,
                    started_at=started_at,
                    metadata_status="running",
                    include_append_streams=True,
                    eval_name="final",
                    metadata_extra_payload={
                        **metadata_extra_payload,
                        "train_summary": train_result,
                        "run_duration_seconds": float(train_result.get("train_duration_seconds", 0.0)),
                    },
                )
                emit_metric_lines(final_metrics)
                emit_named_eval_metric_lines(final_metrics_by_name)
                write_run_metadata(
                    log_path,
                    args,
                    status="completed",
                    started_at=started_at,
                    ended_at=time.time(),
                    include_append_streams=True,
                    extra_payload={
                        **metadata_extra_payload,
                        "train_summary": train_result,
                        "run_duration_seconds": float(train_result.get("train_duration_seconds", 0.0)),
                    },
                )
                return 0
            except Exception as exc:
                write_run_metadata(
                    log_path,
                    args,
                    status="failed",
                    started_at=started_at,
                    ended_at=time.time(),
                    error=str(exc),
                    include_append_streams=not args.eval_only,
                    extra_payload=metadata_extra_payload if "metadata_extra_payload" in locals() else {"overlap": overlap},
                )
                raise
            finally:
                close_service_client_quietly(service_client)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
