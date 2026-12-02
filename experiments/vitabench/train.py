#!/usr/bin/env python3
"""Eval-first VitaBench experiment with official eval-only and a minimal MinT SFT path."""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import re
import requests
import shlex
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

import tinker as mint
from mint import types
from tinker_cookbook import model_info
from tinker_cookbook.renderers import (
    ToolCall,
    TrainOnWhat,
    format_content_as_string,
    get_renderer,
)
from tinker_cookbook.supervised.data import conversation_to_datum
from tinker_cookbook.third_party.openai_compat import (
    openai_messages_to_tinker,
    openai_tools_to_tinker,
)


# ===== Paths and constants =====

EXPERIMENT_DIR = Path(__file__).resolve().parent
DATA_DIR = EXPERIMENT_DIR / "data"
LOCAL_ENV_KEYS = {"MINT_API_KEY", "MINT_BASE_URL", "NOVITA_API_KEY"}
TRANSPORT_ONLY_MODEL_KEYS = {
    "name",
    "base_url",
    "headers",
    "timeout",
    "reference_model",
    "cost_1m_token_dollar",
    "max_input_tokens",
}
OPENAI_COMPATIBLE_REQUEST_KEYS = {
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "seed",
    "reasoning_effort",
    "thinking",
    "stop",
    "frequency_penalty",
    "presence_penalty",
    "response_format",
    "parallel_tool_calls",
}
TINKER_NATIVE_REQUEST_KEYS = {
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "stop",
}
INLINE_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
INLINE_STANDALONE_FUNCTION_BLOCK_RE = re.compile(
    r"<function=[^>\n]+>\s*.*?\s*</function>",
    re.DOTALL,
)
INLINE_FUNCTION_BLOCK_RE = re.compile(
    r"^\s*<function=(?P<name>[^>\n]+)>\s*(?P<body>.*?)\s*</function>\s*$",
    re.DOTALL,
)
INLINE_PARAMETER_RE = re.compile(
    r"<parameter=([^>\n]+)>\s*(.*?)\s*</parameter>",
    re.DOTALL,
)
SUPPORTED_EVAL_SUITES = {"delivery", "instore", "ota", "cross_domain"}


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
    os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


load_local_env(EXPERIMENT_DIR / ".env")
apply_offline_env_defaults()


# ===== Runtime backend compatibility =====

def is_sampler_model_path(model_ref: str) -> bool:
    return model_ref.startswith(("tinker://", "mint://")) and "/sampler_weights/" in model_ref


def create_service_client(*, timeout: float | None = None) -> Any:
    return mint.ServiceClient(
        base_url=os.environ.get("MINT_BASE_URL"),
        timeout=timeout,
    )


_NATIVE_SERVICE_CLIENTS: dict[float | None, Any] = {}
_NATIVE_SAMPLING_CLIENTS: dict[tuple[float | None, str], Any] = {}


def get_cached_service_client(*, timeout: float | None = None) -> Any:
    if timeout not in _NATIVE_SERVICE_CLIENTS:
        _NATIVE_SERVICE_CLIENTS[timeout] = create_service_client(timeout=timeout)
    return _NATIVE_SERVICE_CLIENTS[timeout]


def get_cached_native_sampling_client(
    *, timeout: float | None, model: str
) -> Any:
    cache_key = (timeout, model)
    if cache_key not in _NATIVE_SAMPLING_CLIENTS:
        service_client = get_cached_service_client(timeout=timeout)
        client_kwargs = {"model_path": model} if is_sampler_model_path(model) else {"base_model": model}
        _NATIVE_SAMPLING_CLIENTS[cache_key] = service_client.create_sampling_client(
            **client_kwargs
        )
    return _NATIVE_SAMPLING_CLIENTS[cache_key]


def resolve_api_result(maybe_result: Any) -> Any:
    if hasattr(maybe_result, "result") and callable(maybe_result.result):
        return resolve_api_result(maybe_result.result())
    return maybe_result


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


def cached_tokenizer_dir(model_name: str) -> Path | None:
    if "/" not in model_name:
        return None
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))).expanduser()
    hub_roots = [hf_home if hf_home.name == "hub" else hf_home / "hub"]
    if hf_home.name != "hub" and not (
        hf_home.name == "huggingface" and hf_home.parent.name == ".cache"
    ):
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
        candidates = sorted(
            (p for p in snapshots_dir.iterdir() if has_tokenizer_files(p)),
            reverse=True,
        )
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
        return AutoTokenizer.from_pretrained(
            str(cache_dir), fast=True, local_files_only=True
        )
    if client is not None:
        fn = getattr(client, "get_tokenizer", None)
        if callable(fn):
            return fn()
    if "/" not in model_name:
        raise RuntimeError(
            f"Cannot resolve tokenizer for sampler reference `{model_name}`; expected a client tokenizer or a Hugging Face model id"
        )
    return AutoTokenizer.from_pretrained(model_name, fast=True)


# ===== CLI =====

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the VitaBench experiment.")
    parser.add_argument("--train-data", default=str(DATA_DIR / "train" / "delivery_only.jsonl"), help="Path to training JSONL.")
    parser.add_argument("--eval-data", default="", help="Path to local eval task JSONL.")
    parser.add_argument("--log-path", default=str(EXPERIMENT_DIR / "artifacts" / "latest"))
    parser.add_argument("--base-model", default="Qwen/Qwen3.6-35B-A3B", help="Primary model to evaluate or train.")
    parser.add_argument("--user-model", default="zai-org/glm-5.1", help="Eval manifest user simulator model.")
    parser.add_argument("--evaluator-model", default="zai-org/glm-5.1", help="Eval manifest judge model.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--eval-limit", type=int, default=0, help="Override manifest num_tasks; 0 keeps manifest/default.")
    parser.add_argument("--eval-max-tokens", type=int, default=0, help="Completion token cap for each eval LLM call; 0 leaves the provider default unchanged.")
    parser.add_argument("--eval-max-input-tokens", type=int, default=65536, help="Declared eval prompt token budget for each role model.")
    parser.add_argument("--eval-temperature", type=float, default=0.0, help="Sampling temperature for each eval LLM call.")
    parser.add_argument("--eval-top-p", type=float, default=1.0, help="Nucleus sampling top-p for each eval LLM call.")
    parser.add_argument("--max-concurrent-requests", type=int, default=32, help="Eval max_concurrency override; 0 keeps the dataset default.")
    parser.add_argument("--mint-timeout", type=float, default=600.0)
    parser.add_argument("--language", choices=("chinese", "english"), default="", help="Optional language override for eval manifest.")
    parser.add_argument("--num-trials", type=int, default=0, help="Optional trial override for eval manifest; 0 keeps manifest/default.")
    parser.add_argument("--max-steps", type=int, default=0, help="For eval, overrides manifest max_steps. For train, caps train steps; 0 means default/full.")
    parser.add_argument("--enable-think", action="store_true", help="Force enable-think for eval manifest runs.")
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank for the SFT path.")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--train-max-length", type=int, default=32768)
    parser.add_argument("--lr-schedule", choices=("linear", "cosine"), default="linear")
    parser.add_argument(
        "--train-curriculum",
        choices=("none", "bucketed"),
        default="none",
        help="Optional training curriculum; `bucketed` stages examples by difficulty buckets across epochs.",
    )
    parser.add_argument("--save-every", type=int, default=1, help="Save checkpoint every N steps during training; 0 disables periodic save.")
    parser.add_argument("--train-metrics-every", type=int, default=1)
    parser.add_argument("--train-print-every", type=int, default=1)
    parser.add_argument("--max-conversation-messages", type=int, default=0, help="Skip training rows with more messages than this; 0 = no limit.")
    return parser.parse_args(argv)


def require_eval_data_arg(raw: str, *, dry_run: bool) -> str:
    eval_data_arg = str(raw).strip()
    if eval_data_arg:
        return eval_data_arg
    if dry_run:
        raise RuntimeError("--eval-data is required for --dry-run")
    raise RuntimeError("--eval-data is required")


def resolve_eval_data_arg(raw: str, *, dry_run: bool, eval_only: bool) -> str:
    eval_data_arg = str(raw).strip()
    if not dry_run and not eval_only:
        return eval_data_arg
    if dry_run:
        return require_eval_data_arg(raw, dry_run=True)
    return require_eval_data_arg(raw, dry_run=False)


# ===== Infrastructure helpers =====

class TeeStream:
    """Mirror writes to multiple streams (stdout + console.log file)."""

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
        return any(getattr(s, "isatty", lambda: False)() for s in self.streams)

    def fileno(self) -> int:
        for stream in self.streams:
            fileno = getattr(stream, "fileno", None)
            if fileno is None:
                continue
            try:
                return int(fileno())
            except (OSError, ValueError, AttributeError):
                continue
        raise OSError("TeeStream does not wrap a stream with a file descriptor")


def prepare_run_dir(log_path: Path) -> Path:
    """Create run directory; symlink artifacts/smoke/latest for smoke runs only."""
    log_path.mkdir(parents=True, exist_ok=True)
    if "smoke" in log_path.name:
        smoke_dir = log_path.resolve().parent
        if smoke_dir.name != "smoke":
            smoke_dir = EXPERIMENT_DIR / "artifacts" / "smoke"
            smoke_dir.mkdir(parents=True, exist_ok=True)
        latest = smoke_dir / "latest"
        if latest.is_symlink() or latest.is_file():
            latest.unlink()
        elif latest.exists():
            shutil.rmtree(latest)
        latest.symlink_to(log_path.resolve(), target_is_directory=True)
    return log_path


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise RuntimeError(f"Missing JSONL file: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for i, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSONL at {path}:{i}: {exc}") from exc
            if not isinstance(obj, dict):
                raise RuntimeError(f"Expected object at {path}:{i}")
            rows.append(obj)
    return rows


def write_json(path: Path, payload: Any) -> None:
    ensure_parent(path)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    ensure_parent(path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def infer_eval_suite_name(path: Path) -> str:
    suite_name = path.parent.name
    if suite_name not in SUPPORTED_EVAL_SUITES:
        raise RuntimeError(
            f"Unsupported eval suite for `{path}`: expected parent directory in "
            f"{sorted(SUPPORTED_EVAL_SUITES)}, got `{suite_name}`"
        )
    return suite_name


def infer_eval_dataset_kind(path: Path) -> str:
    stem = path.stem
    if stem.startswith("smoke"):
        return "smoke"
    if stem.startswith("full"):
        return "full"
    return "custom"


def infer_eval_dataset_language(path: Path) -> str:
    stem = path.stem
    if stem.endswith("_en"):
        return "english"
    return "chinese"


def normalize_eval_task_rows(path: Path) -> list[Any]:
    from vita.data_model.tasks import Task

    rows = load_jsonl(path)
    if not rows:
        raise RuntimeError(f"Eval task dataset is empty: {path}")
    tasks: list[Any] = []
    seen_task_ids: set[str] = set()
    for row_index, row in enumerate(rows, start=1):
        try:
            task = Task.model_validate(row)
        except Exception as exc:
            raise RuntimeError(f"Invalid eval task row at {path}:{row_index}: {exc}") from exc
        if task.id in seen_task_ids:
            raise RuntimeError(f"Duplicate eval task id `{task.id}` in {path}")
        seen_task_ids.add(task.id)
        tasks.append(task)
    return tasks


def validate_eval_task_domains(path: Path, suite_name: str, tasks: list[Any]) -> str:
    domains = {str(task.domain) for task in tasks}
    if not domains:
        raise RuntimeError(f"Eval task dataset is empty after validation: {path}")
    if suite_name == "cross_domain":
        if len(domains) != 1:
            raise RuntimeError(
                f"Expected one shared cross-domain string in {path}, found {sorted(domains)}"
            )
        domain = next(iter(domains))
        if "," not in domain:
            raise RuntimeError(
                f"Cross-domain eval dataset `{path}` must use a comma-separated domain string, got `{domain}`"
            )
        return domain
    if domains != {suite_name}:
        raise RuntimeError(
            f"Eval task dataset `{path}` must contain only `{suite_name}` tasks, found {sorted(domains)}"
        )
    return suite_name


def load_eval_dataset(path: Path) -> dict[str, Any]:
    suite_name = infer_eval_suite_name(path)
    dataset_kind = infer_eval_dataset_kind(path)
    language = infer_eval_dataset_language(path)
    tasks = normalize_eval_task_rows(path)
    domain = validate_eval_task_domains(path, suite_name, tasks)
    max_concurrency = 1 if dataset_kind == "smoke" else 32
    return {
        "name": f"{suite_name}-{path.stem}",
        "domain": domain,
        "task_set_name": suite_name,
        "language": language,
        "num_trials": 1,
        "evaluation_type": "trajectory",
        "enable_think": True,
        "max_steps": 300,
        "max_concurrency": max_concurrency,
        "user_llm": "zai-org/glm-5.1",
        "agent_llm": "Qwen/Qwen3.6-35B-A3B",
        "evaluator_llm": "zai-org/glm-5.1",
        "dataset_kind": dataset_kind,
        "tasks": tasks,
        "task_count": len(tasks),
        "path": str(path),
    }


def build_run_paths(log_path: Path) -> dict[str, Path]:
    eval_dir = log_path / "eval"
    train_dir = log_path / "train"
    return {
        "run_json": log_path / "run.json",
        "console_log": log_path / "console.log",
        "examples": eval_dir / "examples.jsonl",
        "predictions": eval_dir / "predictions.jsonl",
        "metrics": eval_dir / "metrics.json",
        "simulation": eval_dir / "official_results.json",
        "model_config": log_path / "tmp" / "vita_models.yaml",
        "train_metrics": train_dir / "metrics.jsonl",
        "train_checkpoints": train_dir / "checkpoints.jsonl",
        "train_batches": train_dir / "batches.jsonl",
    }


def compute_overlap_summary(train_data: str, eval_data: str) -> dict[str, Any]:
    return {
        "train_data": train_data or "",
        "eval_data": eval_data or "",
        "status": "not_checked",
        "reason": "This scaffold keeps train data and benchmark eval task datasets as separate local workflows.",
    }


def scalar_metric_items(metrics: dict[str, Any]) -> dict[str, float]:
    """Filter a metrics dict to only numeric, non-boolean scalars."""
    scalars: dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, bool):
            continue
        try:
            scalars[key] = float(value)
        except (TypeError, ValueError):
            continue
    return scalars


def emit_metric_lines(metrics: dict[str, Any]) -> None:
    for name, value in scalar_metric_items(metrics).items():
        print(f"METRIC {name}={value:.4f}")


# ===== Task-specific helpers =====


def materialize_eval_smoke_from_full(full_path: Path, smoke_path: Path) -> None:
    full_rows = load_jsonl(full_path)
    if not full_rows:
        raise RuntimeError(f"Cannot derive smoke eval data from empty full dataset: {full_path}")
    write_jsonl(smoke_path, [full_rows[0]])


def resolve_eval_max_tokens(raw_value: int) -> int | None:
    value = int(raw_value)
    if value < 0:
        raise RuntimeError(f"--eval-max-tokens must be non-negative, got {raw_value}")
    if value == 0:
        return None
    return value


def resolve_eval_language(manifest: dict[str, Any], args: argparse.Namespace) -> str:
    dataset_language = str(manifest["language"]).strip()
    override_language = str(args.language or "").strip()
    if override_language and override_language != dataset_language:
        raise RuntimeError(
            f"`--language {override_language}` conflicts with eval dataset language "
            f"`{dataset_language}` in `{manifest['path']}`"
        )
    return dataset_language


def resolve_eval_role_models(manifest: dict[str, Any], args: argparse.Namespace) -> dict[str, str]:
    agent_model = str(args.base_model or manifest["agent_llm"]).strip()
    user_model = str(args.user_model or manifest["user_llm"]).strip()
    evaluator_model = str(args.evaluator_model or manifest["evaluator_llm"]).strip()
    resolved = {
        "agent_llm": agent_model,
        "user_llm": user_model,
        "evaluator_llm": evaluator_model,
    }
    missing = [role for role, model_name in resolved.items() if not model_name]
    if missing:
        raise RuntimeError(f"Missing eval role model names for: {missing}")
    return resolved


def resolve_effective_eval_max_concurrency(
    manifest: dict[str, Any],
    args: argparse.Namespace,
) -> int:
    override = int(args.max_concurrent_requests)
    if override > 0:
        return override
    return int(manifest["max_concurrency"])


def resolve_agent_reference_model(
    manifest: dict[str, Any],
    args: argparse.Namespace,
    role_models: dict[str, str],
) -> str:
    # This remains an internal fallback hint for eval metadata and for cases
    # where the sampler backend does not expose its underlying HF base model.
    override = str(getattr(args, "agent_reference_model", "") or "").strip()
    if override:
        return override
    if is_sampler_model_path(role_models["agent_llm"]):
        return str(manifest["agent_llm"]).strip()
    return str(role_models["agent_llm"])


def build_resolved_eval_run_config(
    manifest: dict[str, Any],
    args: argparse.Namespace,
    *,
    agent_reference_model: str | None = None,
    agent_reference_model_source: str | None = None,
) -> dict[str, Any]:
    role_models = resolve_eval_role_models(manifest, args)
    resolved_agent_reference_model = resolve_agent_reference_model(manifest, args, role_models)
    resolved_agent_reference_model_source = (
        "transport.reference_model" if is_sampler_model_path(role_models["agent_llm"]) else "base_model"
    )
    if isinstance(agent_reference_model, str) and agent_reference_model.strip():
        resolved_agent_reference_model = agent_reference_model.strip()
    if isinstance(agent_reference_model_source, str) and agent_reference_model_source.strip():
        resolved_agent_reference_model_source = agent_reference_model_source.strip()
    return {
        "eval_data": str(manifest["path"]),
        "task_set_name": str(manifest["task_set_name"]),
        "domain": str(manifest["domain"]),
        "dataset_kind": str(manifest["dataset_kind"]),
        "language": resolve_eval_language(manifest, args),
        "task_count": int(manifest["task_count"]),
        "num_trials": int(args.num_trials or int(manifest["num_trials"])),
        "max_steps": int(args.max_steps or int(manifest["max_steps"])),
        "evaluation_type": str(manifest.get("evaluation_type", "trajectory")),
        "enable_think": bool(args.enable_think or bool(manifest.get("enable_think", False))),
        "eval_max_tokens": int(args.eval_max_tokens),
        "eval_max_input_tokens": int(args.eval_max_input_tokens),
        "eval_temperature": float(args.eval_temperature),
        "eval_top_p": float(args.eval_top_p),
        "requested_max_concurrent_requests": int(args.max_concurrent_requests),
        "default_max_concurrency": int(manifest["max_concurrency"]),
        "effective_max_concurrency": resolve_effective_eval_max_concurrency(manifest, args),
        "agent_llm": str(role_models["agent_llm"]),
        "agent_reference_model": resolved_agent_reference_model,
        "agent_reference_model_source": resolved_agent_reference_model_source,
        "user_llm": str(role_models["user_llm"]),
        "evaluator_llm": str(role_models["evaluator_llm"]),
    }


def build_openai_compatible_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def build_openai_eval_model_entry(
    model_name: str,
    *,
    max_tokens: int,
    max_input_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> dict[str, Any]:
    api_key = (os.environ.get("NOVITA_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError(f"Missing NOVITA_API_KEY for eval role model `{model_name}`")
    return {
        "name": model_name,
        "base_url": "https://api.novita.ai/v3/openai/chat/completions",
        "headers": build_openai_compatible_headers(api_key),
        "max_tokens": max_tokens,
        "max_input_tokens": max_input_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "thinking": {"type": "disabled"},
        "cost_1m_token_dollar": {
            "prompt_price": 0.0,
            "completion_price": 0.0,
        },
    }


def build_native_eval_model_entry(
    model_name: str,
    *,
    max_tokens: int,
    max_input_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> dict[str, Any]:
    return {
        "name": model_name,
        "max_tokens": max_tokens,
        "max_input_tokens": max_input_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "cost_1m_token_dollar": {
            "prompt_price": 0.0,
            "completion_price": 0.0,
        },
    }


def build_eval_role_configs(
    role_models: dict[str, str],
    timeout_s: float,
    eval_max_tokens: int,
    eval_max_input_tokens: int,
    eval_temperature: float,
    eval_top_p: float,
    seed: int,
    *,
    agent_reference_model: str | None = None,
) -> dict[str, dict[str, Any]]:
    resolved_max_tokens = resolve_eval_max_tokens(eval_max_tokens)
    role_to_config = {}
    for role, model_name in role_models.items():
        builder = build_native_eval_model_entry if role == "agent_llm" else build_openai_eval_model_entry
        config = builder(
            model_name,
            max_tokens=resolved_max_tokens,
            max_input_tokens=int(eval_max_input_tokens),
            temperature=float(eval_temperature),
            top_p=float(eval_top_p),
            seed=int(seed),
        )
        config["timeout"] = timeout_s
        config["role"] = role
        if role == "agent_llm" and agent_reference_model:
            config["reference_model"] = str(agent_reference_model).strip()
        role_to_config[role] = config
    return role_to_config


def split_inline_thinking_from_content(content: Any) -> tuple[Any, str | None]:
    if not isinstance(content, str):
        return content, None
    stripped = content.strip()
    if not stripped:
        return "", None
    if "</think>" not in content:
        return stripped, None
    hidden, visible = content.split("</think>", 1)
    hidden = hidden.replace("<think>", "", 1).strip()
    return visible.strip(), hidden or None


def format_content_for_vitabench(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    try:
        return format_content_as_string(content).strip()
    except Exception:
        return str(content).strip()


def recover_tool_call_from_inline_xml_block(block: str) -> dict[str, Any] | None:
    function_match = INLINE_FUNCTION_BLOCK_RE.match(block)
    if function_match is None:
        return None
    function_name = function_match.group("name").strip()
    if not function_name:
        return None
    body = function_match.group("body")
    arguments: dict[str, Any] = {}
    position = 0
    for parameter_match in INLINE_PARAMETER_RE.finditer(body):
        if body[position : parameter_match.start()].strip():
            return None
        param_name = parameter_match.group(1).strip()
        if not param_name:
            return None
        raw_value = parameter_match.group(2).strip()
        try:
            arguments[param_name] = json.loads(raw_value)
        except json.JSONDecodeError:
            try:
                arguments[param_name] = ast.literal_eval(raw_value)
            except (ValueError, SyntaxError):
                arguments[param_name] = raw_value
        position = parameter_match.end()
    if body[position:].strip():
        return None
    return {
        "id": f"call_{uuid.uuid4().hex}",
        "name": function_name,
        "arguments": arguments,
    }


def build_structured_tool_call_from_recovered_xml(
    recovered_tool_call: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": recovered_tool_call["id"],
        "type": "function",
        "function": {
            "name": recovered_tool_call["name"],
            "arguments": json.dumps(
                recovered_tool_call["arguments"], ensure_ascii=False
            ),
        },
    }


def recover_structured_tool_calls_from_explicit_xml_content(
    content: str,
) -> tuple[str, list[dict[str, Any]]]:
    recovered_tool_calls: list[dict[str, Any]] = []

    def _replace_wrapped_tool_call(match: re.Match[str]) -> str:
        recovered_tool_call = recover_tool_call_from_inline_xml_block(match.group(1))
        if recovered_tool_call is not None:
            recovered_tool_calls.append(
                build_structured_tool_call_from_recovered_xml(recovered_tool_call)
            )
        return ""

    content_without_wrapped_blocks = INLINE_TOOL_CALL_BLOCK_RE.sub(
        _replace_wrapped_tool_call,
        content,
    ).strip()

    def _replace_standalone_function_block(match: re.Match[str]) -> str:
        recovered_tool_call = recover_tool_call_from_inline_xml_block(match.group(0))
        if recovered_tool_call is not None:
            recovered_tool_calls.append(
                build_structured_tool_call_from_recovered_xml(recovered_tool_call)
            )
        return ""

    content_without_xml_tool_calls = INLINE_STANDALONE_FUNCTION_BLOCK_RE.sub(
        _replace_standalone_function_block,
        content_without_wrapped_blocks,
    ).strip()
    return content_without_xml_tool_calls, recovered_tool_calls


def normalize_tool_call_for_tinker_openai_compat(
    tool_call: Any,
) -> dict[str, Any] | None:
    if not isinstance(tool_call, dict):
        return None
    function_payload = tool_call.get("function")
    function_name = ""
    arguments_payload: Any = {}
    if isinstance(function_payload, dict):
        function_name = str(
            function_payload.get("name") or tool_call.get("name") or ""
        ).strip()
        arguments_payload = function_payload.get("arguments")
    else:
        function_name = str(tool_call.get("name") or "").strip()
        arguments_payload = tool_call.get("arguments")
    if not function_name:
        return None
    if isinstance(arguments_payload, str):
        normalized_arguments = arguments_payload
    else:
        normalized_arguments = json.dumps(arguments_payload or {}, ensure_ascii=False)
    return {
        "id": str(tool_call.get("id") or f"call_{uuid.uuid4().hex}"),
        "type": "function",
        "function": {
            "name": function_name,
            "arguments": normalized_arguments,
        },
    }


def normalize_messages_for_tinker_openai_compat(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    normalized_messages: list[dict[str, Any]] = []
    for raw_message in messages:
        normalized_message = dict(raw_message)
        tool_calls = raw_message.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            normalized_tool_calls = [
                normalized_tool_call
                for tool_call in tool_calls
                if (
                    normalized_tool_call := normalize_tool_call_for_tinker_openai_compat(
                        tool_call
                    )
                )
                is not None
            ]
            normalized_message["tool_calls"] = normalized_tool_calls or None
        elif tool_calls is None:
            normalized_message.pop("tool_calls", None)
        else:
            normalized_message.pop("tool_calls", None)
        if normalized_message.get("name") is None:
            normalized_message.pop("name", None)
        if normalized_message.get("tool_call_id") is None:
            normalized_message.pop("tool_call_id", None)
        if normalized_message.get("reasoning_content") is None:
            normalized_message.pop("reasoning_content", None)
        normalized_messages.append(normalized_message)
    return normalized_messages


def build_allowed_tool_argument_map(
    tools_formatted: list[dict[str, Any]] | None,
) -> dict[str, set[str]]:
    allowed_arguments: dict[str, set[str]] = {}
    for tool in tools_formatted or []:
        if not isinstance(tool, dict):
            continue
        function_payload = tool.get("function")
        if not isinstance(function_payload, dict):
            continue
        tool_name = str(function_payload.get("name") or "").strip()
        if not tool_name:
            continue
        parameters_payload = function_payload.get("parameters")
        if not isinstance(parameters_payload, dict):
            continue
        properties_payload = parameters_payload.get("properties")
        if not isinstance(properties_payload, dict):
            continue
        allowed_arguments[tool_name] = set(properties_payload.keys())
    return allowed_arguments


def normalize_tool_call_arguments_to_schema(
    tool_calls: list[dict[str, Any]] | None,
    tools_formatted: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]]]:
    if not tool_calls:
        return None, []
    allowed_arguments = build_allowed_tool_argument_map(tools_formatted)
    if not allowed_arguments:
        return tool_calls, []

    schema_mismatch_events: list[dict[str, Any]] = []
    for tool_call in tool_calls:
        if not isinstance(tool_call, dict):
            continue
        function_payload = tool_call.get("function")
        if not isinstance(function_payload, dict):
            continue
        tool_name = str(function_payload.get("name") or "").strip()
        allowed_keys = allowed_arguments.get(tool_name)
        arguments_payload = function_payload.get("arguments")
        if not tool_name or not allowed_keys or not isinstance(arguments_payload, str):
            continue
        try:
            parsed_arguments = json.loads(arguments_payload)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed_arguments, dict):
            continue
        unexpected_keys = [key for key in parsed_arguments if key not in allowed_keys]
        if not unexpected_keys:
            continue
        schema_mismatch_events.append(
            {
                "tool_name": tool_name,
                "unexpected_keys": unexpected_keys,
                "arguments": parsed_arguments,
            }
        )
    return tool_calls, schema_mismatch_events


def normalize_assistant_message_payload(
    message_payload: dict[str, Any],
) -> tuple[Any, list[dict[str, Any]] | None, str | None]:
    content, hidden_thinking = split_inline_thinking_from_content(
        format_content_for_vitabench(message_payload.get("content"))
    )
    structured_tool_calls = message_payload.get("tool_calls") or []
    normalized_tool_calls: list[dict[str, Any]] = []
    if isinstance(structured_tool_calls, list):
        normalized_tool_calls.extend(
            tool_call for tool_call in structured_tool_calls if isinstance(tool_call, dict)
        )
    if isinstance(content, str) and (
        "<tool_call>" in content or "<function=" in content
    ):
        content, recovered_tool_calls_from_xml = (
            recover_structured_tool_calls_from_explicit_xml_content(content)
        )
        if recovered_tool_calls_from_xml and not normalized_tool_calls:
            normalized_tool_calls = recovered_tool_calls_from_xml
    return content, normalized_tool_calls or None, hidden_thinking


def format_stop_sequences_for_tinker_native(stop: Any) -> list[str] | None:
    if stop is None:
        return None
    if isinstance(stop, str):
        return [stop]
    if isinstance(stop, list):
        normalized = [str(item) for item in stop if item is not None]
        return normalized or None
    raise RuntimeError(
        f"Unsupported stop type for Tinker native sampling: {type(stop).__name__}"
    )


def resolve_openai_compatible_timeout(
    transport_config: dict[str, Any],
) -> tuple[float, float]:
    raw_timeout = transport_config.get("timeout")
    if raw_timeout is None:
        return (10.0, 600.0)
    try:
        read_timeout = float(raw_timeout)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid compat timeout: {raw_timeout!r}") from exc
    if read_timeout <= 0:
        raise RuntimeError(f"Compat timeout must be positive, got {raw_timeout!r}")
    return (min(10.0, read_timeout), read_timeout)


def normalize_tinker_native_sampling_params(
    transport_config: dict[str, Any],
) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for key, value in transport_config.items():
        if value is None or key not in TINKER_NATIVE_REQUEST_KEYS:
            continue
        if key in {"max_tokens", "max_completion_tokens"}:
            params["max_tokens"] = int(value)
            continue
        if key == "temperature":
            params["temperature"] = float(value)
            continue
        if key == "top_p":
            params["top_p"] = float(value)
            continue
        if key == "top_k":
            params["top_k"] = int(value)
            continue
        if key == "seed":
            params["seed"] = int(value)
            continue
        if key == "stop":
            params["stop"] = format_stop_sequences_for_tinker_native(value)
            continue
    return params


def vitabench_messages_to_chat_template_format(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for message in messages:
        role = str(message["role"])
        if role == "assistant":
            fmt_msg: dict[str, Any] = {
                "role": "assistant",
                "content": message.get("content") or "",
            }
            raw_tool_calls = message.get("tool_calls") or []
            if raw_tool_calls:
                tool_calls_out = []
                for tc in raw_tool_calls:
                    func = tc.get("function") or {}
                    raw_args = func.get("arguments") or "{}"
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args)
                        except json.JSONDecodeError:
                            parsed_args = {}
                    else:
                        parsed_args = raw_args
                    tool_calls_out.append({
                        "type": "function",
                        "id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                        "function": {
                            "name": func.get("name") or "",
                            "arguments": parsed_args,
                        },
                    })
                fmt_msg["tool_calls"] = tool_calls_out
            formatted.append(fmt_msg)
        elif role == "tool":
            formatted.append({
                "role": "tool",
                "content": message.get("content") or "",
                "tool_call_id": message.get("tool_call_id") or "",
                "name": message.get("name") or "",
            })
        else:
            fmt_msg = {"role": role, "content": message.get("content") or ""}
            if "name" in message:
                fmt_msg["name"] = message["name"]
            formatted.append(fmt_msg)
    return formatted


def sample_tinker_native_chat_completion(
    *,
    model: str,
    messages_formatted: list[dict[str, Any]],
    tools_formatted: list[dict[str, Any]] | None,
    transport_config: dict[str, Any],
) -> dict[str, Any]:
    sampling_client = get_cached_native_sampling_client(
        timeout=transport_config.get("timeout"),
        model=model,
    )
    tokenizer = get_tokenizer(sampling_client, model)
    chat_messages = vitabench_messages_to_chat_template_format(messages_formatted)
    apply_kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": True,
    }
    if tools_formatted:
        apply_kwargs["tools"] = tools_formatted
    prompt_token_ids = tokenizer.apply_chat_template(chat_messages, **apply_kwargs)
    if hasattr(prompt_token_ids, "input_ids"):
        prompt_token_ids = prompt_token_ids.input_ids
    elif isinstance(prompt_token_ids, dict) and "input_ids" in prompt_token_ids:
        prompt_token_ids = prompt_token_ids["input_ids"]
    if hasattr(prompt_token_ids, "tolist"):
        prompt_token_ids = prompt_token_ids.tolist()
    if isinstance(prompt_token_ids, list) and prompt_token_ids and isinstance(prompt_token_ids[0], list):
        prompt_token_ids = prompt_token_ids[0]
    prompt_token_ids = [int(t) for t in prompt_token_ids]
    model_input = types.ModelInput.from_ints(tokens=prompt_token_ids)
    eos_token = getattr(tokenizer, "eos_token", None) or "<|im_end|>"
    sampling_params_payload = normalize_tinker_native_sampling_params(transport_config)
    stop = sampling_params_payload.get("stop")
    if stop is None:
        stop = [eos_token]
    max_tokens = sampling_params_payload.get("max_tokens")
    if max_tokens is None:
        max_tokens = (
            transport_config.get("max_completion_tokens")
            or transport_config.get("max_tokens")
            or None
        )
    for required_key in ("temperature", "top_p", "seed"):
        if required_key not in sampling_params_payload:
            raise RuntimeError(f"Tinker native sampling requires explicit eval {required_key}")
    sampling_params_kwargs: dict[str, Any] = {
        "temperature": float(sampling_params_payload["temperature"]),
        "top_p": float(sampling_params_payload["top_p"]),
        "top_k": int(sampling_params_payload.get("top_k", -1)),
        "stop": stop,
        "seed": int(sampling_params_payload["seed"]),
    }
    if max_tokens is not None:
        sampling_params_kwargs["max_tokens"] = int(max_tokens)
    print(
        "LLM_NATIVE_SAMPLING_PARAMS"
        f" model={model}"
        f" temperature={sampling_params_kwargs.get('temperature')}"
        f" top_p={sampling_params_kwargs.get('top_p')}"
        f" top_k={sampling_params_kwargs.get('top_k')}"
        f" seed={sampling_params_kwargs.get('seed')}"
        f" max_tokens={sampling_params_kwargs.get('max_tokens')}"
        f" stop_count={len(stop or [])}",
        flush=True,
    )
    sampling_params = mint.SamplingParams(**sampling_params_kwargs)
    sample_response = sampling_client.sample(
        prompt=model_input,
        num_samples=1,
        sampling_params=sampling_params,
    ).result()
    sequence = sample_response.sequences[0]
    decoded_text = tokenizer.decode(sequence.tokens, skip_special_tokens=False)
    decoded_text = decoded_text.replace(eos_token, "").strip()
    content, recovered_tool_calls = recover_structured_tool_calls_from_explicit_xml_content(
        decoded_text
    )
    tool_calls_out = recovered_tool_calls or None
    message_payload: dict[str, Any] = {
        "role": "assistant",
        "content": content or None,
    }
    if tool_calls_out:
        message_payload["tool_calls"] = tool_calls_out
    sequence_finish_reason = getattr(sequence, "finish_reason", None)
    if sequence_finish_reason is None:
        sequence_finish_reason = getattr(sequence, "stop_reason", None)
    if tool_calls_out:
        finish_reason = "tool_calls"
    elif sequence_finish_reason and "stop" in str(sequence_finish_reason).lower():
        finish_reason = "stop"
    else:
        finish_reason = "length"
    return {
        "choices": [
            {
                "index": 0,
                "message": message_payload,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": len(prompt_token_ids),
            "completion_tokens": len(sequence.tokens),
            "total_tokens": len(prompt_token_ids) + len(sequence.tokens),
        },
        "model": model,
    }


def should_use_tinker_native_backend(*, role: str | None = None) -> bool:
    return role == "agent_llm"


def build_openai_compatible_request_payload(
    *,
    model: str,
    messages: list[Any],
    messages_formatted: list[dict[str, Any]],
    tools_formatted: list[dict[str, Any]] | None,
    tool_choice: str | None,
    enable_think: bool,
    transport_config: dict[str, Any],
    kwargs_adapter: Any,
) -> dict[str, Any]:
    openai_messages_to_tinker(messages_formatted)
    if tools_formatted:
        openai_tools_to_tinker(tools_formatted)
    resolved_tool_choice = tool_choice
    if tools_formatted and resolved_tool_choice is None:
        resolved_tool_choice = "auto"
    request_payload: dict[str, Any] = {
        "model": model,
        "messages": messages_formatted,
        "stream": False,
        "tools": tools_formatted,
        "tool_choice": resolved_tool_choice,
    }
    for key, value in transport_config.items():
        if value is None:
            continue
        if key in TRANSPORT_ONLY_MODEL_KEYS:
            continue
        if key in {
            "model",
            "messages",
            "stream",
            "tools",
            "tool_choice",
            "num_retries",
        }:
            continue
        if key in OPENAI_COMPATIBLE_REQUEST_KEYS:
            request_payload[key] = value
    request_payload = kwargs_adapter(request_payload, enable_think, messages)
    return request_payload


def request_openai_compatible_chat_completion(
    *,
    model: str,
    request_payload: dict[str, Any],
    transport_config: dict[str, Any],
) -> dict[str, Any]:
    headers = transport_config["headers"]
    base_url = transport_config["base_url"]
    request_timeout = resolve_openai_compatible_timeout(transport_config)
    max_retries = 3
    retry_delay = 1.0
    response_payload: dict[str, Any] | None = None
    for attempt in range(max_retries + 1):
        try:
            request_started_at = time.time()
            response = requests.post(
                base_url,
                json=request_payload,
                headers=headers,
                timeout=request_timeout,
            )
            elapsed = time.time() - request_started_at
            print(
                "LLM_RESPONSE"
                f" model={model}"
                f" status={response.status_code}"
                f" elapsed_seconds={elapsed:.2f}"
                f" attempt={attempt + 1}",
                flush=True,
            )
            if response.status_code == 500 and attempt < max_retries:
                time.sleep(retry_delay)
                retry_delay *= 2
                continue
            response_payload = response.json()
            if response.status_code >= 400:
                debug_tail = request_payload["messages"][-3:]
                print(
                    "LLM_BAD_RESPONSE"
                    f" model={model}"
                    f" status={response.status_code}"
                    f" response={json.dumps(response_payload, ensure_ascii=False)[:1200]}"
                    f" request_tail={json.dumps(debug_tail, ensure_ascii=False)[:2000]}",
                    flush=True,
                )
            break
        except requests.exceptions.RequestException as exc:
            elapsed = time.time() - request_started_at
            print(
                "LLM_ERROR"
                f" model={model}"
                f" elapsed_seconds={elapsed:.2f}"
                f" attempt={attempt + 1}"
                f" error={exc!r}",
                flush=True,
            )
            if attempt >= max_retries:
                raise
            time.sleep(retry_delay)
            retry_delay *= 2
    if not isinstance(response_payload, dict):
        raise RuntimeError(
            f"Invalid LLM response type for `{model}`: {type(response_payload).__name__}"
        )
    return response_payload


def finalize_vitabench_assistant_message(
    *,
    response_payload: dict[str, Any],
    model: str,
    tools_formatted: list[dict[str, Any]] | None,
    get_response_usage: Any,
    assistant_message_cls: Any,
    tool_call_cls: Any,
    pricing: dict[str, Any] | None,
) -> Any:
    if "choices" not in response_payload:
        raise RuntimeError(
            f"LLM response for `{model}` is missing `choices`: {json.dumps(response_payload, ensure_ascii=False)[:1200]}"
        )
    usage = get_response_usage(response_payload)
    prompt_price = float((pricing or {}).get("prompt_price") or 0.0)
    completion_price = float((pricing or {}).get("completion_price") or 0.0)
    cost = 0.0
    if usage is not None and (prompt_price or completion_price):
        cost = (
            prompt_price * float(usage.get("prompt_tokens", 0))
            + completion_price * float(usage.get("completion_tokens", 0))
        ) / 1_000_000
    choice = response_payload["choices"][0]
    if not isinstance(choice, dict):
        raise RuntimeError(
            f"Invalid LLM choice type for `{model}`: {type(choice).__name__}"
        )
    message_payload = choice.get("message")
    if not isinstance(message_payload, dict):
        raise RuntimeError(
            f"Invalid LLM message type for `{model}`: {type(message_payload).__name__}"
        )
    if message_payload.get("role") != "assistant":
        raise RuntimeError(
            f"Expected assistant message for `{model}`, got {message_payload.get('role')!r}"
        )
    content, tool_calls, stripped_internal_planning = normalize_assistant_message_payload(
        message_payload
    )
    tool_calls, tool_argument_schema_mismatch_events = normalize_tool_call_arguments_to_schema(
        tool_calls,
        tools_formatted,
    )
    for mismatch_event in tool_argument_schema_mismatch_events:
        print(
            "LLM_TOOL_ARGS_SCHEMA_MISMATCH"
            f" model={model}"
            f" tool_name={mismatch_event['tool_name']}"
            f" unexpected_keys={json.dumps(mismatch_event['unexpected_keys'], ensure_ascii=False)}"
            f" arguments={json.dumps(mismatch_event['arguments'], ensure_ascii=False)[:1200]}",
            flush=True,
        )
    if stripped_internal_planning:
        raw_content = message_payload.get("content")
        print(
            "LLM_INTERNAL_PLANNING_STRIPPED"
            f" model={model}"
            f" content={json.dumps(raw_content, ensure_ascii=False)[:2000]}",
            flush=True,
        )
    tool_calls = tool_calls or []
    normalized_raw_choice = build_normalized_assistant_raw_choice(
        choice,
        content=content,
        tool_calls=tool_calls,
        reasoning_content=stripped_internal_planning,
    )
    parsed_tool_calls: list[Any] = []
    for tool_call in tool_calls:
        if not isinstance(tool_call, dict):
            raise RuntimeError(
                f"Invalid tool_call type for `{model}`: {type(tool_call).__name__}"
            )
        function_payload = tool_call.get("function")
        if not isinstance(function_payload, dict):
            raise RuntimeError(
                f"Invalid tool_call.function type for `{model}`: {type(function_payload).__name__}"
            )
        arguments_payload = function_payload.get("arguments")
        if arguments_payload and not isinstance(arguments_payload, str):
            raise RuntimeError(
                f"Invalid tool_call.function.arguments type for `{model}`: "
                f"{type(arguments_payload).__name__}"
            )
        parsed_tool_calls.append(
            tool_call_cls(
                id=tool_call.get("id"),
                name=function_payload.get("name"),
                arguments=json.loads(arguments_payload) if arguments_payload else {},
            )
        )
    parsed_tool_calls = parsed_tool_calls or None
    return assistant_message_cls(
        role="assistant",
        content=content,
        tool_calls=parsed_tool_calls,
        cost=cost,
        usage=usage,
        raw_data=normalized_raw_choice,
    )


def build_normalized_assistant_raw_choice(
    choice: dict[str, Any],
    *,
    content: Any,
    tool_calls: list[dict[str, Any]] | None,
    reasoning_content: str | None,
) -> dict[str, Any]:
    normalized_choice = dict(choice)
    raw_message = choice.get("message")
    if not isinstance(raw_message, dict):
        raise RuntimeError(
            f"Invalid LLM message type in raw choice: {type(raw_message).__name__}"
        )
    normalized_message = dict(raw_message)
    normalized_message["content"] = content
    normalized_message["tool_calls"] = tool_calls or None
    normalized_message["reasoning_content"] = reasoning_content
    if normalized_message.get("name") is None:
        normalized_message["name"] = None
    if normalized_message.get("tool_call_id") is None:
        normalized_message["tool_call_id"] = None
    normalized_choice["message"] = normalized_message
    return normalized_choice


def install_vita_generate_patch() -> None:
    import vita.agent.llm_agent as vita_llm_agent
    import vita.evaluator.evaluator_traj as vita_evaluator_traj
    import vita.user.user_simulator as vita_user_simulator
    import vita.utils.llm_utils as vita_llm_utils

    def patched_generate(
        model: str,
        messages: list[Any],
        tools: list[Any] | None = None,
        tool_choice: str | None = None,
        enable_think: bool = False,
        **kwargs: Any,
    ) -> Any:
        transport_config = dict(kwargs)
        if transport_config.get("num_retries") is None:
            transport_config["num_retries"] = 3
        role = str(transport_config.get("role") or "").strip() or None
        messages_formatted = normalize_messages_for_tinker_openai_compat(
            vita_llm_utils.format_messages(messages)
        )
        tools_formatted = [tool.openai_schema for tool in tools] if tools else None
        use_tinker_native = should_use_tinker_native_backend(role=role)
        request_tail: list[dict[str, Any]] | None = None

        if use_tinker_native:
            print(
                "LLM_REQUEST"
                f" model={model}"
                f" backend=tinker-native"
                f" messages={len(messages_formatted)}"
                f" tools={0 if not tools_formatted else len(tools_formatted)}",
                flush=True,
            )
            request_started_at = time.time()
            response_payload = sample_tinker_native_chat_completion(
                model=model,
                messages_formatted=messages_formatted,
                tools_formatted=tools_formatted,
                transport_config=transport_config,
            )
            elapsed = time.time() - request_started_at
            print(
                "LLM_RESPONSE"
                f" model={model}"
                f" status=native"
                f" elapsed_seconds={elapsed:.2f}",
                flush=True,
            )
        else:
            request_payload = build_openai_compatible_request_payload(
                model=model,
                messages=messages,
                messages_formatted=messages_formatted,
                tools_formatted=tools_formatted,
                tool_choice=tool_choice,
                enable_think=enable_think,
                transport_config=transport_config,
                kwargs_adapter=vita_llm_utils.kwargs_adapter,
            )
            request_tail = request_payload.get("messages", [])[-3:]
            print(
                "LLM_REQUEST"
                f" model={model}"
                f" base_url={transport_config['base_url']}"
                f" messages={len(messages_formatted)}"
                f" tools={0 if not tools_formatted else len(tools_formatted)}",
                flush=True,
            )
            response_payload = request_openai_compatible_chat_completion(
                model=model,
                request_payload=request_payload,
                transport_config=transport_config,
            )

        if "choices" not in response_payload:
            request_tail_json = (
                json.dumps(request_tail, ensure_ascii=False)[:2000]
                if request_tail is not None
                else "null"
            )
            print(
                "LLM_MISSING_CHOICES"
                f" model={model}"
                f" response={json.dumps(response_payload, ensure_ascii=False)[:1200]}"
                f" request_tail={request_tail_json}",
                flush=True,
            )

        return finalize_vitabench_assistant_message(
            response_payload=response_payload,
            model=model,
            tools_formatted=tools_formatted,
            get_response_usage=vita_llm_utils.get_response_usage,
            assistant_message_cls=vita_llm_utils.AssistantMessage,
            tool_call_cls=vita_llm_utils.ToolCall,
            pricing=transport_config.get("cost_1m_token_dollar"),
        )

    vita_llm_utils.generate = patched_generate
    vita_llm_agent.generate = patched_generate
    vita_user_simulator.generate = patched_generate
    vita_evaluator_traj.generate = patched_generate


def compute_eval_metrics_from_official_results(results_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    from vita.data_model.simulation import Results
    from vita.metrics.agent_metrics import compute_metrics, is_successful

    results = Results.load(results_path)
    metrics = compute_metrics(results).as_dict()
    predictions: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    for sim in results.simulations:
        reward = float(sim.reward_info.reward if sim.reward_info else 0.0)
        success = bool(is_successful(reward))
        predictions.append(
            {
                "simulation_id": sim.id,
                "task_id": sim.task_id,
                "trial": sim.trial,
                "reward": reward,
                "success": success,
                "duration_seconds": sim.duration,
                "termination_reason": str(sim.termination_reason),
                "agent_cost": sim.agent_cost,
                "user_cost": sim.user_cost,
            }
        )
        examples.append(
            {
                "task_id": sim.task_id,
                "trial": sim.trial,
                "success": success,
                "reward": reward,
                "num_messages": len(sim.messages),
            }
        )
    local_metrics = {
        "eval_avg_reward": metrics.get("avg_reward"),
        "eval_pass_hat_1": metrics.get("pass_hat_1"),
        "eval_pass_at_1": metrics.get("pass_at_1"),
        "eval_average_at_1": metrics.get("average_at_1"),
        "eval_avg_agent_cost": metrics.get("avg_agent_cost"),
        "eval_total_duration_seconds": metrics.get("total_duration"),
        "eval_total_simulations": len(predictions),
        "eval_success_count": sum(1 for row in predictions if row["success"]),
        "official_metrics": metrics,
    }
    return local_metrics, examples, predictions


def run_dry_run(eval_dataset: dict[str, Any], paths: dict[str, Path], args: argparse.Namespace) -> dict[str, Any]:
    eval_language = resolve_eval_language(eval_dataset, args)
    role_models = resolve_eval_role_models(eval_dataset, args)
    examples = [
        {
            "eval_name": eval_dataset["name"],
            "domain": eval_dataset["domain"],
            "task_set_name": eval_dataset["task_set_name"],
            "task_count": int(eval_dataset["task_count"]),
            "messages": [
                {
                    "role": "system",
                    "content": "The local eval dataset freezes the VitaBench task rows and benchmark contract.",
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "eval_data": eval_dataset["path"],
                            "task_set_name": eval_dataset["task_set_name"],
                            "domain": eval_dataset["domain"],
                            "language": eval_language,
                            "task_count": eval_dataset["task_count"],
                            "dataset_kind": eval_dataset["dataset_kind"],
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
        }
    ]
    predictions = [
        {
            "eval_name": eval_dataset["name"],
            "status": "dry_run_only",
            "agent_llm": role_models["agent_llm"],
            "user_llm": role_models["user_llm"],
            "evaluator_llm": role_models["evaluator_llm"],
        }
    ]
    metrics = {
        "eval_contract_valid": 1.0,
        "eval_domain": eval_dataset["domain"],
        "eval_language": eval_language,
        "eval_num_trials": float(eval_dataset["num_trials"]),
        "eval_max_steps": float(eval_dataset["max_steps"]),
        "eval_task_rows": float(eval_dataset["task_count"]),
        "eval_role_models_resolved": 1.0,
    }
    write_jsonl(paths["examples"], examples)
    write_jsonl(paths["predictions"], predictions)
    write_json(paths["metrics"], metrics)
    emit_metric_lines(
        {
            "eval_contract_valid": metrics["eval_contract_valid"],
            "eval_task_rows": metrics["eval_task_rows"],
            "eval_role_models_resolved": metrics["eval_role_models_resolved"],
        }
    )
    return metrics


def run_eval_only(
    manifest: dict[str, Any],
    paths: dict[str, Path],
    args: argparse.Namespace,
    log_path: Path,
    *,
    run_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    eval_language = resolve_eval_language(manifest, args)
    role_models = resolve_eval_role_models(manifest, args)
    agent_reference_model = resolve_agent_reference_model(manifest, args, role_models)
    agent_reference_model_source = (
        "transport.reference_model" if is_sampler_model_path(role_models["agent_llm"]) else "base_model"
    )
    if run_payload is not None:
        run_payload["resolved_eval"] = build_resolved_eval_run_config(
            manifest,
            args,
            agent_reference_model=agent_reference_model,
            agent_reference_model_source=agent_reference_model_source,
        )
        write_json(paths["run_json"], run_payload)
    role_configs = build_eval_role_configs(
        role_models,
        args.mint_timeout,
        int(args.eval_max_tokens),
        int(args.eval_max_input_tokens),
        float(args.eval_temperature),
        float(args.eval_top_p),
        int(args.seed),
        agent_reference_model=agent_reference_model,
    )
    install_vita_generate_patch()
    from vita.metrics.agent_metrics import compute_metrics
    from vita.run import run_tasks

    tasks = list(manifest["tasks"])
    if args.eval_limit > 0:
        tasks = tasks[: int(args.eval_limit)]
    if not tasks:
        raise RuntimeError(f"No eval tasks selected from `{manifest['path']}`")
    ensure_parent(paths["simulation"])
    results = run_tasks(
        domain=manifest["domain"],
        tasks=tasks,
        agent="llm_agent",
        user="user_simulator",
        llm_agent=role_models["agent_llm"],
        llm_args_agent=role_configs["agent_llm"],
        llm_user=role_models["user_llm"],
        llm_args_user=role_configs["user_llm"],
        num_trials=args.num_trials or int(manifest["num_trials"]),
        max_steps=args.max_steps or int(manifest["max_steps"]),
        max_errors=10,
        save_to=paths["simulation"],
        console_display=True,
        evaluation_type=manifest.get("evaluation_type", "trajectory"),
        max_concurrency=resolve_effective_eval_max_concurrency(manifest, args),
        seed=args.seed,
        log_level="DEBUG",
        enable_think=args.enable_think or bool(manifest.get("enable_think", False)),
        llm_evaluator=role_models["evaluator_llm"],
        llm_args_evaluator=role_configs["evaluator_llm"],
        language=eval_language,
    )
    results.save(paths["simulation"])
    if not results.simulations:
        raise RuntimeError(
            "official vita run produced 0 successful simulations; "
            f"saved `{paths['simulation']}` but local metric derivation requires at least one simulation. "
            "See console.log for task errors."
        )
    _ = compute_metrics(results)
    metrics, examples, predictions = compute_eval_metrics_from_official_results(paths["simulation"])
    write_jsonl(paths["examples"], examples)
    write_jsonl(paths["predictions"], predictions)
    write_json(paths["metrics"], metrics)
    emit_metric_lines(
        {
            name: metrics.get(name)
            for name in (
                "eval_avg_reward",
                "eval_pass_hat_1",
                "eval_pass_at_1",
                "eval_total_duration_seconds",
                "eval_success_count",
                "eval_total_simulations",
            )
        }
    )
    return metrics


def run_post_train_eval(
    eval_data_arg: str,
    *,
    train_metrics: dict[str, Any],
    paths: dict[str, Path],
    args: argparse.Namespace,
    log_path: Path,
    run_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    eval_data_path = str(eval_data_arg).strip()
    if not eval_data_path:
        return {}
    sampler_path = str(train_metrics.get("train_sampler_path") or "").strip()
    if not sampler_path:
        raise RuntimeError(
            "Training completed without `train_sampler_path`; cannot run post-train eval"
        )
    eval_args = argparse.Namespace(**vars(args))
    # Post-train eval swaps `base_model` to the saved sampler path, so preserve
    # the train-time HF id as the renderer/tokenizer reference internally.
    eval_args.agent_reference_model = str(args.base_model or "").strip()
    eval_args.base_model = sampler_path
    # Keep train-time `--max-steps` from silently mutating the official
    # post-train eval horizon. Training may use a short cap for smoke or
    # quick-turn probes, while benchmark eval should fall back to the
    # dataset contract unless the caller launches a dedicated eval-only run.
    eval_args.max_steps = 0
    manifest = load_eval_dataset(Path(eval_data_path))
    if run_payload is not None:
        run_payload["resolved_post_train_eval_agent_llm"] = sampler_path
        run_payload["resolved_eval"] = build_resolved_eval_run_config(manifest, eval_args)
        write_json(paths["run_json"], run_payload)
    return run_eval_only(manifest, paths, eval_args, log_path, run_payload=run_payload)


# ===== Training helpers =====

def normalize_train_rows(path: Path) -> list[dict[str, Any]]:
    rows = load_jsonl(path)
    if not rows:
        raise RuntimeError(f"Train data is empty: {path}")
    return rows


def row_uses_chat_messages(row: dict[str, Any]) -> bool:
    return isinstance(row.get("messages"), list)


def validate_instruction_train_rows(rows: list[dict[str, Any]], path: Path) -> list[dict[str, Any]]:
    seen: set[str] = set()
    validated: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        example_id = str(row.get("example_id") or f"row-{index}")
        if example_id in seen:
            raise RuntimeError(f"Duplicate example_id `{example_id}` in {path}")
        seen.add(example_id)
        for key in ("instruction", "output"):
            value = row.get(key)
            if not isinstance(value, str) or not value.strip():
                raise RuntimeError(f"{path}:{index} missing non-empty string field `{key}`")
        validated.append(
            {
                "kind": "instruction",
                "example_id": example_id,
                "instruction": str(row["instruction"]),
                "output": str(row["output"]),
            }
        )
    return validated


def preview_text(text: str, limit: int = 200) -> str:
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1] + "…"


def build_train_prompt(row: dict[str, Any]) -> str:
    instruction = str(row["instruction"]).strip()
    return (
        "You are a helpful tool-using agent.\n"
        "Respond with a concise next action or answer.\n\n"
        f"Task:\n{instruction}\n\n"
        "Assistant:"
    )


def build_supervised_datum(
    tokenizer: Any,
    prompt_tokens: list[int],
    assistant_text: str,
) -> Any:
    completion_tokens = tokenizer.encode(assistant_text, add_special_tokens=False)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is not None:
        completion_tokens.append(int(eos_token_id))
    all_tokens = list(prompt_tokens) + completion_tokens
    if len(all_tokens) < 2:
        raise RuntimeError("Need at least two tokens to build supervised datum")
    weights = [0.0] * len(prompt_tokens) + [1.0] * len(completion_tokens)
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens=all_tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": all_tokens[1:],
            "weights": weights[1:],
        },
    )


def normalize_chat_content(content: Any, row_label: str) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise RuntimeError(
            f"{row_label} content must be a string or list of content parts, got {type(content).__name__}"
        )
    normalized_parts: list[dict[str, Any]] = []
    for part_index, part in enumerate(content, start=1):
        if isinstance(part, str):
            normalized_parts.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            raise RuntimeError(
                f"{row_label} content part {part_index} must be a dict, got {type(part).__name__}"
            )
        if part.get("type") == "text" or ("text" in part and "thinking" not in part):
            normalized_parts.append({"type": "text", "text": str(part.get("text", ""))})
            continue
        if part.get("type") == "thinking" or "thinking" in part:
            normalized_parts.append(
                {"type": "thinking", "thinking": str(part.get("thinking", ""))}
            )
            continue
        if part.get("type") == "image" and "image" in part:
            normalized_parts.append({"type": "image", "image": part["image"]})
            continue
        raise RuntimeError(
            f"{row_label} content part {part_index} has unsupported keys: {sorted(part.keys())}"
        )
    return normalized_parts


def normalize_chat_tool_calls(tool_calls: Any, row_label: str) -> list[ToolCall] | None:
    if not tool_calls:
        return None
    if not isinstance(tool_calls, list):
        raise RuntimeError(
            f"{row_label} tool_calls must be a list, got {type(tool_calls).__name__}"
        )
    normalized_calls: list[ToolCall] = []
    for call_index, tool_call in enumerate(tool_calls, start=1):
        if isinstance(tool_call, ToolCall):
            normalized_calls.append(tool_call)
            continue
        if not isinstance(tool_call, dict):
            raise RuntimeError(
                f"{row_label} tool_call {call_index} must be a dict, got {type(tool_call).__name__}"
            )
        function_payload = dict(tool_call.get("function") or {})
        arguments = function_payload.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments or {}, ensure_ascii=False)
        normalized_calls.append(
            ToolCall.model_validate(
                {
                    "type": tool_call.get("type") or "function",
                    "id": tool_call.get("id"),
                    "function": {
                        "name": function_payload.get("name") or "",
                        "arguments": arguments,
                    },
                }
            )
        )
    return normalized_calls


def build_supervised_chat_messages(messages: list[Any], row_label: str) -> list[dict[str, Any]]:
    if not messages:
        raise RuntimeError(f"{row_label} messages must not be empty")
    normalized_messages: list[dict[str, Any]] = []
    for message_index, message in enumerate(messages, start=1):
        if not isinstance(message, dict):
            raise RuntimeError(
                f"{row_label} message {message_index} must be a dict, got {type(message).__name__}"
            )
        role = str(message.get("role") or "").strip()
        if role not in {"system", "user", "assistant", "tool"}:
            raise RuntimeError(f"{row_label} message {message_index} has unsupported role `{role}`")
        normalized_message: dict[str, Any] = {
            "role": role,
            "content": normalize_chat_content(
                message.get("content", ""),
                f"{row_label} message {message_index}",
            ),
        }
        tool_calls = normalize_chat_tool_calls(
            message.get("tool_calls"),
            f"{row_label} message {message_index}",
        )
        if tool_calls:
            normalized_message["tool_calls"] = tool_calls
        for key in ("tool_call_id", "name"):
            value = message.get(key)
            if value is not None:
                normalized_message[key] = value
        normalized_messages.append(normalized_message)
    if not any(message["role"] == "assistant" for message in normalized_messages):
        raise RuntimeError(f"{row_label} must contain at least one assistant message")
    return normalized_messages


def flatten_message_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
            continue
        if not isinstance(part, dict):
            continue
        if "thinking" in part:
            parts.append(str(part["thinking"]))
        elif "text" in part:
            parts.append(str(part["text"]))
    return "\n".join(part for part in parts if str(part).strip())


def flatten_visible_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
            continue
        if not isinstance(part, dict):
            continue
        if "text" in part:
            parts.append(str(part["text"]))
    return "\n".join(part for part in parts if str(part).strip())


def assistant_message_preview(message: dict[str, Any]) -> str:
    content_preview = flatten_visible_content_text(message.get("content", ""))
    tool_calls = message.get("tool_calls") or []
    if tool_calls:
        tool_names = [tool_call.function.name for tool_call in tool_calls]
        tool_suffix = f" [tool_calls: {', '.join(tool_names)}]"
    else:
        tool_suffix = ""
    preview = content_preview.strip() or "(tool call only)"
    return preview + tool_suffix


def build_chat_renderer(tokenizer: Any, base_model: str) -> tuple[str, Any]:
    if "Qwen/Qwen3.6" in base_model:
        from tinker_cookbook.renderers.qwen3_5 import Qwen3_5Renderer
        renderer_name = "qwen3_5"
        renderer = Qwen3_5Renderer(tokenizer, strip_thinking_from_history=False)
    else:
        renderer_name = model_info.get_recommended_renderer_name(base_model)
        renderer = get_renderer(renderer_name, tokenizer, model_name=base_model)
    return renderer_name, renderer


def infer_chat_difficulty_buckets(normalized_messages: list[dict[str, Any]]) -> list[str]:
    assistant_messages = [message for message in normalized_messages if message["role"] == "assistant"]
    tool_messages = [message for message in normalized_messages if message["role"] == "tool"]
    user_text = "\n".join(
        flatten_message_content_text(message.get("content"))
        for message in normalized_messages
        if message["role"] in {"user", "assistant"}
    ).lower()
    tool_names = {
        str(
            (
                tool_call.get("function", {}).get("name")
                if isinstance(tool_call, dict)
                else getattr(getattr(tool_call, "function", None), "name", "")
            )
        ).strip()
        for message in assistant_messages
        for tool_call in (message.get("tool_calls") or [])
        if (
            (isinstance(tool_call, dict) and tool_call.get("function") is not None)
            or getattr(tool_call, "function", None) is not None
        )
    }
    num_messages = len(normalized_messages)
    num_tool_calls = sum(len(message.get("tool_calls") or []) for message in assistant_messages)
    has_failure_language = any(
        token in user_text
        for token in (
            "失败",
            "报错",
            "错误",
            "异常",
            "不行",
            "重新",
            "重试",
            "再试",
            "取消",
        )
    ) or any(
        token in " ".join(
            flatten_message_content_text(message.get("content")).lower()
            for message in tool_messages
        )
        for token in ("error", "failed", "invalid", "exception")
    )
    has_time_constraints = any(
        token in user_text
        for token in (
            "时间",
            "几点",
            "送到",
            "之前",
            "之前到",
            "六点",
            "18:00",
            "deadline",
            "截止",
        )
    )
    has_replan_language = any(
        token in user_text
        for token in (
            "换",
            "改",
            "重新",
            "再",
            "不对",
            "不是",
            "换成",
            "修改",
            "调整",
            "替换",
        )
    ) or any(name in {"modify_delivery_order", "cancel_delivery_order"} for name in tool_names)
    buckets: list[str] = []
    if num_messages <= 36 and num_tool_calls <= 4:
        buckets.append("easy")
    if num_tool_calls >= 6 or len(tool_names) >= 4 or len(tool_messages) >= 6:
        buckets.append("tool_heavy")
    if has_replan_language:
        buckets.append("replan")
    if has_time_constraints:
        buckets.append("time_constraint")
    if has_failure_language:
        buckets.append("failure_repair")
    if any(name in {"modify_delivery_order", "cancel_delivery_order", "pay_delivery_order"} for name in tool_names):
        buckets.append("modify")
    if not buckets:
        buckets.append("easy")
    return sorted(set(buckets))


def resolve_curriculum_stage(epoch_idx: int, total_epochs: int) -> str:
    if total_epochs <= 1:
        return "warmup"
    progress = epoch_idx / max(total_epochs - 1, 1)
    if progress < 0.34:
        return "warmup"
    if progress < 0.67:
        return "mix"
    return "hard"


def curriculum_bucket_weight(stage: str, buckets: list[str]) -> float:
    bucket_set = set(buckets)
    if stage == "warmup":
        if "easy" in bucket_set:
            return 4.0
        if "tool_heavy" in bucket_set:
            return 2.0
        if "modify" in bucket_set or "time_constraint" in bucket_set:
            return 0.9
        return 0.5
    if stage == "mix":
        if "easy" in bucket_set or "tool_heavy" in bucket_set:
            return 2.0
        if "modify" in bucket_set or "time_constraint" in bucket_set:
            return 1.4
        return 1.0
    if stage == "hard":
        if "failure_repair" in bucket_set or "replan" in bucket_set:
            return 4.0
        if "modify" in bucket_set or "time_constraint" in bucket_set:
            return 2.0
        return 1.0
    return 1.0


def weighted_shuffle_examples(
    examples: list[dict[str, Any]],
    *,
    seed: str,
    stage: str,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    ranked: list[tuple[float, dict[str, Any]]] = []
    for index, example in enumerate(examples):
        weight = float(example.get("difficulty_weight") or 1.0)
        if weight <= 0:
            weight = 1.0
        score = rng.random() ** (1.0 / weight)
        ranked.append((score, example))
    ranked.sort(key=lambda item: (item[0], str(item[1].get("example_id") or "")), reverse=True)
    return [example for _, example in ranked]


def build_qwen35_tools_system_content(
    tools: list[dict[str, Any]],
    system_prompt: str = "",
) -> str:
    tool_specs: list[dict[str, Any]] = []
    for tool in tools:
        if isinstance(tool, dict) and "function" in tool:
            tool_specs.append(tool["function"])
        else:
            tool_specs.append(tool)
    tool_lines = "\n".join(json.dumps(spec) for spec in tool_specs)
    tools_text = (
        "# Tools\n\n"
        "You have access to the following functions:\n\n"
        "<tools>\n"
        f"{tool_lines}\n"
        "</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n"
        "<function=example_function_name>\n"
        "<parameter=example_parameter_1>\n"
        "value_1\n"
        "</parameter>\n"
        "<parameter=example_parameter_2>\n"
        "This is the value for the second parameter\n"
        "that can span\n"
        "multiple lines\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n\n"
        "<IMPORTANT>\n"
        "Reminder:\n"
        "- Function calls MUST follow the specified format: "
        "an inner <function=...></function> block must be nested within "
        "<tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language "
        "BEFORE the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with "
        "your current knowledge and do not tell the user about function calls\n"
        "</IMPORTANT>"
    )
    if system_prompt:
        return tools_text + "\n\n" + system_prompt
    return tools_text


def inject_tools_into_messages(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    existing_system_content = ""
    has_system = False
    if messages and messages[0].get("role") == "system":
        has_system = True
        raw_content = messages[0].get("content", "")
        if isinstance(raw_content, str):
            existing_system_content = raw_content
        elif isinstance(raw_content, list):
            existing_system_content = "\n".join(
                str(p.get("text", p.get("thinking", "")))
                for p in raw_content
                if isinstance(p, dict)
            )
    merged_content = build_qwen35_tools_system_content(tools, existing_system_content)
    new_system_message: dict[str, Any] = {"role": "system", "content": merged_content}
    if has_system:
        return [new_system_message] + list(messages[1:])
    return [new_system_message] + list(messages)


def build_chat_train_examples(
    rows: list[dict[str, Any]],
    renderer: Any,
    path: Path,
    *,
    max_conversation_messages: int = 0,
    curriculum_mode: str = "none",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    rows_skipped = 0
    rows_tools_injected = 0
    difficulty_bucket_counts: dict[str, int] = {}
    for row_index, row in enumerate(rows, start=1):
        row_label = f"{path}:{row_index}"
        raw_messages = row["messages"]
        row_tools = row.get("tools")
        if isinstance(row_tools, list) and row_tools:
            raw_messages = inject_tools_into_messages(raw_messages, row_tools)
            rows_tools_injected += 1
        normalized_messages = build_supervised_chat_messages(raw_messages, row_label)
        if max_conversation_messages > 0 and len(normalized_messages) > max_conversation_messages:
            rows_skipped += 1
            continue
        assistant_count = sum(
            1 for message in normalized_messages if message["role"] == "assistant"
        )
        difficulty_buckets = infer_chat_difficulty_buckets(normalized_messages)
        primary_bucket = difficulty_buckets[0]
        difficulty_bucket_counts[primary_bucket] = difficulty_bucket_counts.get(primary_bucket, 0) + 1
        examples.append(
            {
                "kind": "chat",
                "example_id": f"row-{row_index:05d}",
                "messages": normalized_messages,
                "train_on_what": TrainOnWhat.ALL_ASSISTANT_MESSAGES.value,
                "source_row_index": row_index,
                "assistant_index": assistant_count,
                "difficulty_buckets": difficulty_buckets,
                "difficulty_bucket": primary_bucket,
                "difficulty_weight": 1.0,
            }
        )
    if rows_tools_injected > 0:
        print(f"  injected tools into {rows_tools_injected}/{len(rows)} rows from row-level 'tools' field")
    if rows_skipped > 0:
        print(f"  skipped {rows_skipped}/{len(rows)} rows (>{max_conversation_messages} messages)")
    if not examples:
        raise RuntimeError(f"No trainable chat examples were built from {path}")
    if curriculum_mode != "none":
        print(f"  difficulty_buckets={json.dumps(difficulty_bucket_counts, ensure_ascii=False, sort_keys=True)}")
    return examples, {
        "train_data_format": "chat_messages",
        "train_renderer_strategy": "single_sequence_all_assistant_messages",
        "rows_skipped_by_message_limit": rows_skipped,
        "rows_tools_injected": rows_tools_injected,
        "max_conversation_messages": max_conversation_messages,
        "difficulty_bucket_counts": difficulty_bucket_counts,
        "curriculum_mode": curriculum_mode,
    }


def build_train_examples(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    args: argparse.Namespace,
    path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    uses_chat_format = [row_uses_chat_messages(row) for row in rows]
    if any(uses_chat_format) and not all(uses_chat_format):
        raise RuntimeError(f"{path} mixes chat-format and instruction-format rows")
    if all(uses_chat_format):
        renderer_name, renderer = build_chat_renderer(tokenizer, str(args.base_model))
        examples, context = build_chat_train_examples(
            rows,
            renderer,
            path,
            max_conversation_messages=int(getattr(args, "max_conversation_messages", 0)),
            curriculum_mode=str(getattr(args, "train_curriculum", "none") or "none"),
        )
        context.update(
            {
                "train_renderer_name": renderer_name,
                "train_source_rows": len(rows),
                "train_examples": len(examples),
                "renderer": renderer,
            }
        )
        return examples, context
    instruction_examples = validate_instruction_train_rows(rows, path)
    return instruction_examples, {
        "train_data_format": "instruction_output",
        "train_source_rows": len(instruction_examples),
        "train_examples": len(instruction_examples),
        "renderer": None,
    }


def build_train_example_datum(
    tokenizer: Any,
    example: dict[str, Any],
    renderer: Any,
    args: argparse.Namespace,
) -> Any:
    if example["kind"] == "instruction":
        prompt_tokens = tokenizer.encode(build_train_prompt(example), add_special_tokens=True)
        return build_supervised_datum(tokenizer, prompt_tokens, str(example["output"]))
    max_length = int(args.train_max_length)
    train_on_what = TrainOnWhat(str(example["train_on_what"]))
    return conversation_to_datum(
        example["messages"],
        renderer=renderer,
        max_length=max_length if max_length > 0 else None,
        train_on_what=train_on_what,
    )


def compute_total_train_steps(
    train_row_count: int,
    *,
    batch_size: int,
    num_epochs: int,
    max_steps: int | None,
) -> int:
    if batch_size <= 0:
        raise RuntimeError(f"--batch-size must be positive, got {batch_size}")
    if train_row_count <= 0:
        raise RuntimeError(f"Train example count must be positive, got {train_row_count}")
    n_batches = math.ceil(train_row_count / batch_size)
    total_steps = n_batches * num_epochs
    if max_steps is not None and max_steps > 0:
        total_steps = min(total_steps, max_steps)
    return total_steps


def compute_lr_multiplier(schedule: str, step: int, total_steps: int) -> float:
    if total_steps <= 0:
        return 1.0
    progress = min(max(step / total_steps, 0.0), 1.0)
    if schedule == "linear":
        return 1.0 - progress
    if schedule == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    raise RuntimeError(f"Unknown lr_schedule: {schedule}")


def compute_mean_nll(fwd_bwd_result: Any, datums: list[Any]) -> tuple[float, float]:
    """Return (mean_nll, total_weight) from a cross-entropy forward_backward result."""
    loss_fn_outputs = getattr(fwd_bwd_result, "loss_fn_outputs", None)
    if loss_fn_outputs is None and isinstance(fwd_bwd_result, dict):
        loss_fn_outputs = fwd_bwd_result.get("loss_fn_outputs")
    if not isinstance(loss_fn_outputs, list):
        raise RuntimeError("forward_backward result missing loss_fn_outputs")
    total_loss = 0.0
    total_weight = 0.0
    for idx, output in enumerate(loss_fn_outputs):
        logprobs = output["logprobs"]
        if hasattr(logprobs, "tolist"):
            logprobs = logprobs.tolist()
        weights = datums[idx].loss_fn_inputs["weights"]
        if hasattr(weights, "tolist"):
            weights = weights.tolist()
        for logprob, weight in zip(logprobs, weights):
            total_loss += -float(logprob) * float(weight)
            total_weight += float(weight)
    if total_weight == 0:
        return float("nan"), 0.0
    return total_loss / total_weight, total_weight


def should_record_train_metrics_row(
    step: int,
    total_steps: int,
    every: int,
    *,
    has_merged_eval: bool,
) -> bool:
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


def datum_token_count(datum: Any) -> int:
    model_input = datum.model_input
    if hasattr(model_input, "to_ints") and callable(model_input.to_ints):
        return len(model_input.to_ints())
    return int(getattr(model_input, "length", 0))


def datum_weight_sum(datum: Any) -> float:
    weights = datum.loss_fn_inputs["weights"]
    if hasattr(weights, "tolist"):
        weights = weights.tolist()
    return sum(float(weight) for weight in weights)


def build_supervised_batch_trace_record(
    *,
    step: int,
    total_steps: int,
    epoch_idx: int,
    batch_idx: int,
    batch_examples: list[dict[str, Any]],
    datums: list[Any],
) -> dict[str, Any]:
    examples: list[dict[str, Any]] = []
    for example, datum in list(zip(batch_examples, datums, strict=False))[:3]:
        if example["kind"] == "instruction":
            prompt = build_train_prompt(example)
            assistant_preview = preview_text(str(example["output"]))
            examples.append(
                {
                    "example_id": str(example.get("example_id") or ""),
                    "format": "instruction_output",
                    "prompt_preview": preview_text(prompt),
                    "assistant_text_preview": assistant_preview,
                    "input_tokens": datum_token_count(datum),
                    "loss_tokens": int(datum_weight_sum(datum)),
                }
            )
            continue
        last_user_message = next(
            (message for message in reversed(example["messages"]) if message["role"] == "user"),
            None,
        )
        assistant_message = example["messages"][-1]
        examples.append(
            {
                "example_id": str(example.get("example_id") or ""),
                "format": "chat_messages",
                "train_on_what": str(example.get("train_on_what") or ""),
                "num_messages": len(example["messages"]),
                "last_user_preview": preview_text(
                    flatten_message_content_text(last_user_message["content"]) if last_user_message else ""
                ),
                "assistant_preview": preview_text(assistant_message_preview(assistant_message)),
                "input_tokens": datum_token_count(datum),
                "loss_tokens": int(datum_weight_sum(datum)),
            }
        )
    return {
        "step": step,
        "total_steps": total_steps,
        "epoch": epoch_idx,
        "batch_index": batch_idx + 1,
        "curriculum_stage": resolve_curriculum_stage(epoch_idx, total_steps if total_steps > 0 else 1),
        "num_sequences": len(batch_examples),
        "logged_example_count": len(examples),
        "examples": examples,
    }


def build_state_save_name(base_model: str, log_path: Path) -> str:
    model_slug = re.sub(r"[^a-z0-9]+", "-", base_model.lower()).strip("-")
    output_slug = re.sub(r"[^a-z0-9]+", "-", log_path.name.lower()).strip("-") or "latest"
    return f"{EXPERIMENT_DIR.name}-{output_slug}-{model_slug}-sft"


def checkpoint_save_names(base_name: str) -> tuple[str, str]:
    return f"{base_name}-state", f"{base_name}-sampler"


def create_training_client(
    service_client: Any,
    args: argparse.Namespace,
    *,
    resume_state_path: str | None = None,
) -> Any:
    if resume_state_path is not None:
        raise RuntimeError("resume_state_path is not supported in vitabench yet")
    create_fn = getattr(service_client, "create_lora_training_client", None)
    if not callable(create_fn):
        raise RuntimeError("Service client must expose create_lora_training_client")
    return resolve_api_result(
        create_fn(
            base_model=args.base_model,
            rank=int(args.rank),
            seed=int(args.seed),
            train_mlp=True,
            train_attn=True,
            train_unembed=True,
        )
    )


def save_training_state(training_client: Any, save_name: str) -> str | None:
    save_fn = getattr(training_client, "save_state", None)
    if not callable(save_fn):
        print("warning: training client does not expose save_state(); skipping checkpoint")
        return None
    return extract_api_path(resolve_api_result(save_fn(name=save_name)))


def save_sampler_checkpoint(training_client: Any, save_name: str) -> str | None:
    save_fn = getattr(training_client, "save_weights_for_sampler", None)
    if not callable(save_fn):
        print("warning: training client does not expose save_weights_for_sampler(); skipping sampler checkpoint")
        return None
    return extract_api_path(resolve_api_result(save_fn(name=save_name)))


def reset_supervised_append_streams(
    log_path: Path,
    *,
    resume_checkpoint: dict[str, Any] | None = None,
    include_periodic_eval: bool = True,
    include_checkpoints: bool = True,
    include_train_metrics: bool = True,
    include_batch_trace: bool = True,
) -> None:
    if resume_checkpoint is not None:
        return
    log_path.mkdir(parents=True, exist_ok=True)
    for path, enabled in (
        (log_path / "eval" / "periodic.jsonl", include_periodic_eval),
        (log_path / "train" / "checkpoints.jsonl", include_checkpoints),
        (log_path / "train" / "metrics.jsonl", include_train_metrics),
        (log_path / "train" / "batches.jsonl", include_batch_trace),
    ):
        if enabled:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")
        elif path.exists():
            path.unlink()


def shuffled_train_rows_for_epoch(
    train_rows: list[dict[str, Any]],
    *,
    seed: int,
    epoch_idx: int,
    total_epochs: int,
    curriculum_mode: str,
) -> list[dict[str, Any]]:
    shuffled = list(train_rows)
    stage = resolve_curriculum_stage(epoch_idx, total_epochs)
    if curriculum_mode == "bucketed":
        for example in shuffled:
            example["difficulty_weight"] = curriculum_bucket_weight(
                stage,
                list(example.get("difficulty_buckets") or [example.get("difficulty_bucket") or "easy"]),
            )
        shuffled = weighted_shuffle_examples(shuffled, seed=f"{seed}:{epoch_idx}:{stage}", stage=stage)
    else:
        random.Random(f"{seed}:{epoch_idx}").shuffle(shuffled)
    return shuffled


def run_train(train_rows: list[dict[str, Any]], paths: dict[str, Path], args: argparse.Namespace, log_path: Path) -> dict[str, Any]:
    service_client = create_service_client(timeout=args.mint_timeout)
    training_client = create_training_client(service_client, args)
    tokenizer = get_tokenizer(training_client, args.base_model)
    train_examples, train_context = build_train_examples(
        train_rows,
        tokenizer,
        args,
        Path(args.train_data),
    )
    renderer = train_context.get("renderer")
    print(
        "train_data_format="
        f"{train_context.get('train_data_format')} "
        f"renderer={train_context.get('train_renderer_name', '<none>')} "
        f"strategy={train_context.get('train_renderer_strategy', 'single_turn')} "
        f"source_rows={train_context.get('train_source_rows')} "
        f"train_examples={train_context.get('train_examples')}"
    )

    batch_size = int(args.batch_size)
    if batch_size <= 0:
        raise RuntimeError(f"--batch-size must be positive, got {batch_size}")
    n_batches = math.ceil(len(train_examples) / batch_size)
    total_steps = compute_total_train_steps(
        len(train_examples),
        batch_size=batch_size,
        num_epochs=int(args.num_epochs),
        max_steps=int(args.max_steps),
    )
    reset_supervised_append_streams(
        log_path,
        resume_checkpoint=None,
        include_periodic_eval=False,
        include_checkpoints=True,
        include_train_metrics=True,
        include_batch_trace=True,
    )

    final_loss = float("inf")
    step = 0
    base_lr = float(args.learning_rate)
    save_every = max(0, int(args.save_every))
    metrics_every = max(1, int(args.train_metrics_every))
    started_at = time.time()
    state_name_prefix = build_state_save_name(args.base_model, log_path)

    for epoch_idx in range(int(args.num_epochs)):
        shuffled = shuffled_train_rows_for_epoch(
            train_examples,
            seed=int(args.seed),
            epoch_idx=epoch_idx,
            total_epochs=int(args.num_epochs),
            curriculum_mode=str(getattr(args, "train_curriculum", "none") or "none"),
        )
        for batch_idx in range(n_batches):
            if step >= total_steps:
                break

            step_started_at = time.time()
            learning_rate = base_lr * compute_lr_multiplier(str(args.lr_schedule), step, total_steps)
            batch_examples = shuffled[batch_idx * batch_size : (batch_idx + 1) * batch_size]
            datums = [
                build_train_example_datum(tokenizer, example, renderer, args)
                for example in batch_examples
            ]

            num_tokens = 0
            for datum in datums:
                num_tokens += datum_token_count(datum)

            forward_backward_fn = getattr(training_client, "forward_backward", None)
            if not callable(forward_backward_fn):
                raise RuntimeError("Training client must expose forward_backward")
            fwd_bwd_result = resolve_api_result(forward_backward_fn(datums, loss_fn="cross_entropy"))
            final_loss, total_weight = compute_mean_nll(fwd_bwd_result, datums)

            optim_step_fn = getattr(training_client, "optim_step", None)
            if not callable(optim_step_fn):
                raise RuntimeError("Training client must expose optim_step")
            optim_step_result = resolve_api_result(
                optim_step_fn(types.AdamParams(learning_rate=learning_rate))
            )

            step += 1
            step_time = time.time() - step_started_at
            progress = step / total_steps if total_steps > 0 else 1.0
            tokens_per_second = num_tokens / step_time if step_time > 0 else 0.0

            step_record: dict[str, Any] = {
                "step": step,
                "epoch": epoch_idx,
                "curriculum_stage": resolve_curriculum_stage(epoch_idx, int(args.num_epochs)),
                "train_mean_nll": final_loss,
                "learning_rate": learning_rate,
                "num_sequences": len(datums),
                "num_tokens": num_tokens,
                "num_loss_tokens": int(total_weight),
                "step_time_seconds": round(step_time, 3),
                "tokens_per_second": round(tokens_per_second, 1),
                "progress": round(progress, 4),
                "lora_rank": int(args.rank),
            }
            optim_metrics = getattr(optim_step_result, "metrics", None)
            if isinstance(optim_metrics, dict):
                for key, value in optim_metrics.items():
                    if key not in step_record:
                        step_record[key] = value
            if should_record_train_metrics_row(
                step,
                total_steps,
                metrics_every,
                has_merged_eval=False,
            ):
                append_jsonl(paths["train_metrics"], step_record)
            append_jsonl(
                paths["train_batches"],
                build_supervised_batch_trace_record(
                    step=step,
                    total_steps=total_steps,
                    epoch_idx=epoch_idx,
                    batch_idx=batch_idx,
                    batch_examples=batch_examples,
                    datums=datums,
                ),
            )

            if save_every > 0 and step % save_every == 0:
                checkpoint_name = f"{state_name_prefix}-step-{step:06d}"
                state_save_name, sampler_save_name = checkpoint_save_names(checkpoint_name)
                checkpoint_row: dict[str, Any] = {
                    "name": checkpoint_name,
                    "step": step,
                    "epoch": epoch_idx,
                    "batch": batch_idx + 1,
                }
                state_path = save_training_state(training_client, state_save_name)
                sampler_path = save_sampler_checkpoint(training_client, sampler_save_name)
                if state_path:
                    checkpoint_row["state_path"] = state_path
                if sampler_path:
                    checkpoint_row["sampler_path"] = sampler_path
                append_jsonl(paths["train_checkpoints"], checkpoint_row)

            if should_print_train_step(step, total_steps, int(args.train_print_every)):
                print(
                    f"  Step {step}/{total_steps} ({progress:.0%}): "
                    f"loss={final_loss:.4f} lr={learning_rate:.6f} "
                    f"tok/s={tokens_per_second:.0f} step_time={step_time:.1f}s"
                )
        if step >= total_steps:
            break

    final_state_name, final_sampler_name = checkpoint_save_names(f"{state_name_prefix}-final")
    final_state_path = save_training_state(training_client, final_state_name)
    final_sampler_path = save_sampler_checkpoint(training_client, final_sampler_name)
    final_checkpoint_row = {
        "name": f"{state_name_prefix}-final",
        "step": step,
        "epoch": int(args.num_epochs),
        "batch": 0,
        "state_path": final_state_path,
        "sampler_path": final_sampler_path,
    }
    append_jsonl(paths["train_checkpoints"], final_checkpoint_row)

    metrics = {
        "train_duration_seconds": round(time.time() - started_at, 1),
        "train_steps": float(step),
        "train_total_steps": float(total_steps),
        "train_mean_nll": final_loss,
        "train_sampler_path": final_sampler_path or "",
        "train_state_path": final_state_path or "",
        "train_data_format": str(train_context.get("train_data_format") or ""),
        "train_example_count": float(train_context.get("train_examples") or 0),
        "train_source_rows": float(train_context.get("train_source_rows") or 0),
    }
    emit_metric_lines(
        {
            "train_steps": metrics["train_steps"],
            "train_total_steps": metrics["train_total_steps"],
            "train_mean_nll": metrics["train_mean_nll"],
            "train_duration_seconds": metrics["train_duration_seconds"],
        }
    )
    return metrics


# ===== Runtime entrypoints =====

def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    eval_data_arg = resolve_eval_data_arg(
        args.eval_data,
        dry_run=args.dry_run,
        eval_only=args.eval_only,
    )
    eval_manifest = load_eval_dataset(Path(eval_data_arg)) if eval_data_arg else None
    log_path = prepare_run_dir(Path(args.log_path).expanduser().resolve())
    paths = build_run_paths(log_path)
    ensure_parent(paths["console_log"])
    run_start = time.time()
    run_mode = "dry_run" if args.dry_run else ("eval_only" if args.eval_only else "train_then_eval")
    run_payload = {
        "status": "running",
        "run_mode": run_mode,
        "experiment": "vitabench",
        "dry_run": bool(args.dry_run),
        "eval_only": bool(args.eval_only),
        "base_model": args.base_model,
        "max_concurrent_requests": int(args.max_concurrent_requests),
        "command": " ".join(shlex.quote(part) for part in (sys.argv if argv is None else [Path(__file__).name, *argv])),
        "train_data": str(args.train_data or ""),
        "eval_data": eval_data_arg,
        "artifacts": {
            "eval": {
                "examples": str(paths["examples"].relative_to(log_path)),
                "predictions": str(paths["predictions"].relative_to(log_path)),
                "metrics": str(paths["metrics"].relative_to(log_path)),
                "official_simulation": str(paths["simulation"].relative_to(log_path)),
            },
            "train": {
                "metrics": str(paths["train_metrics"].relative_to(log_path)),
                "checkpoints": str(paths["train_checkpoints"].relative_to(log_path)),
                "batches": str(paths["train_batches"].relative_to(log_path)),
            },
        },
        "overlap_audit": compute_overlap_summary(str(args.train_data or ""), eval_data_arg),
        "args": vars(args),
    }
    if eval_manifest is not None:
        run_payload["resolved_eval"] = build_resolved_eval_run_config(eval_manifest, args)
    write_json(paths["run_json"], run_payload)

    with paths["console_log"].open("w", encoding="utf-8") as console_handle:
        tee = TeeStream(sys.stdout, console_handle)
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        sys.stdout = tee
        sys.stderr = tee
        try:
            if args.dry_run:
                metrics = run_dry_run(eval_manifest, paths, args)
            elif args.eval_only:
                metrics = run_eval_only(eval_manifest, paths, args, log_path, run_payload=run_payload)
            else:
                train_metrics = run_train(
                    normalize_train_rows(Path(args.train_data)),
                    paths,
                    args,
                    log_path,
                )
                eval_metrics = run_post_train_eval(
                    eval_data_arg,
                    train_metrics=train_metrics,
                    paths=paths,
                    args=args,
                    log_path=log_path,
                    run_payload=run_payload,
                )
                metrics = {**train_metrics, **eval_metrics}
            run_payload["status"] = "completed"
            run_payload["metrics"] = metrics
            run_payload["wall_time_seconds"] = time.time() - run_start
            write_json(paths["run_json"], run_payload)
            return 0
        except Exception as exc:
            run_payload["status"] = "failed"
            run_payload["error"] = str(exc)
            run_payload["wall_time_seconds"] = time.time() - run_start
            write_json(paths["run_json"], run_payload)
            print(f"ERROR {exc}", file=original_stderr)
            return 1
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


# ===== Entry point =====

if __name__ == "__main__":
    raise SystemExit(main())
