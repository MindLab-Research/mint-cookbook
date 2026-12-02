#!/usr/bin/env python3
"""gpqa_diamond_grpo - direct GRPO on GPQA-Diamond with the simple-evals prompt/scorer.

This experiment runs RL (GRPO) on the 198-row GPQA-Diamond benchmark using the
MinT runtime, then reports the frozen-benchmark pass rate.

Benchmark contract (see README.md "Benchmark contract"):
  prompt  - simple-evals QUERY_TEMPLATE_MULTICHOICE, answer options randomized
            once per rollout group and shared by every sample in that group
  parser  - simple-evals ANSWER_PATTERN_MULTICHOICE regex
  scorer  - exact string equality on the extracted letter; reward 1.0 / 0.0.
            There is no LLM judge, so reward is deterministic and free.
  metric  - METRIC gpqa_diamond_accuracy=<0..1> (primary), plus reward/format stats

Train-on-test note: GPQA-Diamond has no official train split, so this
experiment deliberately trains and evaluates on the same 198 rows (an RL
self-improvement loop, not supervised memorization). See AGENTS.md.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

# ===== Paths and constants =====

EXPERIMENT_DIR = Path(__file__).resolve().parent
DATA_DIR = EXPERIMENT_DIR / "data"
DEFAULT_TRAIN_DATA_PATH = DATA_DIR / "train" / "full.csv"
DEFAULT_EVAL_DATA_PATH = DATA_DIR / "eval" / "full.csv"
DEFAULT_LOG_DIR = EXPERIMENT_DIR / "artifacts" / "latest"
LOCAL_ENV_KEYS = ("MINT_API_KEY", "MINT_BASE_URL")

GPQA_EXPECTED_ROWS = 198

# simple-evals prompt, verbatim (gpqa_eval.py). Do not reflow the text: the
# benchmark contract is the byte-exact upstream prompt.
QUERY_TEMPLATE_MULTICHOICE = """
Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{Question}

A) {A}
B) {B}
C) {C}
D) {D}
""".strip()

# simple-evals common.py, verbatim.
ANSWER_PATTERN_MULTICHOICE = r"(?i)Answer[ \t]*:[ \t]*\$?([A-D])\$?"

REQUIRED_CSV_COLUMNS = (
    "Question",
    "Correct Answer",
    "Incorrect Answer 1",
    "Incorrect Answer 2",
    "Incorrect Answer 3",
)

# MinT loss functions (engine/contract/protocol.py). GRPO uses the
# importance-sampling surrogate: the datum's weights ARE the signed
# group-normalized advantages and logprobs carries the rollout policy.
# ppo is the PPO-clipped surrogate (PR #3 contract: -min(r*A, clip(r)*A)*w
# with asymmetric clip_low/clip_high thresholds).
LOSS_FN_IMPORTANCE_SAMPLING = "importance_sampling"
LOSS_FN_PPO = "ppo"


# ===== Local env loading =====


def load_local_env(path: Path) -> None:
    """Load KEY=value pairs from a local .env without overriding the shell."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def mint_base_url() -> str | None:
    return os.environ.get("MINT_BASE_URL")


def mint_api_key() -> str | None:
    return os.environ.get("MINT_API_KEY")


# ===== Runtime backend compatibility =====


def import_mint() -> tuple[Any, Any]:
    """Import the MinT SDK lazily so --dry-run works without it installed."""
    try:
        import mint  # type: ignore
        from mint import types  # type: ignore
    except ImportError as exc:  # pragma: no cover - environment guard
        raise RuntimeError(
            "the MinT SDK is required for live runs; install it with `uv sync`"
        ) from exc
    return mint, types


async def resolve_api_result_async(value: Any) -> Any:
    """Normalize the SDK's async return shapes into the final result.

    mint/tinker calls answer with nesting that varies by method and version:
    an ``AwaitableConcurrentFuture`` may wrap another future, or a plain
    result. Unwrap recursively (the reference GRPO experiment does the same);
    a single-level unwrap silently returns the future object itself, whose
    ``metrics``/``loss_fn_outputs`` are empty — which reads as "the trainer
    returned nothing" rather than as an error.
    """
    result_async = getattr(value, "result_async", None)
    if callable(result_async):
        return await resolve_api_result_async(await result_async())
    if asyncio.isfuture(value):
        return await resolve_api_result_async(await value)
    if hasattr(value, "__await__"):
        return await resolve_api_result_async(await value)
    result = getattr(value, "result", None)
    if callable(result):
        return await resolve_api_result_async(await asyncio.to_thread(result))
    return value


def require_method(obj: Any, *names: str, what: str) -> Any:
    for name in names:
        fn = getattr(obj, name, None)
        if callable(fn):
            return fn
    raise RuntimeError(f"{what} must expose one of {names}")


async def create_training_client(
    service_client: Any,
    args: argparse.Namespace,
    *,
    resume_state_path: str | None = None,
) -> Any:
    """Create the LoRA training client (rank/targets fixed by the experiment)."""
    create_async = getattr(service_client, "create_lora_training_client_async", None)
    if callable(create_async):
        handle = await resolve_api_result_async(
            await create_async(
                base_model=args.base_model,
                rank=args.rank,
                seed=args.seed,
                train_mlp=True,
                train_attn=True,
                train_unembed=False,
            )
        )
    else:
        create_fn = require_method(
            service_client, "create_lora_training_client", what="service client"
        )
        handle = await asyncio.to_thread(
            lambda: create_fn(
                base_model=args.base_model,
                rank=args.rank,
                seed=args.seed,
                train_mlp=True,
                train_attn=True,
                train_unembed=False,
            )
        )
    if resume_state_path:
        load_fn = require_method(
            handle, "load_state_with_optimizer", what="training client"
        )
        await resolve_api_result_async(await asyncio.to_thread(load_fn, resume_state_path))
    return handle


def get_tokenizer(training_client: Any, base_model: str) -> Any:
    fn = getattr(training_client, "get_tokenizer", None)
    if callable(fn):
        return fn()
    from transformers import AutoTokenizer  # local import: only live runs need it

    return AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)


async def _create_base_sampling_client(service_client: Any, base_model: str) -> Any:
    """Sampling client for the un-trained base model (the eval-only path)."""
    create = getattr(service_client, "create_sampling_client_async", None)
    if callable(create):
        return await resolve_api_result_async(create(base_model=base_model))
    create = require_method(
        service_client, "create_sampling_client", what="service client"
    )
    return await asyncio.to_thread(lambda: create(base_model=base_model))


async def new_sampling_client(training_client: Any, *, name: str) -> Any:
    """Export current weights and return a sampler bound to them.

    Each GRPO step re-exports so the rollout policy matches the trained policy;
    this is the documented MinT path used by the other RL experiments here.
    """
    fn_async = getattr(training_client, "save_weights_and_get_sampling_client_async", None)
    if callable(fn_async):
        return await resolve_api_result_async(await fn_async(name=name))
    fn = require_method(
        training_client,
        "save_weights_and_get_sampling_client",
        what="training client",
    )
    return await asyncio.to_thread(lambda: fn(name=name))


async def save_training_state(training_client: Any, name: str) -> str | None:
    fn = getattr(training_client, "save_state", None)
    if not callable(fn):
        return None
    result = await resolve_api_result_async(await asyncio.to_thread(lambda: fn(name)))
    path = getattr(result, "path", None)
    if path is None and isinstance(result, dict):
        path = result.get("path")
    return str(path) if path else None


async def forward_backward_async(
    training_client: Any,
    datums: Sequence[Any],
    loss_fn: str,
    loss_fn_config: dict[str, float] | None = None,
) -> Any:
    """Forward+backward, NO blind retry.

    Retrying a failed FB by re-sending the same datums to the same session
    is NOT safe on the mlite backend: gradients are never zeroed at FB entry
    and accumulate in the per-session buffer (issue #1080), and "composer
    lost connection" does not prove the worker died — it may still be alive
    and mid-backward. A blind re-send can therefore double-count gradients.

    The safe recovery is at the step level: roll back to the last
    checkpoint, rebuild the training client, and re-run the whole step
    (see forward_backward_epochs' rebuild_client)."""

    fn_async = getattr(training_client, "forward_backward_async", None)
    if callable(fn_async):
        return await resolve_api_result_async(
            await fn_async(list(datums), loss_fn=loss_fn, loss_fn_config=loss_fn_config)
        )
    fn = require_method(training_client, "forward_backward", what="training client")
    return await asyncio.to_thread(
        lambda: fn(list(datums), loss_fn=loss_fn, loss_fn_config=loss_fn_config)
    )


async def optim_step_async(
    training_client: Any, learning_rate: float, grad_clip_norm: float = 0.0,
    max_retries: int = 3, retry_base_delay: float = 10.0,
) -> Any:
    """Optimizer step with retry on transient composer loss.

    Retrying optim_step is safe: it is the ONLY consumer + reset of the
    per-session gradient buffer (mlite issue #1080). If the first attempt
    applied and only the response was lost, the retry applies a zeroed
    buffer (a near-no-op); if it never applied, the retry applies once.
    (Adam momentum may decay marginally on a zero-grad re-application —
    negligible against the alternative of losing the step entirely.)"""
    _, types = import_mint()

    async def _call() -> Any:
        params = types.AdamParams(
            learning_rate=learning_rate, grad_clip_norm=grad_clip_norm
        )
        fn_async = getattr(training_client, "optim_step_async", None)
        if callable(fn_async):
            return await resolve_api_result_async(await fn_async(params))
        fn = require_method(training_client, "optim_step", what="training client")
        return await asyncio.to_thread(lambda: fn(params))

    return await retry_async_call(
        _call, max_retries=max_retries, base_delay=retry_base_delay, label="optim_step"
    )


def ppo_loss_config(args: argparse.Namespace) -> dict[str, float]:
    """PPO clip thresholds under the engine's LossFnConfig alias keys.

    PR #3 DAPO clip-higher: the lower band stays 1-eps while the upper is
    1+eps_high, so a rare-but-advantaged token is not suppressed back into
    the trust region (engine/contract/protocol.py accepts both the
    clip_low/clip_high names and these threshold aliases).
    """
    return {
        "clip_low_threshold": 1.0 - args.ppo_clip_eps,
        "clip_high_threshold": 1.0 + args.ppo_clip_eps_high,
    }


async def forward_backward_epochs(
    training_client: Any,
    datums: Sequence[Any],
    loss_fn: str,
    loss_fn_config: dict[str, float] | None,
    learning_rate: float,
    grad_clip_norm: float,
    epochs: int,
    max_retries: int = 3,
    retry_base_delay: float = 10.0,
    rebuild_client: Any = None,
) -> tuple[Any, Any, Any, list[dict[str, float]]]:
    """Run ``epochs`` full-batch updates over the same rollout data (PR #3
    PPO contract, also used with epochs=1 for importance_sampling).

    Full-batch accumulation makes datum order irrelevant. Per-epoch
    ratio/clipfrac ride fb.metrics; a non-finite loss or gradient aborts
    before the checkpoint can advance.

    FB failures are NOT re-sent blind: a failed FB may leave half-written
    gradients in the session buffer (mlite never zeroes at FB entry, issue
    #1080), and "composer lost" does not prove the worker died. The only
    trusted state is the last checkpoint, so each retry calls
    ``rebuild_client()`` (load last state into a FRESH training client) and
    re-runs the epoch from zero. Without a rebuild callback, an FB failure
    propagates immediately (no blind retry). Returns
    (fb_result, optim_result, training_client, detail) — the client may have
    been replaced by the rebuild."""
    detail: list[dict[str, float]] = []
    fb_result = optim_result = None
    for epoch in range(1, max(1, int(epochs)) + 1):
        for attempt in range(max_retries + 1):
            try:
                fb_result = await forward_backward_async(
                    training_client, datums, loss_fn, loss_fn_config=loss_fn_config,
                )
                optim_result = await optim_step_async(
                    training_client, learning_rate, grad_clip_norm,
                    max_retries=max_retries, retry_base_delay=retry_base_delay,
                )
                break
            except Exception as exc:
                if attempt >= max_retries or rebuild_client is None:
                    raise
                delay = retry_base_delay * (2 ** attempt)
                print(
                    f"@@ forward_backward epoch={epoch} attempt {attempt + 1}/"
                    f"{max_retries + 1} failed: {type(exc).__name__}: "
                    f"{str(exc)[:140]} — rolling back to the last checkpoint "
                    f"and rebuilding the training client in {delay:.0f}s",
                    flush=True,
                )
                await asyncio.sleep(delay)
                training_client = await rebuild_client()
        fb_metrics = getattr(fb_result, "metrics", None) or {}
        optim_metrics = getattr(optim_result, "metrics", None) or {}
        loss = metric_value(fb_metrics, "loss:mean")
        grad_norm = metric_value(optim_metrics, "grad_norm")
        if not math.isfinite(loss) or not math.isfinite(grad_norm):
            raise RuntimeError(
                f"non-finite training loss/gradient at epoch {epoch}; "
                "checkpoint not advanced"
            )
        detail.append(
            {
                "epoch": float(epoch),
                "loss": loss,
                "grad_norm": grad_norm,
                "ratio_mean": metric_value(fb_metrics, "ratio:mean"),
                "clipfrac_mean": metric_value(fb_metrics, "clipfrac:mean"),
            }
        )
    return fb_result, optim_result, training_client, detail


def metric_value(metrics: Any, key: str) -> float:
    if not isinstance(metrics, dict):
        metrics = getattr(metrics, "__dict__", {}) or {}
    value = metrics.get(key)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


# ===== CLI =====


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GPQA-Diamond GRPO (simple-evals prompt/scorer, MinT runtime)"
    )
    parser.add_argument("--train-data", default=str(DEFAULT_TRAIN_DATA_PATH))
    parser.add_argument("--eval-data", default=str(DEFAULT_EVAL_DATA_PATH))
    parser.add_argument("--base-model", default="Qwen/Qwen3.6-35B-A3B")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-path", default=str(DEFAULT_LOG_DIR))
    parser.add_argument("--mint-timeout", type=float, default=3600.0)
    parser.add_argument("--client-create-timeout", type=float, default=1800.0)

    # -- run mode
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from the latest checkpoint in --log-path: load its "
        "optimizer state, start at next_step, and trim any step records "
        "at or beyond next_step from metrics/rollouts/periodic jsonl files.",
    )
    parser.add_argument("--load-checkpoint-path", default="")
    parser.add_argument("--save-state-name", default="")

    # -- GRPO loop (defaults mirror the HLE-Hard-RL GPQA-Diamond recipe)
    parser.add_argument("--grpo-steps", type=int, default=20)
    parser.add_argument("--groups-per-batch", type=int, default=64)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--rl-learning-rate", type=float, default=1e-5)
    parser.add_argument("--rl-temperature", type=float, default=1.0)
    parser.add_argument("--rl-top-p", type=float, default=0.95)
    parser.add_argument("--rl-max-tokens", type=int, default=131072)
    parser.add_argument(
        "--rl-loss",
        choices=("importance_sampling", "ppo"),
        default="importance_sampling",
        help="GRPO surrogate. importance_sampling = -ratio*adv*w (Tinker "
        "contract); ppo = -min(ratio*adv, clip(ratio)*adv)*w with the "
        "asymmetric DAPO clip-higher band (PR #3 gpqa contract).",
    )
    parser.add_argument("--ppo-clip-eps", type=float, default=0.2)
    parser.add_argument("--ppo-clip-eps-high", type=float, default=0.28)
    parser.add_argument(
        "--ppo-epochs",
        type=int,
        default=1,
        help="full-batch inner updates per step over the same rollout data "
        "(PR #3: 1; watch the epoch-2+ clipfrac — heavily clipped extra "
        "epochs carry no signal).",
    )
    parser.add_argument(
        "--advantage-mode",
        choices=("std", "raw"),
        default="std",
        help="std = z-score (r-mean)/std (port default); raw = Dr.GRPO-style "
        "within-group deviation without std normalization (PR #3 2026-10-05 "
        "decision: z-score amplifies narrow-variance groups).",
    )
    parser.add_argument(
        "--grad-clip-norm",
        type=float,
        default=0.0,
        help="optim-step global gradient clip (SDK default 0.0 = OFF). "
        "PR #3 keeps 1.0 for every epoch (a pathological batch walked the "
        "weights once with clipping off).",
    )
    parser.add_argument(
        "--sample-max-retries",
        type=int,
        default=3,
        help="retry a failed sample request this many times with exponential "
        "backoff (shared clusters drop composers mid-request; 0 = no retry).",
    )
    parser.add_argument(
        "--sample-retry-base-delay",
        type=float,
        default=10.0,
        help="base seconds for the sample-retry exponential backoff.",
    )
    parser.add_argument("--max-concurrent-requests", type=int, default=64)
    parser.add_argument("--eval-every-steps", type=int, default=0)
    parser.add_argument(
        "--save-state-every-steps",
        type=int,
        default=1,
        help="save an optimizer checkpoint every N steps (default 1: every "
        "step, so a killed run resumes from the last completed step).",
    )
    parser.add_argument("--train-rollout-jsonl", action="store_true", default=True)
    parser.add_argument("--no-train-rollout-jsonl", dest="train_rollout_jsonl",
                        action="store_false")

    # -- eval
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--eval-num-samples", type=int, default=1)
    parser.add_argument("--eval-temperature", type=float, default=1.0)
    parser.add_argument("--eval-top-p", type=float, default=1.0)
    parser.add_argument("--eval-max-tokens", type=int, default=131072)

    args = parser.parse_args(argv)

    if args.groups_per_batch < 1:
        parser.error("--groups-per-batch must be >= 1")
    if args.group_size < 2:
        # A single sample per group has zero advantage by construction, so the
        # step would produce no gradient. Refuse rather than train on noise.
        parser.error("--group-size must be >= 2 (GRPO needs in-group contrast)")
    if args.grpo_steps < 0:
        parser.error("--grpo-steps must be >= 0")
    if args.rank < 1:
        parser.error("--rank must be >= 1")
    if args.ppo_epochs < 1:
        parser.error("--ppo-epochs must be >= 1")
    if args.sample_max_retries < 0:
        parser.error("--sample-max-retries must be >= 0")
    if args.sample_retry_base_delay < 0:
        parser.error("--sample-retry-base-delay must be >= 0")
    if not 0.0 < args.ppo_clip_eps < 1.0:
        parser.error("--ppo-clip-eps must be in (0, 1)")
    if not 0.0 < args.ppo_clip_eps_high < 1.0:
        parser.error("--ppo-clip-eps-high must be in (0, 1)")
    return args


# ===== Infrastructure helpers =====


@dataclass
class RunState:
    """Loop state carried across steps (also what a resume restores)."""

    completed_steps: int = 0
    next_step: int = 1
    sampler_path: str | None = None
    state_path: str | None = None


def read_last_checkpoint(checkpoints_path: Path) -> dict[str, Any] | None:
    """Return the last checkpoint record, or None when the file is absent/empty."""
    if not checkpoints_path.is_file():
        return None
    last: dict[str, Any] | None = None
    for line in checkpoints_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        last = json.loads(line)
    return last


def trim_run_artifacts(run_dir: Path, next_step: int) -> int:
    """Drop step records at or beyond ``next_step`` from the run artifacts so a
    resume re-runs only the un-committed steps. Returns rows removed."""
    removed = 0
    for rel in (
        "train/metrics.jsonl",
        "train/rollouts.jsonl",
        "eval/periodic.jsonl",
    ):
        path = run_dir / rel
        if not path.is_file():
            continue
        kept: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                step = int(json.loads(line).get("step"))
            except (ValueError, TypeError, json.JSONDecodeError):
                kept.append(line)  # unparseable lines survive untouched
                continue
            if step < next_step:
                kept.append(line)
            else:
                removed += 1
        path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    return removed


@dataclass
class RolloutGroup:
    """One prompt group: a question, its gold letter, and its samples."""

    step: int
    row_index: int
    row: dict[str, Any]
    prompt_tokens: list[int]
    gold_letter: str
    prompt_text: str
    tokens: list[list[int]] = field(default_factory=list)
    logprobs: list[list[float]] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    extracted: list[str | None] = field(default_factory=list)
    advantages: list[float] = field(default_factory=list)


def make_float_tensor_data(values: Sequence[float]) -> Any:
    _, types = import_mint()
    return types.TensorData(
        data=[float(v) for v in values], shape=[len(values)], dtype="float32"
    )


def make_int_tensor_data(values: Sequence[int]) -> Any:
    _, types = import_mint()
    return types.TensorData(
        data=[int(v) for v in values], shape=[len(values)], dtype="int64"
    )


def build_prompt_tokens(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    """Render chat messages to token ids (generation prompt included).

    ``apply_chat_template`` returns a bare list on some transformers versions
    and a ``BatchEncoding`` (with input_ids/attention_mask) on others; normalize
    both, or the caller silently iterates over the mapping's KEYS.
    """
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True
    )
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    elif isinstance(ids, dict) and "input_ids" in ids:
        ids = ids["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if isinstance(ids, list) and ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return [int(token) for token in ids]


def decode_tokens(tokenizer: Any, tokens: Sequence[int]) -> str:
    try:
        return tokenizer.decode(list(tokens), skip_special_tokens=True)
    except Exception:  # noqa: BLE001 - decoding is diagnostic only
        return ""


def select_cyclic_rows(rows: list[dict[str, Any]], step: int, count: int) -> list[dict[str, Any]]:
    """Deterministic cyclic window over the dataset (PR #3 semantics).

    ``step`` is 1-based. Every ``ceil(len(rows)/count)`` steps the window has
    covered the whole dataset once, with no repeats inside a step.
    """
    if not rows:
        raise RuntimeError("dataset is empty")
    total = len(rows)
    start = ((step - 1) * count) % total
    return [rows[(start + offset) % total] for offset in range(count)]


async def retry_async_call(
    call: Any,
    *,
    max_retries: int,
    base_delay: float,
    label: str,
) -> Any:
    """Run an async ``call`` with exponential backoff on transient failures.

    Shared-cluster backends can drop a composer mid-request
    (``RequestFailedError: composer instance lost connection``) and the SDK
    does not retry those. Retry here so a long GRPO run survives engine
    churn; the per-request SDK timeout bounds each attempt, so the backoff
    never stacks on a hung backend.
    """
    attempt = 0
    while True:
        try:
            return await call()
        except Exception as exc:  # SDK error classes vary across versions
            attempt += 1
            if attempt > max_retries:
                raise
            delay = base_delay * (2 ** (attempt - 1))
            print(
                f"@@ {label} attempt {attempt}/{max_retries} failed: "
                f"{type(exc).__name__}: {str(exc)[:140]} — "
                f"retrying in {delay:.0f}s",
                flush=True,
            )
            await asyncio.sleep(delay)


async def sample_group_async(
    sampler: Any,
    prompt_tokens: list[int],
    *,
    num_samples: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    stop_token_ids: Sequence[int] | None = None,
    max_retries: int = 3,
    retry_base_delay: float = 10.0,
) -> Any:
    """One prompt -> num_samples completions, with per-token logprobs.

    The request is retried with exponential backoff (``max_retries`` attempts,
    base delay ``retry_base_delay``) so transient composer disconnects on a
    shared cluster do not kill the run."""
    _, types = import_mint()
    prompt = types.ModelInput.from_ints(tokens=prompt_tokens)
    kwargs: dict[str, Any] = {
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    if stop_token_ids:
        kwargs["stop_token_ids"] = list(stop_token_ids)
    sampling_params = types.SamplingParams(**kwargs)

    async def _call() -> Any:
        fn_async = getattr(sampler, "sample_async", None)
        if callable(fn_async):
            return await resolve_api_result_async(
                await fn_async(
                    prompt=prompt, num_samples=num_samples, sampling_params=sampling_params
                )
            )
        fn = require_method(sampler, "sample", what="sampling client")
        return await asyncio.to_thread(
            lambda: fn(prompt=prompt, num_samples=num_samples, sampling_params=sampling_params)
        )

    return await retry_async_call(
        _call,
        max_retries=max_retries,
        base_delay=retry_base_delay,
        label="sample",
    )


def extract_group_sequences(sample_result: Any) -> tuple[list[list[int]], list[list[float]]]:
    """Pull (tokens, logprobs) per sequence out of a sample response."""
    sequences = getattr(sample_result, "sequences", None)
    if sequences is None and isinstance(sample_result, list):
        sequences = sample_result
    if sequences is None:
        return [], []
    tokens_group: list[list[int]] = []
    logprobs_group: list[list[float]] = []
    for sequence in sequences:
        tokens = [int(t) for t in (getattr(sequence, "tokens", None) or [])]
        logprobs = [float(lp) for lp in (getattr(sequence, "logprobs", None) or [])]
        tokens_group.append(tokens)
        logprobs_group.append(logprobs)
    return tokens_group, logprobs_group


def group_advantages(rewards: Sequence[float], mode: str = "std") -> list[float]:
    """GRPO in-group baseline.

    std: z-score (r - mean) / (std + eps) — the port default.
    raw: within-group deviation only, no std normalization (Dr.GRPO, PR #3
    2026-10-05 decision: the z-scored form amplified judge noise to full
    magnitude for narrow-variance groups)."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    if mode == "raw":
        return [r - mean for r in rewards]
    if len(rewards) > 1:
        variance = sum((r - mean) ** 2 for r in rewards) / (len(rewards) - 1)
        std = math.sqrt(variance)
    else:
        std = 0.0
    return [(r - mean) / (std + 1e-6) for r in rewards]


def build_datums_for_group(group: RolloutGroup, types_module: Any) -> list[Any]:
    """Turn one scored rollout group into importance-sampling datums.

    Layout per datum (matches the other RL experiments in this repo):
      model_input   = (prompt + response)[:-1]
      target_tokens = model_input shifted by one (target[i] == input[i+1])
      logprobs      = rollout policy logprobs (0.0 over the prompt span)
      advantages    = group-normalized advantage broadcast over the response
      weights       = 0.0 over the prompt span, 1.0 over the response

    The prompt span keeps weight 0, so its targets carry no loss — but they
    cannot be zero-filled: mlite packs THD and fails loud unless the targets
    really are the shifted inputs ("THD packing requires targets == input
    shifted by one"), even where the weights are 0.
    """
    if not group.tokens:
        return []
    prefix_len = max(len(group.prompt_tokens) - 1, 0)
    datums: list[Any] = []
    for tokens, logprobs, advantage in zip(
        group.tokens, group.logprobs, group.advantages, strict=False
    ):
        if not tokens:
            continue
        if len(logprobs) != len(tokens):
            # Truncated/partial logprobs cannot be trusted for the ratio; skip
            # this trajectory rather than fabricate zeros.
            continue
        full_tokens = list(group.prompt_tokens) + list(tokens)
        target_tokens = full_tokens[1:]
        padded_logprobs = [0.0] * prefix_len + list(logprobs)
        padded_advantages = [0.0] * prefix_len + [float(advantage)] * len(tokens)
        padded_weights = [0.0] * prefix_len + [1.0] * len(tokens)
        datums.append(
            types_module.Datum(
                model_input=types_module.ModelInput.from_ints(tokens=full_tokens[:-1]),
                loss_fn_inputs={
                    "target_tokens": make_int_tensor_data(target_tokens),
                    "logprobs": make_float_tensor_data(padded_logprobs),
                    "advantages": make_float_tensor_data(padded_advantages),
                    "weights": make_float_tensor_data(padded_weights),
                },
            )
        )
    return datums


# ===== Training helpers =====


async def grpo_train_loop(
    service_client: Any,
    training_client: Any,
    tokenizer: Any,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    args: argparse.Namespace,
    run_dir: Path,
    state: RunState,
) -> tuple[dict[str, float], str | None]:
    """GRPO: rollout -> reward -> group advantage -> IS forward_backward -> optim."""
    _, types = import_mint()
    train_dir = run_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = train_dir / "metrics.jsonl"
    rollouts_path = train_dir / "rollouts.jsonl"
    checkpoints_path = train_dir / "checkpoints.jsonl"

    sampler = await new_sampling_client(training_client, name=f"gpqa-step-{state.next_step - 1}")
    sampler_path = None
    semaphore = asyncio.Semaphore(max(args.max_concurrent_requests, 1))
    stop_token_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id else None

    last_metrics: dict[str, float] = {}

    for step in range(state.next_step, args.grpo_steps + 1):
        step_started = time.time()
        step_rows = select_cyclic_rows(train_rows, step, args.groups_per_batch)

        async def run_one(row_index: int, row: dict[str, Any]) -> RolloutGroup:
            async with semaphore:
                # Option order is drawn ONCE for the whole group (seeded from
                # seed/step/row so a re-run reproduces the same prompt): every
                # member must see identical choices, or the gold letter differs
                # between them and the in-group comparison is meaningless.
                group_rng = rollout_rng(args.seed, step, row_index)
                prompt_text, gold = format_question_with_answer(row, rng=group_rng)
                messages = [{"role": "user", "content": prompt_text}]
                prompt_tokens = await asyncio.to_thread(
                    build_prompt_tokens, tokenizer, messages
                )
                result = await sample_group_async(
                    sampler,
                    prompt_tokens,
                    num_samples=args.group_size,
                    max_tokens=args.rl_max_tokens,
                    temperature=args.rl_temperature,
                    top_p=args.rl_top_p,
                    stop_token_ids=stop_token_ids,
                    max_retries=args.sample_max_retries,
                    retry_base_delay=args.sample_retry_base_delay,
                )
            group = RolloutGroup(
                step=step,
                row_index=row_index,
                row=row,
                prompt_tokens=prompt_tokens,
                gold_letter=gold,
                prompt_text=prompt_text,
            )
            tokens_group, logprobs_group = extract_group_sequences(result)
            group.tokens = tokens_group
            group.logprobs = logprobs_group
            group.texts = [
                await asyncio.to_thread(decode_tokens, tokenizer, tokens)
                for tokens in tokens_group
            ]
            group.extracted = [extract_answer(text) for text in group.texts]
            group.rewards = [
                score_response(extracted, gold) for extracted in group.extracted
            ]
            group.advantages = group_advantages(
                group.rewards, mode=args.advantage_mode
            )
            return group

        groups = await asyncio.gather(
            *(run_one(index, row) for index, row in enumerate(step_rows, start=1))
        )

        datums: list[Any] = []
        reward_values: list[float] = []
        format_hits = 0
        trajectory_total = 0
        for group in groups:
            reward_values.extend(group.rewards)
            format_hits += sum(1 for extracted in group.extracted if extracted)
            trajectory_total += len(group.tokens)
            datums.extend(build_datums_for_group(group, types))

        if not datums:
            raise RuntimeError(
                f"step {step}: no usable trajectories (check sampler logprobs); "
                "refusing to optim_step on an empty batch"
            )

        loss_fn = args.rl_loss
        loss_fn_config = ppo_loss_config(args) if loss_fn == "ppo" else None

        async def rebuild_client() -> Any:
            """Roll back to the last saved checkpoint and rebuild the training
            client. The last checkpoint is the only state we can trust after
            an FB failure (gradients may be half-written in the dead session)."""
            if not state.state_path:
                raise RuntimeError(
                    "no checkpoint to roll back to; cannot safely retry "
                    "forward_backward after a failure"
                )
            print(
                f"@@ rebuilding training client from {str(state.state_path)[:60]}...",
                flush=True,
            )
            return await create_training_client(
                service_client, args, resume_state_path=state.state_path
            )

        fb_result, optim_result, training_client, ppo_epoch_detail = (
            await forward_backward_epochs(
                training_client,
                datums,
                loss_fn,
                loss_fn_config,
                args.rl_learning_rate,
                args.grad_clip_norm,
                args.ppo_epochs,
                max_retries=args.sample_max_retries,
                retry_base_delay=args.sample_retry_base_delay,
                rebuild_client=rebuild_client,
            )
        )
        fb_metrics = getattr(fb_result, "metrics", None) or {}
        optim_metrics = getattr(optim_result, "metrics", None) or {}

        reward_mean = sum(reward_values) / len(reward_values) if reward_values else 0.0
        format_rate = format_hits / trajectory_total if trajectory_total else 0.0
        step_metrics = {
            "reward_mean": reward_mean,
            "format_rate": format_rate,
            "loss_fn": loss_fn,
            "loss_mean": metric_value(fb_metrics, "loss:mean"),
            "ratio_mean": metric_value(fb_metrics, "ratio:mean"),
            "clipfrac_mean": metric_value(fb_metrics, "clipfrac:mean"),
            "grad_norm": metric_value(optim_metrics, "grad_norm"),
            "datums": float(len(datums)),
            "trajectories": float(trajectory_total),
            "step_seconds": round(time.time() - step_started, 1),
            "accepted_groups": float(len(groups)),
            "ppo_epoch_detail": ppo_epoch_detail,
        }
        last_metrics = step_metrics
        state.completed_steps = step
        state.next_step = step + 1

        print(
            f"@@ step={step} reward={reward_mean:.4f} format={format_rate:.4f} "
            f"loss={step_metrics['loss_mean']:.6f} ratio={step_metrics['ratio_mean']:.6f} "
            f"grad={step_metrics['grad_norm']:.4f} datums={len(datums)} "
            f"trajectories={trajectory_total} seconds={step_metrics['step_seconds']:.1f}",
            flush=True,
        )

        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"step": step, **step_metrics}) + "\n")
        if args.train_rollout_jsonl:
            with rollouts_path.open("a", encoding="utf-8") as handle:
                for group in groups:
                    handle.write(
                        json.dumps(
                            {
                                "step": step,
                                "row_index": group.row_index,
                                "id": group.row.get("id"),
                                "question": group.row.get("question"),
                                "gold_letter": group.gold_letter,
                                "rewards": group.rewards,
                                "advantages": group.advantages,
                                "extracted": group.extracted,
                                "token_counts": [len(t) for t in group.tokens],
                                "text_preview": [t[:200] for t in group.texts],
                            }
                        )
                        + "\n"
                    )

        # Re-export after every step so the next rollout uses the updated policy.
        sampler = await new_sampling_client(
            training_client, name=f"gpqa-step-{step}-{time.time_ns()}"
        )
        state.sampler_path = getattr(sampler, "model_path", None)

        should_save_state = (
            args.save_state_every_steps > 0
            and step % args.save_state_every_steps == 0
        ) or step == args.grpo_steps
        if should_save_state:
            name = args.save_state_name or f"gpqa-diamond-grpo-step-{step:06d}"
            saved = await save_training_state(training_client, name)
            state.state_path = saved
            with checkpoints_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "step": step,
                            "completed_steps": step,
                            "next_step": step + 1,
                            "state_path": saved,
                            "sampler_path": state.sampler_path,
                        }
                    )
                    + "\n"
                )
            sampler_path = state.sampler_path

        if args.eval_every_steps > 0 and step % args.eval_every_steps == 0:
            periodic = await run_eval(sampler, tokenizer, eval_rows, args)
            periodic_metrics = {f"periodic_{k}": v for k, v in periodic.items()}
            with (run_dir / "eval" / "periodic.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": step, **periodic_metrics}) + "\n")
            print(
                f"@@ periodic_eval step={step} accuracy={periodic['accuracy']:.4f}",
                flush=True,
            )

    return last_metrics, sampler_path


# ===== Task-specific helpers =====


def rollout_rng(seed: int, *parts: object) -> random.Random:
    """Deterministic per-key RNG stream.

    Each (seed, *parts) key gets an independent stream. The rollout loop keys
    on (step, row_index) so one group's option order is drawn once and shared
    by every member of that group, while the eval loop keys on the row id so
    two questions never get the same permutation.
    """
    return random.Random(":".join([str(seed), *(str(part) for part in parts)]))


def format_question_with_answer(
    row: dict[str, Any], rng: random.Random | None = None
) -> tuple[str, str]:
    """Randomize this group's option order; return (prompt, gold letter).

    Option order is drawn once per rollout group and used for every sample in
    that group: GRPO compares samples inside a group, so they must all see the
    same choices or the gold letter would differ between members.
    """
    options = list(row["gpqa_options"])
    sampler = rng or random
    choices = sampler.sample(options, len(options))
    gold = "ABCD"[choices.index(row["answer"]["correct_answer"])]
    prompt = QUERY_TEMPLATE_MULTICHOICE.format(
        Question=row["question"], A=choices[0], B=choices[1], C=choices[2], D=choices[3]
    )
    return prompt, gold


def extract_answer(text: str) -> str | None:
    """simple-evals extraction: the LAST `Answer: X` line wins."""
    matches = re.findall(ANSWER_PATTERN_MULTICHOICE, text)
    if not matches:
        return None
    return matches[-1].upper()


def score_response(extracted: str | None, gold_letter: str) -> float:
    """Exact-match reward: 1.0 correct, 0.0 otherwise (no partial credit)."""
    if extracted is None:
        return 0.0
    return 1.0 if extracted.upper() == gold_letter.upper() else 0.0


# ===== Task-specific adapters =====


def normalize_row(source: dict[str, str], index: int) -> dict[str, Any]:
    """CSV row -> the internal row shape used by prompt/score helpers."""
    missing = [key for key in REQUIRED_CSV_COLUMNS if not source.get(key)]
    if missing:
        raise ValueError(f"GPQA row {index} is missing fields: {missing}")
    return {
        "id": f"gpqa-{index:03d}",
        "question": source["Question"],
        "answer": {"correct_answer": source["Correct Answer"]},
        "gpqa_options": [
            source["Correct Answer"],
            source["Incorrect Answer 1"],
            source["Incorrect Answer 2"],
            source["Incorrect Answer 3"],
        ],
        "primary_discipline": source.get("High-level domain", ""),
        "secondary_discipline": source.get("Subdomain", ""),
    }


def expects_full_split(path: str | Path) -> bool:
    """Whether this split file must carry the full 198-row benchmark.

    The data layout is `data/{train,eval}/{full,smoke}.csv`: a `full.*` split is
    the frozen benchmark and is validated by row count, while a `smoke.*` split
    is any subset. Validating by name keeps `--eval-data data/eval/smoke.csv`
    usable for the credential-free self-test without weakening the full-split
    check.
    """
    return Path(path).name.startswith("full")


def load_rows(path: Path, *, expect_full: bool) -> list[dict[str, Any]]:
    """Read and validate a GPQA CSV split."""
    if not path.is_file():
        raise FileNotFoundError(f"missing data file: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        raw_rows = list(csv.DictReader(handle))
    rows = [normalize_row(row, index) for index, row in enumerate(raw_rows)]
    if expect_full and len(rows) != GPQA_EXPECTED_ROWS:
        raise ValueError(
            f"GPQA-Diamond requires {GPQA_EXPECTED_ROWS} rows, got {len(rows)}"
        )
    return rows


# ===== Runtime entrypoints =====


async def run_eval(
    sampler: Any,
    tokenizer: Any,
    eval_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, float]:
    """Frozen benchmark: sample + score; accuracy is the primary metric."""
    rows = eval_rows
    if args.eval_limit > 0:
        rows = rows[: args.eval_limit]
    semaphore = asyncio.Semaphore(max(args.max_concurrent_requests, 1))
    stop_token_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id else None

    async def eval_one(row: dict[str, Any]) -> tuple[list[float], int, int]:
        async with semaphore:
            # Per-row seed: a single shared seed would give every question the
            # same option permutation (same gold slot every time), which turns
            # the benchmark into a position prior test.
            prompt_text, gold = format_question_with_answer(
                row, rng=rollout_rng(args.seed, row.get("id", ""))
            )
            messages = [{"role": "user", "content": prompt_text}]
            prompt_tokens = await asyncio.to_thread(build_prompt_tokens, tokenizer, messages)
            result = await sample_group_async(
                sampler,
                prompt_tokens,
                num_samples=args.eval_num_samples,
                max_tokens=args.eval_max_tokens,
                temperature=args.eval_temperature,
                top_p=args.eval_top_p,
                stop_token_ids=stop_token_ids,
                max_retries=args.sample_max_retries,
                retry_base_delay=args.sample_retry_base_delay,
            )
        tokens_group, _ = extract_group_sequences(result)
        rewards: list[float] = []
        formatted = 0
        for tokens in tokens_group:
            text = await asyncio.to_thread(decode_tokens, tokenizer, tokens)
            extracted = extract_answer(text)
            if extracted:
                formatted += 1
            rewards.append(score_response(extracted, gold))
        return rewards, formatted, len(tokens_group)

    results = await asyncio.gather(*(eval_one(row) for row in rows))
    all_rewards = [r for rewards, _, _ in results for r in rewards]
    trajectories = sum(total for _, _, total in results)
    formatted = sum(hits for _, hits, _ in results)
    accuracy = sum(all_rewards) / len(all_rewards) if all_rewards else 0.0
    # pass@1 at the question level: first sample of each question is correct.
    first_sample_accuracy = (
        sum(rewards[0] for rewards, _, _ in results if rewards) / len(results)
        if results
        else 0.0
    )
    return {
        "accuracy": accuracy,
        "first_sample_accuracy": first_sample_accuracy,
        "reward_mean": accuracy,
        "format_rate": (formatted / trajectories) if trajectories else 0.0,
        "questions": float(len(results)),
        "trajectories": float(trajectories),
    }


async def main_async(args: argparse.Namespace) -> int:
    run_dir = Path(args.log_path)
    is_fresh_run = not (run_dir / "train" / "checkpoints.jsonl").is_file()
    eval_dir = run_dir / "eval"
    train_dir = run_dir / "train"
    eval_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)

    # ---- Data ----
    train_rows = load_rows(Path(args.train_data), expect_full=expects_full_split(args.train_data))
    eval_rows = load_rows(Path(args.eval_data), expect_full=expects_full_split(args.eval_data))
    print(
        f">> data train_rows={len(train_rows)} eval_rows={len(eval_rows)} "
        f"train_data={args.train_data} eval_data={args.eval_data}",
        flush=True,
    )

    # ---- Dry run (no credentials needed) ----
    if args.dry_run:
        ok = dry_run_check(train_rows)
        print(
            f"@@ dry_run ok={ok} rows={len(train_rows)} "
            f"prompt_chars={len(format_question_with_answer(train_rows[0], random.Random(0))[0])}",
            flush=True,
        )
        return 0 if ok else 1

    if not mint_base_url() or not mint_api_key():
        print(
            "[gpqa] MINT_BASE_URL and MINT_API_KEY are required "
            "(copy ../../.env.example to .env or export them)",
            file=sys.stderr,
        )
        return 2

    # ---- Run directory ----
    if is_fresh_run:
        for name in ("metrics.jsonl", "rollouts.jsonl", "checkpoints.jsonl"):
            (train_dir / name).write_text("", encoding="utf-8")
        (eval_dir / "periodic.jsonl").write_text("", encoding="utf-8")

    # ---- Service client ----
    mint, _ = import_mint()
    service_client = mint.ServiceClient(
        base_url=mint_base_url(), api_key=mint_api_key()
    )

    # ---- Eval-only ----
    if args.eval_only:
        # A frozen benchmark run samples from the BASE model, not from saved
        # weights: `model_path` is a weights URI (mint://…/tinker://…), so
        # passing the routing name there fails with
        # "failed to parse URI 'Qwen/Qwen3.6-35B-A3B'".
        sampler = await _create_base_sampling_client(service_client, args.base_model)
        tokenizer = get_tokenizer(sampler, args.base_model)
        metrics = await run_eval(sampler, tokenizer, eval_rows, args)
        write_outputs(run_dir, args, metrics, None, mode="eval-only")
        print(f"METRIC gpqa_diamond_accuracy={metrics['accuracy']:.6f}", flush=True)
        print(f"METRIC gpqa_diamond_format_rate={metrics['format_rate']:.6f}", flush=True)
        return 0

    # ---- GRPO training ----
    state = RunState()
    resume_state_path = args.load_checkpoint_path or None
    if args.resume:
        last = read_last_checkpoint(train_dir / "checkpoints.jsonl")
        if last is None:
            print(
                "[gpqa] --resume: no checkpoint records in --log-path; "
                "nothing to resume from",
                file=sys.stderr,
            )
            return 2
        resume_state_path = resume_state_path or last.get("state_path")
        if not resume_state_path:
            print("[gpqa] --resume: latest checkpoint has no state_path", file=sys.stderr)
            return 2
        state.completed_steps = int(last.get("completed_steps", 0))
        state.next_step = int(last.get("next_step", 1))
        removed = trim_run_artifacts(run_dir, state.next_step)
        print(
            f">> resume: next_step={state.next_step} "
            f"state={str(resume_state_path)[:60]} trimmed={removed}",
            flush=True,
        )
    training_client = await create_training_client(
        service_client, args, resume_state_path=resume_state_path
    )
    tokenizer = get_tokenizer(training_client, args.base_model)
    print(">> training client ready", flush=True)

    rl_metrics, sampler_path = await grpo_train_loop(
        service_client, training_client, tokenizer, train_rows, eval_rows, args, run_dir, state
    )

    final_sampler = await new_sampling_client(training_client, name="gpqa-final-sampler")
    metrics = await run_eval(final_sampler, tokenizer, eval_rows, args)
    metrics.update({f"rl_{k}": v for k, v in rl_metrics.items()})
    write_outputs(
        run_dir,
        args,
        metrics,
        {"sampler_path": sampler_path, "state_path": state.state_path},
        mode="grpo",
    )
    print(f"METRIC gpqa_diamond_accuracy={metrics['accuracy']:.6f}", flush=True)
    print(f"METRIC gpqa_diamond_format_rate={metrics['format_rate']:.6f}", flush=True)
    print(f"METRIC gpqa_diamond_reward_mean={metrics.get('reward_mean', 0.0):.6f}", flush=True)
    print(f"METRIC gpqa_diamond_train_steps={state.completed_steps}", flush=True)
    return 0


def dry_run_check(rows: list[dict[str, Any]]) -> bool:
    """Credential-free validation of prompt/scorer wiring."""
    if len(rows) != GPQA_EXPECTED_ROWS:
        print(f"[dry-run] expected {GPQA_EXPECTED_ROWS} rows, got {len(rows)}")
        return False
    row = rows[0]
    seen_orders = set()
    for _ in range(16):
        prompt, gold = format_question_with_answer(row)
        seen_orders.add(prompt)
        # the gold letter must point at the real correct answer
        options = dict(re.findall(r"(?m)^([A-D])\) (.+)$", prompt))
        if options.get(gold) != row["answer"]["correct_answer"]:
            print("[dry-run] gold letter does not match the rendered option")
            return False
        if extract_answer(f"reasoning...\nAnswer: {gold}") != gold:
            print("[dry-run] parser failed on a well-formed response")
            return False
        if score_response(extract_answer(f"Answer: {gold}"), gold) != 1.0:
            print("[dry-run] scorer failed on a correct response")
            return False
    if len(seen_orders) < 2:
        print("[dry-run] option order is not being randomized")
        return False
    wrong = "A" if row["answer"]["correct_answer"] != "A" else "B"
    if score_response(wrong, "A") != (1.0 if wrong == "A" else 0.0):
        print("[dry-run] scorer is not exact-match")
        return False
    return True


# ===== Artifact writing =====


def write_outputs(
    run_dir: Path,
    args: argparse.Namespace,
    metrics: dict[str, float],
    extra: dict[str, Any] | None,
    *,
    mode: str,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": mode,
        "base_model": args.base_model,
        "rank": args.rank,
        "seed": args.seed,
        "train_data": args.train_data,
        "eval_data": args.eval_data,
        "grpo_steps": args.grpo_steps,
        "groups_per_batch": args.groups_per_batch,
        "group_size": args.group_size,
        "rl_learning_rate": args.rl_learning_rate,
        "rl_temperature": args.rl_temperature,
        "rl_top_p": args.rl_top_p,
        "rl_max_tokens": args.rl_max_tokens,
        "rl_loss": args.rl_loss,
        "ppo_clip_eps": args.ppo_clip_eps,
        "ppo_clip_eps_high": args.ppo_clip_eps_high,
        "ppo_epochs": args.ppo_epochs,
        "advantage_mode": args.advantage_mode,
        "grad_clip_norm": args.grad_clip_norm,
        "eval_num_samples": args.eval_num_samples,
        "eval_max_tokens": args.eval_max_tokens,
        "max_concurrent_requests": args.max_concurrent_requests,
        "metrics": metrics,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "artifacts": {
            "eval.metrics": str(eval_dir / "metrics.json"),
            "train.metrics": str(run_dir / "train" / "metrics.jsonl"),
            "train.rollouts": str(run_dir / "train" / "rollouts.jsonl"),
            "train.checkpoints": str(run_dir / "train" / "checkpoints.jsonl"),
        },
    }
    if extra:
        payload.update(extra)
    (run_dir / "run.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (eval_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


# ===== Entry point =====


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_local_env(EXPERIMENT_DIR / ".env")
    if args.dry_run:
        return asyncio.run(main_async(args))
    try:
        return asyncio.run(main_async(args))
    except KeyboardInterrupt:
        print("[gpqa] interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
