#!/usr/bin/env python3
"""Single-turn GRPO loop on MinT. Sampling and training both go through mint_cookbook.runtime.

``--async`` overlaps later groups with the current train/publish window, matching Fireworks
``sampling_steps_ahead``: admission may run that many published versions ahead, and each group
keeps the sampler snapshot it was submitted on.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import random
import re
import sys
import time
import types
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from task import SingleTurnTask

from mint_cookbook.eval import evaluate_tasks
from mint_cookbook.obs.metrics import (
    compute_data_metrics,
    compute_offpolicy_metrics,
    compute_train_infer_mismatch,
    compute_val_metrics,
)
from mint_cookbook.obs.records import rollout_row, token_audit_row
from mint_cookbook.obs.run import RunWriter
from mint_cookbook.obs.trace import TraceRecorder
from mint_cookbook.rl import algo
from mint_cookbook.rl.rollout import run_group
from mint_cookbook.rl.types import Outcome, OutcomeStatus, RolloutGroup, RolloutTask, TopKHead, Trajectory
from mint_cookbook.runtime import (
    FakeServiceClient,
    FakeUserClient,
    MintCallTimeoutError,
    close_service_client,
    create_sampler,
    create_service_client,
    create_trainer,
    create_user_client,
    forward_backward_async,
    is_transient_error,
    load_trainer_state,
    optim_step_async,
    publish_sampler_weights,
    sample_tokens_async,
    save_training_state,
    save_weights_only,
)

DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214:1M"
SAMPLING = {"temperature": 1.0, "top_p": 1.0}
RESUME_STEP_RE = re.compile(r"step-(\d+)")
RENDER_SRC = Path(__file__).resolve().parents[2] / "render" / "src"
SAVE_ATTEMPTS = 3
SAVE_RETRY_DELAY_S = 20.0
DEPLOY_ATTEMPTS = 3
DEPLOY_RETRY_DELAY_S = 20.0
LOST_CONNECTION_ATTEMPTS = 3
LOST_CONNECTION_DELAY_S = 20.0
FLEET_PROBE_ATTEMPTS = 3
BACKEND_RETRY_ATTEMPTS = 5


def _visible_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
        return "".join(parts)
    return ""


class MintRenderChat:
    """Prompt tokens and parsed answers from the standalone ``mint_render`` package."""

    def __init__(self, model_name: str, *, thinking: bool = True) -> None:
        if str(RENDER_SRC) not in sys.path:
            sys.path.insert(0, str(RENDER_SRC))
        from mint_render import get_model_renderer, get_renderer, load_model_tokenizer, resolve_model

        # Catalog names carry a context suffix such as :1M; mint_render resolves the bare model name.
        render_name = re.sub(r":[0-9]+[kKmM]?$", "", model_name)
        resolved = resolve_model(render_name)
        tokenizer = load_model_tokenizer(render_name)
        vocab = getattr(tokenizer, "vocab_size", None)
        self.vocab_size = max(int(vocab or 0), len(tokenizer))
        if thinking or resolved.renderer != "deepseekv4_1_preserve_thinking":
            self.renderer = get_model_renderer(render_name, tokenizer)
        else:
            self.renderer = get_renderer(
                "MindLab/deepseek_v4_1_flash_disable_thinking", tokenizer, model_name=resolved.name
            )
        stops = self.renderer.get_stop_sequences()
        self.stop_token_ids = [int(token) for token in stops if isinstance(token, int)]

    def render_prompt(self, messages: list[dict]) -> list[int]:
        return [int(token) for token in self.renderer.build_generation_prompt(messages).to_ints()]

    def parse_response(self, token_ids: list[int]):
        message, termination = self.renderer.parse_response(list(token_ids))
        content = _visible_text(message.get("content", ""))
        return content, termination.is_clean


class OfflineRenderer:
    """Stand-in renderer for ``--offline`` and ``--smoke-test``. Live runs use ``MintRenderChat``."""

    stop_token_ids: list[int] = list(range(16))
    vocab_size = 128

    def __init__(self, prompt_text: str = "") -> None:
        self.calls = 0
        match = re.search(r"(?im)^\s*FINAL\w*\s*[:=]\s*\S+", prompt_text)
        self.example = match.group(0).strip() if match else ""

    def render_prompt(self, messages: list[dict]) -> list[int]:
        text = str(messages[0]["content"])
        return [1, *[ord(char) % 251 + 2 for char in text[:12]]]

    def parse_response(self, token_ids: list[int]) -> tuple[str, bool]:
        del token_ids
        self.calls += 1
        return (self.example if self.example and self.calls % 2 else ""), True


class SingleTurnRunner:
    """Render the task prompt, sample one continuation, and keep the decoded answer on the trajectory."""

    def __init__(self, task: SingleTurnTask, renderer, sampling: dict, *, stream: bool,
                 topk_sample_logprobs: int = 0, truncated_policy: str = "drop") -> None:
        if truncated_policy not in ("drop", "mask", "keep"):
            raise ValueError(f"truncated_policy must be 'drop', 'mask', or 'keep', got {truncated_policy!r}")
        self.task = task
        self.renderer = renderer
        self.sampling = sampling
        self.stream = stream
        self.topk_sample_logprobs = int(topk_sample_logprobs)
        self.truncated_policy = truncated_policy

    async def run(self, task: RolloutTask, sampler, policy_version: int, rollout_idx: int) -> Trajectory:
        prompt = self.renderer.render_prompt([{"role": "user", "content": task.payload["prompt"]}])
        sampled = await sample_tokens_async(
            sampler, prompt, self.sampling, topk_sample_logprobs=self.topk_sample_logprobs, stream=self.stream,
        )
        text, thinking_closed = self.renderer.parse_response(sampled.tokens)
        truncated = sampled.stop_reason == "length"
        if self.truncated_policy == "drop" and truncated:
            outcome = Outcome.no_verdict("truncated")
        else:
            # Provisional reward; the group pass applies duplicate decay before advantages.
            parsed = self.task.parse_answer(text)
            score = self.task.reward(
                parsed, len(sampled.tokens), max_tokens=int(self.sampling["max_tokens"]),
                overlong_buffer=0, overlong_max_penalty=0.0,
            )
            outcome = Outcome.verdict(score.training_reward, score.status)
        topk_head = None
        if self.topk_sample_logprobs > 0:
            if sampled.topk_token_ids is None or sampled.topk_logprobs is None:
                raise RuntimeError("score centering needs the sampler top-k head")
            if len(sampled.topk_token_ids) != len(sampled.tokens):
                raise RuntimeError(
                    f"top-k head has {len(sampled.topk_token_ids)} rows for {len(sampled.tokens)} sampled tokens"
                )
            topk_head = TopKHead(sampled.topk_token_ids, sampled.topk_logprobs)
        trajectory = Trajectory.single_turn(
            task.task_id, f"{task.task_id}/{rollout_idx}", prompt_ids=prompt, response_ids=sampled.tokens,
            logprobs=sampled.logprobs, outcome=outcome,
            stop_reason=sampled.stop_reason, policy_version=policy_version, sampling_params=self.sampling,
            thinking_closed=thinking_closed, tags={"answer": text}, topk_head=topk_head,
        )
        if self.truncated_policy == "mask" and truncated:
            trajectory.turns[0].stale_masked = True
        return trajectory


def sampled_entropy(trajectories: Sequence[Trajectory]) -> float:
    """Monte Carlo estimate of policy entropy: mean ``-logprob`` over sampled response tokens.

    verl's ``actor/entropy`` is the exact token entropy from the full vocabulary. MinT returns only
    the sampled token logprob, so this is the sample estimate of that quantity under raw sampling.
    """
    total = 0.0
    count = 0
    for trajectory in trajectories:
        for turn in trajectory.turns:
            if len(turn.logprobs) != len(turn.response_ids):
                raise RuntimeError(
                    f"{trajectory.rollout_id}: {len(turn.logprobs)} logprobs for {len(turn.response_ids)} tokens"
                )
            for logprob in turn.logprobs:
                if not math.isfinite(logprob):
                    raise RuntimeError(f"{trajectory.rollout_id}: non-finite logprob {logprob!r}")
                total -= logprob
                count += 1
    if count == 0:
        raise RuntimeError("sampled entropy needs at least one response token")
    return total / count


def grad_norm_from_optim(result: dict) -> float | None:
    """Read the server grad norm when the step reports one. Missing is not a failed update."""
    if "grad_norm" in result:
        value = result["grad_norm"]
    elif isinstance(result.get("metrics"), dict) and "grad_norm" in result["metrics"]:
        value = result["metrics"]["grad_norm"]
    else:
        return None
    return float(value)


def save_retryable(exc: BaseException) -> bool:
    """Upload publication failures and transport faults can succeed on a later save of the same name."""
    if getattr(exc, "status", None) == 422:
        return False
    text = str(exc)
    lowered = text.lower()
    if "idempotency conflict" in lowered or "resource sequence already exists" in lowered:
        return False
    if "Checkpoint upload failed before publication" in text:
        return True
    if any(marker in text for marker in ("already exists", "already ready", "already uploading", "already staging")):
        return True
    return isinstance(exc, MintCallTimeoutError) or is_transient_error(exc)


def service_session_id(service_client) -> str | None:
    """Session id of this ServiceClient, including the SDK private field."""
    value = getattr(service_client, "session_id", None)
    if callable(value):
        try:
            value = value()
        except Exception:
            value = None
    if not (isinstance(value, str) and value.strip()):
        value = getattr(service_client, "_session_id", None)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def artifact_belongs_to_run(item, *, session_id: str | None, model_id: str | None) -> bool:
    """Keep a same-name artifact only when it belongs to this session and trainer."""
    item_session = getattr(item, "service_session_id", None)
    if session_id and item_session and item_session != session_id:
        return False
    item_model = getattr(item, "training_model_id", None)
    if model_id and item_model and item_model != model_id:
        return False
    if session_id and not item_session:
        return False
    return True


async def find_saved_path(service_client, user_client, *, kind: str, name: str, trainer=None) -> str | None:
    """Return the ready artifact URI for this save name in the current session, if it is already published."""
    session_id = service_session_id(service_client)
    model_id = getattr(trainer, "model_id", None) if trainer is not None else None
    if user_client is None:
        items = list(getattr(service_client, "artifacts", []) or [])
    else:
        list_kwargs = {"kind": kind, "keyword": name, "page_size": 100}
        if session_id:
            list_kwargs["training_id"] = session_id
        result = await asyncio.to_thread(user_client.artifacts.list, **list_kwargs)
        items = list(getattr(result, "items", result) or [])
    for item in items:
        if getattr(item, "name", None) != name or getattr(item, "kind", None) != kind:
            continue
        if not artifact_belongs_to_run(item, session_id=session_id, model_id=model_id):
            continue
        if getattr(item, "expired", False):
            continue
        if kind == "state" and not getattr(item, "can_train", True):
            continue
        if kind == "sampler" and not getattr(item, "deployable", True):
            continue
        uri = getattr(item, "uri", None)
        if uri:
            return str(uri)
    return None


async def save_with_retry(save_fn, trainer, name: str, *, kind: str, service_client, user_client,
                          writer: RunWriter, offline: bool) -> str:
    """Save once, then retry the same name after checking whether the first attempt already published."""
    last_exc: BaseException | None = None
    overwrite = False
    for attempt in range(1, SAVE_ATTEMPTS + 1):
        try:
            return await save_fn(trainer, name, overwrite=overwrite)
        except Exception as exc:
            last_exc = exc
            existing = await find_saved_path(
                service_client, user_client, kind=kind, name=name, trainer=trainer,
            )
            if existing:
                writer.log(f"{kind} {name} already published at {existing}; using that path")
                return existing
            if attempt == SAVE_ATTEMPTS or not save_retryable(exc):
                raise
            writer.log(f"{kind} {name} save attempt {attempt} failed: {exc}; retrying")
            if not offline:
                await asyncio.sleep(SAVE_RETRY_DELAY_S)
            overwrite = "already" in str(exc)
    raise RuntimeError(f"{kind} {name} save failed") from last_exc


def resume_start_step(resume_state: str, start_step: int) -> int:
    """Continue numbering after the checkpoint named in ``resume_state``, unless ``start_step`` is set."""
    if start_step > 0:
        return start_step
    if not resume_state:
        return 1
    match = RESUME_STEP_RE.search(resume_state)
    if match is None:
        raise SystemExit("--resume-state must contain step-XXXXXX, or pass --start-step")
    return int(match.group(1)) + 1


def is_gone_error(exc: BaseException) -> bool:
    """True when the relay or Fleet rejected a request because its session or sampler expired (HTTP 410)."""
    if getattr(exc, "status", None) == 410:
        return True
    if "goneerror" in type(exc).__name__.lower() or "sessionclosederror" in type(exc).__name__.lower():
        return True
    text = str(exc).lower()
    return "status=410" in text or "session_not_found" in text or "session is finished or lost" in text


def is_lost_connection(exc: BaseException) -> bool:
    """MinT marks an in-flight trainer/sampler call failed after composer/session drop or seq conflict."""
    lowered = str(exc).lower()
    if "idempotency conflict" in lowered or "resource sequence already exists" in lowered:
        return True
    return "lost connection" in lowered or is_gone_error(exc)


def is_incompatible_backend(exc: BaseException) -> bool:
    """A new trainer cannot load a checkpoint written by the other execution backend."""
    return "incompatible checkpoint backend" in str(exc).lower()


async def open_trainer(service_client, args, state_path: str | None):
    """Create a fresh trainer, then load ``state_path`` when resuming."""
    trainer = await create_trainer(
        service_client, args.model, rank=args.rank, seed=args.seed,
    )
    if state_path:
        await load_trainer_state(trainer, state_path, timeout_s=args.train_timeout)
        print(f"trainer loaded from checkpoint: {trainer.model_id}", flush=True)
    return trainer


async def open_trainer_with_retry(service_client, args, state_path: str | None, *, writer: RunWriter, offline: bool):
    last_exc: BaseException | None = None
    attempts = BACKEND_RETRY_ATTEMPTS if state_path else LOST_CONNECTION_ATTEMPTS
    for attempt in range(1, attempts + 1):
        try:
            return await open_trainer(service_client, args, state_path)
        except Exception as exc:
            last_exc = exc
            retryable = is_lost_connection(exc) or (state_path is not None and is_incompatible_backend(exc))
            if attempt == attempts or not retryable:
                raise
            writer.log(f"open trainer attempt {attempt} failed: {exc}; retrying")
            if not offline:
                await asyncio.sleep(LOST_CONNECTION_DELAY_S)
    raise RuntimeError("open trainer failed") from last_exc


async def probe_loaded_trainer_on_fleet(trainer, service_client, args, *, name: str, step: int,
                                        prompt_ids: list[int], writer: RunWriter, offline: bool,
                                        user_client=None) -> str:
    """Export the loaded trainer and deploy once. Fleet cannot serve a verisplice adapter."""
    sampler_path = await save_with_retry(
        save_weights_only, trainer, name, kind="sampler", service_client=service_client,
        user_client=user_client, writer=writer, offline=offline,
    )
    await deploy_saved_sampler(
        trainer, service_client, model=args.model, name=name, step=step,
        prompt_ids=prompt_ids, sampler_path=sampler_path, writer=writer, offline=offline,
    )
    writer.log(f"fleet probe {name} deployed from {sampler_path}")
    return sampler_path


async def open_fleet_trainer(service_client, args, state_path: str | None, *, prompt_ids: list[int],
                             step: int, writer: RunWriter, offline: bool, user_client=None):
    """Open a trainer, and when a checkpoint is loaded, keep recreating until Fleet can deploy it."""
    last_exc: BaseException | None = None
    for attempt in range(1, FLEET_PROBE_ATTEMPTS + 1):
        trainer = await open_trainer_with_retry(
            service_client, args, state_path, writer=writer, offline=offline,
        )
        if not state_path:
            return trainer
        try:
            await probe_loaded_trainer_on_fleet(
                trainer, service_client, args, name=f"fleet-probe-{attempt}", step=step,
                prompt_ids=prompt_ids, writer=writer, offline=offline, user_client=user_client,
            )
            return trainer
        except Exception as exc:
            last_exc = exc
            if attempt == FLEET_PROBE_ATTEMPTS or "采样部署失败" not in str(exc):
                raise
            writer.log(
                f"fleet probe attempt {attempt} failed: {exc}; "
                "creating a fresh trainer and loading the checkpoint again"
            )
            if not offline:
                await asyncio.sleep(DEPLOY_RETRY_DELAY_S)
    raise RuntimeError("fleet probe failed") from last_exc


def deploy_retryable(exc: BaseException) -> bool:
    """A failed sampler deployment can succeed on a later create of the same saved weights."""
    if getattr(exc, "category", None) == "user":
        return False
    if "采样部署失败" in str(exc):
        return True
    return isinstance(exc, MintCallTimeoutError) or is_transient_error(exc)


async def retry_deploy(action, *, writer: RunWriter, offline: bool, what: str):
    """Retry one deploy call. The saved weights stay the same; nothing is exported again."""
    last_exc: BaseException | None = None
    for attempt in range(1, DEPLOY_ATTEMPTS + 1):
        try:
            return await action()
        except Exception as exc:
            last_exc = exc
            if attempt == DEPLOY_ATTEMPTS or not deploy_retryable(exc):
                raise
            writer.log(f"{what} attempt {attempt} failed: {exc}; retrying")
            if not offline:
                await asyncio.sleep(DEPLOY_RETRY_DELAY_S)
    raise RuntimeError(f"{what} failed") from last_exc


async def deploy_saved_sampler(trainer, service_client, *, model: str, name: str, step: int, prompt_ids: list[int],
                              sampler_path: str, writer: RunWriter, offline: bool):
    async def deploy():
        return await publish_sampler_weights(
            trainer,
            step,
            warmup_prompt_ids=prompt_ids,
            ready_delay_s=0 if offline else 20.0,
            service_client=service_client,
            sampler_base_model=model,
            existing_weights_path=sampler_path,
            stream=not offline,
        )

    return await retry_deploy(deploy, writer=writer, offline=offline, what=f"deploy {name}")


async def republish_sampler_from_state(service_client, args, *, state_path: str, name: str, step: int,
                                       prompt_ids: list[int], writer: RunWriter, offline: bool, user_client=None):
    """If the just-saved sampler weights cannot be deployed, reload the state on a fresh trainer and export again."""
    writer.log(f"deploy {name} failed after retries; reloading {state_path} on a fresh trainer and exporting again")
    trainer = await open_fleet_trainer(
        service_client, args, state_path, prompt_ids=prompt_ids, step=step,
        writer=writer, offline=offline, user_client=user_client,
    )
    sampler_path = await save_with_retry(
        save_weights_only, trainer, f"{name}-redeploy", kind="sampler", service_client=service_client,
        user_client=user_client, writer=writer, offline=offline,
    )
    published = await deploy_saved_sampler(
        trainer, service_client, model=args.model, name=f"{name}-redeploy", step=step,
        prompt_ids=prompt_ids, sampler_path=sampler_path, writer=writer, offline=offline,
    )
    return trainer, published.sampler, sampler_path


async def publish_checkpoint(trainer, service_client, args, *, name: str, step: int, prompt_ids: list[int],
                             writer: RunWriter, offline: bool, user_client=None,
                             tracer: TraceRecorder | None = None, version: int | None = None,
                             updates: int | None = None):
    """Save a resumable state and sampler weights, then deploy that sampler path."""
    t0 = time.monotonic()
    state_path = await save_with_retry(
        save_training_state, trainer, name, kind="state", service_client=service_client,
        user_client=user_client, writer=writer, offline=offline,
    )
    if tracer is not None:
        tracer.complete("save_state", "checkpoint", t0, step=step, checkpoint_name=name)
    ckpt_meta: dict[str, object] = {"step": step, "name": name, "state_path": state_path}
    if version is not None:
        ckpt_meta["version"] = version
    if updates is not None:
        ckpt_meta["updates"] = updates
    writer.log_checkpoint(ckpt_meta)
    t1 = time.monotonic()
    sampler_path = await save_with_retry(
        save_weights_only, trainer, name, kind="sampler", service_client=service_client,
        user_client=user_client, writer=writer, offline=offline,
    )
    if tracer is not None:
        tracer.complete("save_weights", "publish", t1, step=step, checkpoint_name=name)
    t2 = time.monotonic()
    try:
        published = await deploy_saved_sampler(
            trainer, service_client, model=args.model, name=name, step=step,
            prompt_ids=prompt_ids, sampler_path=sampler_path, writer=writer, offline=offline,
        )
        sampler = published.sampler
    except Exception as exc:
        if "采样部署失败" not in str(exc):
            raise
        trainer, sampler, sampler_path = await republish_sampler_from_state(
            service_client, args, state_path=state_path, name=name, step=step,
            prompt_ids=prompt_ids, writer=writer, offline=offline, user_client=user_client,
        )
    if tracer is not None:
        tracer.complete("deploy_sampler", "publish", t2, step=step, checkpoint_name=name)
    writer.log_checkpoint({**ckpt_meta, "sampler_path": sampler_path})
    return sampler, state_path, sampler_path, trainer


def expand_sample_stream_pool(service_client, max_connections: int) -> None:
    """Raise the live SDK sample-stream pool while preserving stream timeouts, HTTP/2, and keepalive."""
    async_transport_attr = getattr(service_client, "async_transport", None)
    if async_transport_attr is None or max_connections <= 0:
        return
    import httpx

    transport = async_transport_attr() if callable(async_transport_attr) else async_transport_attr
    if transport is None:
        return
    if getattr(transport, "_clients", None):
        raise RuntimeError("sample-stream pool must be raised before the first sample")
    original = transport._client
    config = transport._config
    client_options = getattr(transport, "_client_options", None)

    def _client(self, pool: str, base_url: str):
        if pool != "sample-stream":
            return original(pool, base_url)
        if self._closed:
            raise RuntimeError("transport is closed")
        key = f"{pool}:{base_url}"
        client = self._clients.get(key)
        if client is None:
            limits = httpx.Limits(
                max_connections=max_connections, max_keepalive_connections=max_connections,
            )
            if callable(client_options):
                options = dict(client_options(pool, asynchronous=True))
                options["limits"] = limits
                if "transport" in options:
                    old_transport = options.pop("transport")
                    sock_opts = getattr(getattr(old_transport, "_pool", None), "_socket_options", None)
                    transport_kwargs = {
                        "limits": limits,
                        "http2": options.get("http2", False),
                        "trust_env": options.get("trust_env", config.trust_env),
                    }
                    if sock_opts is not None:
                        transport_kwargs["socket_options"] = sock_opts
                    options["transport"] = httpx.AsyncHTTPTransport(**transport_kwargs)
                client = httpx.AsyncClient(
                    base_url=base_url,
                    **options,
                    follow_redirects=False,
                    headers={"Accept-Encoding": "identity"},
                )
            else:
                read_timeout = getattr(config, "stream_read_timeout", config.timeout)
                client = httpx.AsyncClient(
                    base_url=base_url,
                    timeout=httpx.Timeout(config.timeout, connect=config.connect_timeout, read=read_timeout),
                    trust_env=config.trust_env,
                    follow_redirects=False,
                    limits=limits,
                    headers={"Accept-Encoding": "identity"},
                )
            self._clients[key] = client
        return client

    transport._client = types.MethodType(_client, transport)


def resolve_loss_config(args: argparse.Namespace) -> tuple[algo.OffPolicyConfig, str]:
    """Build ``OffPolicyConfig`` using Fireworks defaults for MIS/TIS/SC and PPO/CISPO clipping."""
    loss_fn = args.loss_fn
    weighting = args.weighting
    mask_low, mask_high, truncate_at = args.mask_low, args.mask_high, args.truncate_at
    if loss_fn != "importance_sampling":
        if args.score_centering or weighting is not None or any(
            v is not None for v in (mask_low, mask_high, truncate_at)
        ):
            raise ValueError(
                f"--score-centering / --weighting / --mask-low / --mask-high / --truncate-at "
                f"apply to --loss-fn importance_sampling only, not {loss_fn!r}"
            )
        config = algo.OffPolicyConfig(
            loss_fn=loss_fn,
            clip_low_threshold=args.clip_low,
            clip_high_threshold=args.clip_high,
        )
        return config, "none"

    if weighting is None:
        if mask_low is not None or mask_high is not None:
            weighting = "mis"
        elif truncate_at is not None:
            weighting = "tis"
        elif args.score_centering:
            # Fireworks rl-custom-loss.md: score centering defaults to weighting="none".
            weighting = "none"
        else:
            weighting = "mis"

    if weighting == "none":
        if any(v is not None for v in (mask_low, mask_high, truncate_at)):
            raise ValueError("--weighting none cannot be combined with --mask-low / --mask-high / --truncate-at")
    elif weighting == "mis":
        if mask_low is None:
            mask_low = 0.5
        if mask_high is None:
            mask_high = 5.0
    elif weighting == "tis":
        if truncate_at is None:
            truncate_at = 2.0
    else:
        raise ValueError(f"unsupported weighting: {weighting!r}")

    topk = args.sc_k if args.score_centering else None
    config = algo.OffPolicyConfig(
        loss_fn="importance_sampling",
        mask_low=mask_low,
        mask_high=mask_high,
        truncate_at=truncate_at,
        score_centering=args.score_centering,
        topk_sample_logprobs=topk,
    )
    return config, weighting


def compute_learning_rate(
    base_lr: float,
    optim_step: int,
    total_optim_steps: int,
    *,
    schedule: str = "constant",
    warmup_steps: int = 0,
    min_ratio: float = 0.0,
) -> float:
    """Per-optimizer-step LR schedule (constant / linear / cosine) with linear warmup."""
    step = max(1, int(optim_step))
    if warmup_steps > 0 and step <= warmup_steps:
        return algo.warmup_learning_rate(base_lr, step, warmup_steps)
    if schedule == "constant":
        return float(base_lr)
    decay_steps = max(1, int(total_optim_steps) - max(0, int(warmup_steps)))
    progress = min(1.0, max(0.0, (step - max(0, int(warmup_steps))) / decay_steps))
    if schedule == "linear":
        factor = min_ratio + (1.0 - min_ratio) * (1.0 - progress)
    elif schedule == "cosine":
        factor = min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))
    else:
        raise ValueError(f"unsupported lr schedule: {schedule!r}")
    return float(base_lr * factor)


class CircuitBreakerError(RuntimeError):
    """Raised when consecutive or windowed rollout infrastructure failures exceed Fireworks limits."""


class CircuitBreaker:
    """Fireworks-aligned rollout failure guard: 5 consecutive or >= 50% in last 20 (after 10 obs)."""

    def __init__(
        self,
        *,
        max_consecutive: int = 5,
        window_size: int = 20,
        max_failure_rate: float = 0.5,
        min_observations: int = 10,
    ) -> None:
        self.max_consecutive = int(max_consecutive)
        self.window_size = max(1, int(window_size))
        self.max_failure_rate = float(max_failure_rate)
        self.min_observations = max(1, int(min_observations))
        self.consecutive_failures = 0
        self.total_failures = 0
        self.window: deque[bool] = deque(maxlen=self.window_size)

    def observe(self, failed: bool) -> None:
        if self.max_consecutive <= 0:
            return
        self.window.append(bool(failed))
        if failed:
            self.consecutive_failures += 1
            self.total_failures += 1
        else:
            self.consecutive_failures = 0
        if self.consecutive_failures >= self.max_consecutive:
            raise CircuitBreakerError(
                f"circuit breaker tripped: {self.consecutive_failures} consecutive rollout infra failures"
            )
        if len(self.window) >= self.min_observations:
            rate = sum(self.window) / len(self.window)
            if rate >= self.max_failure_rate:
                raise CircuitBreakerError(
                    f"circuit breaker tripped: rollout infra failure rate {rate:.2%} "
                    f"({sum(self.window)}/{len(self.window)}) >= {self.max_failure_rate:.2%}"
                )


@dataclass(frozen=True)
class CollectedGroup:
    """Result of collecting one rollout group, including actual policy version and wall time."""

    group: RolloutGroup | None
    observed: list[Trajectory]
    scores: list
    advantages: list[float]
    zero_variance: bool
    sample_version: int
    rollout_wall_s: float
    admit_id: int = 0


async def collect_group(
    runner: SingleTurnRunner,
    rollout_task: RolloutTask,
    sampler,
    version: int,
    task: SingleTurnTask,
    args: argparse.Namespace,
    *,
    step: int,
    semaphore: asyncio.Semaphore | None = None,
    get_policy: Callable[[], tuple[object, int]] | None = None,
    tracer: TraceRecorder | None = None,
    circuit_breaker: CircuitBreaker | None = None,
) -> CollectedGroup:
    """Sample one GRPO group, refreshing to the latest published sampler on resample rounds."""
    started = time.perf_counter()
    group = None
    observed: list[Trajectory] = []
    scores = []
    advantages: list[float] = []
    zero = True
    current_sampler, current_version = sampler, version
    min_group_size = max(1, int(getattr(args, "min_group_size", 2)))
    for _round in range(args.max_resample_rounds + 1):
        if _round > 0 and get_policy is not None:
            current_sampler, current_version = get_policy()
        group_id = f"{rollout_task.task_id}@v{current_version}/s{step}"
        result = await run_group(
            runner, rollout_task, current_sampler, current_version, args.group_size,
            group_id=f"{group_id}/r{_round}", semaphore=semaphore,
            min_group_size=min_group_size, tracer=tracer,
        )
        observed = result.observed
        if circuit_breaker is not None:
            for item in observed:
                circuit_breaker.observe(item.outcome.status is OutcomeStatus.INFRA_FAILURE)
        if result.group is None:
            continue
        scores = rescore_group(
            task, result.group, max_tokens=args.max_tokens, overlong_buffer=args.overlong_buffer,
            overlong_max_penalty=args.overlong_max_penalty,
        )
        packed_group = algo.compute_group_advantages(result.group, clip=args.adv_clip)
        advantages = packed_group.advantages
        zero = packed_group.zero_variance
        group = result.group
        if not zero:
            break
    return CollectedGroup(
        group=group,
        observed=observed,
        scores=scores,
        advantages=advantages,
        zero_variance=zero,
        sample_version=current_version,
        rollout_wall_s=time.perf_counter() - started,
        admit_id=step,
    )


class AsyncGroupPool:
    """Fireworks-aligned completion-order producer with optional random rollout buffer and expiry."""

    def __init__(
        self,
        *,
        admit_fn: Callable[[int, object, int], asyncio.Task[CollectedGroup]],
        get_policy: Callable[[], tuple[object, int]],
        ahead: int,
        total_steps: int,
        start_step: int,
        random_buffer: bool = False,
        max_staleness: int | None = None,
        seed: int = 0,
    ) -> None:
        self._admit_fn = admit_fn
        self._get_policy = get_policy
        self.ahead = max(0, int(ahead))
        self.max_slots = 1 + self.ahead
        self.random_buffer = bool(random_buffer) and self.ahead > 0
        # Fireworks rl-async.md: random_rollout_buffer expires groups whose lag > O by default.
        if max_staleness is not None:
            self.expiry_cap: int | None = int(max_staleness)
        elif self.random_buffer:
            self.expiry_cap = self.ahead
        else:
            self.expiry_cap = None
        self._rng = random.Random(seed)
        self._next_id = start_step
        self._remaining_to_dispatch = max(0, total_steps - start_step + 1)
        self._in_flight: dict[asyncio.Task[CollectedGroup], int] = {}
        self._ready: list[CollectedGroup] = []
        self.stale_group_drops = 0
        self.completion_refills = 0

    @property
    def in_flight_count(self) -> int:
        return len(self._in_flight)

    @property
    def buffered_count(self) -> int:
        return len(self._ready)

    def _refill(self, *, is_completion: bool = False) -> None:
        sampler, version = self._get_policy()
        while (len(self._in_flight) + len(self._ready)) < self.max_slots and self._remaining_to_dispatch > 0:
            admit_id = self._next_id
            self._next_id += 1
            self._remaining_to_dispatch -= 1
            task = self._admit_fn(admit_id, sampler, version)
            self._in_flight[task] = version
            if is_completion:
                self.completion_refills += 1

    def start(self) -> None:
        self._refill(is_completion=False)

    def _collect_done_tasks(self, done: Sequence[asyncio.Task[CollectedGroup]]) -> None:
        first_exc: BaseException | None = None
        for task in done:
            self._in_flight.pop(task, None)
            try:
                self._ready.append(task.result())
            except BaseException as exc:
                self._remaining_to_dispatch += 1
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc

    def _expire_ready(self, current_version: int) -> int:
        if self.expiry_cap is None or not self._ready:
            return 0
        kept: list[CollectedGroup] = []
        dropped = 0
        for item in self._ready:
            if current_version - item.sample_version > self.expiry_cap:
                dropped += 1
            else:
                kept.append(item)
        if dropped:
            self._ready = kept
            self.stale_group_drops += dropped
            self._remaining_to_dispatch += dropped
        return dropped

    async def next_group(self, current_version: int) -> CollectedGroup:
        while True:
            done_now = [t for t in list(self._in_flight) if t.done()]
            if done_now:
                self._collect_done_tasks(done_now)
            self._expire_ready(current_version)
            self._refill(is_completion=bool(done_now))
            if self._ready:
                if self.random_buffer and len(self._ready) > 1:
                    idx = self._rng.randrange(len(self._ready))
                    return self._ready.pop(idx)
                return self._ready.pop(0)
            if not self._in_flight:
                self._remaining_to_dispatch = max(self._remaining_to_dispatch, 1)
                self._refill(is_completion=False)
            done, _pending = await asyncio.wait(self._in_flight.keys(), return_when=asyncio.FIRST_COMPLETED)
            self._collect_done_tasks(list(done))
            self._expire_ready(current_version)
            self._refill(is_completion=True)

    async def on_step_settled(self, current_version: int) -> None:
        self._expire_ready(current_version)
        if self.expiry_cap is not None and self._in_flight:
            expired_tasks = [
                task for task, admit_ver in list(self._in_flight.items())
                if current_version - admit_ver > self.expiry_cap
            ]
            if expired_tasks:
                for task in expired_tasks:
                    self._in_flight.pop(task, None)
                    task.cancel()
                await asyncio.gather(*expired_tasks, return_exceptions=True)
                self.stale_group_drops += len(expired_tasks)
                self._remaining_to_dispatch += len(expired_tasks)
        self._refill(is_completion=False)

    async def refresh_in_flight(self) -> None:
        """Cancel tasks bound to a dead/redeployed sampler and re-admit them on the fresh sampler."""
        tasks = list(self._in_flight)
        self._in_flight.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
            self._remaining_to_dispatch += len(tasks)
        self._refill(is_completion=False)

    async def aclose(self) -> None:
        tasks = list(self._in_flight)
        self._in_flight.clear()
        self._ready.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


class OverlappedEvaluator:
    """Fireworks-aligned version-scoped background evaluation: fail-open, joined before weight sync."""

    def __init__(
        self,
        *,
        eval_every: int,
        eval_samples: int,
        eval_concurrency: int,
        task: SingleTurnTask,
        prompt_text: str,
        runner: SingleTurnRunner,
        writer: RunWriter,
        tracer: TraceRecorder | None = None,
    ) -> None:
        self.eval_every = int(eval_every)
        self.eval_samples = max(1, int(eval_samples))
        self.eval_concurrency = max(1, int(eval_concurrency))
        self._task = task
        self._prompt_text = prompt_text
        self._runner = runner
        self._writer = writer
        self._tracer = tracer
        self._active: asyncio.Task[None] | None = None
        self._active_step: int | None = None
        self._evaluated_steps: set[int] = set()

    def should_run(self, step: int, *, force: bool = False) -> bool:
        if self.eval_every <= 0 or step in self._evaluated_steps:
            return False
        return force or (step % self.eval_every == 0)

    def start(self, step: int, sampler, version: int, *, force: bool = False) -> bool:
        if not self.should_run(step, force=force):
            return False
        if self._active is not None and not self._active.done():
            raise RuntimeError(f"previous evaluation at step {self._active_step} was not joined")
        self._evaluated_steps.add(step)
        self._active_step = step
        self._active = asyncio.create_task(self._run(step, sampler, version))
        return True

    async def _run(self, step: int, sampler, version: int) -> None:
        started = time.perf_counter()
        eval_tasks = [
            RolloutTask(f"eval-{idx:03d}", {"prompt": self._prompt_text})
            for idx in range(self.eval_samples)
        ]
        try:
            result = await evaluate_tasks(
                eval_tasks,
                self._runner,
                sampler,
                policy_version=version,
                max_concurrency=self.eval_concurrency,
                pass_threshold=0.5,
                tracer=self._tracer,
            )
            eval_scores = [
                self._task.reward(
                    self._task.parse_answer(str(item.tags.get("answer", ""))),
                    item.num_action_tokens,
                    max_tokens=int(self._runner.sampling["max_tokens"]),
                    overlong_buffer=0,
                    overlong_max_penalty=0.0,
                )
                for item in result.trajectories
                if item.is_verdict
            ]
            extra = {
                f"val/{k.split('/', 1)[1]}": v
                for k, v in (self._task.summarize(eval_scores) if eval_scores else {}).items()
            }
            self._writer.log_eval({
                "policy_version": version,
                "eval/failed": 0.0,
                "eval/wall_time": time.perf_counter() - started,
                **compute_val_metrics(result.summary.to_dict()),
                **extra,
            }, step=step)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._writer.log(f"eval at step {step} (v{version}) failed (fail-open): {exc}")
            self._writer.log_eval({
                "policy_version": version,
                "eval/failed": 1.0,
                "eval/wall_time": time.perf_counter() - started,
                "eval/error": f"{type(exc).__name__}: {exc}",
            }, step=step)

    async def join(self) -> float:
        """Await any active evaluation before weight publication; return wait time in seconds."""
        if self._active is None:
            return 0.0
        started = time.perf_counter()
        try:
            await self._active
        finally:
            self._active = None
            self._active_step = None
        return time.perf_counter() - started

    async def cancel(self) -> None:
        if self._active is None:
            return
        task = self._active
        self._active = None
        self._active_step = None
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def rescore_group(task: SingleTurnTask, group: RolloutGroup, *, max_tokens: int, overlong_buffer: int,
                  overlong_max_penalty: float) -> list:
    texts = [str(trajectory.tags.get("answer", "")) for trajectory in group.trajectories]
    lengths = [len(trajectory.turns[0].response_ids) for trajectory in group.trajectories]
    scores = task.score_texts(
        texts, lengths, max_tokens=max_tokens, overlong_buffer=overlong_buffer,
        overlong_max_penalty=overlong_max_penalty,
    )
    for trajectory, score in zip(group.trajectories, scores, strict=True):
        trajectory.outcome = Outcome.verdict(score.training_reward, score.status)
    return scores


async def train(args: argparse.Namespace, *, service_client=None, renderer=None) -> dict:
    task = SingleTurnTask(args.data_dir, format_bonus=args.format_bonus, charge_bonus=args.charge_bonus,
                          duplicate_decay=args.duplicate_decay, duplicate_mode=args.duplicate_mode)
    if args.dry_run:
        print(
            f"[dry-run] items={len(task.table.item_index)} table_entries={len(task.table.scores)} "
            f"max_score={task.table.max_score:.4f}",
            flush=True,
        )
        print(f"METRIC table_entries={len(task.table.scores)}", flush=True)
        return {"table_entries": len(task.table.scores)}

    owns_client = service_client is None
    if service_client is None:
        service_client = (
            FakeServiceClient(seed=args.seed) if args.offline else create_service_client(name=args.run_name)
        )

    writer = None
    user_client = None
    updates = 0
    last_summary: dict[str, float] = {}
    failed = False
    interrupted = False
    try:
        ahead = args.sampling_steps_ahead if args.async_rl else 0
        effective_mini_batch = args.group_size if args.mini_batch == 0 else args.mini_batch
        pool_size = (
            args.max_concurrency if args.max_concurrency > 0 else args.group_size * (ahead + 1)
        )
        if not args.offline and pool_size > 64:
            expand_sample_stream_pool(service_client, pool_size)
        if renderer is None:
            renderer = (
                OfflineRenderer(task.prompt_text) if args.offline
                else MintRenderChat(args.model, thinking=not args.no_thinking)
            )

        loss, weighting = resolve_loss_config(args)
        sampling = {**SAMPLING, "max_tokens": args.max_tokens}
        stop_ids = getattr(renderer, "stop_token_ids", None)
        if stop_ids:
            sampling["stop_tokens"] = list(stop_ids)
        topk = int(loss.topk_sample_logprobs or 0)
        runner = SingleTurnRunner(
            task, renderer, sampling, stream=not args.offline, topk_sample_logprobs=topk,
            truncated_policy=args.truncated_policy,
        )
        prompt_text = task.read_prompt()
        prompt_ids = renderer.render_prompt([{"role": "user", "content": prompt_text}])
        rollout_task = RolloutTask("single-turn", {"prompt": prompt_text})
        vocab_size = getattr(renderer, "vocab_size", None)
        if loss.score_centering and not vocab_size:
            raise SystemExit("score centering needs renderer.vocab_size to pad the sampler top-k head")

        start_step = resume_start_step(args.resume_state, args.start_step)
        if start_step > args.steps:
            raise SystemExit(f"start step {start_step} is past --steps {args.steps}")
        output_dir = Path(args.output_dir)
        writer = RunWriter(
            output_dir, overwrite=args.overwrite,
            service_client=None if args.offline else service_client,
        )
        tracer = TraceRecorder.in_run_dir(output_dir)
        writer.write_run(config={
            "model": args.model, "steps": args.steps, "group_size": args.group_size,
            "mini_batch": effective_mini_batch, "rank": args.rank, "lr": args.lr,
            "lr_schedule": args.lr_schedule, "lr_warmup_steps": args.lr_warmup_steps,
            "lr_min_ratio": args.lr_min_ratio, "adam_eps": args.adam_eps,
            "grad_clip_norm": args.grad_clip_norm, "max_tokens": args.max_tokens,
            "loss_fn": loss.loss_fn, "weighting": weighting,
            "mask_low": loss.mask_low, "mask_high": loss.mask_high,
            "truncate_at": loss.truncate_at,
            "clip_low": loss.clip_low_threshold, "clip_high": loss.clip_high_threshold,
            "token_reduction": args.token_reduction, "truncated_policy": args.truncated_policy,
            "min_group_size": args.min_group_size,
            "duplicate_decay": args.duplicate_decay, "duplicate_mode": args.duplicate_mode,
            "score_centering": loss.score_centering, "sc_k": topk, "train_timeout": args.train_timeout,
            "start_step": start_step, "offline": args.offline,
            "async": args.async_rl, "sampling_steps_ahead": args.sampling_steps_ahead,
            "random_rollout_buffer": args.random_rollout_buffer,
            "max_staleness": args.max_staleness, "max_concurrency": args.max_concurrency,
            "eval_every": args.eval_every, "eval_samples": args.eval_samples,
            "eval_concurrency": args.eval_concurrency,
            "cb_max_consecutive": args.cb_max_consecutive,
            "cb_max_failure_rate": args.cb_max_failure_rate,
            "token_audit_limit": args.token_audit_limit,
            "resume_load": "fresh_trainer_load_state" if args.resume_state else "",
        })
        if not args.offline:
            user_client = (
                FakeUserClient(service_client)
                if isinstance(service_client, FakeServiceClient)
                else create_user_client()
            )

        updates_per_step = max(1, -(-args.group_size // effective_mini_batch))
        updates = max(0, start_step - 1) * updates_per_step
        total_optim_steps = args.steps * updates_per_step
        last_state = args.resume_state or None
        last_sampler_path = args.resume_sampler or None
        trainer = await open_fleet_trainer(
            service_client, args, last_state, prompt_ids=prompt_ids, step=max(0, start_step - 1),
            writer=writer, offline=args.offline, user_client=user_client,
        )
        if args.resume_state:
            if not args.resume_sampler:
                raise SystemExit("--resume-state needs --resume-sampler: deploy the saved sampler_path")

            async def deploy_resume():
                return await create_sampler(
                    service_client, base_model=args.model, model_path=args.resume_sampler,
                )

            sampler = await retry_deploy(
                deploy_resume, writer=writer, offline=args.offline, what="deploy resume sampler",
            )
        else:
            async def deploy_base():
                return await create_sampler(service_client, base_model=args.model)

            sampler = await retry_deploy(
                deploy_base, writer=writer, offline=args.offline, what="deploy base sampler",
            )
        version = max(0, start_step - 1)
        version_updates: dict[int, int] = {version: updates}
        live_policy: dict[str, object] = {"sampler": sampler, "version": version}
        sample_semaphore = (
            asyncio.Semaphore(args.max_concurrency) if args.max_concurrency > 0 else None
        )
        breaker = CircuitBreaker(
            max_consecutive=args.cb_max_consecutive,
            max_failure_rate=args.cb_max_failure_rate,
        )

        def get_live_policy() -> tuple[object, int]:
            return live_policy["sampler"], int(live_policy["version"])  # type: ignore[arg-type]

        def admit_task(admit_id: int, sample_sampler, sample_version: int) -> asyncio.Task[CollectedGroup]:
            return asyncio.create_task(
                collect_group(
                    runner, rollout_task, sample_sampler, sample_version, task, args,
                    step=admit_id, semaphore=sample_semaphore, get_policy=get_live_policy,
                    tracer=tracer, circuit_breaker=breaker,
                )
            )

        pool = AsyncGroupPool(
            admit_fn=admit_task,
            get_policy=get_live_policy,
            ahead=ahead,
            total_steps=args.steps,
            start_step=start_step,
            random_buffer=args.random_rollout_buffer,
            max_staleness=args.max_staleness,
            seed=args.seed,
        )
        evaluator = OverlappedEvaluator(
            eval_every=args.eval_every,
            eval_samples=args.eval_samples,
            eval_concurrency=args.eval_concurrency,
            task=task,
            prompt_text=prompt_text,
            runner=runner,
            writer=writer,
            tracer=tracer,
        )
        async def redeploy_current_sampler(current_service, current_trainer):
            del current_trainer
            if last_sampler_path:
                async def _deploy():
                    return await create_sampler(
                        current_service, base_model=args.model, model_path=last_sampler_path,
                    )

                return await retry_deploy(
                    _deploy, writer=writer, offline=args.offline,
                    what="redeploy last sampler after session/sampler expiry",
                )

            async def _deploy_base():
                return await create_sampler(current_service, base_model=args.model)

            return await retry_deploy(
                _deploy_base, writer=writer, offline=args.offline,
                what="redeploy base sampler after session/sampler expiry",
            )

        async def recover_after_session_drop(current_step: int, exc: BaseException) -> None:
            nonlocal service_client, trainer, sampler
            writer.log(
                f"step {current_step} sampling failed with recoverable session/sampler drop ({exc}); "
                "redeploying sampler and retrying"
            )
            if not args.offline:
                await asyncio.sleep(LOST_CONNECTION_DELAY_S)
            try:
                sampler = await redeploy_current_sampler(service_client, trainer)
            except Exception as deploy_exc:
                if not (owns_client and not args.offline and is_lost_connection(deploy_exc)):
                    raise
                writer.log(
                    f"step {current_step} sampler redeploy hit expired session ({deploy_exc}); "
                    "reopening MinT session from last saved checkpoint"
                )
                try:
                    await close_service_client(service_client, "errored")
                except Exception:
                    pass
                service_client = create_service_client(name=args.run_name)
                if pool_size > 64:
                    expand_sample_stream_pool(service_client, pool_size)
                trainer = await open_fleet_trainer(
                    service_client, args, last_state, prompt_ids=prompt_ids,
                    step=max(0, current_step - 1), writer=writer, offline=args.offline,
                    user_client=user_client,
                )
                sampler = await redeploy_current_sampler(service_client, trainer)
            live_policy["sampler"] = sampler
            await pool.refresh_in_flight()

        pool.start()
        evaluator.start(max(0, start_step - 1), sampler, version, force=True)
        try:
            for step in range(start_step, args.steps + 1):
                step_start = time.perf_counter()
                step_mono = time.monotonic()
                collected = None
                for sample_attempt in range(1, LOST_CONNECTION_ATTEMPTS + 1):
                    try:
                        collected = await pool.next_group(version)
                        break
                    except Exception as exc:
                        if sample_attempt == LOST_CONNECTION_ATTEMPTS or not is_lost_connection(exc):
                            raise
                        await recover_after_session_drop(step, exc)
                assert collected is not None
                group = collected.group
                observed = collected.observed
                scores = collected.scores
                advantages = collected.advantages
                zero = collected.zero_variance
                sample_version = collected.sample_version
                datums = []
                buffer_wait_s = time.perf_counter() - step_start
                staleness = max(0, version - sample_version)
                last_summary = task.summarize(scores) if scores else {}
                entropy = sampled_entropy(group.trajectories) if group is not None else None
                raw_samples = len(observed)
                graded_count = 0 if group is None else len(group.trajectories)
                truncated_dropped = sum(1 for item in observed if item.outcome.detail == "truncated")
                truncated_masked = sum(
                    1 for item in observed if item.turns and item.turns[0].stale_masked
                )
                step_lr = compute_learning_rate(
                    args.lr, updates + 1, total_optim_steps,
                    schedule=args.lr_schedule, warmup_steps=args.lr_warmup_steps,
                    min_ratio=args.lr_min_ratio,
                )
                row: dict[str, float] = {
                    "train/updates": updates, "actor/lr": step_lr,
                    "timing_s/rollout": buffer_wait_s,
                    "timing_s/buffer_wait": buffer_wait_s,
                    "timing_s/rollout_wall": collected.rollout_wall_s,
                    "async/staleness_mean": float(staleness), "async/staleness_max": float(staleness),
                    "async/trainer_version": float(version),
                    "async/in_flight_groups": float(pool.in_flight_count),
                    "async/buffer_groups": float(pool.buffered_count),
                    "async/stale_group_drops": float(pool.stale_group_drops),
                    "async/completion_refills": float(pool.completion_refills),
                    "async/circuit_breaker_failures": float(breaker.total_failures),
                    "rollout/raw_samples": float(raw_samples),
                    "rollout/filtered_samples": float(graded_count),
                    "rollout/filter_ratio": (1.0 - graded_count / raw_samples) if raw_samples else 0.0,
                    "rollout/truncated_dropped": float(truncated_dropped),
                    "rollout/truncated_masked": float(truncated_masked),
                    "rollout/graded_count": float(graded_count),
                    **last_summary,
                }
                if entropy is not None:
                    row["actor/entropy"] = entropy

                adv_by_id: dict[str, float] = {}
                score_by_id: dict[str, float] = {}
                if group is not None:
                    for traj, adv, sc in zip(group.trajectories, advantages, scores, strict=True):
                        adv_by_id[traj.rollout_id] = float(adv)
                        score_by_id[traj.rollout_id] = float(sc.strict_score)
                group_label = group.group_id if group is not None else f"{rollout_task.task_id}@v{sample_version}"
                for item in observed:
                    extra_scores = (
                        {"strict_score": score_by_id[item.rollout_id]}
                        if item.rollout_id in score_by_id
                        else None
                    )
                    writer.log_rollout(rollout_row(
                        item, step=step, group_id=group_label,
                        advantage=adv_by_id.get(item.rollout_id), scores=extra_scores,
                    ))

                train_s = 0.0
                publish_s = 0.0
                eval_wait_s = 0.0
                if group is not None and not zero:
                    mean_reward = sum(float(item.outcome.reward) for item in group.trajectories) / len(advantages)
                    members = list(zip(group.trajectories, advantages, strict=True))
                    mini_batches = algo.split_minibatches(members, effective_mini_batch, seed=args.seed + step)
                    updates_before_train = updates
                    sample_updates = version_updates.get(sample_version, 0)
                    last_exc: BaseException | None = None
                    for attempt in range(1, LOST_CONNECTION_ATTEMPTS + 1):
                        loss_sums = []
                        grad_norms = []
                        optim_lags: list[int] = []
                        mismatch: dict[str, float] = {}
                        datums = []
                        all_trainer_logprobs = []
                        updates = updates_before_train
                        train_start = time.perf_counter()
                        try:
                            for mb_idx, batch in enumerate(mini_batches):
                                sub_group = RolloutGroup(group.group_id, group.task_id, [item[0] for item in batch])
                                packed = algo.GroupAdvantages([item[1] for item in batch], False, mean_reward, 0.0)
                                batch_datums = algo.build_minibatch_datums(
                                    [(sub_group, packed)], loss, token_reduction=args.token_reduction,
                                    vocab_size=vocab_size,
                                )
                                if not batch_datums:
                                    continue
                                fb_mono = time.monotonic()
                                trained = await forward_backward_async(
                                    trainer, batch_datums, loss.loss_fn, algo.build_loss_fn_config(loss),
                                    timeout_s=args.train_timeout,
                                )
                                tracer.complete("forward_backward", "trainer", fb_mono, step=step, mini_batch=mb_idx)
                                optim_lags.append(max(0, updates - sample_updates))
                                # train_infer_mismatch/* is same-weight only (staleness == 0, first mini-batch).
                                if staleness == 0 and not datums:
                                    mismatch = compute_train_infer_mismatch(
                                        batch_datums, trained.logprobs,
                                        mask_low=loss.mask_low, mask_high=loss.mask_high,
                                    )
                                mb_lr = compute_learning_rate(
                                    args.lr, updates + 1, total_optim_steps,
                                    schedule=args.lr_schedule, warmup_steps=args.lr_warmup_steps,
                                    min_ratio=args.lr_min_ratio,
                                )
                                opt_mono = time.monotonic()
                                optim = await optim_step_async(
                                    trainer, learning_rate=mb_lr, eps=args.adam_eps,
                                    grad_clip_norm=args.grad_clip_norm, timeout_s=args.train_timeout,
                                )
                                tracer.complete("optim_step", "trainer", opt_mono, step=step, mini_batch=mb_idx)
                                step_lr = mb_lr
                                loss_sums.append(trained.loss_sum)
                                grad_norm = grad_norm_from_optim(optim)
                                if grad_norm is not None:
                                    grad_norms.append(grad_norm)
                                datums.extend(batch_datums)
                                all_trainer_logprobs.extend(trained.logprobs)
                                updates += 1
                            train_s = time.perf_counter() - train_start
                            if loss_sums:
                                rollout_corr = compute_offpolicy_metrics(
                                    datums, all_trainer_logprobs,
                                    mask_low=loss.mask_low, mask_high=loss.mask_high,
                                    truncate_at=loss.truncate_at,
                                )
                                if args.token_audit_limit > 0:
                                    traj_by_id = {t.rollout_id: t for t in group.trajectories}
                                    for datum, tr_lp in zip(
                                        datums[:args.token_audit_limit],
                                        all_trainer_logprobs[:args.token_audit_limit],
                                        strict=True,
                                    ):
                                        traj = traj_by_id.get(datum.rollout_id)
                                        if traj is not None:
                                            writer.log_token_audit(token_audit_row(
                                                traj, datum.segment_idx, step=step,
                                                weights=datum.loss_fn_inputs["weights"],
                                                trainer_logprobs=tr_lp,
                                                mask_low=loss.mask_low, mask_high=loss.mask_high,
                                            ))
                                # Fireworks: join version-scoped evaluation before hotloading newer weights.
                                eval_wait_s = await evaluator.join()
                                publish_start = time.perf_counter()
                                next_version = version + 1
                                sampler, last_state, last_sampler_path, trainer = await publish_checkpoint(
                                    trainer, service_client, args, name=f"step-{step:06d}", step=step,
                                    prompt_ids=prompt_ids, writer=writer, offline=args.offline,
                                    user_client=user_client, tracer=tracer, version=next_version, updates=updates,
                                )
                                publish_s = time.perf_counter() - publish_start
                                version = next_version
                                version_updates[version] = updates
                                live_policy["sampler"] = sampler
                                live_policy["version"] = version
                                mean_loss = sum(loss_sums) / len(loss_sums)
                                row.update({
                                    "actor/lr": step_lr,
                                    "train/loss": mean_loss, "actor/pg_loss": mean_loss,
                                    "train/mini_batches": float(len(loss_sums)),
                                    "train/updates": updates,
                                    "async/optim_lag_mean": sum(optim_lags) / len(optim_lags),
                                    "async/optim_lag_max": float(max(optim_lags)),
                                    "eval/weight_sync_wait_time": eval_wait_s,
                                    **rollout_corr,
                                    **mismatch,
                                })
                                if grad_norms:
                                    row.update({"train/grad_norm": grad_norms[-1], "actor/grad_norm": grad_norms[-1]})
                                evaluator.start(step, sampler, version)
                            last_exc = None
                            break
                        except Exception as exc:
                            last_exc = exc
                            if attempt == LOST_CONNECTION_ATTEMPTS or not is_lost_connection(exc):
                                raise
                            writer.log(
                                f"step {step} train attempt {attempt} failed: {exc}; "
                                "reloading the last checkpoint on a fresh trainer and retrying"
                            )
                            if not args.offline:
                                await asyncio.sleep(LOST_CONNECTION_DELAY_S)
                            try:
                                trainer = await open_fleet_trainer(
                                    service_client, args, last_state, prompt_ids=prompt_ids,
                                    step=max(0, step - 1), writer=writer, offline=args.offline,
                                    user_client=user_client,
                                )
                            except Exception as reopen_exc:
                                if not (owns_client and not args.offline and is_lost_connection(reopen_exc)):
                                    raise
                                writer.log(
                                    f"step {step} trainer reopen hit expired session ({reopen_exc}); "
                                    "reopening MinT session from last saved checkpoint"
                                )
                                try:
                                    await close_service_client(service_client, "errored")
                                except Exception:
                                    pass
                                service_client = create_service_client(name=args.run_name)
                                if pool_size > 64:
                                    expand_sample_stream_pool(service_client, pool_size)
                                trainer = await open_fleet_trainer(
                                    service_client, args, last_state, prompt_ids=prompt_ids,
                                    step=max(0, step - 1), writer=writer, offline=args.offline,
                                    user_client=user_client,
                                )
                            sampler = await redeploy_current_sampler(service_client, trainer)
                            live_policy["sampler"] = sampler
                            await pool.refresh_in_flight()
                    if last_exc is not None:
                        raise last_exc
                row.update(compute_data_metrics(observed, datums))
                row.update({
                    "timing_s/train": train_s, "timing_s/publish": publish_s,
                    "timing_s/step": time.perf_counter() - step_start,
                })
                tracer.complete("step", "step", step_mono, step=step, version=version, staleness=staleness)
                writer.log_metrics(row, step=step)
                await pool.on_step_settled(version)
            await evaluator.join()
            evaluator.start(args.steps, sampler, version, force=True)
            await evaluator.join()
        finally:
            try:
                await evaluator.cancel()
            finally:
                await pool.aclose()
        writer.write_summary(updates=updates, **last_summary)
    except BaseException as exc:
        failed = True
        interrupted = isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError))
        raise
    finally:
        if writer is not None:
            writer.__exit__(*sys.exc_info())
        if owns_client and not args.offline:
            status = "interrupted" if interrupted else ("errored" if failed else "success")
            await close_service_client(service_client, status)
        if user_client is not None and hasattr(user_client, "close"):
            user_client.close()

    print(f"METRIC updates={updates}", flush=True)
    if last_summary:
        print(f"METRIC strict_mean_score={last_summary['task/strict_mean_score']:.6f}", flush=True)
        print(f"METRIC valid_rate={last_summary['task/valid_rate']:.6f}", flush=True)
    return {"updates": updates, **last_summary}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", default="runs/single-turn-rl")
    parser.add_argument("--run-name", default="single-turn-rl")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--mini-batch", type=int, default=0,
                        help="mini-batch size per optim_step; 0 uses full group (Fireworks 1 optim_step per publish)")
    parser.add_argument("--min-group-size", type=int, default=2,
                        help="minimum graded rollouts required to form a training group")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-schedule", choices=("constant", "linear", "cosine"), default="constant")
    parser.add_argument("--lr-warmup-steps", type=int, default=0,
                        help="linear warmup in optimizer steps")
    parser.add_argument("--lr-min-ratio", type=float, default=0.0,
                        help="minimum LR ratio for linear/cosine decay")
    parser.add_argument("--adam-eps", type=float, default=1e-15)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=81920)
    parser.add_argument("--overlong-buffer", type=int, default=16384)
    parser.add_argument("--overlong-max-penalty", type=float, default=0.20)
    parser.add_argument("--format-bonus", type=float, default=0.02)
    parser.add_argument("--charge-bonus", type=float, default=0.03)
    parser.add_argument("--duplicate-decay", type=float, default=0.99)
    parser.add_argument("--duplicate-mode", choices=("sequential", "all"), default="sequential",
                        help="sequential: first copy keeps full table score; all: every copy is decayed")
    parser.add_argument("--adv-clip", type=float, default=5.0)
    parser.add_argument("--loss-fn", choices=("importance_sampling", "ppo", "cispo"),
                        default="importance_sampling",
                        help="built-in policy loss: importance_sampling (with SC/MIS/TIS), ppo (GRPO), or cispo")
    parser.add_argument("--weighting", choices=("none", "mis", "tis"), default=None,
                        help="importance weighting for importance_sampling (Fireworks defaults: none with SC, "
                             "mis [0.5, 5.0] otherwise, tis 2.0)")
    parser.add_argument("--mask-low", type=float, default=None,
                        help="MIS lower ratio bound (default 0.5 when weighting=mis)")
    parser.add_argument("--mask-high", type=float, default=None,
                        help="MIS upper ratio bound (default 5.0 when weighting=mis)")
    parser.add_argument("--truncate-at", type=float, default=None,
                        help="TIS upper ratio cap (default 2.0 when weighting=tis)")
    parser.add_argument("--clip-low", type=float, default=0.8,
                        help="PPO/CISPO lower clip threshold (1 - eps_clip)")
    parser.add_argument("--clip-high", type=float, default=1.2,
                        help="PPO/CISPO upper clip threshold (1 + eps_clip_high, supports Clip-Higher)")
    parser.add_argument("--token-reduction", choices=("batch_token_mean", "token_mean", "raw"),
                        default="batch_token_mean",
                        help="batch_token_mean matches Fireworks NUM_LOSS_TOKENS / DAPO token-mean; "
                             "token_mean normalizes per episode; raw uses weight 1 per token")
    parser.add_argument("--truncated-policy", choices=("drop", "mask", "keep"), default="drop",
                        help="drop: exclude stop_reason=='length' from group/loss; mask: keep in reward "
                             "baseline with weight 0; keep: train normally")
    parser.add_argument("--max-resample-rounds", type=int, default=2)
    parser.add_argument("--score-centering", action="store_true",
                        help="center scores with the sampler top-k head; needs --sc-k")
    parser.add_argument("--sc-k", type=int, default=20, help="sampler top-k width used by score centering")
    parser.add_argument("--async", dest="async_rl", action="store_true",
                        help="overlap later groups with the current train/publish window")
    parser.add_argument("--sampling-steps-ahead", type=int, default=1,
                        help="Fireworks sampling_steps_ahead: published versions sampling may run ahead")
    parser.add_argument("--random-rollout-buffer", action="store_true",
                        help="Fireworks random_rollout_buffer: draw uniformly from ready groups and expire > ahead")
    parser.add_argument("--max-staleness", type=int, default=None,
                        help="optional published-version lag cap; older groups are dropped and resampled")
    parser.add_argument("--max-concurrency", type=int, default=0,
                        help="cap in-flight rollouts; 0 leaves the group unbounded")
    parser.add_argument("--cb-max-consecutive", type=int, default=5,
                        help="circuit breaker consecutive infra-failure limit; 0 disables")
    parser.add_argument("--cb-max-failure-rate", type=float, default=0.5,
                        help="circuit breaker rolling 20-window infra-failure rate threshold")
    parser.add_argument("--eval-every", type=int, default=0,
                        help="run overlapped version-scoped evaluation every N published steps (0 disables)")
    parser.add_argument("--eval-samples", type=int, default=16,
                        help="number of rollouts per overlapped evaluation")
    parser.add_argument("--eval-concurrency", type=int, default=8,
                        help="max concurrent rollouts during overlapped evaluation")
    parser.add_argument("--token-audit-limit", type=int, default=0,
                        help="log token_audit.jsonl for up to K trained datums per step (0 disables)")
    parser.add_argument("--train-timeout", type=float, default=2400.0,
                        help="seconds to wait for one forward_backward or optim_step")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--offline", action="store_true", help="fake backend and the character renderer")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume-state", default="", help="mint:// checkpoint path from save_state")
    parser.add_argument("--resume-sampler", default="", help="mint:// sampler weights saved with that state")
    parser.add_argument("--start-step", type=int, default=0,
                        help="first step number to run; 0 means 1, or the resume checkpoint step plus 1")
    parser.add_argument("--smoke-test", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.smoke_test:
        args.steps = 1
        args.group_size = min(args.group_size, 4)
        args.max_tokens = min(args.max_tokens, 256)
        args.offline = True
        args.overwrite = True
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise SystemExit("learning rate must be positive")
    if args.group_size < 1:
        raise SystemExit("group size must be positive")
    if args.mini_batch < 0:
        raise SystemExit("mini batch must be >= 0 (0 uses full group)")
    if args.min_group_size < 1:
        raise SystemExit("min group size must be >= 1")
    if args.lr_warmup_steps < 0:
        raise SystemExit("lr warmup steps must be >= 0")
    if not (0.0 <= args.lr_min_ratio <= 1.0):
        raise SystemExit("lr min ratio must be in [0, 1]")
    if args.start_step < 0:
        raise SystemExit("start step must be >= 0")
    args.start_step = resume_start_step(args.resume_state, args.start_step)
    if args.start_step > args.steps:
        raise SystemExit(f"start step {args.start_step} is past --steps {args.steps}")
    if not math.isfinite(args.adam_eps) or args.adam_eps < 0:
        raise SystemExit("adam eps must be a non-negative finite number")
    if not math.isfinite(args.grad_clip_norm):
        raise SystemExit("grad clip norm must be a finite number")
    if args.score_centering and args.sc_k < 1:
        raise SystemExit("score centering needs --sc-k >= 1")
    if args.sampling_steps_ahead < 0:
        raise SystemExit("sampling steps ahead must be >= 0")
    if args.max_staleness is not None and args.max_staleness < 0:
        raise SystemExit("max staleness must be >= 0")
    if args.max_concurrency < 0:
        raise SystemExit("max concurrency must be >= 0")
    if args.cb_max_consecutive < 0:
        raise SystemExit("cb max consecutive must be >= 0")
    if not (0.0 < args.cb_max_failure_rate <= 1.0):
        raise SystemExit("cb max failure rate must be in (0, 1]")
    if args.eval_every < 0 or args.eval_samples < 1 or args.eval_concurrency < 1:
        raise SystemExit("invalid eval settings")
    if args.token_audit_limit < 0:
        raise SystemExit("token audit limit must be >= 0")
    if args.async_rl and args.sampling_steps_ahead == 0:
        args.async_rl = False
    try:
        resolve_loss_config(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not math.isfinite(args.train_timeout) or args.train_timeout <= 0:
        raise SystemExit("train timeout must be a positive finite number")
    asyncio.run(train(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
