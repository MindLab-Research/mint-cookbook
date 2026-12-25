#!/usr/bin/env python3
"""Single-turn GRPO loop on MinT. Sampling and training both go through mint_cookbook.runtime."""

from __future__ import annotations

import argparse
import asyncio
import math
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from task import SingleTurnTask

from mint_cookbook.obs.metrics import compute_data_metrics, compute_train_infer_mismatch
from mint_cookbook.obs.run import RunWriter
from mint_cookbook.rl import algo
from mint_cookbook.rl.rollout import run_group
from mint_cookbook.rl.types import Outcome, RolloutGroup, RolloutTask, TopKHead, Trajectory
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

    stop_token_ids: list[int] = []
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
                 topk_sample_logprobs: int = 0) -> None:
        self.task = task
        self.renderer = renderer
        self.sampling = sampling
        self.stream = stream
        self.topk_sample_logprobs = int(topk_sample_logprobs)

    async def run(self, task: RolloutTask, sampler, policy_version: int, rollout_idx: int) -> Trajectory:
        prompt = self.renderer.render_prompt([{"role": "user", "content": task.payload["prompt"]}])
        sampled = await sample_tokens_async(
            sampler, prompt, self.sampling, topk_sample_logprobs=self.topk_sample_logprobs, stream=self.stream,
        )
        text, thinking_closed = self.renderer.parse_response(sampled.tokens)
        # Provisional reward; the group pass applies duplicate decay before advantages.
        parsed = self.task.parse_answer(text)
        score = self.task.reward(
            parsed, len(sampled.tokens), max_tokens=int(self.sampling["max_tokens"]),
            overlong_buffer=0, overlong_max_penalty=0.0,
        )
        topk_head = None
        if self.topk_sample_logprobs > 0:
            if sampled.topk_token_ids is None or sampled.topk_logprobs is None:
                raise RuntimeError("score centering needs the sampler top-k head")
            if len(sampled.topk_token_ids) != len(sampled.tokens):
                raise RuntimeError(
                    f"top-k head has {len(sampled.topk_token_ids)} rows for {len(sampled.tokens)} sampled tokens"
                )
            topk_head = TopKHead(sampled.topk_token_ids, sampled.topk_logprobs)
        return Trajectory.single_turn(
            task.task_id, f"{task.task_id}/{rollout_idx}", prompt_ids=prompt, response_ids=sampled.tokens,
            logprobs=sampled.logprobs, outcome=Outcome.verdict(score.training_reward, score.status),
            stop_reason=sampled.stop_reason, policy_version=policy_version, sampling_params=self.sampling,
            thinking_closed=thinking_closed, tags={"answer": text}, topk_head=topk_head,
        )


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
    text = str(exc)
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


def is_lost_connection(exc: BaseException) -> bool:
    """MinT marks an in-flight trainer call failed after the composer drops."""
    return "lost connection" in str(exc).lower()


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
                             writer: RunWriter, offline: bool, user_client=None):
    """Save a resumable state and sampler weights, then deploy that sampler path."""
    state_path = await save_with_retry(
        save_training_state, trainer, name, kind="state", service_client=service_client,
        user_client=user_client, writer=writer, offline=offline,
    )
    writer.log_checkpoint({"step": step, "name": name, "state_path": state_path})
    sampler_path = await save_with_retry(
        save_weights_only, trainer, name, kind="sampler", service_client=service_client,
        user_client=user_client, writer=writer, offline=offline,
    )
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
    writer.log_checkpoint({"step": step, "name": name, "state_path": state_path, "sampler_path": sampler_path})
    return sampler, state_path, sampler_path, trainer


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
        if renderer is None:
            renderer = (
                OfflineRenderer(task.prompt_text) if args.offline
                else MintRenderChat(args.model, thinking=not args.no_thinking)
            )

        sampling = {**SAMPLING, "max_tokens": args.max_tokens}
        stop_ids = getattr(renderer, "stop_token_ids", None)
        if stop_ids:
            sampling["stop_tokens"] = list(stop_ids)
        topk = args.sc_k if args.score_centering else 0
        runner = SingleTurnRunner(task, renderer, sampling, stream=not args.offline, topk_sample_logprobs=topk)
        prompt_text = task.read_prompt()
        prompt_ids = renderer.render_prompt([{"role": "user", "content": prompt_text}])
        rollout_task = RolloutTask("single-turn", {"prompt": prompt_text})
        loss = algo.OffPolicyConfig(
            loss_fn="importance_sampling", mask_low=args.mask_low, mask_high=args.mask_high,
            score_centering=args.score_centering, topk_sample_logprobs=topk or None,
        )
        vocab_size = getattr(renderer, "vocab_size", None)
        if args.score_centering and not vocab_size:
            raise SystemExit("score centering needs renderer.vocab_size to pad the sampler top-k head")

        start_step = resume_start_step(args.resume_state, args.start_step)
        if start_step > args.steps:
            raise SystemExit(f"start step {start_step} is past --steps {args.steps}")
        output_dir = Path(args.output_dir)
        writer = RunWriter(
            output_dir, overwrite=args.overwrite,
            service_client=None if args.offline else service_client,
        )
        writer.write_run(config={
            "model": args.model, "steps": args.steps, "group_size": args.group_size, "mini_batch": args.mini_batch,
            "rank": args.rank, "lr": args.lr, "adam_eps": args.adam_eps, "grad_clip_norm": args.grad_clip_norm,
            "max_tokens": args.max_tokens, "mask_low": args.mask_low, "mask_high": args.mask_high,
            "duplicate_decay": args.duplicate_decay, "duplicate_mode": args.duplicate_mode,
            "score_centering": args.score_centering, "sc_k": topk, "train_timeout": args.train_timeout,
            "start_step": start_step, "offline": args.offline,
            "resume_load": "fresh_trainer_load_state" if args.resume_state else "",
        })
        if not args.offline:
            user_client = (
                FakeUserClient(service_client)
                if isinstance(service_client, FakeServiceClient)
                else create_user_client()
            )

        updates = max(0, start_step - 1) * max(1, args.group_size // args.mini_batch)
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
                    training_model_id=trainer.model_id,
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
        for step in range(start_step, args.steps + 1):
            step_start = time.perf_counter()
            group = None
            observed: list[Trajectory] = []
            scores = []
            advantages: list[float] = []
            zero = True
            datums = []
            for _round in range(args.max_resample_rounds + 1):
                result = await run_group(runner, rollout_task, sampler, version, args.group_size)
                observed = result.observed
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
            rollout_s = time.perf_counter() - step_start
            last_summary = task.summarize(scores) if scores else {}
            entropy = sampled_entropy(group.trajectories) if group is not None else None
            row: dict[str, float] = {
                "train/updates": updates, "actor/lr": args.lr, "timing_s/rollout": rollout_s, **last_summary,
            }
            if entropy is not None:
                row["actor/entropy"] = entropy
            train_s = 0.0
            publish_s = 0.0
            if group is not None and not zero:
                mean_reward = sum(float(item.outcome.reward) for item in group.trajectories) / len(advantages)
                members = list(zip(group.trajectories, advantages, strict=True))
                mini_batches = algo.split_minibatches(members, args.mini_batch, seed=args.seed + step)
                updates_before_train = updates
                last_exc: BaseException | None = None
                for attempt in range(1, LOST_CONNECTION_ATTEMPTS + 1):
                    loss_sums = []
                    grad_norms = []
                    mismatch = {}
                    datums = []
                    updates = updates_before_train
                    train_start = time.perf_counter()
                    try:
                        for batch in mini_batches:
                            sub_group = RolloutGroup(group.group_id, group.task_id, [item[0] for item in batch])
                            packed = algo.GroupAdvantages([item[1] for item in batch], False, mean_reward, 0.0)
                            batch_datums = algo.build_minibatch_datums(
                                [(sub_group, packed)], loss, token_reduction="raw", vocab_size=vocab_size,
                            )
                            if not batch_datums:
                                continue
                            trained = await forward_backward_async(
                                trainer, batch_datums, loss.loss_fn, algo.build_loss_fn_config(loss),
                                timeout_s=args.train_timeout,
                            )
                            # Same weights as sampling: only the first forward is before any optim_step.
                            if not mismatch:
                                mismatch = compute_train_infer_mismatch(
                                    batch_datums, trained.logprobs, mask_low=args.mask_low, mask_high=args.mask_high,
                                )
                            optim = await optim_step_async(
                                trainer, learning_rate=args.lr, eps=args.adam_eps, grad_clip_norm=args.grad_clip_norm,
                                timeout_s=args.train_timeout,
                            )
                            loss_sums.append(trained.loss_sum)
                            grad_norm = grad_norm_from_optim(optim)
                            if grad_norm is not None:
                                grad_norms.append(grad_norm)
                            datums.extend(batch_datums)
                            updates += 1
                        train_s = time.perf_counter() - train_start
                        if loss_sums:
                            publish_start = time.perf_counter()
                            sampler, last_state, last_sampler_path, trainer = await publish_checkpoint(
                                trainer, service_client, args, name=f"step-{step:06d}", step=step,
                                prompt_ids=prompt_ids, writer=writer, offline=args.offline, user_client=user_client,
                            )
                            publish_s = time.perf_counter() - publish_start
                            version += 1
                            mean_loss = sum(loss_sums) / len(loss_sums)
                            row.update({
                                "train/loss": mean_loss, "actor/pg_loss": mean_loss,
                                "train/mini_batches": float(len(loss_sums)),
                                "train/updates": updates, **mismatch,
                            })
                            if grad_norms:
                                row.update({"train/grad_norm": grad_norms[-1], "actor/grad_norm": grad_norms[-1]})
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
                        trainer = await open_fleet_trainer(
                            service_client, args, last_state, prompt_ids=prompt_ids,
                            step=max(0, step - 1), writer=writer, offline=args.offline,
                            user_client=user_client,
                        )
                        if last_sampler_path:
                            async def deploy_last_sampler(path=last_sampler_path, current=trainer):
                                return await create_sampler(
                                    service_client, base_model=args.model, model_path=path,
                                    training_model_id=current.model_id,
                                )

                            sampler = await retry_deploy(
                                deploy_last_sampler, writer=writer, offline=args.offline,
                                what="redeploy last sampler after lost connection",
                            )
                if last_exc is not None:
                    raise last_exc
            row.update(compute_data_metrics(observed, datums))
            row.update({
                "timing_s/train": train_s, "timing_s/publish": publish_s,
                "timing_s/step": time.perf_counter() - step_start,
            })
            writer.log_metrics(row, step=step)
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
    parser.add_argument("--mini-batch", type=int, default=32)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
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
    parser.add_argument("--mask-low", type=float, default=0.6)
    parser.add_argument("--mask-high", type=float, default=1.8)
    parser.add_argument("--max-resample-rounds", type=int, default=2)
    parser.add_argument("--score-centering", action="store_true",
                        help="center scores with the sampler top-k head; needs --sc-k")
    parser.add_argument("--sc-k", type=int, default=20, help="sampler top-k width used by score centering")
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
    if args.mini_batch < 1:
        raise SystemExit("mini batch must be positive")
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
    if not math.isfinite(args.train_timeout) or args.train_timeout <= 0:
        raise SystemExit("train timeout must be a positive finite number")
    asyncio.run(train(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
