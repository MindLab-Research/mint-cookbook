"""Delivery-only synthesis orchestrator.

Replaces the multi-domain LangGraph pipeline with a straightforward procedural
flow: profile → enrich → blueprint → service DB → task → review → postprocess.

Supports both sequential and parallel generation.
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from .quality.checks import filter_grounded_tasks, validate_tasks
from .synthesis.context import load_domain_tasks, mine_delivery_patterns, save_patterns
from .synthesis.postprocess import postprocess_delivery_task, postprocess_delivery_tasks, strip_distance_m_from_stores
from .quality.feasibility import check_tasks_feasibility
from ...core.http_clients import GaodeClient, LLMClient, load_gaode_keys, load_novita_key
from .quality.profile import enrich_profiles, review_profiles_with_llm
from .pipeline import (
    delivery_generate_parallel,
    _append_synthetic_task_checkpoint,
)
from .synthesis.service_db import build_delivery_service_db
from .synthesis.blueprint import BlueprintSynthesisError, blueprint_for_llm, design_delivery_blueprint
from .quality.task_review import review_delivery_task_with_llm
from .synthesis.task import build_delivery_task, TaskSynthesisError


def _resolve_workspace_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "user_profiles").is_dir():
            return parent
    return here.parents[1]


WORKSPACE_ROOT = _resolve_workspace_root()

DeliveryShape = Literal[
    "single_create",
    "multi_create",
    "cancel_then_create",
    "third_party_create",
]


@dataclass(frozen=True)
class DeliverySynthConfig:
    count: int = 2
    seed: int = 20260525
    llm_max_calls: int = 100
    llm_timeout_sec: int = 90
    llm_max_retries: int = 3
    llm_retry_backoff_sec: float = 1.5
    profile_review_max_attempts: int = 3
    stores_per_task: int | tuple[int, int] = (3, 6)
    concurrency: int = 1
    blueprint_shape: DeliveryShape | None = None
    task_category: str | None = None
    sub_type: str | None = None
    output_dir: Path = WORKSPACE_ROOT / "synth_tasks"
    env_path: Path | None = None
    vita_data_dir: Path | None = None
    show_progress: bool = True
    # v7 phrasing-mode injection axis. None = use library defaults; a dict
    # comes from recipe_v7.json's phrasing_mix block. Forwarded into every
    # design_delivery_blueprint call without further interpretation here.
    phrasing_mix: dict[str, Any] | None = None

    @property
    def domain(self) -> str:
        return "delivery"


def run_delivery_synthesis(config: DeliverySynthConfig) -> dict[str, Any]:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (checkpoint_dir / "synthetic_tasks.jsonl").write_text("", encoding="utf-8")
    (checkpoint_dir / "progress.json").write_text("{}", encoding="utf-8")

    env_path = config.env_path or _find_env_file()
    novita_key = load_novita_key(env_path)
    if not novita_key:
        raise RuntimeError(f"NOVITA_API_KEY is required but missing. Checked env vars and {env_path}.")

    rng = random.Random(config.seed)
    gaode_geocode_key, gaode_search_key = load_gaode_keys(env_path)
    gaode = GaodeClient(
        key=gaode_search_key or gaode_geocode_key,
        geocode_key=gaode_geocode_key,
        search_key=gaode_search_key,
        cache_path=output_dir / "gaode_cache_delivery.json",
    )
    # World anchoring is non-negotiable: without a Gaode key the pipeline would
    # silently fabricate stores and addresses. Fail fast at the entrypoint.
    if not gaode.enabled:
        raise RuntimeError(
            "Gaode API key is required for world anchoring but missing. "
            "Set GAODE_WEB_SERVICE_API_KEY (or GAODE_GEOCODE_API_KEY + "
            f"GAODE_SEARCH_API_KEY) in env vars or {env_path}."
        )
    llm = LLMClient(
        api_key=novita_key,
        max_calls=config.llm_max_calls,
        timeout_sec=config.llm_timeout_sec,
        max_retries=config.llm_max_retries,
        retry_backoff_sec=config.llm_retry_backoff_sec,
    )

    pipeline_steps: list[str] = ["prepare_runtime"]
    errors: list[str] = []

    # --- schema patterns ---
    patterns: dict[str, Any] = {"domain": "delivery", "status": "standalone"}
    if config.vita_data_dir:
        try:
            delivery_tasks = load_domain_tasks(config.vita_data_dir, "delivery")
            patterns = mine_delivery_patterns(delivery_tasks)
            save_patterns(patterns, output_dir / "delivery_schema_patterns.json")
            pipeline_steps.append("mine_schema_patterns")
        except Exception as exc:
            errors.append(f"schema mining skipped: {exc}")
            pipeline_steps.append("mine_schema_patterns_skipped")
    else:
        pipeline_steps.append("mine_schema_patterns_skipped_no_vita_data")

    # --- profiles ---
    profiles, profile_options = _make_profiles(config.count, config.seed)
    pipeline_steps.append("make_base_profiles")

    def profile_resampler(idx: int) -> dict[str, str]:
        from user_profiles.generate_user_profiles import build_probability_table, make_user_profile
        raw = json.loads((WORKSPACE_ROOT / "user_profiles" / "user_profile_expand.json").read_text(encoding="utf-8"))
        opts = raw["normalized_field_options"]
        probs = build_probability_table(opts)
        sampled = make_user_profile(idx, random.Random(config.seed), opts, probs)
        sampled["用户id"] = f"U{idx:06d}"
        return sampled

    profiles, profile_review = review_profiles_with_llm(
        profiles=profiles,
        profile_options=profile_options,
        llm=llm,
        profile_resampler=profile_resampler,
        max_attempts=config.profile_review_max_attempts,
    )
    pipeline_steps.append("review_profiles")

    enriched_profiles = enrich_profiles(profiles, gaode, llm, rng)
    pipeline_steps.append("enrich_profiles")

    # --- generation ---
    if config.concurrency > 1:
        state = _build_parallel_state(config, enriched_profiles, output_dir, gaode, llm, rng)
        result = delivery_generate_parallel(state)
        tasks = result["tasks"]
        delivery_contexts = result.get("delivery_contexts", [])
        task_review_report = result.get("task_review_report", [])
        errors.extend(result.get("errors", []))
        pipeline_steps.append(f"delivery_generate_parallel_{config.concurrency}_workers")
    else:
        tasks, delivery_contexts, task_review_report = _generate_sequential(
            config, enriched_profiles, output_dir, gaode, llm, rng, pipeline_steps,
        )

    # --- postprocess & validate ---
    tasks = postprocess_delivery_tasks(tasks)

    # --- world-grounding gate: drop any task that slipped through with a
    #     fabricated store/address/coordinate (Layer-1 safety net) ---
    grounding = filter_grounded_tasks(tasks)
    if grounding["dropped_count"]:
        errors.append(
            f"world_grounding dropped {grounding['dropped_count']} task(s): "
            + ", ".join(str(d["task_id"]) for d in grounding["dropped"])
        )
    tasks = grounding["kept"]
    pipeline_steps.append("world_grounding_gate")

    validation = validate_tasks(tasks)
    pipeline_steps.append("validate_tasks")

    # --- feasibility gate ---
    feasibility = check_tasks_feasibility(tasks)
    pipeline_steps.append("feasibility_gate")

    # --- strip distance_m (benchmark format has no distance_m) ---
    for task in tasks:
        env = task.get("environment")
        if isinstance(env, dict):
            strip_distance_m_from_stores(env)

    # --- write outputs ---
    manifest = {
        "seed": config.seed,
        "count": config.count,
        "domain": "delivery",
        "blueprint_shape": config.blueprint_shape,
        "task_category": config.task_category,
        "sub_type": config.sub_type,
        "orchestrator": "delivery_standalone",
        "task_count": len(tasks),
        "llm_calls_made": llm.calls_made,
        "llm_errors": llm.errors,
        "gaode_enabled": gaode.enabled,
        "validation_ok": validation.get("ok", False),
        "world_grounding_pass_rate": grounding.get("pass_rate"),
        "world_grounding_dropped": grounding.get("dropped_count"),
        "feasibility_pass_rate": feasibility.get("pass_rate"),
        "feasibility_fail_count": feasibility.get("fail"),
        "errors": errors,
        "pipeline": pipeline_steps,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    files = {
        "generated_delivery_tasks.json": tasks,
        "generated_profiles.json": enriched_profiles,
        "validation_report.json": validation,
        "world_grounding_report.json": {
            "pass_rate": grounding.get("pass_rate"),
            "dropped_count": grounding.get("dropped_count"),
            "dropped": grounding.get("dropped"),
        },
        "llm_trace.json": llm.trace,
        "gaode_trace.json": gaode.trace,
        "profile_review_report.json": profile_review,
        "task_review_report.json": task_review_report,
        "feasibility_report.json": feasibility,
        "manifest.json": manifest,
    }
    for name, payload in files.items():
        (output_dir / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    pipeline_steps.append("write_outputs")

    return {
        "manifest": manifest,
        "tasks": tasks,
        "validation": validation,
        "errors": errors,
        "pipeline": pipeline_steps,
    }


def _find_env_file() -> Path:
    candidates = [
        WORKSPACE_ROOT / ".env",
        WORKSPACE_ROOT.parent / ".env",
        Path.cwd() / ".env",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def _make_profiles(count: int, seed: int) -> tuple[list[dict[str, str]], dict[str, list[str]]]:
    user_gen_dir = WORKSPACE_ROOT / "user_profiles"
    sys.path.insert(0, str(user_gen_dir))
    from user_profiles.generate_user_profiles import build_probability_table, make_user_profile

    raw = json.loads((user_gen_dir / "user_profile_expand.json").read_text(encoding="utf-8"))
    options = raw["normalized_field_options"]
    probs = build_probability_table(options)
    rng = random.Random(seed)
    profiles = [make_user_profile(i + 1, rng, options, probs) for i in range(count)]
    return profiles, options


def _generate_sequential(
    config: DeliverySynthConfig,
    profiles: list[dict[str, Any]],
    output_dir: Path,
    gaode: GaodeClient,
    llm: LLMClient,
    rng: random.Random,
    pipeline_steps: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    from .synthesis.service_db import ServiceDBSynthError

    tasks: list[dict[str, Any]] = []
    contexts: list[dict[str, Any]] = []
    reviews: list[dict[str, Any]] = []
    total = len(profiles)
    skipped = 0

    for idx, profile in enumerate(profiles, start=1):
        try:
            blueprint = design_delivery_blueprint(
                profile, gaode, llm, rng,
                forced_shape=config.blueprint_shape,
                forced_category=config.task_category,
                forced_sub_type=config.sub_type,
                phrasing_mix=config.phrasing_mix,
            )
            contexts.append(blueprint_for_llm(blueprint))

            stores_per_task = config.stores_per_task
            if isinstance(stores_per_task, tuple):
                stores_per_task = rng.randint(*stores_per_task)

            service_db = build_delivery_service_db(
                profile=profile, gaode=gaode, llm=llm, rng=rng,
                stores_per_task=stores_per_task,
                delivery_context=blueprint,
            )

            task = build_delivery_task(
                task_idx=idx - skipped, profile=profile, service_db=service_db,
                llm=llm, rng=rng, delivery_context=blueprint,
            )

            task, review = review_delivery_task_with_llm(task, profile, llm)
            task = postprocess_delivery_task(task)

            _append_synthetic_task_checkpoint(
                output_dir=output_dir, task=task, domain="delivery",
                completed=len(tasks) + 1, total=total,
            )

            tasks.append(task)
            reviews.append({"task_id": task["id"], **review})
            pipeline_steps.append(f"delivery_task_{idx}")
        except ServiceDBSynthError as exc:
            skipped += 1
            pipeline_steps.append(f"delivery_task_{idx}_skipped")
            print(f"[delivery synth] {idx}/{total} SKIPPED: {exc}", flush=True)
            continue
        except (BlueprintSynthesisError, TaskSynthesisError) as exc:
            skipped += 1
            pipeline_steps.append(f"delivery_task_{idx}_rejected")
            print(f"[delivery synth] {idx}/{total} REJECTED (no-fallback): {exc}", flush=True)
            continue
        except Exception as exc:
            # Hard-reject: any LLM/runtime failure (network, budget, schema)
            # skips this task instead of falling back to template content.
            skipped += 1
            pipeline_steps.append(f"delivery_task_{idx}_hard_rejected")
            print(f"[delivery synth] {idx}/{total} HARD-REJECT ({type(exc).__name__}): {exc}", flush=True)
            continue

        print(f"[delivery synth] {idx}/{total} ({len(tasks)} produced)", flush=True)

    if skipped:
        print(f"[delivery synth] finished: {len(tasks)} tasks produced, {skipped} skipped (no POI data)", flush=True)

    return tasks, contexts, reviews


def _build_parallel_state(
    config: DeliverySynthConfig,
    profiles: list[dict[str, Any]],
    output_dir: Path,
    gaode: GaodeClient,
    llm: LLMClient,
    rng: random.Random,
) -> dict[str, Any]:
    return {
        "config": config,
        "profiles": profiles,
        "output_dir": output_dir,
        "gaode": gaode,
        "llm": llm,
        "rng": rng,
        "tasks": [],
        "delivery_contexts": [],
        "task_review_report": [],
        "errors": [],
        "pipeline": [],
    }
