from __future__ import annotations

import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from vitabench_synth.core.pipeline_runtime import (
    _NullProgress,
    append_synthetic_task_checkpoint as _append_synthetic_task_checkpoint,
    install_emergency_flush,
    make_progress as _make_progress,
    restore_emergency_flush,
)

from .synthesis.postprocess import postprocess_delivery_task
from ...core.http_clients import GaodeClient, LLMClient
from .synthesis.service_db import ServiceDBSynthError, build_delivery_service_db as synthesize_delivery_service_db
from .synthesis.blueprint import BlueprintSynthesisError, blueprint_for_llm, design_delivery_blueprint
from .quality.task_review import review_delivery_task_with_llm
from .synthesis.task import build_delivery_task, TaskSynthesisError


_EMERGENCY_FRAMES = ("delivery_generate_parallel",)


def delivery_design_blueprint(state: dict[str, Any]) -> dict[str, Any]:
    config = state["config"]
    blueprint = design_delivery_blueprint(
        state["current_profile"],
        state["gaode"],
        state["llm"],
        state["rng"],
        forced_shape=config.blueprint_shape,
        forced_category=config.task_category,
        forced_sub_type=config.sub_type,
        phrasing_mix=config.phrasing_mix,
    )
    return {
        "current_blueprint": blueprint,
        "delivery_contexts": state.get("delivery_contexts", []) + [blueprint_for_llm(blueprint)],
        "pipeline": state.get("pipeline", []) + ["delivery_design_blueprint"],
    }


def delivery_build_service_db(state: dict[str, Any]) -> dict[str, Any]:
    stores_per_task = state["config"].stores_per_task
    if isinstance(stores_per_task, tuple):
        stores_per_task = state["rng"].randint(*stores_per_task)
    service_db = synthesize_delivery_service_db(
        profile=state["current_profile"],
        gaode=state["gaode"],
        llm=state["llm"],
        rng=state["rng"],
        stores_per_task=stores_per_task,
        delivery_context=state["current_blueprint"],
    )
    return {
        "current_service_db": service_db,
        "pipeline": state.get("pipeline", []) + ["delivery_build_service_db"],
    }


def delivery_build_task_node(state: dict[str, Any]) -> dict[str, Any]:
    task = build_delivery_task(
        task_idx=state.get("profile_index", 0) + 1,
        profile=state["current_profile"],
        service_db=state["current_service_db"],
        llm=state["llm"],
        rng=state["rng"],
        delivery_context=state["current_blueprint"],
    )
    return {
        "current_task": task,
        "pipeline": state.get("pipeline", []) + ["delivery_build_task"],
    }


def delivery_review_task_node(state: dict[str, Any]) -> dict[str, Any]:
    task, task_review = review_delivery_task_with_llm(state["current_task"], state["current_profile"], state["llm"])
    task = postprocess_delivery_task(task)
    _append_synthetic_task_checkpoint(
        output_dir=state["output_dir"],
        task=task,
        domain=state["config"].domain,
        completed=state.get("profile_index", 0) + 1,
        total=state["config"].count,
    )
    return {
        "tasks": state.get("tasks", []) + [task],
        "task_review_report": state.get("task_review_report", []) + [{"task_id": task["id"], **task_review}],
        "profile_index": state.get("profile_index", 0) + 1,
        "pipeline": state.get("pipeline", []) + ["delivery_review_task"],
    }


def delivery_generate_parallel(state: dict[str, Any]) -> dict[str, Any]:
    config = state["config"]
    profiles = state.get("profiles", [])
    workers = max(1, min(config.concurrency, len(profiles) or 1))
    results: list[dict[str, Any]] = []
    errors = list(state.get("errors", []))
    usr1_installed, prev_usr1 = install_emergency_flush(
        output_dir=state["output_dir"],
        target_co_names=_EMERGENCY_FRAMES,
    )
    if usr1_installed:
        print(
            f"[vitabench] emergency: kill -USR1 {os.getpid()} to flush partial delivery tasks "
            f"to {state['output_dir'] / 'checkpoints' / 'emergency_parallel_sigusr1_*.json'}",
            flush=True,
        )
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_generate_one_delivery_task, idx, profile, state): idx
                for idx, profile in enumerate(profiles, start=1)
            }
            total = len(futures)
            progress = _make_progress(total=total, enabled=config.show_progress, desc="delivery synth")
            completed = 0
            skipped = 0
            with progress:
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        item = future.result()
                        results.append(item)
                        _append_synthetic_task_checkpoint(
                            output_dir=state["output_dir"],
                            task=item["task"],
                            domain=config.domain,
                            completed=len(results),
                            total=total,
                        )
                    except ServiceDBSynthError as exc:
                        skipped += 1
                        errors.append(f"delivery worker {idx} skipped (no POI data): {exc}")
                    except BlueprintSynthesisError as exc:
                        skipped += 1
                        errors.append(f"delivery worker {idx} skipped (blueprint hard-reject, v7-A): {exc}")
                    except TaskSynthesisError as exc:
                        skipped += 1
                        errors.append(f"delivery worker {idx} skipped (no-fallback reject): {exc}")
                    except Exception as exc:
                        # Hard-reject: count any LLM/runtime failure as skipped so
                        # the manifest reflects reality and a single transient
                        # failure can't slip through as a fabricated task.
                        skipped += 1
                        errors.append(
                            f"delivery worker {idx} hard-rejected ({type(exc).__name__}): {exc}"
                        )
                    finally:
                        completed += 1
                        progress.update(1)
                        if isinstance(progress, _NullProgress):
                            if completed == total or completed % max(1, total // 20) == 0:
                                print(f"[delivery synth] progress {completed}/{total} ({skipped} skipped)", flush=True)
    finally:
        restore_emergency_flush(usr1_installed, prev_usr1)

    results.sort(key=lambda item: item["idx"])
    tasks = [item["task"] for item in results]
    contexts = [item["delivery_context"] for item in results]
    task_reviews = [item["task_review"] for item in results]
    worker_llm_trace = [trace for item in results for trace in item["llm_trace"]]
    worker_gaode_trace = [trace for item in results for trace in item["gaode_trace"]]
    worker_llm_errors = [error for item in results for error in item["llm_errors"]]
    worker_calls = sum(item["llm_calls_made"] for item in results)
    return {
        "tasks": tasks,
        "delivery_contexts": contexts,
        "task_review_report": task_reviews,
        "llm_trace": state["llm"].trace + worker_llm_trace,
        "gaode_trace": state["gaode"].trace + worker_gaode_trace,
        "llm_calls_made": state["llm"].calls_made + worker_calls,
        "llm_errors": state["llm"].errors + worker_llm_errors,
        "profile_index": len(profiles),
        "errors": errors,
        "pipeline": state.get("pipeline", []) + [f"delivery_generate_parallel_{workers}_workers"],
    }


def _generate_one_delivery_task(idx: int, profile: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    config = state["config"]
    rng = random.Random(config.seed + idx * 10007)
    llm = LLMClient(
        api_key=state["llm"].api_key,
        model=state["llm"].model,
        api_url=state["llm"].api_url,
        max_calls=config.llm_max_calls,
        timeout_sec=config.llm_timeout_sec,
        max_retries=config.llm_max_retries,
        retry_backoff_sec=config.llm_retry_backoff_sec,
    )
    gaode = GaodeClient(
        key=state["gaode"].key,
        geocode_key=state["gaode"].geocode_key,
        search_key=state["gaode"].search_key,
        cache_path=state["output_dir"] / f"gaode_cache_worker_{idx:03d}.json",
    )
    blueprint = design_delivery_blueprint(
        profile,
        gaode,
        llm,
        rng,
        forced_shape=config.blueprint_shape,
        forced_category=config.task_category,
        forced_sub_type=config.sub_type,
        phrasing_mix=config.phrasing_mix,
    )
    stores_per_task = config.stores_per_task
    if isinstance(stores_per_task, tuple):
        stores_per_task = rng.randint(*stores_per_task)
    service_db = synthesize_delivery_service_db(
        profile=profile,
        gaode=gaode,
        llm=llm,
        rng=rng,
        stores_per_task=stores_per_task,
        delivery_context=blueprint,
    )
    task = build_delivery_task(
        task_idx=idx,
        profile=profile,
        service_db=service_db,
        llm=llm,
        rng=rng,
        delivery_context=blueprint,
    )
    task, task_review = review_delivery_task_with_llm(task, profile, llm)
    task = postprocess_delivery_task(task)
    return {
        "idx": idx,
        "task": task,
        "delivery_context": blueprint_for_llm(blueprint),
        "task_review": {"task_id": task["id"], **task_review},
        "llm_trace": llm.trace,
        "gaode_trace": gaode.trace,
        "llm_calls_made": llm.calls_made,
        "llm_errors": llm.errors,
    }
