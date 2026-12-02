"""Instore synthesis orchestrator with hard-reject LLM strategy.

Coordinates the Instore synthesis pipeline:
1. Profile generation + enrichment via shared Gaode/LLM pipeline (same as
   delivery/ota): weighted sampling from the official field distribution,
   then real home/work POI anchors + coordinates + geo/spending profile.
2. Gaode + LLM-driven shop generation (real POI anchored on the user's home
   coordinates + LLM product catalog)
3. Blueprint design with phrasing_mix (uses the shops above)
4. Task synthesis with LLM (hard-reject; any failure raises)
5. Validation and feasibility checks
"""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from ...core.generation_runner import run_generation
from ...core.http_clients import GaodeClient, LLMClient, load_gaode_keys, load_novita_key
from ..delivery.quality.profile import make_enriched_profile
from .quality.feasibility import check_instore_feasibility
from .synthesis.blueprint import InstoreBlueprintSynthesisError
from .synthesis.task import build_instore_task_with_phrasing, design_instore_blueprint_with_phrasing


# Repo-relative workspace root: parents[3] == vitabench_synth/, which holds
# user_profiles/user_profile_expand.json (the shared field distribution).
WORKSPACE_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class InstoreSynthConfig:
    """Configuration for Instore synthesis."""
    count: int
    seed: int
    sub_type: str
    output_dir: Path
    llm_api_url: str = "https://api.novita.ai/v3/openai/chat/completions"
    llm_model: str = "zai-org/glm-5.1"
    llm_max_calls: int = 100
    llm_timeout_sec: int = 90
    llm_max_retries: int = 3
    llm_retry_backoff_sec: float = 1.5
    gaode_timeout_sec: int = 20
    gaode_max_retries: int = 3
    gaode_retry_backoff_sec: float = 1.2
    env_path: Optional[Path] = None
    concurrency: int = 1


def run_instore_synthesis(config: InstoreSynthConfig) -> dict[str, Any]:
    """Run Instore synthesis pipeline.

    Args:
        config: Synthesis configuration

    Returns:
        Manifest dict with:
            - tasks: List of generated tasks
            - stats: Generation statistics
            - errors: Error summary
            - feasibility_report: Feasibility check results

    Raises:
        ValueError: If configuration is invalid
    """
    # Validate config
    if config.count <= 0:
        raise ValueError(f"count must be positive, got {config.count}")

    # Load API key from environment
    api_key = load_novita_key(config.env_path)
    if not api_key:
        raise ValueError(
            "NOVITA_API_KEY not found in environment or .env file. "
            "Set NOVITA_API_KEY in your environment or provide --env-path to a .env file."
        )

    # Create LLM client (hard-reject only — see core.http_clients)
    llm_client = LLMClient(
        api_key=api_key,
        model=config.llm_model,
        api_url=config.llm_api_url,
        max_calls=config.llm_max_calls,
        timeout_sec=config.llm_timeout_sec,
        max_retries=config.llm_max_retries,
        retry_backoff_sec=config.llm_retry_backoff_sec,
    )

    geocode_key, search_key = load_gaode_keys(config.env_path)
    gaode_key = geocode_key or search_key
    if not gaode_key:
        raise ValueError(
            "Gaode API key not found in environment or .env file. "
            "Set GAODE_WEB_SERVICE_API_KEY or split GAODE_GEOCODE_API_KEY/GAODE_SEARCH_API_KEY."
        )
    gaode_client = GaodeClient(
        key=gaode_key,
        geocode_key=geocode_key,
        search_key=search_key,
        cache_path=config.output_dir / "gaode_cache.json",
        timeout_sec=config.gaode_timeout_sec,
        max_retries=config.gaode_max_retries,
        retry_backoff_sec=config.gaode_retry_backoff_sec,
    )

    # Create output directory
    config.output_dir.mkdir(parents=True, exist_ok=True)

    # Serial: reuse the run-level LLM + Gaode clients (the original serial path
    # did the same). Parallel: each worker gets its own LLM client (per-task
    # call budget) + its own Gaode cache file (GaodeClient mutates a shared dict
    # and rewrites the cache file unlocked, so workers must not share one).
    def generate_one(index: int, rng: random.Random) -> dict[str, Any]:
        return _generate_one_instore_task(index, config, llm_client, gaode_client, rng)

    def generate_one_parallel(index: int, rng: random.Random) -> dict[str, Any]:
        task_llm = LLMClient(
            api_key=llm_client.api_key,
            model=llm_client.model,
            api_url=llm_client.api_url,
            max_calls=config.llm_max_calls,
            timeout_sec=config.llm_timeout_sec,
            max_retries=config.llm_max_retries,
            retry_backoff_sec=config.llm_retry_backoff_sec,
        )
        task_gaode = GaodeClient(
            key=gaode_client.key,
            geocode_key=gaode_client.geocode_key,
            search_key=gaode_client.search_key,
            cache_path=config.output_dir / f"gaode_cache_worker_{index:03d}.json",
            timeout_sec=config.gaode_timeout_sec,
            max_retries=config.gaode_max_retries,
            retry_backoff_sec=config.gaode_retry_backoff_sec,
        )
        try:
            return _generate_one_instore_task(index, config, task_llm, task_gaode, rng)
        finally:
            # Fold this task's call count / errors back into the run-level client
            # so the manifest reflects the whole batch. Best-effort under threads.
            llm_client.calls_made += task_llm.calls_made
            llm_client.errors.extend(task_llm.errors)

    gen = run_generation(
        count=config.count,
        seed=config.seed,
        concurrency=config.concurrency,
        generate_one=generate_one,
        generate_one_parallel=generate_one_parallel,
        known_error=InstoreBlueprintSynthesisError,
        serial_progress=False,
        parallel_progress=True,
    )
    tasks, errors, skipped = gen.tasks, gen.errors, gen.skipped

    # Run feasibility checks
    feasibility_report = check_instore_feasibility(tasks) if tasks else {
        "feasibility_pass_rate": 0.0,
        "feasibility_fail_count": 0,
        "failed_tasks": [],
        "rule_statistics": {},
    }

    # Build manifest
    manifest = {
        "config": {
            "sub_type": config.sub_type,
            "count": config.count,
            "seed": config.seed,
            "llm_model": config.llm_model,
        },
        "stats": {
            "requested": config.count,
            "generated": len(tasks),
            "skipped": skipped,
            "feasibility_pass_rate": feasibility_report["feasibility_pass_rate"],
            "feasibility_fail_count": feasibility_report["feasibility_fail_count"],
        },
        "tasks": tasks,
        "errors": errors,
        "feasibility_report": feasibility_report,
    }

    # Save manifest
    manifest_path = config.output_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # Save individual tasks
    tasks_path = config.output_dir / "tasks.jsonl"
    with open(tasks_path, "w", encoding="utf-8") as f:
        for task in tasks:
            f.write(json.dumps(task, ensure_ascii=False) + "\n")

    print(f"✓ Generated {len(tasks)}/{config.count} tasks ({skipped} skipped)")
    print(f"✓ Feasibility pass rate: {feasibility_report['feasibility_pass_rate']:.1%}")
    if feasibility_report.get("rule_statistics"):
        print(f"✓ Rule statistics:")
        for rule_name, stats in feasibility_report["rule_statistics"].items():
            total = stats["pass"] + stats["fail"]
            rate = stats["pass"] / total if total > 0 else 0.0
            print(f"  - {rule_name}: {stats['pass']}/{total} ({rate:.1%})")
    print(f"✓ Output: {config.output_dir}")

    return manifest


def _create_enriched_profile(
    index: int, gaode_client: GaodeClient, llm_client: LLMClient, rng: random.Random,
) -> dict[str, Any]:
    """Generate a full 10-field user profile, enriched via Gaode + LLM.

    Thin wrapper over the shared ``make_enriched_profile`` (delivery.quality.
    profile); kept as a module-level seam so selftests can patch it. Passes this
    module's ``WORKSPACE_ROOT`` so the shared helper finds user_profile_expand.json.

    Raises:
        ProfileEnrichError: If Gaode is unavailable (hard-reject, no fallback).
    """
    return make_enriched_profile(
        index, gaode_client, llm_client, rng, workspace_root=WORKSPACE_ROOT,
    )


def _generate_one_instore_task(
    index: int,
    config: InstoreSynthConfig,
    llm_client: LLMClient,
    gaode_client: GaodeClient,
    rng: random.Random,
) -> dict[str, Any]:
    """Generate one instore task: enrich profile → blueprint → task.

    Shared by the serial and parallel paths so they stay byte-for-byte
    consistent. The parallel path passes a worker-local LLMClient/GaodeClient/
    rng (see ``run_instore_synthesis.generate_one_parallel``); the serial path
    passes the run-level ones.
    """
    profile = _create_enriched_profile(index, gaode_client, llm_client, rng)
    blueprint = design_instore_blueprint_with_phrasing(
        profile=profile,
        sub_type=config.sub_type,
        rng=rng,
        task_idx=index + 1,
        gaode=gaode_client,
        llm=llm_client,
        city=profile.get("常住地"),
    )
    return build_instore_task_with_phrasing(
        blueprint=blueprint,
        llm_client=llm_client,
        rng=rng,
    )


if __name__ == "__main__":
    # Self-test: no real LLM, no network. Verifies (a) count<=0 raises and
    # (b) concurrency==1 never instantiates ThreadPoolExecutor while
    # concurrency>1 does. Profile/blueprint/task are mocked so the shared
    # Gaode+LLM pipeline is not exercised here.
    import sys
    import tempfile
    from unittest.mock import MagicMock, patch

    from ...core import generation_runner as _runner_mod

    _module = sys.modules[__name__]

    _FAKE_PROFILE = {"用户id": "U000001", "常住地": "北京", "家庭坐标": {"longitude": 116.4, "latitude": 39.9}}
    _FAKE_FEAS = {
        "feasibility_pass_rate": 1.0,
        "feasibility_fail_count": 0,
        "failed_tasks": [],
        "rule_statistics": {},
    }

    # --- Test 1: count=0 raises ValueError ---
    cfg0 = InstoreSynthConfig(count=0, seed=42, sub_type="fresh_simple", output_dir=Path("/tmp"))
    try:
        run_instore_synthesis(cfg0)
    except ValueError:
        print("[selftest] OK count<=0 raises ValueError")
    else:
        raise AssertionError("expected ValueError for count=0")

    # --- Test 2: concurrency=1 does NOT create ThreadPoolExecutor ---
    with tempfile.TemporaryDirectory() as tmp:
        cfg1 = InstoreSynthConfig(
            count=2, seed=42, sub_type="fresh_simple",
            output_dir=Path(tmp), concurrency=1,
        )
        with patch.object(_runner_mod, "ThreadPoolExecutor") as tpe_mock, \
             patch.object(_module, "load_novita_key", return_value="FAKE_KEY"), \
             patch.object(_module, "load_gaode_keys", return_value=("FAKE_GEO", "FAKE_SEARCH")), \
             patch.object(_module, "LLMClient", return_value=MagicMock()), \
             patch.object(_module, "GaodeClient", return_value=MagicMock()), \
             patch.object(_module, "_create_enriched_profile", return_value=dict(_FAKE_PROFILE)), \
             patch.object(_module, "design_instore_blueprint_with_phrasing", return_value={"sub_type": "fresh_simple", "profile": _FAKE_PROFILE}), \
             patch.object(_module, "build_instore_task_with_phrasing", side_effect=lambda blueprint, llm_client, rng: {"id": f"task_{rng.randint(1, 9999)}"}), \
             patch.object(_module, "check_instore_feasibility", return_value=_FAKE_FEAS):
            run_instore_synthesis(cfg1)
        assert tpe_mock.call_count == 0, (
            f"concurrency=1 must not create ThreadPoolExecutor; got {tpe_mock.call_count} call(s)"
        )
        print("[selftest] OK concurrency=1 does not instantiate ThreadPoolExecutor")

    # --- Test 3: concurrency>1 DOES create ThreadPoolExecutor ---
    with tempfile.TemporaryDirectory() as tmp:
        cfg2 = InstoreSynthConfig(
            count=3, seed=42, sub_type="fresh_simple",
            output_dir=Path(tmp), concurrency=4,
        )
        real_tpe = ThreadPoolExecutor
        spy = MagicMock(side_effect=real_tpe)
        with patch.object(_runner_mod, "ThreadPoolExecutor", spy), \
             patch.object(_module, "load_novita_key", return_value="FAKE_KEY"), \
             patch.object(_module, "load_gaode_keys", return_value=("FAKE_GEO", "FAKE_SEARCH")), \
             patch.object(_module, "LLMClient", return_value=MagicMock()), \
             patch.object(_module, "GaodeClient", return_value=MagicMock()), \
             patch.object(_module, "_create_enriched_profile", return_value=dict(_FAKE_PROFILE)), \
             patch.object(_module, "design_instore_blueprint_with_phrasing", return_value={"sub_type": "fresh_simple", "profile": _FAKE_PROFILE}), \
             patch.object(_module, "build_instore_task_with_phrasing", side_effect=lambda blueprint, llm_client, rng: {"id": f"task_{rng.randint(1, 9999)}"}), \
             patch.object(_module, "check_instore_feasibility", return_value=_FAKE_FEAS):
            run_instore_synthesis(cfg2)
        assert spy.call_count == 1, f"concurrency>1 must create exactly 1 executor; got {spy.call_count}"
        print("[selftest] OK concurrency>1 instantiates ThreadPoolExecutor exactly once")

    # --- Test 4: parallel path isolates per-task LLMClient + per-worker Gaode
    # cache (budget is per-task, not a shared run-level cap). Guards the bug
    # where all workers shared one LLMClient and starved the call budget. ---
    with tempfile.TemporaryDirectory() as tmp:
        n_tasks = 3
        cfg3 = InstoreSynthConfig(
            count=n_tasks, seed=42, sub_type="fresh_simple",
            output_dir=Path(tmp), concurrency=2,
        )
        llm_ctor = MagicMock(side_effect=lambda *a, **k: MagicMock(calls_made=0, errors=[]))
        gaode_ctor = MagicMock(side_effect=lambda *a, **k: MagicMock())
        with patch.object(_module, "load_novita_key", return_value="FAKE_KEY"), \
             patch.object(_module, "load_gaode_keys", return_value=("FAKE_GEO", "FAKE_SEARCH")), \
             patch.object(_module, "LLMClient", llm_ctor), \
             patch.object(_module, "GaodeClient", gaode_ctor), \
             patch.object(_module, "_create_enriched_profile", return_value=dict(_FAKE_PROFILE)), \
             patch.object(_module, "design_instore_blueprint_with_phrasing", return_value={"sub_type": "fresh_simple", "profile": _FAKE_PROFILE}), \
             patch.object(_module, "build_instore_task_with_phrasing", side_effect=lambda blueprint, llm_client, rng: {"id": f"task_{rng.randint(1, 9999)}"}), \
             patch.object(_module, "check_instore_feasibility", return_value=_FAKE_FEAS):
            run_instore_synthesis(cfg3)
        # 1 run-level LLMClient + 1 per task.
        assert llm_ctor.call_count == 1 + n_tasks, (
            f"expected {1 + n_tasks} LLMClient constructions (1 run-level + "
            f"{n_tasks} per-task); got {llm_ctor.call_count} — workers may be "
            "sharing one client and starving the call budget"
        )
        # 1 run-level GaodeClient + 1 per worker, each with a distinct cache path.
        assert gaode_ctor.call_count == 1 + n_tasks, (
            f"expected {1 + n_tasks} GaodeClient constructions; got {gaode_ctor.call_count}"
        )
        worker_cache_paths = {
            str(kw.get("cache_path")) for _, kw in gaode_ctor.call_args_list
            if "worker_" in str(kw.get("cache_path"))
        }
        assert len(worker_cache_paths) == n_tasks, (
            f"expected {n_tasks} distinct per-worker Gaode cache files; got "
            f"{len(worker_cache_paths)}: {worker_cache_paths}"
        )
        print("[selftest] OK parallel path builds per-task LLMClient + per-worker Gaode cache")

    print("[selftest] all checks passed")
