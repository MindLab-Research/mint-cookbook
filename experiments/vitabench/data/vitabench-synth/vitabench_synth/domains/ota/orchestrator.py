"""OTA synthesis orchestrator with hard-reject LLM strategy.

Pipeline:
1. Profile generation + enrichment via Gaode/LLM
2. Blueprint design with phrasing_mix sampling
3. Task synthesis via real LLMClient (hard-reject only)
4. Validation + feasibility checks (4 schema-level rules)

Defaults to GLM5.1 on Novita to match the delivery domain. Reads
NOVITA_API_KEY from --env-path or process env. Any LLM failure raises
OTABlueprintSynthesisError; the worker skips that task and accumulates
errors[] in the manifest by exception type for diagnosis.

Concurrency: when ``OTASynthConfig.concurrency > 1`` workers run inside a
``ThreadPoolExecutor`` and share a single :class:`LLMClient`. The shared
client's ``calls_made`` counter and ``trace[]``/``errors[]`` lists are
not lock-protected, so under contention ``calls_made`` may slightly
under-count and trace ordering is best-effort. This is intentional: the
counters are diagnostic only and the LLM call itself does not depend on
them. When ``concurrency == 1`` we keep the original serial loop and do
not create an executor — useful both for low-overhead small batches and
for deterministic debugging.
"""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from ...core.generation_runner import run_generation
from ...core.http_clients import (
    DEFAULT_MODEL as DEFAULT_NOVITA_MODEL,
    DEFAULT_NOVITA_URL,
    GaodeClient,
    LLMClient,
    load_gaode_keys,
    load_novita_key,
)
from .quality.feasibility import ota_feasibility_check
from .synthesis.blueprint import OTABlueprintSynthesisError
from .synthesis.service_db import build_ota_service_db
from .synthesis.task import build_ota_task_with_phrasing, design_ota_blueprint_with_phrasing
from ..delivery.quality.profile import make_enriched_profile


# Repo-relative workspace root used when caller doesn't provide --output-dir.
WORKSPACE_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class OTASynthConfig:
    count: int
    seed: int
    sub_type: str
    output_dir: Path
    llm_api_url: str = DEFAULT_NOVITA_URL
    llm_model: str = DEFAULT_NOVITA_MODEL
    llm_max_calls: int = 100
    llm_timeout_sec: int = 90
    llm_max_retries: int = 3
    llm_retry_backoff_sec: float = 1.5
    concurrency: int = 1
    env_path: Optional[Path] = None
    show_progress: bool = True
    gaode_api_key: Optional[str] = None
    gaode_cache_path: Optional[Path] = None


def run_ota_synthesis(config: OTASynthConfig) -> dict[str, Any]:
    """Run OTA synthesis pipeline. See module docstring for behavior."""
    if config.count <= 0:
        raise ValueError(f"count must be positive, got {config.count}")

    api_key = load_novita_key(config.env_path)
    if not api_key:
        raise RuntimeError(
            "NOVITA_API_KEY missing; OTA synthesis is hard-reject only. "
            f"Set it in env or pass --env-path. (env_path={config.env_path})"
        )

    llm_client = LLMClient(
        api_key=api_key,
        model=config.llm_model,
        max_calls=config.llm_max_calls,
        api_url=config.llm_api_url,
        timeout_sec=config.llm_timeout_sec,
        max_retries=config.llm_max_retries,
        retry_backoff_sec=config.llm_retry_backoff_sec,
    )

    gaode_geocode_key, gaode_search_key = load_gaode_keys(config.env_path)
    gaode_key = config.gaode_api_key or gaode_geocode_key or gaode_search_key
    if not gaode_key:
        raise RuntimeError(
            "Gaode key missing; OTA requires real POI anchoring. "
            "Set GAODE_WEB_SERVICE_API_KEY or split GAODE_GEOCODE_API_KEY/"
            "GAODE_SEARCH_API_KEY in env or pass --gaode-api-key. "
            f"(env_path={config.env_path})"
        )

    gaode_client = GaodeClient(
        key=gaode_key,
        cache_path=config.gaode_cache_path,
        geocode_key=gaode_geocode_key or gaode_key,
        search_key=gaode_search_key or gaode_key,
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)

    # OTA rebuilds the LLM client per task inside _generate_one_ota_task (so the
    # call budget is per-task), so the serial and parallel paths share one
    # callback — only rng seeding differs, which the runner owns.
    def generate_one(index: int, rng: random.Random) -> dict[str, Any]:
        return _generate_one_ota_task(index, config, llm_client, gaode_client, rng)

    gen = run_generation(
        count=config.count,
        seed=config.seed,
        concurrency=config.concurrency,
        generate_one=generate_one,
        known_error=OTABlueprintSynthesisError,
        serial_progress=config.show_progress,
        parallel_progress=config.show_progress,
    )
    tasks, errors, error_counts = gen.tasks, gen.errors, gen.error_counts

    feasibility = ota_feasibility_check(tasks) if tasks else {
        "feasibility_pass_rate": 0.0,
        "feasibility_fail_count": 0,
        "feasibility_report": [],
    }

    manifest = {
        "config": {
            "sub_type": config.sub_type,
            "count": config.count,
            "seed": config.seed,
            "llm_model": config.llm_model,
            "llm_api_url": config.llm_api_url,
            "concurrency": config.concurrency,
        },
        "stats": {
            "requested": config.count,
            "generated": len(tasks),
            "skipped": len(errors),
            "feasibility_pass_rate": feasibility["feasibility_pass_rate"],
            "feasibility_fail_count": feasibility["feasibility_fail_count"],
            "llm_calls_made": getattr(llm_client, "calls_made", None),
            "error_counts_by_type": error_counts,
        },
        "tasks": tasks,
        "errors": errors,
        "feasibility_report": feasibility["feasibility_report"],
    }

    (config.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (config.output_dir / "tasks.json").write_text(
        json.dumps(tasks, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"✓ Generated {len(tasks)}/{config.count} tasks ({len(errors)} skipped)")
    if error_counts:
        print(f"  error breakdown: {error_counts}")
    print(f"✓ Feasibility pass rate: {feasibility['feasibility_pass_rate']:.1%}")
    print(f"✓ Output: {config.output_dir}")

    return manifest


def _generate_one_ota_task(
    index: int, config: OTASynthConfig, llm_client: LLMClient,
    gaode_client: GaodeClient, rng: random.Random,
) -> dict[str, Any]:
    # Per-task LLMClient so the call budget is per-task, not shared across the
    # whole batch (aligned with delivery's _generate_one_delivery_task). A
    # shared client starves large batches: ~3 calls/task means a flat 100-call
    # run-level cap hard-rejects every task past ~33. Rebuilding here also keeps
    # the mutable calls_made counter thread-local under ThreadPoolExecutor.
    task_llm = LLMClient(
        api_key=llm_client.api_key,
        model=llm_client.model,
        max_calls=config.llm_max_calls,
        api_url=llm_client.api_url,
        timeout_sec=config.llm_timeout_sec,
        max_retries=config.llm_max_retries,
        retry_backoff_sec=config.llm_retry_backoff_sec,
    )
    try:
        profile = _create_enriched_profile(index, gaode_client, task_llm, rng)
        blueprint = design_ota_blueprint_with_phrasing(
            profile=profile, sub_type=config.sub_type, rng=rng,
        )
        environment = build_ota_service_db(
            blueprint=blueprint, rng=rng, gaode=gaode_client,
        )
        return build_ota_task_with_phrasing(
            blueprint=blueprint, environment=environment,
            llm_client=task_llm, rng=rng,
        )
    finally:
        # Fold this task's call count / errors back into the run-level client so
        # the manifest's llm_calls_made reflects the whole batch. Like calls_made
        # itself (see module docstring), this aggregation is best-effort under
        # ThreadPoolExecutor and may be slightly approximate.
        llm_client.calls_made += task_llm.calls_made
        llm_client.errors.extend(task_llm.errors)


def _create_enriched_profile(
    index: int, gaode_client: GaodeClient, llm_client: LLMClient, rng: random.Random,
) -> dict[str, Any]:
    """Generate a full 10-field user profile, enriched via Gaode + LLM.

    Thin wrapper over the shared ``make_enriched_profile`` (delivery.quality.
    profile); kept as a module-level seam so selftests can patch it. Passes this
    module's ``WORKSPACE_ROOT`` so the shared helper finds user_profile_expand.json.
    """
    return make_enriched_profile(
        index, gaode_client, llm_client, rng, workspace_root=WORKSPACE_ROOT,
    )


if __name__ == "__main__":
    # Self-test: no real LLM, no network. Verifies (a) count<=0 raises and
    # (b) concurrency==1 never instantiates ThreadPoolExecutor.
    import sys
    import tempfile
    from unittest.mock import MagicMock, patch

    from ...core import generation_runner as _runner_mod

    _module = sys.modules[__name__]

    # --- Test 1: count=0 raises ValueError ---
    cfg0 = OTASynthConfig(count=0, seed=42, sub_type="ride", output_dir=Path("/tmp"))
    try:
        run_ota_synthesis(cfg0)
    except ValueError:
        print("[selftest] OK count<=0 raises ValueError")
    else:
        raise AssertionError("expected ValueError for count=0")

    # --- Test 2: concurrency=1 does NOT create ThreadPoolExecutor ---
    with tempfile.TemporaryDirectory() as tmp:
        cfg1 = OTASynthConfig(
            count=2, seed=42, sub_type="ride",
            output_dir=Path(tmp), concurrency=1, show_progress=False,
        )
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.calls_made = 0
        fake_llm.errors = []
        fake_llm.api_key, fake_llm.model, fake_llm.api_url = "K", "M", "U"
        with patch.object(_runner_mod, "ThreadPoolExecutor") as tpe_mock, \
             patch.object(_module, "load_novita_key", return_value="FAKE_KEY"), \
             patch.object(_module, "LLMClient", return_value=fake_llm), \
             patch.dict("os.environ", {"GAODE_API_KEY": "FAKE_GAODE"}), \
             patch.object(_module, "GaodeClient", return_value=MagicMock()), \
             patch.object(_module, "_create_enriched_profile", return_value={"用户id": "U000001", "常住地": "北京"}), \
             patch.object(_module, "build_ota_service_db", return_value={"user_id": "U000001"}), \
             patch.object(_module, "design_ota_blueprint_with_phrasing", return_value={"phrasing": {}, "sub_type": "ride"}), \
             patch.object(_module, "build_ota_task_with_phrasing", side_effect=lambda blueprint, environment, llm_client, rng: {"task_id": f"task_{rng.randint(1, 9999)}"}), \
             patch.object(_module, "ota_feasibility_check", return_value={"feasibility_pass_rate": 1.0, "feasibility_fail_count": 0, "feasibility_report": []}):
            run_ota_synthesis(cfg1)
        assert tpe_mock.call_count == 0, (
            f"concurrency=1 must not create ThreadPoolExecutor; got {tpe_mock.call_count} call(s)"
        )
        print("[selftest] OK concurrency=1 does not instantiate ThreadPoolExecutor")

    # --- Test 3: concurrency>1 DOES create ThreadPoolExecutor ---
    with tempfile.TemporaryDirectory() as tmp:
        cfg2 = OTASynthConfig(
            count=3, seed=42, sub_type="ride",
            output_dir=Path(tmp), concurrency=4, show_progress=False,
        )
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.calls_made = 0
        fake_llm.errors = []
        fake_llm.api_key, fake_llm.model, fake_llm.api_url = "K", "M", "U"
        # Need a real executor for the parallel path to actually finish; just
        # spy on the constructor without replacing behavior.
        real_tpe = ThreadPoolExecutor
        spy = MagicMock(side_effect=real_tpe)
        with patch.object(_runner_mod, "ThreadPoolExecutor", spy), \
             patch.object(_module, "load_novita_key", return_value="FAKE_KEY"), \
             patch.object(_module, "LLMClient", return_value=fake_llm), \
             patch.dict("os.environ", {"GAODE_API_KEY": "FAKE_GAODE"}), \
             patch.object(_module, "GaodeClient", return_value=MagicMock()), \
             patch.object(_module, "_create_enriched_profile", return_value={"用户id": "U000001", "常住地": "北京"}), \
             patch.object(_module, "build_ota_service_db", return_value={"user_id": "U000001"}), \
             patch.object(_module, "design_ota_blueprint_with_phrasing", return_value={"phrasing": {}, "sub_type": "ride"}), \
             patch.object(_module, "build_ota_task_with_phrasing", side_effect=lambda blueprint, environment, llm_client, rng: {"task_id": f"task_{rng.randint(1, 9999)}"}), \
             patch.object(_module, "ota_feasibility_check", return_value={"feasibility_pass_rate": 1.0, "feasibility_fail_count": 0, "feasibility_report": []}):
            run_ota_synthesis(cfg2)
        assert spy.call_count == 1, f"concurrency>1 must create exactly 1 executor; got {spy.call_count}"
        print("[selftest] OK concurrency>1 instantiates ThreadPoolExecutor exactly once")

    print("[selftest] all checks passed")
