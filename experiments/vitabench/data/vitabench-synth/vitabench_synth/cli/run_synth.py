#!/usr/bin/env python3
"""Unified VitaBench synthetic task generator entrypoint."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from vitabench_synth.domains.delivery.orchestrator import (
    DeliverySynthConfig,
    WORKSPACE_ROOT,
    run_delivery_synthesis,
)

try:
    from vitabench_synth.domains.ota.orchestrator import (
        OTASynthConfig,
        run_ota_synthesis,
    )
    OTA_AVAILABLE = True
except ImportError:
    OTA_AVAILABLE = False

try:
    from vitabench_synth.domains.instore.orchestrator import (
        InstoreSynthConfig,
        run_instore_synthesis,
    )
    INSTORE_AVAILABLE = True
except ImportError:
    INSTORE_AVAILABLE = False


def _load_phrasing_mix(path: str | None) -> dict | None:
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and isinstance(raw.get("phrasing_mix"), dict):
        return raw["phrasing_mix"]
    return raw if isinstance(raw, dict) else None


def build_parser(*, include_domain: bool) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate VitaBench synthetic tasks.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    if include_domain:
        domain_choices = ["delivery"]
        if OTA_AVAILABLE:
            domain_choices.append("ota")
        if INSTORE_AVAILABLE:
            domain_choices.append("instore")
        parser.add_argument("--domain", choices=domain_choices, default="delivery")
    parser.add_argument("--count", type=int, default=2, help="Number of delivery tasks to generate.")
    parser.add_argument("--seed", type=int, default=20260525)
    parser.add_argument("--llm-max-calls", type=int, default=100)
    parser.add_argument("--llm-timeout-sec", type=int, default=90)
    parser.add_argument("--llm-max-retries", type=int, default=3)
    parser.add_argument("--llm-retry-backoff-sec", type=float, default=1.5)
    parser.add_argument("--profile-review-max-attempts", type=int, default=3)
    parser.add_argument("--stores-per-task", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=1, help="Parallel workers for delivery generation.")
    parser.add_argument(
        "--blueprint-shape",
        choices=["single_create", "multi_create", "cancel_then_create", "third_party_create", "modify_then_create"],
        default=None,
        help="Force a specific delivery task shape.",
    )
    parser.add_argument(
        "--task-category",
        choices=["single", "multi", "cancel", "modify"],
        default=None,
        help="Generate tasks for a specific operation skeleton (recipe_v5: single/multi/cancel/modify).",
    )
    parser.add_argument(
        "--sub-type",
        default=None,
        help="Force a specific sub-type within a skeleton (e.g. single_standard, same_address_multi_store, simple_cancel).",
    )
    parser.add_argument("--output-dir", default=None, help="Output directory (default: synth_tasks/<timestamp>).")
    parser.add_argument("--env-path", default=None, help="Path to .env file with API keys.")
    parser.add_argument("--vita-data-dir", default=None, help="Path to vitabench data/vita/ for schema mining.")
    parser.add_argument("--gaode-api-key", default=None, help="Gaode API key (OTA/Instore); falls back to env GAODE_API_KEY.")
    parser.add_argument("--gaode-cache-path", default=None, help="Gaode cache path (default: data/.gaode_cache.json).")
    parser.add_argument("--no-progress-bar", action="store_true")
    parser.add_argument(
        "--phrasing-mix",
        default=None,
        help=(
            "Path to JSON file with v7 phrasing-mode weights "
            "(time_phrasing dict + per-flag *_pct floats). "
            "Forwarded into DeliverySynthConfig.phrasing_mix."
        ),
    )
    return parser


def _delivery_output_dir(args: argparse.Namespace) -> str:
    if args.output_dir is not None:
        return args.output_dir
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    shape_tag = f"_{args.blueprint_shape}" if args.blueprint_shape else ""
    return str(WORKSPACE_ROOT / "synth_tasks" / f"delivery_{args.count}{shape_tag}_{ts}")


def run_delivery_from_args(args: argparse.Namespace) -> int:
    output_dir = _delivery_output_dir(args)
    phrasing_mix = _load_phrasing_mix(args.phrasing_mix)

    config = DeliverySynthConfig(
        count=args.count,
        seed=args.seed,
        llm_max_calls=args.llm_max_calls,
        llm_timeout_sec=args.llm_timeout_sec,
        llm_max_retries=args.llm_max_retries,
        llm_retry_backoff_sec=args.llm_retry_backoff_sec,
        profile_review_max_attempts=args.profile_review_max_attempts,
        stores_per_task=args.stores_per_task,
        concurrency=args.concurrency,
        blueprint_shape=args.blueprint_shape,
        task_category=args.task_category,
        sub_type=args.sub_type,
        output_dir=Path(output_dir),
        env_path=Path(args.env_path) if args.env_path else None,
        vita_data_dir=Path(args.vita_data_dir) if args.vita_data_dir else None,
        show_progress=not args.no_progress_bar,
        phrasing_mix=phrasing_mix,
    )

    print(
        f"[delivery synth] config: count={config.count} seed={config.seed} "
        f"shape={config.blueprint_shape} concurrency={config.concurrency}"
    )
    print(f"[delivery synth] output: {config.output_dir}")

    result = run_delivery_synthesis(config)
    manifest = result["manifest"]
    print(json.dumps(manifest, ensure_ascii=False, indent=2))

    feasibility_fails = int(manifest.get("feasibility_fail_count") or 0)
    if feasibility_fails > 0:
        total = int(manifest.get("total_tasks") or config.count)
        print(f"[delivery synth] WARNING: {feasibility_fails}/{total} tasks failed feasibility gate")

    ok = manifest.get("validation_ok", False) and not result.get("errors")
    return 0 if ok else 1


def run_delivery_main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser(include_domain=False)
    args = parser.parse_args(argv)
    return run_delivery_from_args(args)


def run_ota_from_args(args: argparse.Namespace) -> int:
    """Run OTA synthesis from CLI arguments."""
    if not OTA_AVAILABLE:
        print("ERROR: OTA domain not available. Install required dependencies.")
        return 1

    # Output directory
    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        subtype_tag = f"_{args.sub_type}" if args.sub_type else ""
        output_dir = WORKSPACE_ROOT / "synth_tasks" / f"ota_{args.count}{subtype_tag}_{ts}"

    # Validate sub_type is provided for OTA
    if not args.sub_type:
        print("ERROR: --sub-type is required for OTA domain")
        print("Available sub_types: fresh_standard, fresh_multi_branch, fresh_heavy_evidence, " +
              "history_distractor, history_referenced, cancel_simple, cancel_complex_trip, " +
              "no_pay_partial, no_pay_all, modify_transport_repay")
        return 1

    # Gaode API key resolution
    import os
    gaode_key = args.gaode_api_key or os.getenv("GAODE_API_KEY")

    # Gaode cache path resolution
    gaode_cache = None
    if args.gaode_cache_path:
        gaode_cache = Path(args.gaode_cache_path)
    elif args.env_path:
        gaode_cache = Path(args.env_path).parent / "data" / ".gaode_cache.json"

    config = OTASynthConfig(
        count=args.count,
        seed=args.seed,
        sub_type=args.sub_type,
        output_dir=output_dir,
        concurrency=args.concurrency,
        env_path=Path(args.env_path) if args.env_path else None,
        llm_max_calls=args.llm_max_calls,
        llm_timeout_sec=args.llm_timeout_sec,
        llm_max_retries=args.llm_max_retries,
        llm_retry_backoff_sec=args.llm_retry_backoff_sec,
        show_progress=not args.no_progress_bar,
        gaode_api_key=gaode_key,
        gaode_cache_path=gaode_cache,
    )

    print(
        f"[ota synth] config: count={config.count} seed={config.seed} "
        f"sub_type={config.sub_type} concurrency={config.concurrency}"
    )
    print(f"[ota synth] output: {config.output_dir}")

    manifest = run_ota_synthesis(config)
    print(json.dumps(manifest["stats"], ensure_ascii=False, indent=2))

    feasibility_fails = manifest["stats"].get("feasibility_fail_count", 0)
    if feasibility_fails > 0:
        total = manifest["stats"]["generated"]
        print(f"[ota synth] WARNING: {feasibility_fails}/{total} tasks failed feasibility gate")

    return 0 if manifest["stats"]["generated"] > 0 else 1


def run_instore_from_args(args: argparse.Namespace) -> int:
    """Run Instore synthesis from CLI arguments."""
    if not INSTORE_AVAILABLE:
        print("ERROR: Instore domain not available. Install required dependencies.")
        return 1

    # Output directory
    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        subtype_tag = f"_{args.sub_type}" if args.sub_type else ""
        output_dir = WORKSPACE_ROOT / "synth_tasks" / f"instore_{args.count}{subtype_tag}_{ts}"

    # Validate sub_type is provided for Instore
    if not args.sub_type:
        print("ERROR: --sub-type is required for Instore domain")
        print("Available sub_types: fresh_simple, fresh_standard, fresh_complex, " +
              "history_reference, history_distractor, cancel_simple, cancel_multi, " +
              "no_pay_partial, no_pay_all")
        return 1

    config = InstoreSynthConfig(
        count=args.count,
        seed=args.seed,
        sub_type=args.sub_type,
        output_dir=output_dir,
        concurrency=args.concurrency,
        env_path=Path(args.env_path) if args.env_path else None,
        llm_max_calls=args.llm_max_calls,
        llm_timeout_sec=args.llm_timeout_sec,
        llm_max_retries=args.llm_max_retries,
        llm_retry_backoff_sec=args.llm_retry_backoff_sec,
    )

    print(
        f"[instore synth] config: count={config.count} seed={config.seed} "
        f"sub_type={config.sub_type} concurrency={config.concurrency}"
    )
    print(f"[instore synth] output: {config.output_dir}")

    manifest = run_instore_synthesis(config)
    print(json.dumps(manifest["stats"], ensure_ascii=False, indent=2))

    feasibility_fails = manifest["stats"].get("feasibility_fail_count", 0)
    if feasibility_fails > 0:
        total = manifest["stats"]["generated"]
        print(f"[instore synth] WARNING: {feasibility_fails}/{total} tasks failed feasibility gate")

    return 0 if manifest["stats"]["generated"] > 0 else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser(include_domain=True)
    args = parser.parse_args(argv)

    if args.domain == "delivery":
        return run_delivery_from_args(args)
    elif args.domain == "ota":
        return run_ota_from_args(args)
    elif args.domain == "instore":
        return run_instore_from_args(args)
    else:
        parser.error(f"unsupported domain: {args.domain}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
