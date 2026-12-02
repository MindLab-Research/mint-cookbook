#!/usr/bin/env python3
"""Build a composite LawBench train manifest by overlaying manifests on example_id."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_TRAIN = "data/train/v2_document_corrections.jsonl"
DEFAULT_OUTPUT_META = "data/train/v2_document_corrections.meta.json"
DEFAULT_RECIPE_NAME = "v2_document_corrections"
REQUIRED_KEYS = ("example_id", "task_name", "cognitive_level", "prompt", "assistant_text")


class DataError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-train",
        action="append",
        default=[],
        help="Input train manifest to overlay. Repeat in merge order; later manifests override earlier rows by example_id.",
    )
    parser.add_argument(
        "--output-train",
        default=DEFAULT_OUTPUT_TRAIN,
        help="Output path for the composite train manifest.",
    )
    parser.add_argument(
        "--output-meta",
        default=DEFAULT_OUTPUT_META,
        help="Output path for the composite manifest summary.",
    )
    parser.add_argument(
        "--recipe-name",
        default=DEFAULT_RECIPE_NAME,
        help=f"Metadata key used to annotate composite rows. Default: {DEFAULT_RECIPE_NAME}.",
    )
    parser.add_argument(
        "--replace-only",
        action="store_true",
        help=(
            "Treat the first manifest as the base set and only allow later manifests to "
            "replace rows whose example_id already exists in that base set."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used for deterministic output shuffling.",
    )
    return parser.parse_args()


def resolve_experiment_path(path_like: str | Path) -> Path:
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return path
    cwd_path = Path.cwd() / path
    if cwd_path.exists() or cwd_path.parent.exists():
        return cwd_path
    return EXPERIMENT_DIR / path


def portable_path(path_like: str | Path) -> str:
    path = resolve_experiment_path(path_like)
    try:
        return path.resolve().relative_to(EXPERIMENT_DIR).as_posix()
    except ValueError:
        return str(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict):
                raise DataError(f"Expected object row in {path}:{line_number}.")
            rows.append(item)
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_row(row: dict[str, Any], *, path: Path, line_number: int) -> None:
    missing = [key for key in REQUIRED_KEYS if not str(row.get(key, "")).strip()]
    if missing:
        joined = ", ".join(missing)
        raise DataError(f"Missing required keys in {path}:{line_number}: {joined}.")


def annotate_row(
    row: dict[str, Any],
    *,
    recipe_name: str,
    source_manifest: str,
    composite_policy: str,
    replaced_existing_row: bool,
) -> dict[str, Any]:
    output = dict(row)
    metadata = dict(row.get("metadata") or {})
    metadata[recipe_name] = {
        "composite_policy": composite_policy,
        "source_manifest": source_manifest,
        "replaced_existing_row": replaced_existing_row,
    }
    output["metadata"] = metadata
    return output


def build_composite_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not args.input_train:
        raise DataError("At least one --input-train manifest is required.")

    merged_rows: dict[str, dict[str, Any]] = {}
    row_source_manifests: dict[str, str] = {}
    replaced_existing_flags: dict[str, bool] = {}
    input_row_counts: dict[str, int] = {}
    replaced_example_count = 0
    ignored_new_example_count = 0

    for manifest_index, manifest in enumerate(args.input_train):
        input_path = resolve_experiment_path(manifest)
        source_manifest = portable_path(input_path)
        rows = read_jsonl(input_path)
        input_row_counts[source_manifest] = len(rows)
        for line_number, row in enumerate(rows, start=1):
            validate_row(row, path=input_path, line_number=line_number)
            example_id = str(row["example_id"]).strip()
            if example_id in merged_rows:
                replaced_example_count += 1
                merged_rows[example_id] = row
                row_source_manifests[example_id] = source_manifest
                replaced_existing_flags[example_id] = True
                continue
            if args.replace_only and manifest_index > 0:
                ignored_new_example_count += 1
                continue
            merged_rows[example_id] = row
            row_source_manifests[example_id] = source_manifest
            replaced_existing_flags[example_id] = False

    composite_policy = "replace-only" if args.replace_only else "append-or-replace"
    output_rows = [
        annotate_row(
            row,
            recipe_name=args.recipe_name,
            source_manifest=row_source_manifests[example_id],
            composite_policy=composite_policy,
            replaced_existing_row=replaced_existing_flags[example_id],
        )
        for example_id, row in merged_rows.items()
    ]
    rng = random.Random(f"lawbench-composite:{args.seed}")
    rng.shuffle(output_rows)

    task_counts: Counter[str] = Counter(str(row["task_name"]) for row in output_rows)
    level_counts: Counter[str] = Counter(str(row["cognitive_level"]) for row in output_rows)
    meta = {
        "input_trains": [portable_path(path) for path in args.input_train],
        "input_row_counts": input_row_counts,
        "output_train": portable_path(args.output_train),
        "output_meta": portable_path(args.output_meta),
        "recipe_name": args.recipe_name,
        "composite_policy": composite_policy,
        "seed": int(args.seed),
        "selected_row_count": len(output_rows),
        "selected_task_counts": dict(sorted(task_counts.items())),
        "selected_cognitive_level_counts": dict(sorted(level_counts.items())),
        "replaced_example_count": replaced_example_count,
        "ignored_new_example_count": ignored_new_example_count,
        "notes": [
            "Rows are merged by example_id in input order.",
            "Later manifests override earlier rows when they reuse the same example_id.",
            (
                "When --replace-only is set, later manifests may replace existing example_ids "
                "but may not introduce new ones."
            ),
        ],
    }
    return output_rows, meta


def main() -> int:
    args = parse_args()
    output_rows, meta = build_composite_rows(args)
    output_train = resolve_experiment_path(args.output_train)
    output_meta = resolve_experiment_path(args.output_meta)
    write_jsonl(output_train, output_rows)
    write_json(output_meta, meta)
    print(
        "composite_manifest "
        f"rows={meta['selected_row_count']} "
        f"replaced={meta['replaced_example_count']} "
        f"ignored_new={meta['ignored_new_example_count']} "
        f"output={portable_path(output_train)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
