#!/usr/bin/env python3
"""Build a benchmark-aligned LawBench SFT train artifact from the canonical local train manifest."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_TRAIN = "data/train/full.jsonl"
DEFAULT_OUTPUT_TRAIN = "data/train/v1_base_reweighted.jsonl"
DEFAULT_OUTPUT_META = "data/train/v1_base_reweighted.meta.json"
DEFAULT_RECIPE_NAME = "v1_base_reweighted"
DEFAULT_BUDGET_FLAGS = (
    "statute-interpretation=30000",
    "case-application=30000",
)
DEFAULT_LENGTH_SHARE_FLAGS = (
    "short=0.55",
    "medium=0.35",
    "long=0.10",
)
LENGTH_BUCKET_SPECS = (
    ("short", 0, 128),
    ("medium", 129, 384),
    ("long", 385, None),
)
REQUIRED_KEYS = ("example_id", "task_name", "cognitive_level", "prompt", "assistant_text")


class DataError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-train",
        default=DEFAULT_INPUT_TRAIN,
        help="Canonical local train manifest to read.",
    )
    parser.add_argument(
        "--output-train",
        default=DEFAULT_OUTPUT_TRAIN,
        help="Output path for the benchmark-aligned reweighted train artifact.",
    )
    parser.add_argument(
        "--output-meta",
        default=DEFAULT_OUTPUT_META,
        help="Output path for the reweighting summary.",
    )
    parser.add_argument(
        "--recipe-name",
        default=DEFAULT_RECIPE_NAME,
        help=(
            "Metadata key used to annotate selected rows and summaries. "
            f"Default: {DEFAULT_RECIPE_NAME}."
        ),
    )
    parser.add_argument(
        "--budget",
        action="append",
        default=[],
        help=(
            "Dominant-task budget in task_name=count form. Repeat per task. "
            "Defaults to statute-interpretation=30000 and case-application=30000."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used for deterministic downsampling and output shuffling.",
    )
    parser.add_argument(
        "--length-share",
        action="append",
        default=[],
        help=(
            "Answer-length share in bucket=ratio form for budgeted tasks. Repeat for "
            "short, medium, and long. Defaults to short=0.55, medium=0.35, long=0.10."
        ),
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


def parse_budget_entry(value: str) -> tuple[str, int]:
    task_name, sep, raw_budget = value.partition("=")
    task_name = task_name.strip()
    raw_budget = raw_budget.strip()
    if sep != "=" or not task_name or not raw_budget:
        raise DataError(f"Invalid --budget entry `{value}`; expected task_name=count.")
    try:
        budget = int(raw_budget)
    except ValueError as exc:
        raise DataError(f"Invalid budget count in `{value}`; expected an integer.") from exc
    if budget <= 0:
        raise DataError(f"Invalid budget count in `{value}`; expected a positive integer.")
    return task_name, budget


def budget_map_from_args(raw_entries: list[str]) -> dict[str, int]:
    entries = raw_entries or list(DEFAULT_BUDGET_FLAGS)
    budgets: dict[str, int] = {}
    for item in entries:
        task_name, budget = parse_budget_entry(item)
        if task_name in budgets:
            raise DataError(f"Duplicate --budget entry for task `{task_name}`.")
        budgets[task_name] = budget
    return budgets


def parse_length_share_entry(value: str) -> tuple[str, float]:
    bucket_name, sep, raw_share = value.partition("=")
    bucket_name = bucket_name.strip()
    raw_share = raw_share.strip()
    valid_names = {name for name, _minimum, _maximum in LENGTH_BUCKET_SPECS}
    if sep != "=" or bucket_name not in valid_names or not raw_share:
        raise DataError(
            f"Invalid --length-share entry `{value}`; expected one of "
            f"{', '.join(sorted(valid_names))}=ratio."
        )
    try:
        share = float(raw_share)
    except ValueError as exc:
        raise DataError(f"Invalid share value in `{value}`; expected a float.") from exc
    if share < 0.0:
        raise DataError(f"Invalid share value in `{value}`; expected a non-negative float.")
    return bucket_name, share


def length_share_map_from_args(raw_entries: list[str]) -> dict[str, float]:
    entries = raw_entries or list(DEFAULT_LENGTH_SHARE_FLAGS)
    shares: dict[str, float] = {}
    for item in entries:
        bucket_name, share = parse_length_share_entry(item)
        if bucket_name in shares:
            raise DataError(f"Duplicate --length-share entry for bucket `{bucket_name}`.")
        shares[bucket_name] = share
    expected_names = [name for name, _minimum, _maximum in LENGTH_BUCKET_SPECS]
    missing = [name for name in expected_names if name not in shares]
    extra = [name for name in shares if name not in expected_names]
    if missing or extra:
        raise DataError(
            "Length-share config must define exactly short, medium, and long; "
            f"missing={missing} extra={extra}."
        )
    total_share = sum(shares.values())
    if not math.isclose(total_share, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise DataError(f"Length shares must sum to 1.0; got {total_share}.")
    return shares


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
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_row(row: dict[str, Any], *, line_number: int) -> None:
    missing = [key for key in REQUIRED_KEYS if not str(row.get(key, "")).strip()]
    if missing:
        joined = ", ".join(missing)
        raise DataError(f"Missing required keys in input row {line_number}: {joined}.")
    metadata = row.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise DataError(f"Row {line_number} has non-object metadata.")


def length_bucket_for(text: str) -> str:
    size = len(text)
    for name, minimum, maximum in LENGTH_BUCKET_SPECS:
        if size < minimum:
            continue
        if maximum is None or size <= maximum:
            return name
    raise DataError(f"Unexpected answer length {size}.")


def compute_bucket_quotas(total: int, *, length_shares: dict[str, float]) -> dict[str, int]:
    raw = [(name, total * length_shares[name]) for name, _minimum, _maximum in LENGTH_BUCKET_SPECS]
    quotas = {name: math.floor(value) for name, value in raw}
    remainder = total - sum(quotas.values())
    ordered_names = [name for name, _minimum, _maximum in LENGTH_BUCKET_SPECS]
    ranked = sorted(
        raw,
        key=lambda item: ((item[1] - quotas[item[0]]), -ordered_names.index(item[0])),
        reverse=True,
    )
    for index in range(remainder):
        quotas[ranked[index][0]] += 1
    if sum(quotas.values()) != total:
        raise DataError(f"Bucket quotas do not sum to {total}.")
    return quotas


def annotate_row(
    row: dict[str, Any],
    *,
    recipe_name: str,
    selection_policy: str,
    length_bucket: str,
) -> dict[str, Any]:
    output = dict(row)
    metadata = dict(row.get("metadata") or {})
    metadata[recipe_name] = {
        "selection_policy": selection_policy,
        "length_bucket": length_bucket,
    }
    output["metadata"] = metadata
    return output


def select_budgeted_rows(
    task_name: str,
    rows: list[dict[str, Any]],
    *,
    budget: int,
    recipe_name: str,
    length_shares: dict[str, float],
    seed: int,
) -> list[dict[str, Any]]:
    if len(rows) < budget:
        raise DataError(f"Task `{task_name}` has only {len(rows)} rows, below the requested budget {budget}.")
    quotas = compute_bucket_quotas(budget, length_shares=length_shares)
    bucket_rows: dict[str, list[dict[str, Any]]] = {name: [] for name, _minimum, _maximum in LENGTH_BUCKET_SPECS}
    for row in rows:
        bucket_rows[length_bucket_for(row["assistant_text"])].append(row)
    for bucket_name, bucket_budget in quotas.items():
        available = len(bucket_rows[bucket_name])
        if available < bucket_budget:
            raise DataError(
                f"Task `{task_name}` has only {available} `{bucket_name}` rows, below the requested bucket budget {bucket_budget}."
            )
    task_rng = random.Random(f"lawbench-reweighted-v1:{seed}:{task_name}")
    selected: list[dict[str, Any]] = []
    for bucket_name, _minimum, _maximum in LENGTH_BUCKET_SPECS:
        candidates = list(bucket_rows[bucket_name])
        task_rng.shuffle(candidates)
        selected.extend(
            annotate_row(
                row,
                recipe_name=recipe_name,
                selection_policy="task-budget",
                length_bucket=bucket_name,
            )
            for row in candidates[: quotas[bucket_name]]
        )
    task_rng.shuffle(selected)
    return selected


def build_reweighted_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    input_train = resolve_experiment_path(args.input_train)
    rows = read_jsonl(input_train)
    for line_number, row in enumerate(rows, start=1):
        validate_row(row, line_number=line_number)
    budgets = budget_map_from_args(args.budget)
    length_shares = length_share_map_from_args(args.length_share)

    rows_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_task[str(row["task_name"])].append(row)

    missing_tasks = [task_name for task_name in budgets if task_name not in rows_by_task]
    if missing_tasks:
        joined = ", ".join(sorted(missing_tasks))
        raise DataError(f"Budget references missing task(s): {joined}.")

    selected_rows: list[dict[str, Any]] = []
    selected_task_counts: Counter[str] = Counter()
    selected_bucket_counts: Counter[str] = Counter()
    selected_bucket_counts_by_task: dict[str, Counter[str]] = defaultdict(Counter)

    for task_name, task_rows in rows_by_task.items():
        if task_name in budgets:
            task_selected = select_budgeted_rows(
                task_name,
                task_rows,
                budget=budgets[task_name],
                recipe_name=args.recipe_name,
                length_shares=length_shares,
                seed=args.seed,
            )
        else:
            task_selected = [
                annotate_row(
                    row,
                    recipe_name=args.recipe_name,
                    selection_policy="keep-all",
                    length_bucket=length_bucket_for(row["assistant_text"]),
                )
                for row in task_rows
            ]
        selected_rows.extend(task_selected)
        selected_task_counts[task_name] += len(task_selected)
        for row in task_selected:
            bucket_name = row["metadata"][args.recipe_name]["length_bucket"]
            selected_bucket_counts[bucket_name] += 1
            selected_bucket_counts_by_task[task_name][bucket_name] += 1

    output_rng = random.Random(f"lawbench-reweighted-v1:output:{args.seed}")
    output_rng.shuffle(selected_rows)

    source_task_counts = {task_name: len(task_rows) for task_name, task_rows in rows_by_task.items()}
    meta = {
        "recipe_name": args.recipe_name,
        "input_train": portable_path(args.input_train),
        "output_train": portable_path(args.output_train),
        "output_meta": portable_path(args.output_meta),
        "seed": args.seed,
        "source_row_count": len(rows),
        "selected_row_count": len(selected_rows),
        "task_budgets": dict(sorted(budgets.items())),
        "dominant_task_budgets": dict(sorted(budgets.items())),
        "length_bucket_shares": {name: length_shares[name] for name, _minimum, _maximum in LENGTH_BUCKET_SPECS},
        "source_task_counts": dict(sorted(source_task_counts.items())),
        "selected_task_counts": dict(sorted(selected_task_counts.items())),
        "selected_length_bucket_counts": dict(sorted(selected_bucket_counts.items())),
        "selected_length_bucket_counts_by_task": {
            task_name: dict(sorted(counter.items()))
            for task_name, counter in sorted(selected_bucket_counts_by_task.items())
        },
        "notes": [
            f"{args.recipe_name} keeps every unbudgeted task row and down-samples budgeted tasks through explicit per-task budgets.",
            (
                "Budgeted tasks are sampled against explicit answer-length quotas from "
                "--length-share (default short=55%, medium=35%, long=10%)."
            ),
            "This artifact is an optional benchmark-aligned SFT train set for LawBench experiments; it does not replace the canonical full train manifest.",
        ],
    }
    return selected_rows, meta


def main() -> int:
    args = parse_args()
    selected_rows, meta = build_reweighted_rows(args)
    if not selected_rows:
        raise SystemExit("No rows survived reweighting.")
    output_train = resolve_experiment_path(args.output_train)
    output_meta = resolve_experiment_path(args.output_meta)
    write_jsonl(output_train, selected_rows)
    write_json(output_meta, meta)
    print(f"Wrote {len(selected_rows)} rows to {output_train}")
    print(f"Wrote summary to {output_meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
