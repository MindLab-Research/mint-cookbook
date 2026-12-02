#!/usr/bin/env python3
"""Build the fixed periodic-eval proxy manifest for opsd-aime."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


EVAL_DIR = Path(__file__).resolve().parent
SOURCE_FILES = {
    2024: EVAL_DIR / "aime2024.jsonl",
    2025: EVAL_DIR / "aime2025.jsonl",
    2026: EVAL_DIR / "aime2026.jsonl",
}
DEFAULT_OUTPUT_PATH = EVAL_DIR / "train_eval_30.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the fixed periodic-eval proxy manifest by sampling one third "
            "of each AIME year with a deterministic per-year seed."
        )
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help=f"Output JSONL path. Default: {DEFAULT_OUTPUT_PATH}",
    )
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if not isinstance(payload, dict):
                raise RuntimeError(f"Expected object in {path}:{line_number}")
            rows.append(payload)
    return rows


def select_rows(rows: list[dict], *, seed: int) -> list[dict]:
    if not rows:
        raise RuntimeError("Cannot sample from an empty eval split")
    if len(rows) % 3 != 0:
        raise RuntimeError(
            f"Expected eval split size divisible by 3, got {len(rows)}"
        )
    keep_count = len(rows) // 3
    selected_indices = set(random.Random(seed).sample(range(len(rows)), keep_count))
    return [row for index, row in enumerate(rows) if index in selected_indices]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    merged_rows: list[dict] = []
    for year, path in SOURCE_FILES.items():
        selected_rows = select_rows(load_rows(path), seed=year)
        merged_rows.extend(selected_rows)
        selected_ids = [str(row.get("ID", "")) for row in selected_rows]
        print(
            f"{path.name}: seed={year} kept={len(selected_rows)} ids={selected_ids}"
        )
    write_rows(Path(args.output), merged_rows)
    print(f"wrote {len(merged_rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
