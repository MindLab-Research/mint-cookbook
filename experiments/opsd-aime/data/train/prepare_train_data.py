#!/usr/bin/env python3
"""Normalize local OPSD training data into the experiment's `data/train.jsonl` contract."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
ANSWER_LINE_RE = re.compile(r"(?im)^\s*Answer\s*:\s*([^\n<]+)")
STOP_TOKEN_RE = re.compile(r"<\|[^>]+\|>")

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "train.jsonl"
DEFAULT_LOCAL_DATASET_REPO = "datasets--siyanzhao--Openthoughts_math_30k_opsd"
DEFAULT_LOCAL_SOURCE = "siyanzhao/Openthoughts_math_30k_opsd"


def hf_hub_cache_root() -> Path:
    """Resolve the local Hugging Face hub cache (HF_HOME or the standard default)."""
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def default_local_snapshot() -> Path:
    return hf_hub_cache_root() / DEFAULT_LOCAL_DATASET_REPO / "snapshots"


QUESTION_KEYS = ("question", "problem", "prompt", "instruction", "query", "Question")
SOLUTION_KEYS = ("solution", "reference_solution", "cot", "reasoning", "response", "output", "COT_Reason")
ANSWER_KEYS = ("answer", "final_answer", "target", "ground_truth", "Answer")
ID_KEYS = ("id", "example_id", "task_id", "problem_id")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="",
        help=(
            "Path to upstream JSON, JSONL, parquet, or a directory of parquet shards. "
            "If omitted, the helper tries the locally cached OpenThoughts-style dataset."
        ),
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Path to normalized train.jsonl output.")
    parser.add_argument("--limit", type=int, default=0, help="Optional row cap; 0 means all rows.")
    parser.add_argument("--dedupe-by", choices=("id", "question", "none"), default="question")
    parser.add_argument("--source", default=DEFAULT_LOCAL_SOURCE, help="Source label to stamp onto normalized rows when upstream rows omit it.")
    return parser.parse_args()


def discover_default_input() -> Path:
    snapshot_root = default_local_snapshot()
    if not snapshot_root.exists():
        raise RuntimeError(
            "No --input provided and the local cached OpenThoughts dataset was not found at "
            f"{snapshot_root}. Set HF_HOME or pre-download "
            f"{DEFAULT_LOCAL_SOURCE} into the Hugging Face cache, or pass --input explicitly."
        )
    snapshots = sorted(path for path in snapshot_root.iterdir() if path.is_dir())
    if not snapshots:
        raise RuntimeError(f"No snapshots found under {snapshot_root}")
    data_dir = snapshots[-1] / "data"
    if not data_dir.exists():
        raise RuntimeError(f"Expected parquet data directory at {data_dir}")
    return data_dir


def load_parquet_rows(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        table = pq.read_table(path)
        rows.extend(table.to_pylist())
    return rows


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if not isinstance(payload, dict):
                raise RuntimeError(f"Expected object JSONL row at {path}:{line_number}")
            rows.append(payload)
    return rows


def strip_generation_tokens(text: str) -> str:
    return STOP_TOKEN_RE.sub("", text)


def parse_final_answer(text: str | None) -> str | None:
    if text is None:
        return None
    cleaned = strip_generation_tokens(str(text))
    matches = ANSWER_LINE_RE.findall(cleaned[-2048:])
    if matches:
        return matches[-1].strip() or None
    return None


def load_rows(path: Path) -> list[dict[str, Any]]:
    if path.is_dir():
        parquet_files = sorted(path.glob('*.parquet'))
        if parquet_files:
            return load_parquet_rows(parquet_files)
        raise RuntimeError(f"No parquet shards found under {path}")
    if path.suffix.lower() == ".jsonl":
        return load_jsonl(path)
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list) and all(isinstance(item, dict) for item in payload):
            return payload
        if isinstance(payload, dict):
            for key in ("data", "rows", "examples", "train"):
                value = payload.get(key)
                if isinstance(value, list) and all(isinstance(item, dict) for item in value):
                    return value
        raise RuntimeError(f"Unsupported JSON structure in {path}")
    if path.suffix.lower() == ".parquet":
        return load_parquet_rows([path])
    raise RuntimeError(f"Unsupported input format for {path}; expected .json, .jsonl, .parquet, or parquet directory")


def pick_first(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = row.get(key)
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return None


def coerce_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                content = item.get("content") or item.get("text")
                if isinstance(content, str) and content.strip():
                    parts.append(content.strip())
        text = "\n\n".join(parts).strip()
        return text or None
    return str(value).strip() or None


def infer_answer_from_solution(solution: str | None) -> str | None:
    if not solution:
        return None
    return parse_final_answer(solution)


def normalize_row(row: dict[str, Any], index: int, *, default_source: str) -> dict[str, Any] | None:
    question = coerce_text(pick_first(row, QUESTION_KEYS))
    solution = coerce_text(pick_first(row, SOLUTION_KEYS))
    answer = coerce_text(pick_first(row, ANSWER_KEYS))
    if answer is None:
        answer = infer_answer_from_solution(solution)
    if question is None or solution is None:
        raise KeyError(
            f"row {index} missing required question/solution fields; supported question keys={QUESTION_KEYS}, solution keys={SOLUTION_KEYS}"
        )
    if answer is None:
        return None
    row_id = coerce_text(pick_first(row, ID_KEYS)) or f"row-{index}"
    source = coerce_text(row.get("source")) or default_source
    return {
        "id": row_id,
        "question": question,
        "solution": solution,
        "answer": answer,
        "source": source,
    }


def normalize_rows(rows: list[dict[str, Any]], *, default_source: str) -> tuple[list[dict[str, Any]], int]:
    normalized: list[dict[str, Any]] = []
    skipped_missing_answer = 0
    for index, row in enumerate(rows, start=1):
        item = normalize_row(row, index, default_source=default_source)
        if item is None:
            skipped_missing_answer += 1
            continue
        normalized.append(item)
    return normalized, skipped_missing_answer


def dedupe_rows(rows: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    if mode == "none":
        return rows
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for row in rows:
        key = row["id"] if mode == "id" else row["question"]
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).resolve() if args.input else discover_default_input()
    output_path = Path(args.output).resolve()
    rows = load_rows(input_path)
    normalized, skipped_missing_answer = normalize_rows(rows, default_source=args.source)
    normalized = dedupe_rows(normalized, args.dedupe_by)
    if args.limit > 0:
        normalized = normalized[: args.limit]
    count = write_jsonl(output_path, normalized)
    print(f"Input source: {input_path}")
    print(f"Skipped {skipped_missing_answer} rows without extractable answers")
    print(f"Wrote {count} rows to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
