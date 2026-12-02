#!/usr/bin/env python3
"""Build an official-2-5-style reading-comprehension supplement from raw DISC-Law rows."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_TRAIN = "data/train/raw/disc-law-sft/DISC-Law-SFT-Pair.jsonl"
DEFAULT_OUTPUT_TRAIN = "data/train/reading_comprehension_v1.jsonl"
DEFAULT_OUTPUT_META = "data/train/reading_comprehension_v1.meta.json"
DEFAULT_RECIPE_NAME = "reading_comprehension_v1"
DEFAULT_SOURCE_PREFIX = "jud_read_compre-"
DEFAULT_MAX_ROWS = 0
REQUIRED_KEYS = ("id", "input", "output")
INPUT_PASSAGE_MARKER = "文本为："
QUESTION_SEPARATORS = ("'，问题为：'", "’，问题为：‘", "\"，问题为：\"", "” ，问题为：“", "”，问题为：“")
OFFICIAL_PROMPT_TEMPLATE = "请根据所给段落回答问题，回答尽可能的简洁。\n段落:{passage}\n问题:{question}"


class DataError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-train",
        default=DEFAULT_INPUT_TRAIN,
        help="Raw DISC-Law jsonl file to read.",
    )
    parser.add_argument(
        "--output-train",
        default=DEFAULT_OUTPUT_TRAIN,
        help="Output path for the official reading-comprehension supplement.",
    )
    parser.add_argument(
        "--output-meta",
        default=DEFAULT_OUTPUT_META,
        help="Output path for the transform summary.",
    )
    parser.add_argument(
        "--recipe-name",
        default=DEFAULT_RECIPE_NAME,
        help=f"Metadata key used to annotate transformed rows. Default: {DEFAULT_RECIPE_NAME}.",
    )
    parser.add_argument(
        "--source-prefix",
        default=DEFAULT_SOURCE_PREFIX,
        help=f"Only rows whose id starts with this prefix are considered. Default: {DEFAULT_SOURCE_PREFIX}.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=DEFAULT_MAX_ROWS,
        help="Optional cap after selection and before deterministic shuffling. Use 0 for all rows.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used for deterministic output shuffling.",
    )
    parser.add_argument(
        "--example-id-suffix",
        default="",
        help=(
            "Optional suffix appended to each selected source id. "
            "Use this when you want transformed rows to append as new training examples."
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


def validate_row(row: dict[str, Any], *, line_number: int) -> None:
    missing = [key for key in REQUIRED_KEYS if not str(row.get(key, "")).strip()]
    if missing:
        joined = ", ".join(missing)
        raise DataError(f"Missing required keys in input row {line_number}: {joined}.")


def trim_quotes(text: str) -> str:
    cleaned = str(text).strip()
    quote_pairs = (("'", "'"), ('"', '"'), ("“", "”"), ("‘", "’"))
    for left, right in quote_pairs:
        if cleaned.startswith(left) and cleaned.endswith(right) and len(cleaned) >= 2:
            return cleaned[len(left) : -len(right)].strip()
    return cleaned.strip("'\"“”‘’").strip()


def extract_passage_and_question(raw_input: str) -> tuple[str, str]:
    if INPUT_PASSAGE_MARKER not in raw_input:
        raise DataError("Reading-comprehension transform expected the source passage marker.")
    payload = raw_input.split(INPUT_PASSAGE_MARKER, 1)[1].strip()
    for separator in QUESTION_SEPARATORS:
        if separator not in payload:
            continue
        left, right = payload.split(separator, 1)
        passage = trim_quotes(left)
        question = trim_quotes(right)
        if passage and question:
            return passage, question
    raise DataError("Reading-comprehension transform could not parse passage/question separators.")


def normalize_answer(answer: str) -> str:
    cleaned = str(answer).strip()
    if not cleaned:
        raise DataError("Reading-comprehension transform produced an empty answer.")
    if cleaned.startswith("回答:"):
        return cleaned
    if cleaned.startswith("回答："):
        return "回答:" + cleaned.split("：", 1)[1].strip()
    return f"回答:{cleaned}"


def build_official_prompt(passage: str, question: str) -> str:
    return OFFICIAL_PROMPT_TEMPLATE.format(passage=passage, question=question)


def transform_row(
    row: dict[str, Any],
    *,
    recipe_name: str,
    example_id_suffix: str,
) -> dict[str, Any]:
    source_id = str(row["id"]).strip()
    passage, question = extract_passage_and_question(str(row["input"]))
    answer = normalize_answer(str(row["output"]))
    example_id = f"{source_id}{example_id_suffix}" if example_id_suffix else source_id
    return {
        "example_id": example_id,
        "task_name": "reading-comprehension",
        "cognitive_level": "understanding",
        "prompt": build_official_prompt(passage, question),
        "assistant_text": answer,
        "metadata": {
            recipe_name: {
                "selection_policy": "disc-law-raw-reading-comprehension",
                "source_prefix": DEFAULT_SOURCE_PREFIX.rstrip("-"),
                "source_example_id": source_id,
                "passage_char_count": len(passage),
                "question_char_count": len(question),
                "answer_char_count": len(answer.removeprefix("回答:")),
                "example_id_suffix": example_id_suffix,
            }
        },
    }


def build_reading_comprehension_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    input_path = resolve_experiment_path(args.input_train)
    rows = read_jsonl(input_path)
    selected: list[dict[str, Any]] = []
    skipped_prefix_rows = 0
    skipped_parse_rows = 0
    answer_length_distribution: Counter[int] = Counter()

    for line_number, row in enumerate(rows, start=1):
        validate_row(row, line_number=line_number)
        source_id = str(row["id"]).strip()
        if not source_id.startswith(str(args.source_prefix)):
            skipped_prefix_rows += 1
            continue
        try:
            output = transform_row(
                row,
                recipe_name=str(args.recipe_name),
                example_id_suffix=str(args.example_id_suffix),
            )
        except DataError:
            skipped_parse_rows += 1
            continue
        selected.append(output)
        answer_len = int(output["metadata"][str(args.recipe_name)]["answer_char_count"])
        answer_length_distribution[answer_len] += 1

    rng = random.Random(int(args.seed))
    rng.shuffle(selected)
    max_rows = max(int(args.max_rows), 0)
    if max_rows:
        selected = selected[:max_rows]

    selected_answer_length_distribution: Counter[int] = Counter()
    for row in selected:
        answer_len = int(row["metadata"][str(args.recipe_name)]["answer_char_count"])
        selected_answer_length_distribution[answer_len] += 1

    meta = {
        "recipe_name": str(args.recipe_name),
        "input_train": portable_path(args.input_train),
        "output_train": portable_path(args.output_train),
        "output_meta": portable_path(args.output_meta),
        "source_prefix": str(args.source_prefix),
        "selected_row_count": len(selected),
        "selected_answer_length_distribution": {
            str(length): selected_answer_length_distribution[length]
            for length in sorted(selected_answer_length_distribution)
        },
        "candidate_answer_length_distribution": {
            str(length): answer_length_distribution[length]
            for length in sorted(answer_length_distribution)
        },
        "skipped_prefix_rows": skipped_prefix_rows,
        "skipped_parse_rows": skipped_parse_rows,
        "seed": int(args.seed),
        "max_rows": max_rows,
        "example_id_suffix": str(args.example_id_suffix),
    }
    return selected, meta


def main() -> int:
    args = parse_args()
    selected, meta = build_reading_comprehension_rows(args)
    output_train = resolve_experiment_path(args.output_train)
    output_meta = resolve_experiment_path(args.output_meta)
    write_jsonl(output_train, selected)
    write_json(output_meta, meta)
    print(
        "Built official reading-comprehension replay rows: "
        f"{meta['selected_row_count']} -> {portable_path(output_train)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
