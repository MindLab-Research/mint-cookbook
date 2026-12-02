#!/usr/bin/env python3
"""Build a 3-8-aligned legal-consultation supplement from raw DISC-Law QA rows."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any


EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_TRAIN = "data/train/raw/disc-law-sft/DISC-Law-SFT-Pair-QA-released.jsonl"
DEFAULT_OUTPUT_TRAIN = "data/train/legal_consultation_basis_v1.jsonl"
DEFAULT_OUTPUT_META = "data/train/legal_consultation_basis_v1.meta.json"
DEFAULT_RECIPE_NAME = "legal_consultation_basis_v1"
DEFAULT_SOURCE_PREFIX = "legal_question_answering_"
DEFAULT_EXAMPLE_ID_SUFFIX = "-legal-consultation-basis-v1"
DEFAULT_MAX_ROWS = 0
DEFAULT_MAX_ANSWER_CHARS = 120
DEFAULT_MIN_BASIS_CHARS = 20
DEFAULT_MAX_BASIS_CHARS = 260
DEFAULT_ANSWER_ONLY = False
REQUIRED_KEYS = ("id", "input", "output")
ARTICLE_RE = re.compile(r"第[一二三四五六七八九十百千0-9]+条")
BASIS_RE = re.compile(r"法律依据\s*[：:]?")
LEADING_ANSWER_RE = re.compile(r"^\s*回答\s*[：:]?")
LEADING_BASIS_RE = re.compile(r"^\s*法律依据\s*[：:]?")
OFFICIAL_PROMPT_TEMPLATE = "请回答下列问题，首先给出回答，然后给出对应的法律依据:\n{question}"


class DataError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-train",
        default=DEFAULT_INPUT_TRAIN,
        help="Raw DISC-Law Pair-QA jsonl file to read.",
    )
    parser.add_argument(
        "--output-train",
        default=DEFAULT_OUTPUT_TRAIN,
        help="Output path for the 3-8-aligned legal-consultation supplement.",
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
        "--example-id-suffix",
        default=DEFAULT_EXAMPLE_ID_SUFFIX,
        help=(
            "Suffix appended to each selected source id so the supplement appends as "
            "new training examples. Default: "
            f"{DEFAULT_EXAMPLE_ID_SUFFIX}."
        ),
    )
    parser.add_argument(
        "--max-answer-chars",
        type=int,
        default=DEFAULT_MAX_ANSWER_CHARS,
        help=(
            "Keep only rows whose answer segment before the explicit basis marker is "
            f"at most this many characters. Default: {DEFAULT_MAX_ANSWER_CHARS}."
        ),
    )
    parser.add_argument(
        "--min-basis-chars",
        type=int,
        default=DEFAULT_MIN_BASIS_CHARS,
        help=(
            "Keep only rows whose basis segment after the explicit basis marker is at "
            f"least this many characters. Default: {DEFAULT_MIN_BASIS_CHARS}."
        ),
    )
    parser.add_argument(
        "--max-basis-chars",
        type=int,
        default=DEFAULT_MAX_BASIS_CHARS,
        help=(
            "Optional upper bound for the basis segment after the explicit basis marker. "
            "Use 0 for no upper bound."
        ),
    )
    parser.add_argument(
        "--answer-only",
        action="store_true",
        help="Emit only the concise answer text instead of the answer-plus-basis training target.",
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


def normalize_text(text: str) -> str:
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    return "\n".join(part.rstrip() for part in cleaned.split("\n")).strip()


def build_official_prompt(question: str) -> str:
    return OFFICIAL_PROMPT_TEMPLATE.format(question=question)


def strip_prefix(text: str, pattern: re.Pattern[str]) -> str:
    return pattern.sub("", text, count=1).strip()


def extract_answer_and_basis(
    raw_output: str,
    *,
    max_answer_chars: int,
    min_basis_chars: int,
    max_basis_chars: int,
) -> tuple[str, str] | None:
    cleaned = normalize_text(raw_output)
    match = BASIS_RE.search(cleaned)
    if match is None:
        return None
    answer = strip_prefix(cleaned[: match.start()], LEADING_ANSWER_RE)
    basis = strip_prefix(cleaned[match.end() :], LEADING_BASIS_RE)
    if not answer or not basis:
        return None
    if len(answer) > int(max_answer_chars) or len(basis) < int(min_basis_chars):
        return None
    if int(max_basis_chars) > 0 and len(basis) > int(max_basis_chars):
        return None
    if ARTICLE_RE.search(cleaned) is None:
        return None
    return answer, basis


def build_official_answer(answer: str, basis: str, *, answer_only: bool) -> str:
    normalized_answer = strip_prefix(normalize_text(answer), LEADING_ANSWER_RE)
    normalized_basis = strip_prefix(normalize_text(basis), LEADING_BASIS_RE)
    if answer_only:
        return normalized_answer
    return f"回答:{normalized_answer}\n法律依据:{normalized_basis}"


def transform_row(
    row: dict[str, Any],
    *,
    recipe_name: str,
    example_id_suffix: str,
    source_path: str,
    source_row: int,
    max_answer_chars: int,
    min_basis_chars: int,
    max_basis_chars: int,
    answer_only: bool,
) -> dict[str, Any] | None:
    source_id = str(row["id"]).strip()
    question = normalize_text(str(row["input"]))
    extracted = extract_answer_and_basis(
        str(row["output"]),
        max_answer_chars=max_answer_chars,
        min_basis_chars=min_basis_chars,
        max_basis_chars=max_basis_chars,
    )
    if extracted is None:
        return None
    answer, basis = extracted
    assistant_text = build_official_answer(answer, basis, answer_only=answer_only)
    return {
        "example_id": f"{source_id}{example_id_suffix}",
        "task_name": "legal-consultation",
        "cognitive_level": "application",
        "prompt": build_official_prompt(question),
        "assistant_text": assistant_text,
        "metadata": {
            "source_name": Path(source_path).stem.replace(".jsonl", ""),
            "source_path": source_path,
            "source_row": source_row,
            "lawbench_mapping": ["3-8"],
            recipe_name: {
                "selection_policy": "explicit-answer-plus-legal-basis",
                "source_example_id": source_id,
                "answer_char_count": len(answer),
                "basis_char_count": len(basis),
                "example_id_suffix": example_id_suffix,
                "max_answer_chars": int(max_answer_chars),
                "min_basis_chars": int(min_basis_chars),
                "max_basis_chars": int(max_basis_chars),
                "answer_only": bool(answer_only),
            },
        },
    }


def build_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    input_path = resolve_experiment_path(args.input_train)
    rows = read_jsonl(input_path)
    source_prefix = str(args.source_prefix)
    recipe_name = str(args.recipe_name)
    example_id_suffix = str(args.example_id_suffix)
    max_answer_chars = int(args.max_answer_chars)
    min_basis_chars = int(args.min_basis_chars)
    max_basis_chars = int(args.max_basis_chars)
    answer_only = bool(getattr(args, "answer_only", False))
    source_path = portable_path(input_path)

    selected: list[dict[str, Any]] = []
    skipped_prefix_rows = 0
    skipped_parse_rows = 0
    answer_lengths: Counter[int] = Counter()
    basis_lengths: Counter[int] = Counter()

    for line_number, row in enumerate(rows, start=1):
        validate_row(row, line_number=line_number)
        source_id = str(row["id"]).strip()
        if not source_id.startswith(source_prefix):
            skipped_prefix_rows += 1
            continue
        transformed = transform_row(
            row,
            recipe_name=recipe_name,
            example_id_suffix=example_id_suffix,
            source_path=source_path,
            source_row=line_number,
            max_answer_chars=max_answer_chars,
            min_basis_chars=min_basis_chars,
            max_basis_chars=max_basis_chars,
            answer_only=answer_only,
        )
        if transformed is None:
            skipped_parse_rows += 1
            continue
        selected.append(transformed)
        selected_meta = transformed["metadata"][recipe_name]
        answer_lengths[int(selected_meta["answer_char_count"])] += 1
        basis_lengths[int(selected_meta["basis_char_count"])] += 1

    rng = random.Random(int(args.seed))
    rng.shuffle(selected)
    max_rows = max(int(args.max_rows), 0)
    if max_rows:
        selected = selected[:max_rows]

    selected_answer_lengths: Counter[int] = Counter()
    selected_basis_lengths: Counter[int] = Counter()
    for row in selected:
        selected_meta = row["metadata"][recipe_name]
        selected_answer_lengths[int(selected_meta["answer_char_count"])] += 1
        selected_basis_lengths[int(selected_meta["basis_char_count"])] += 1

    meta = {
        "recipe_name": recipe_name,
        "input_train": portable_path(args.input_train),
        "output_train": portable_path(args.output_train),
        "output_meta": portable_path(args.output_meta),
        "source_prefix": source_prefix,
        "example_id_suffix": example_id_suffix,
        "selected_row_count": len(selected),
        "selected_answer_length_distribution": {
            str(length): selected_answer_lengths[length]
            for length in sorted(selected_answer_lengths)
        },
        "selected_basis_length_distribution": {
            str(length): selected_basis_lengths[length]
            for length in sorted(selected_basis_lengths)
        },
        "candidate_answer_length_distribution": {
            str(length): answer_lengths[length]
            for length in sorted(answer_lengths)
        },
        "candidate_basis_length_distribution": {
            str(length): basis_lengths[length]
            for length in sorted(basis_lengths)
        },
        "skipped_prefix_rows": skipped_prefix_rows,
        "skipped_parse_rows": skipped_parse_rows,
        "seed": int(args.seed),
        "max_rows": max_rows,
        "max_answer_chars": max_answer_chars,
        "min_basis_chars": min_basis_chars,
        "max_basis_chars": max_basis_chars,
        "notes": [
            "Only raw legal_question_answering rows with an explicit 法律依据 marker are kept.",
            "Rows must also contain at least one statutory article citation and a compact answer prefix.",
            "The output prompt/answer contract is rewritten into a compact official 3-8 legal-consultation shape with a tighter answer cap.",
            "When --answer-only is set, the assistant target keeps only the concise answer text.",
        ],
    }
    return selected, meta


def main() -> int:
    args = parse_args()
    selected, meta = build_rows(args)
    output_train = resolve_experiment_path(args.output_train)
    output_meta = resolve_experiment_path(args.output_meta)
    write_jsonl(output_train, selected)
    write_json(output_meta, meta)
    print(
        "legal_consultation_basis_manifest "
        f"rows={meta['selected_row_count']} "
        f"skipped_prefix={meta['skipped_prefix_rows']} "
        f"skipped_parse={meta['skipped_parse_rows']} "
        f"output={portable_path(output_train)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
