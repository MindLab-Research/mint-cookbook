#!/usr/bin/env python3
"""Build an official-2-1-style document-correction supplement from canonical LawBench train rows."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any


EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_TRAIN = "data/train/full.jsonl"
DEFAULT_OUTPUT_TRAIN = "data/train/document_corrections_v1.jsonl"
DEFAULT_OUTPUT_META = "data/train/document_corrections_v1.meta.json"
DEFAULT_RECIPE_NAME = "document_corrections_v1"
DEFAULT_MAX_ROWS = 2048
DEFAULT_MIN_SENTENCE_CHARS = 18
DEFAULT_MAX_SENTENCE_CHARS = 96
DEFAULT_SOURCE_TASK_NAME = "document-correction"
DEFAULT_EXAMPLE_ID_SUFFIX = "::document_corrections_v1"
REQUIRED_KEYS = ("example_id", "task_name", "cognitive_level", "prompt", "assistant_text")
OFFICIAL_PROMPT_TEMPLATE = (
    "纠正下面法律文书句子中字词的拼写、冗余、缺失、乱序错误，尽量减少对原句的修改，保留原句语义。"
    "只需要给出修改后的句子，请你严格按照这个格式回答。句子： {sentence}"
)
DROP_PREFIXES = ("总结：", "总结:", "回答：", "回答:", "答：", "答:")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；])")
CHINESE_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
WHITESPACE_RE = re.compile(r"\s+")
CONFUSION_MAP = {
    "已": "以",
    "以": "已",
    "在": "再",
    "再": "在",
    "作": "做",
    "做": "作",
    "的": "地",
    "地": "的",
    "付": "附",
    "附": "付",
}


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
        help="Output path for the official document-correction supplement.",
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
        "--source-task-name-filter",
        action="append",
        default=[],
        help=(
            "Optional source task-name filter. Repeat to keep only selected source task_name "
            f"values. Default when unset: {DEFAULT_SOURCE_TASK_NAME}."
        ),
    )
    parser.add_argument(
        "--min-sentence-chars",
        type=int,
        default=DEFAULT_MIN_SENTENCE_CHARS,
        help=f"Minimum cleaned sentence length to keep. Default: {DEFAULT_MIN_SENTENCE_CHARS}.",
    )
    parser.add_argument(
        "--max-sentence-chars",
        type=int,
        default=DEFAULT_MAX_SENTENCE_CHARS,
        help=f"Maximum cleaned sentence length to keep. Default: {DEFAULT_MAX_SENTENCE_CHARS}.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=DEFAULT_MAX_ROWS,
        help=f"Optional cap after selection and before deterministic shuffling. Default: {DEFAULT_MAX_ROWS}. Use 0 for all rows.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used for deterministic output shuffling.",
    )
    parser.add_argument(
        "--example-id-suffix",
        default=DEFAULT_EXAMPLE_ID_SUFFIX,
        help="Suffix appended to generated example ids so rows can be appended as new supervision.",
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
    metadata = row.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise DataError(f"Row {line_number} has non-object metadata.")


def normalize_sentence(text: str) -> str:
    cleaned = WHITESPACE_RE.sub("", str(text).strip())
    for prefix in DROP_PREFIXES:
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
            break
    return cleaned


def is_valid_sentence(sentence: str, *, min_chars: int, max_chars: int) -> bool:
    if not sentence:
        return False
    if len(sentence) < min_chars or len(sentence) > max_chars:
        return False
    if len(CHINESE_CHAR_RE.findall(sentence)) < max(8, min_chars // 2):
        return False
    return True


def split_candidate_sentences(text: str, *, min_chars: int, max_chars: int) -> list[str]:
    pieces = SENTENCE_SPLIT_RE.split(str(text))
    sentences: list[str] = []
    for piece in pieces:
        normalized = normalize_sentence(piece)
        if not is_valid_sentence(normalized, min_chars=min_chars, max_chars=max_chars):
            continue
        sentences.append(normalized)
    return sentences


def is_chinese_char(char: str) -> bool:
    return bool(CHINESE_CHAR_RE.fullmatch(char))


def apply_confusion(sentence: str, rng: random.Random) -> tuple[str, dict[str, Any]] | None:
    positions = [index for index, char in enumerate(sentence) if char in CONFUSION_MAP]
    if not positions:
        return None
    position = rng.choice(positions)
    source_char = sentence[position]
    replacement = CONFUSION_MAP[source_char]
    corrupted = sentence[:position] + replacement + sentence[position + 1 :]
    if corrupted == sentence:
        return None
    return corrupted, {
        "corruption_type": "substitute",
        "position": position,
        "source_char": source_char,
        "replacement_char": replacement,
    }


def apply_delete(sentence: str, rng: random.Random) -> tuple[str, dict[str, Any]] | None:
    positions = [index for index, char in enumerate(sentence) if is_chinese_char(char)]
    if len(positions) < 6:
        return None
    position = rng.choice(positions)
    source_char = sentence[position]
    corrupted = sentence[:position] + sentence[position + 1 :]
    if corrupted == sentence or len(corrupted) < DEFAULT_MIN_SENTENCE_CHARS - 2:
        return None
    return corrupted, {
        "corruption_type": "delete",
        "position": position,
        "source_char": source_char,
    }


def apply_duplicate(sentence: str, rng: random.Random) -> tuple[str, dict[str, Any]] | None:
    positions = [index for index, char in enumerate(sentence) if is_chinese_char(char)]
    if len(positions) < 6:
        return None
    position = rng.choice(positions)
    source_char = sentence[position]
    corrupted = sentence[: position + 1] + source_char + sentence[position + 1 :]
    if corrupted == sentence:
        return None
    return corrupted, {
        "corruption_type": "duplicate",
        "position": position,
        "source_char": source_char,
    }


def apply_swap(sentence: str, rng: random.Random) -> tuple[str, dict[str, Any]] | None:
    positions = [
        index
        for index in range(len(sentence) - 1)
        if is_chinese_char(sentence[index])
        and is_chinese_char(sentence[index + 1])
        and sentence[index] != sentence[index + 1]
    ]
    if not positions:
        return None
    position = rng.choice(positions)
    source_bigram = sentence[position : position + 2]
    corrupted = sentence[:position] + source_bigram[1] + source_bigram[0] + sentence[position + 2 :]
    if corrupted == sentence:
        return None
    return corrupted, {
        "corruption_type": "swap",
        "position": position,
        "source_bigram": source_bigram,
        "replacement_bigram": source_bigram[1] + source_bigram[0],
    }


def corrupt_sentence(sentence: str, *, seed_key: str) -> tuple[str, dict[str, Any]] | None:
    rng = random.Random(seed_key)
    operations = [apply_confusion, apply_delete, apply_duplicate, apply_swap]
    rng.shuffle(operations)
    for operation in operations:
        result = operation(sentence, rng)
        if result is not None:
            return result
    return None


def build_prompt(sentence: str) -> str:
    return OFFICIAL_PROMPT_TEMPLATE.format(sentence=sentence)


def build_document_correction_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    input_path = resolve_experiment_path(args.input_train)
    rows = read_jsonl(input_path)
    selected: list[dict[str, Any]] = []
    skipped_task_name_rows = 0
    skipped_no_sentence_rows = 0
    skipped_uncorruptable_sentences = 0
    source_task_counts: Counter[str] = Counter()
    corruption_type_counts: Counter[str] = Counter()
    candidate_sentence_count = 0

    allowed_task_names = {
        str(name).strip()
        for name in getattr(args, "source_task_name_filter", [])
        if str(name).strip()
    }
    if not allowed_task_names:
        allowed_task_names = {DEFAULT_SOURCE_TASK_NAME}

    for line_number, row in enumerate(rows, start=1):
        validate_row(row, line_number=line_number)
        source_task_name = str(row["task_name"]).strip()
        if source_task_name not in allowed_task_names:
            skipped_task_name_rows += 1
            continue
        sentences = split_candidate_sentences(
            str(row["assistant_text"]),
            min_chars=max(int(args.min_sentence_chars), 1),
            max_chars=max(int(args.max_sentence_chars), 1),
        )
        if not sentences:
            skipped_no_sentence_rows += 1
            continue
        for sentence_index, sentence in enumerate(sentences):
            candidate_sentence_count += 1
            corruption = corrupt_sentence(
                sentence,
                seed_key=f"{args.recipe_name}:{row['example_id']}:{sentence_index}:{args.seed}",
            )
            if corruption is None:
                skipped_uncorruptable_sentences += 1
                continue
            corrupted_sentence, corruption_meta = corruption
            source_task_counts[source_task_name] += 1
            corruption_type_counts[str(corruption_meta["corruption_type"])] += 1
            selected.append(
                {
                    "example_id": f"{row['example_id']}::sent{sentence_index}{args.example_id_suffix}",
                    "task_name": "document-correction",
                    "cognitive_level": "understanding",
                    "prompt": build_prompt(corrupted_sentence),
                    "assistant_text": sentence,
                    "metadata": {
                        args.recipe_name: {
                            "selection_policy": "synthetic-official-document-correction",
                            "source_example_id": str(row["example_id"]),
                            "source_task_name": source_task_name,
                            "source_sentence_index": sentence_index,
                            "source_sentence": sentence,
                            "source_sentence_chars": len(sentence),
                            "corrupted_sentence": corrupted_sentence,
                            "example_id_suffix": str(args.example_id_suffix),
                            **corruption_meta,
                        }
                    },
                }
            )

    rng = random.Random(f"lawbench-document-correction:{args.seed}")
    rng.shuffle(selected)
    max_rows = max(int(args.max_rows), 0)
    if max_rows:
        selected = selected[:max_rows]

    selected_corruption_type_counts: Counter[str] = Counter()
    selected_source_task_counts: Counter[str] = Counter()
    sentence_length_distribution: Counter[int] = Counter()
    for row in selected:
        recipe_meta = row["metadata"][str(args.recipe_name)]
        selected_corruption_type_counts[str(recipe_meta["corruption_type"])] += 1
        selected_source_task_counts[str(recipe_meta["source_task_name"])] += 1
        sentence_length_distribution[int(recipe_meta["source_sentence_chars"])] += 1

    meta = {
        "recipe_name": str(args.recipe_name),
        "input_train": portable_path(args.input_train),
        "output_train": portable_path(args.output_train),
        "output_meta": portable_path(args.output_meta),
        "selected_row_count": len(selected),
        "candidate_sentence_count": candidate_sentence_count,
        "selected_source_task_name_filters": sorted(allowed_task_names),
        "selected_source_task_counts": dict(sorted(selected_source_task_counts.items())),
        "selected_corruption_type_counts": dict(sorted(selected_corruption_type_counts.items())),
        "selected_sentence_length_distribution": {
            str(length): sentence_length_distribution[length]
            for length in sorted(sentence_length_distribution)
        },
        "candidate_source_task_counts": dict(sorted(source_task_counts.items())),
        "candidate_corruption_type_counts": dict(sorted(corruption_type_counts.items())),
        "skipped_task_name_rows": skipped_task_name_rows,
        "skipped_no_sentence_rows": skipped_no_sentence_rows,
        "skipped_uncorruptable_sentences": skipped_uncorruptable_sentences,
        "min_sentence_chars": int(args.min_sentence_chars),
        "max_sentence_chars": int(args.max_sentence_chars),
        "seed": int(args.seed),
        "max_rows": max_rows,
        "example_id_suffix": str(args.example_id_suffix),
        "notes": [
            "Rows are synthesized from clean assistant_text sentences in the canonical train manifest.",
            "The prompt matches the official LawBench 2-1 instruction shape.",
            "Targets are the clean source sentences; inputs apply one deterministic corruption per sentence.",
        ],
    }
    return selected, meta


def main() -> int:
    args = parse_args()
    selected_rows, meta = build_document_correction_rows(args)
    output_train = resolve_experiment_path(args.output_train)
    output_meta = resolve_experiment_path(args.output_meta)
    write_jsonl(output_train, selected_rows)
    write_json(output_meta, meta)
    print(
        "document_correction_manifest "
        f"rows={meta['selected_row_count']} "
        f"candidate_sentences={meta['candidate_sentence_count']} "
        f"output={portable_path(output_train)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
