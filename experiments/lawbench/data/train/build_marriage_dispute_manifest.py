#!/usr/bin/env python3
"""Build an official-2-3-style marriage-dispute supplement from raw DISC-Law rows."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any


EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_TRAIN = "data/train/raw/disc-law-sft/DISC-Law-SFT-Pair.jsonl"
DEFAULT_OUTPUT_TRAIN = "data/train/marriage_disputes_v1.jsonl"
DEFAULT_OUTPUT_META = "data/train/marriage_disputes_v1.meta.json"
DEFAULT_RECIPE_NAME = "marriage_disputes_v1"
DEFAULT_SOURCE_PREFIX = "leg_eve_detec-"
DEFAULT_MAX_ROWS = 0
REQUIRED_KEYS = ("id", "input", "output")
INPUT_SENTENCE_MARKER = "法律文书的案情描述片段："
OUTPUT_LABEL_MARKER = "标签："
OFFICIAL_LABELS = (
    "婚后有子女",
    "限制行为能力子女抚养",
    "有夫妻共同财产",
    "支付抚养费",
    "不动产分割",
    "婚后分局",
    "二次起诉离婚",
    "按月给付抚养费",
    "准予离婚",
    "有夫妻共同债务",
    "婚前个人财产",
    "法定离婚",
    "不履行家庭义务",
    "存在非婚生子",
    "适当帮助",
    "不履行离婚协议",
    "损害赔偿",
    "感情不和分居满二年",
    "子女随非抚养权人生活",
    "婚后个人财产",
)
OFFICIAL_LABEL_SET = set(OFFICIAL_LABELS)
LABEL_ALIASES = {
    "婚后分居": "婚后分局",
}
OFFICIAL_PROMPT_TEMPLATE = (
    "根据标签确定句子类别，标签包括：{label_catalog}。"
    "将答案写在[类别]和<eoa>之间，例如[类别]不动产分割、有夫妻共同财产<eoa>。"
    "请严格按照这个格式回答。\n句子:{sentence}"
)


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
        help="Output path for the official marriage-dispute supplement.",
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
    return cleaned


def unique_preserving_order(items: list[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output


def extract_sentence(raw_input: str) -> str:
    if INPUT_SENTENCE_MARKER not in raw_input:
        raise DataError("Marriage-dispute transform expected the source sentence marker.")
    sentence = raw_input.split(INPUT_SENTENCE_MARKER, 1)[1].strip()
    sentence = trim_quotes(sentence)
    if not sentence:
        raise DataError("Marriage-dispute transform produced an empty sentence.")
    return sentence


def extract_labels(raw_output: str) -> list[str]:
    if OUTPUT_LABEL_MARKER not in raw_output:
        raise DataError("Marriage-dispute transform expected the source label marker.")
    payload = raw_output.split(OUTPUT_LABEL_MARKER, 1)[1].strip()
    quoted = re.findall(r"[\"'“‘]([^\"'”’]+)[\"'”’]", payload)
    pieces = quoted or re.split(r"[，,、]\s*", payload)
    labels = []
    for piece in pieces:
        normalized = LABEL_ALIASES.get(str(piece).strip(), str(piece).strip())
        if normalized:
            labels.append(normalized)
    labels = unique_preserving_order(labels)
    if not labels:
        raise DataError("Marriage-dispute transform produced no labels.")
    if not set(labels).issubset(OFFICIAL_LABEL_SET):
        unexpected = sorted(set(labels) - OFFICIAL_LABEL_SET)
        raise DataError(f"Marriage-dispute transform saw unexpected labels: {unexpected}.")
    return labels


def build_official_prompt(sentence: str) -> str:
    return OFFICIAL_PROMPT_TEMPLATE.format(
        label_catalog="、".join(OFFICIAL_LABELS),
        sentence=sentence,
    )


def transform_row(
    row: dict[str, Any],
    *,
    recipe_name: str,
    example_id_suffix: str,
) -> dict[str, Any]:
    source_id = str(row["id"]).strip()
    sentence = extract_sentence(str(row["input"]))
    labels = extract_labels(str(row["output"]))
    example_id = f"{source_id}{example_id_suffix}" if example_id_suffix else source_id
    return {
        "example_id": example_id,
        "task_name": "marriage-dispute-identification",
        "cognitive_level": "understanding",
        "prompt": build_official_prompt(sentence),
        "assistant_text": f"[类别]{'、'.join(labels)}<eoa>",
        "metadata": {
            recipe_name: {
                "selection_policy": "disc-law-raw-marriage-dispute",
                "source_prefix": DEFAULT_SOURCE_PREFIX.rstrip("-"),
                "source_example_id": source_id,
                "source_sentence": sentence,
                "labels": labels,
                "label_count": len(labels),
                "normalized_label_aliases": {
                    original: normalized
                    for original, normalized in LABEL_ALIASES.items()
                    if original in str(row["output"])
                },
                "example_id_suffix": example_id_suffix,
            }
        },
    }


def build_marriage_dispute_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    input_path = resolve_experiment_path(args.input_train)
    rows = read_jsonl(input_path)
    selected: list[dict[str, Any]] = []
    skipped_prefix_rows = 0
    skipped_parse_rows = 0
    label_count_distribution: Counter[int] = Counter()
    label_frequency: Counter[str] = Counter()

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
        recipe_meta = output["metadata"][str(args.recipe_name)]
        labels = list(recipe_meta["labels"])
        selected.append(output)
        label_count_distribution[len(labels)] += 1
        label_frequency.update(labels)

    rng = random.Random(int(args.seed))
    rng.shuffle(selected)
    max_rows = max(int(args.max_rows), 0)
    if max_rows:
        selected = selected[:max_rows]

    selected_label_frequency: Counter[str] = Counter()
    selected_label_count_distribution: Counter[int] = Counter()
    for row in selected:
        recipe_meta = row["metadata"][str(args.recipe_name)]
        labels = list(recipe_meta["labels"])
        selected_label_frequency.update(labels)
        selected_label_count_distribution[len(labels)] += 1

    meta = {
        "recipe_name": str(args.recipe_name),
        "input_train": portable_path(args.input_train),
        "output_train": portable_path(args.output_train),
        "output_meta": portable_path(args.output_meta),
        "source_prefix": str(args.source_prefix),
        "selected_row_count": len(selected),
        "selected_label_count_distribution": {
            str(count): selected_label_count_distribution[count]
            for count in sorted(selected_label_count_distribution)
        },
        "selected_label_frequency": {
            label: selected_label_frequency[label]
            for label in OFFICIAL_LABELS
            if selected_label_frequency[label]
        },
        "candidate_label_count_distribution": {
            str(count): label_count_distribution[count]
            for count in sorted(label_count_distribution)
        },
        "candidate_label_frequency": {
            label: label_frequency[label]
            for label in OFFICIAL_LABELS
            if label_frequency[label]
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
    selected, meta = build_marriage_dispute_rows(args)
    output_train = resolve_experiment_path(args.output_train)
    output_meta = resolve_experiment_path(args.output_meta)
    write_jsonl(output_train, selected)
    write_json(output_meta, meta)
    print(
        "Built official marriage-dispute replay rows: "
        f"{meta['selected_row_count']} -> {portable_path(output_train)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
