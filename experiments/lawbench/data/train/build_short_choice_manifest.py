#!/usr/bin/env python3
"""Build a strict short-answer single-choice manifest from the canonical LawBench train rows."""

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
DEFAULT_OUTPUT_TRAIN = "data/train/short_choice_v1.jsonl"
DEFAULT_OUTPUT_META = "data/train/short_choice_v1.meta.json"
DEFAULT_RECIPE_NAME = "short_choice_v1"
REQUIRED_KEYS = ("example_id", "task_name", "cognitive_level", "prompt", "assistant_text")
SINGLE_CHOICE_PROMPT_RE = re.compile(
    r"(单选|单项选择|从A[,，]B[,，]C[,，]D中选出一个|从A,B,C,D中选出一个)"
)
LEADING_OPTION_RE = re.compile(r"^\s*([A-D])[\.．、:：]")
LABEL_FALLBACK_RE = re.compile(r"(?:正确答案|答案)[是为：:\s]*([A-D])")
DROP_LINE_PATTERNS = (
    re.compile(r"^You are a Chinese legal assistant\.$"),
    re.compile(r"^Answer:\s*$", re.IGNORECASE),
    re.compile(r"^(?:这是一道|以下是一道)?单(?:选|项选择)题[。:：]?$"),
    re.compile(r"^单选[：:]?$"),
    re.compile(r"^(?:以上|以下)是一道单(?:项)?选择题.*$"),
    re.compile(r"^请一步步思考.*$"),
    re.compile(r"^请给出.*(?:答案|解析|推理过程|理由).*$"),
)
SHORT_CHOICE_PROMPT_PREFIX = (
    "请阅读下面的单项选择法律问题，从A、B、C、D中选出一个正确选项，"
    "并写在[正确答案]和<eoa>之间，例如[正确答案]A<eoa>。请只输出答案，不要解释。"
)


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
        help="Output path for the strict short-answer single-choice manifest.",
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
        "--task-name-filter",
        action="append",
        default=[],
        help=(
            "Optional task-name filter applied after transformation. Repeat to keep only "
            "selected source task_name values."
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


def validate_row(row: dict[str, Any], *, line_number: int) -> None:
    missing = [key for key in REQUIRED_KEYS if not str(row.get(key, "")).strip()]
    if missing:
        joined = ", ".join(missing)
        raise DataError(f"Missing required keys in input row {line_number}: {joined}.")
    metadata = row.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise DataError(f"Row {line_number} has non-object metadata.")


def is_single_choice_prompt(prompt: str) -> bool:
    return bool(SINGLE_CHOICE_PROMPT_RE.search(prompt))


def extract_single_choice_label(assistant_text: str) -> str | None:
    labels: list[str] = []
    for raw_line in assistant_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(("解析", "理由", "说明")):
            break
        match = LEADING_OPTION_RE.match(line)
        if not match:
            break
        labels.append(match.group(1))
    if len(labels) == 1:
        return labels[0]
    if labels:
        return None
    match = LABEL_FALLBACK_RE.search(assistant_text)
    if match:
        return match.group(1)
    return None


def should_drop_source_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    return any(pattern.match(stripped) for pattern in DROP_LINE_PATTERNS)


def clean_source_prompt(prompt: str) -> str:
    lines = [line.rstrip() for line in prompt.replace("\r\n", "\n").split("\n")]
    kept_lines = [line for line in lines if not should_drop_source_line(line)]
    while kept_lines and not kept_lines[0].strip():
        kept_lines.pop(0)
    while kept_lines and not kept_lines[-1].strip():
        kept_lines.pop()
    body = "\n".join(kept_lines).strip()
    if not body:
        raise DataError("Single-choice transform produced an empty prompt body.")
    return body


def build_short_choice_prompt(prompt: str) -> str:
    return f"{SHORT_CHOICE_PROMPT_PREFIX}\n{clean_source_prompt(prompt)}"


def transform_row(row: dict[str, Any], *, recipe_name: str) -> dict[str, Any] | None:
    prompt = str(row["prompt"])
    if not is_single_choice_prompt(prompt):
        return None
    label = extract_single_choice_label(str(row["assistant_text"]))
    if label is None:
        return None
    output = dict(row)
    output["prompt"] = build_short_choice_prompt(prompt)
    output["assistant_text"] = f"[正确答案]{label}<eoa>"
    metadata = dict(row.get("metadata") or {})
    metadata[recipe_name] = {
        "selection_policy": "single-choice-short-answer",
        "answer_label": label,
        "source_task_name": str(row["task_name"]),
    }
    output["metadata"] = metadata
    return output


def build_short_choice_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    input_train = resolve_experiment_path(args.input_train)
    rows = read_jsonl(input_train)
    transformed_rows: list[dict[str, Any]] = []
    task_counts: Counter[str] = Counter()
    level_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    skipped_not_single_choice = 0
    skipped_unparseable = 0
    allowed_task_names = {str(name).strip() for name in getattr(args, "task_name_filter", []) if str(name).strip()}
    skipped_task_name_filter = 0

    for line_number, row in enumerate(rows, start=1):
        validate_row(row, line_number=line_number)
        prompt = str(row["prompt"])
        if not is_single_choice_prompt(prompt):
            skipped_not_single_choice += 1
            continue
        transformed = transform_row(row, recipe_name=args.recipe_name)
        if transformed is None:
            skipped_unparseable += 1
            continue
        task_name = str(transformed["task_name"]).strip()
        if allowed_task_names and task_name not in allowed_task_names:
            skipped_task_name_filter += 1
            continue
        transformed_rows.append(transformed)
        task_counts[task_name] += 1
        level_counts[str(transformed["cognitive_level"])] += 1
        label = str(transformed["metadata"][args.recipe_name]["answer_label"])
        label_counts[label] += 1

    rng = random.Random(f"lawbench-short-choice:{args.seed}")
    rng.shuffle(transformed_rows)

    meta = {
        "recipe_name": args.recipe_name,
        "input_train": portable_path(input_train),
        "output_train": portable_path(args.output_train),
        "output_meta": portable_path(args.output_meta),
        "seed": int(args.seed),
        "selected_task_name_filters": sorted(allowed_task_names),
        "selected_row_count": len(transformed_rows),
        "selected_task_counts": dict(sorted(task_counts.items())),
        "selected_cognitive_level_counts": dict(sorted(level_counts.items())),
        "selected_answer_label_counts": dict(sorted(label_counts.items())),
        "skipped_not_single_choice_rows": skipped_not_single_choice,
        "skipped_unparseable_rows": skipped_unparseable,
        "skipped_task_name_filter_rows": skipped_task_name_filter,
        "notes": [
            "Rows come from the canonical train manifest and preserve the original example_id/task fields.",
            "Only prompts that look like single-choice legal questions and have a parseable leading answer label are kept.",
            "Prompt instructions are rewritten to require a strict [正确答案]X<eoa> response with no explanation.",
        ],
    }
    return transformed_rows, meta


def main() -> int:
    args = parse_args()
    transformed_rows, meta = build_short_choice_rows(args)
    output_train = resolve_experiment_path(args.output_train)
    output_meta = resolve_experiment_path(args.output_meta)
    write_jsonl(output_train, transformed_rows)
    write_json(output_meta, meta)
    print(
        "short_choice_manifest "
        f"rows={meta['selected_row_count']} "
        f"recipe={meta['recipe_name']} "
        f"output={portable_path(output_train)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
