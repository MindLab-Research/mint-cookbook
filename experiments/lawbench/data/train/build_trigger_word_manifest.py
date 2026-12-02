#!/usr/bin/env python3
"""Build a trigger-word extraction supplement from event-trigger train rows."""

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
DEFAULT_OUTPUT_TRAIN = "data/train/trigger_words_v1.jsonl"
DEFAULT_OUTPUT_META = "data/train/trigger_words_v1.meta.json"
DEFAULT_RECIPE_NAME = "trigger_words_v1"
DEFAULT_PROMPT_STYLE = "source-clean"
DEFAULT_MIN_TRIGGER_COUNT = 1
DEFAULT_MAX_TRIGGER_COUNT = 5
DEFAULT_MAX_PROMPT_CHARS = 500
DEFAULT_MAX_SENTENCE_CHARS = 180
REQUIRED_KEYS = ("example_id", "task_name", "cognitive_level", "prompt", "assistant_text")
SYSTEM_LINE_RE = re.compile(r"^You are a Chinese legal assistant\.$")
ANSWER_LINE_RE = re.compile(r"^Answer:\s*$", re.IGNORECASE)
TRIGGER_PROMPT_RE = re.compile(r"触发词")
EVENT_TYPE_PROMPT_RE = re.compile(r"事件类型")
BRACKET_PAIR_RE = re.compile(r'\[\s*"?([^",\]\n]+?)"?\s*,\s*"?([^\]\n]+?)"?\s*\]')
BULLET_PAIR_RE = re.compile(
    r"触发词[：:]\s*(.*?)\s*[；;]\s*类型[：:]\s*(.*?)(?=(?:\s*[-#]\s*触发词[：:])|$)"
)
TRIGGER_WORD_PROMPT_PREFIX = (
    "请阅读下面的法律文本，只输出触发所列事件的词，并用分号隔开，"
    "例如“查扣;退给”。不要解释，不要输出事件类型。"
)
OFFICIAL_TRIGGER_WORD_PROMPT_TEMPLATE = (
    "下面是一句法律文本，请判断这句文本中的哪些词触发了下列一个或多个事件，"
    "事件包括：{event_types}。请直接给出触发事件的词，用分号隔开，"
    "例如“法医鉴定;骨折”。请你严格按照这个格式回答。句子：\n{sentence}"
)
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[。！？；;])")
CLAUSE_BOUNDARY_RE = re.compile(r"(?<=[，,])")
INSTRUCTION_LINE_PREFIXES = (
    "请识别出以下法律案件中的所有事件触发词",
    "请识别出以下案件所有的事件触发词",
    "请识别出该法律案件中的所有事件触发词",
    "给出事件触发词和对应的事件类型",
    "以上是一起案件，请识别出所有的事件触发词和事件类型",
    "请给出所有的事件触发词和对应的事件类型",
    "通过[触发词, 事件类型]的格式回答",
    "请用JSON数组输出结果",
    "例如",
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
        help="Output path for the trigger-word supplement.",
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
        "--prompt-style",
        choices=("source-clean", "official-short"),
        default=DEFAULT_PROMPT_STYLE,
        help=(
            "How to rewrite matched rows. `source-clean` preserves the source case text under a "
            "short trigger-word instruction; `official-short` rebuilds the prompt into an "
            "official-LawBench-like single-sentence trigger-word task."
        ),
    )
    parser.add_argument(
        "--min-trigger-count",
        type=int,
        default=DEFAULT_MIN_TRIGGER_COUNT,
        help=(
            "Keep only rows whose rewritten trigger-word target count is at least this value. "
            f"Default: {DEFAULT_MIN_TRIGGER_COUNT}."
        ),
    )
    parser.add_argument(
        "--source-task-name-filter",
        action="append",
        default=[],
        help=(
            "Optional source task_name filter applied before prompt rewriting. Repeat to keep only "
            "selected source task_name values."
        ),
    )
    parser.add_argument(
        "--source-cognitive-level-filter",
        action="append",
        default=[],
        help=(
            "Optional source cognitive_level filter applied before prompt rewriting. Repeat to keep only "
            "selected source cognitive levels."
        ),
    )
    parser.add_argument(
        "--source-answer-length-bucket-filter",
        action="append",
        choices=("short", "medium", "long"),
        default=[],
        help=(
            "Optional source assistant_text length bucket filter applied before prompt rewriting. "
            "Buckets use short<=128, medium<=384, long>384."
        ),
    )
    parser.add_argument(
        "--max-trigger-count",
        type=int,
        default=DEFAULT_MAX_TRIGGER_COUNT,
        help=(
            "Keep only rows whose parsed trigger-word target count is between 1 and this value. "
            f"Default: {DEFAULT_MAX_TRIGGER_COUNT}."
        ),
    )
    parser.add_argument(
        "--max-prompt-chars",
        type=int,
        default=DEFAULT_MAX_PROMPT_CHARS,
        help=(
            "Keep only rows whose source prompt length is at most this many characters. "
            f"Default: {DEFAULT_MAX_PROMPT_CHARS}."
        ),
    )
    parser.add_argument(
        "--max-sentence-chars",
        type=int,
        default=DEFAULT_MAX_SENTENCE_CHARS,
        help=(
            "When --prompt-style=official-short, keep only rewritten case snippets whose "
            f"sentence length is at most this many characters. Default: {DEFAULT_MAX_SENTENCE_CHARS}."
        ),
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
            "Optional suffix appended to each selected example_id after rewriting. "
            "Use this when you want transformed rows to append as new training examples "
            "instead of replacing source rows in a later composite manifest."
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
    metadata = row.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise DataError(f"Row {line_number} has non-object metadata.")


def is_trigger_prompt(prompt: str) -> bool:
    return bool(TRIGGER_PROMPT_RE.search(prompt) and EVENT_TYPE_PROMPT_RE.search(prompt))


def should_drop_source_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    return bool(SYSTEM_LINE_RE.match(stripped) or ANSWER_LINE_RE.match(stripped))


def clean_source_prompt(prompt: str) -> str:
    lines = [line.rstrip() for line in prompt.replace("\r\n", "\n").split("\n")]
    kept_lines = [line for line in lines if not should_drop_source_line(line)]
    while kept_lines and not kept_lines[0].strip():
        kept_lines.pop(0)
    while kept_lines and not kept_lines[-1].strip():
        kept_lines.pop()
    body = "\n".join(kept_lines).strip()
    if not body:
        raise DataError("Trigger-word transform produced an empty prompt body.")
    return body


def unique_preserving_order(items: list[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output


def get_answer_length_bucket(answer_text: str) -> str:
    length = len(answer_text)
    if length <= 128:
        return "short"
    if length <= 384:
        return "medium"
    return "long"


def parse_trigger_pairs(assistant_text: str) -> tuple[list[tuple[str, str]], str | None]:
    pairs: list[tuple[str, str]] = []
    format_type: str | None = None
    for trigger_word, event_type in BRACKET_PAIR_RE.findall(assistant_text):
        format_type = format_type or "bracket"
        pairs.append((trigger_word.strip(), event_type.strip().strip('"“”')))
    flattened = assistant_text.replace("\r\n", "\n").replace("\n", " ")
    for trigger_word, event_type in BULLET_PAIR_RE.findall(flattened):
        format_type = format_type or "bullet"
        pairs.append((trigger_word.strip(), event_type.strip()))
    deduped: list[tuple[str, str]] = []
    seen_trigger_words: set[str] = set()
    for trigger_word, event_type in pairs:
        cleaned_trigger = trigger_word.strip().strip('"“”[]()（）')
        cleaned_event_type = event_type.strip().strip('"“”[]()（）')
        if not cleaned_trigger or not cleaned_event_type:
            continue
        if cleaned_trigger in seen_trigger_words:
            continue
        seen_trigger_words.add(cleaned_trigger)
        deduped.append((cleaned_trigger, cleaned_event_type))
    return deduped, format_type


def is_instruction_like_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.startswith(INSTRUCTION_LINE_PREFIXES):
        return True
    if stripped.startswith("请") and "触发词" in stripped and "事件类型" in stripped:
        return True
    if stripped.startswith("以上是一起案件") and "触发词" in stripped:
        return True
    if "JSON数组" in stripped:
        return True
    if "通过[触发词, 事件类型]" in stripped:
        return True
    if "例如" in stripped and "事件触发词" in stripped:
        return True
    return False


def extract_narrative_body(prompt: str) -> str:
    lines = [line.strip() for line in prompt.replace("\r\n", "\n").split("\n")]
    kept_lines = [line for line in lines if line and not should_drop_source_line(line)]
    narrative_lines = [line for line in kept_lines if not is_instruction_like_line(line)]
    body = "".join(narrative_lines).strip()
    if body:
        return re.sub(r"\s+", "", body)
    fallback = clean_source_prompt(prompt)
    fallback_lines = [line.strip() for line in fallback.split("\n") if line.strip()]
    fallback_body = "".join(line for line in fallback_lines if not is_instruction_like_line(line)).strip()
    if fallback_body:
        return re.sub(r"\s+", "", fallback_body)
    raise DataError("Trigger-word transform could not isolate narrative case text.")


def split_text_units(text: str, boundary_re: re.Pattern[str]) -> list[str]:
    units = [segment.strip() for segment in boundary_re.split(text) if segment.strip()]
    return units or ([text.strip()] if text.strip() else [])


def iter_candidate_segments(text: str) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()

    def add_candidate(candidate: str) -> None:
        normalized = re.sub(r"\s+", "", candidate).strip()
        if not normalized or normalized in seen:
            return
        seen.add(normalized)
        candidates.append(normalized)

    sentence_units = split_text_units(text, SENTENCE_BOUNDARY_RE)
    for sentence in sentence_units:
        add_candidate(sentence)
        clause_units = split_text_units(sentence, CLAUSE_BOUNDARY_RE)
        for start in range(len(clause_units)):
            snippet = ""
            for end in range(start, min(len(clause_units), start + 4)):
                snippet += clause_units[end]
                add_candidate(snippet)
    add_candidate(text)
    return candidates


def select_official_short_candidate(
    body_text: str,
    *,
    pairs: list[tuple[str, str]],
    min_trigger_count: int,
    max_trigger_count: int,
    max_sentence_chars: int,
) -> tuple[list[tuple[str, str]], str] | None:
    best_match: tuple[tuple[int, int, int, int], list[tuple[str, str]], str] | None = None
    for candidate in iter_candidate_segments(body_text):
        if len(candidate) > max_sentence_chars:
            continue
        matched_pairs = [(trigger_word, event_type) for trigger_word, event_type in pairs if trigger_word in candidate]
        matched_pairs = [(trigger_word, event_type) for trigger_word, event_type in matched_pairs if trigger_word]
        trigger_count = len(matched_pairs)
        if trigger_count < min_trigger_count or trigger_count > max_trigger_count:
            continue
        score = (
            abs(trigger_count - 2),
            abs(len(candidate) - 62),
            len(candidate),
            -trigger_count,
        )
        if best_match is None or score < best_match[0]:
            best_match = (score, matched_pairs, candidate)
    if best_match is None:
        return None
    return best_match[1], best_match[2]


def build_official_short_prompt(event_types: list[str], sentence: str) -> str:
    return OFFICIAL_TRIGGER_WORD_PROMPT_TEMPLATE.format(
        event_types=",".join(event_types),
        sentence=sentence,
    )


def annotate_row(
    row: dict[str, Any],
    *,
    recipe_name: str,
    trigger_words: list[str],
    event_types: list[str],
    source_answer_format: str,
    selection_policy: str,
    prompt_style: str,
    source_trigger_word_count: int,
    selected_sentence_chars: int | None,
) -> dict[str, Any]:
    output = dict(row)
    metadata = dict(row.get("metadata") or {})
    metadata[recipe_name] = {
        "selection_policy": selection_policy,
        "prompt_style": prompt_style,
        "trigger_word_count": len(trigger_words),
        "trigger_words": trigger_words,
        "event_types": event_types,
        "source_trigger_word_count": source_trigger_word_count,
        "selected_sentence_chars": selected_sentence_chars,
        "source_answer_format": source_answer_format,
    }
    output["metadata"] = metadata
    return output


def transform_row(
    row: dict[str, Any],
    *,
    recipe_name: str,
    prompt_style: str,
    min_trigger_count: int,
    max_trigger_count: int,
    max_sentence_chars: int,
) -> tuple[dict[str, Any], str] | tuple[None, str]:
    prompt = str(row["prompt"])
    if not is_trigger_prompt(prompt):
        return None, "not-trigger"
    pairs, source_answer_format = parse_trigger_pairs(str(row["assistant_text"]))
    if not pairs or source_answer_format is None:
        return None, "unparseable"
    if prompt_style == "source-clean":
        trigger_words = [trigger_word for trigger_word, _event_type in pairs]
        event_types = unique_preserving_order([event_type for _trigger_word, event_type in pairs])
        output = annotate_row(
            row,
            recipe_name=recipe_name,
            trigger_words=trigger_words,
            event_types=event_types,
            source_answer_format=source_answer_format,
            selection_policy="trigger-word-semicolon",
            prompt_style=prompt_style,
            source_trigger_word_count=len(trigger_words),
            selected_sentence_chars=None,
        )
        output["prompt"] = f"{TRIGGER_WORD_PROMPT_PREFIX}\n{clean_source_prompt(prompt)}"
        output["assistant_text"] = ";".join(trigger_words)
        return output, source_answer_format

    body_text = extract_narrative_body(prompt)
    selected = select_official_short_candidate(
        body_text,
        pairs=pairs,
        min_trigger_count=min_trigger_count,
        max_trigger_count=max_trigger_count,
        max_sentence_chars=max_sentence_chars,
    )
    if selected is None:
        return None, "rewrite-mismatch"
    selected_pairs, selected_sentence = selected
    trigger_words = [trigger_word for trigger_word, _event_type in selected_pairs]
    event_types = unique_preserving_order([event_type for _trigger_word, event_type in selected_pairs])
    output = annotate_row(
        row,
        recipe_name=recipe_name,
        trigger_words=trigger_words,
        event_types=event_types,
        source_answer_format=source_answer_format,
        selection_policy="trigger-word-official-short",
        prompt_style=prompt_style,
        source_trigger_word_count=len(pairs),
        selected_sentence_chars=len(selected_sentence),
    )
    output["prompt"] = build_official_short_prompt(event_types, selected_sentence)
    output["assistant_text"] = ";".join(trigger_words)
    return output, source_answer_format


def build_trigger_word_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if args.min_trigger_count <= 0:
        raise DataError("--min-trigger-count must be positive.")
    if args.max_trigger_count <= 0:
        raise DataError("--max-trigger-count must be positive.")
    if args.min_trigger_count > args.max_trigger_count:
        raise DataError("--min-trigger-count may not exceed --max-trigger-count.")
    if args.max_prompt_chars <= 0:
        raise DataError("--max-prompt-chars must be positive.")
    if args.max_sentence_chars <= 0:
        raise DataError("--max-sentence-chars must be positive.")
    example_id_suffix = str(getattr(args, "example_id_suffix", "") or "")

    source_task_name_filters = {value.strip() for value in args.source_task_name_filter if value.strip()}
    source_cognitive_level_filters = {
        value.strip() for value in args.source_cognitive_level_filter if value.strip()
    }
    source_answer_length_bucket_filters = {
        value.strip() for value in args.source_answer_length_bucket_filter if value.strip()
    }

    input_train = resolve_experiment_path(args.input_train)
    rows = read_jsonl(input_train)
    transformed_rows: list[dict[str, Any]] = []
    task_counts: Counter[str] = Counter()
    level_counts: Counter[str] = Counter()
    trigger_count_distribution: Counter[int] = Counter()
    event_count_distribution: Counter[int] = Counter()
    source_format_counts: Counter[str] = Counter()
    prompt_char_lengths: list[int] = []
    sentence_char_lengths: list[int] = []
    skipped_not_trigger_rows = 0
    skipped_unparseable_rows = 0
    skipped_rewrite_mismatch_rows = 0
    skipped_source_task_name_rows = 0
    skipped_source_cognitive_level_rows = 0
    skipped_source_answer_length_bucket_rows = 0
    skipped_trigger_count_rows = 0
    skipped_prompt_length_rows = 0

    for line_number, row in enumerate(rows, start=1):
        validate_row(row, line_number=line_number)
        task_name = str(row["task_name"])
        cognitive_level = str(row["cognitive_level"])
        answer_length_bucket = get_answer_length_bucket(str(row["assistant_text"]))
        if source_task_name_filters and task_name not in source_task_name_filters:
            skipped_source_task_name_rows += 1
            continue
        if source_cognitive_level_filters and cognitive_level not in source_cognitive_level_filters:
            skipped_source_cognitive_level_rows += 1
            continue
        if (
            source_answer_length_bucket_filters
            and answer_length_bucket not in source_answer_length_bucket_filters
        ):
            skipped_source_answer_length_bucket_rows += 1
            continue
        prompt = str(row["prompt"])
        if not is_trigger_prompt(prompt):
            skipped_not_trigger_rows += 1
            continue
        output_row, transform_detail = transform_row(
            row,
            recipe_name=args.recipe_name,
            prompt_style=args.prompt_style,
            min_trigger_count=args.min_trigger_count,
            max_trigger_count=args.max_trigger_count,
            max_sentence_chars=args.max_sentence_chars,
        )
        if output_row is None:
            if transform_detail == "rewrite-mismatch":
                skipped_rewrite_mismatch_rows += 1
                continue
            skipped_unparseable_rows += 1
            continue
        source_answer_format = transform_detail
        trigger_word_count = int(output_row["metadata"][args.recipe_name]["trigger_word_count"])
        if trigger_word_count < args.min_trigger_count or trigger_word_count > args.max_trigger_count:
            skipped_trigger_count_rows += 1
            continue
        if args.prompt_style == "source-clean" and len(prompt) > args.max_prompt_chars:
            skipped_prompt_length_rows += 1
            continue
        if example_id_suffix:
            source_example_id = str(output_row["example_id"])
            output_row["example_id"] = f"{source_example_id}{example_id_suffix}"
            output_row["metadata"][args.recipe_name]["source_example_id"] = source_example_id
            output_row["metadata"][args.recipe_name]["example_id_suffix"] = example_id_suffix
        transformed_rows.append(output_row)
        task_counts[str(output_row["task_name"])] += 1
        level_counts[str(output_row["cognitive_level"])] += 1
        trigger_count_distribution[trigger_word_count] += 1
        event_count_distribution[len(output_row["metadata"][args.recipe_name]["event_types"])] += 1
        source_format_counts[source_answer_format] += 1
        prompt_char_lengths.append(len(str(output_row["prompt"])))
        selected_sentence_chars = output_row["metadata"][args.recipe_name]["selected_sentence_chars"]
        if selected_sentence_chars is not None:
            sentence_char_lengths.append(int(selected_sentence_chars))

    rng = random.Random(f"lawbench-trigger-words:{args.seed}")
    rng.shuffle(transformed_rows)

    meta = {
        "recipe_name": args.recipe_name,
        "input_train": portable_path(input_train),
        "output_train": portable_path(args.output_train),
        "output_meta": portable_path(args.output_meta),
        "prompt_style": args.prompt_style,
        "min_trigger_count": int(args.min_trigger_count),
        "max_trigger_count": int(args.max_trigger_count),
        "max_prompt_chars": int(args.max_prompt_chars),
        "max_sentence_chars": int(args.max_sentence_chars),
        "source_task_name_filters": sorted(source_task_name_filters),
        "source_cognitive_level_filters": sorted(source_cognitive_level_filters),
        "source_answer_length_bucket_filters": sorted(source_answer_length_bucket_filters),
        "seed": int(args.seed),
        "example_id_suffix": example_id_suffix,
        "selected_row_count": len(transformed_rows),
        "selected_task_counts": dict(sorted(task_counts.items())),
        "selected_cognitive_level_counts": dict(sorted(level_counts.items())),
        "selected_trigger_count_distribution": {
            str(trigger_count): count
            for trigger_count, count in sorted(trigger_count_distribution.items())
        },
        "selected_event_count_distribution": {
            str(event_count): count
            for event_count, count in sorted(event_count_distribution.items())
        },
        "selected_source_answer_format_counts": dict(sorted(source_format_counts.items())),
        "selected_prompt_char_stats": {
            "min": min(prompt_char_lengths) if prompt_char_lengths else 0,
            "max": max(prompt_char_lengths) if prompt_char_lengths else 0,
            "avg": round(sum(prompt_char_lengths) / len(prompt_char_lengths), 1)
            if prompt_char_lengths
            else 0.0,
        },
        "selected_sentence_char_stats": {
            "min": min(sentence_char_lengths) if sentence_char_lengths else 0,
            "max": max(sentence_char_lengths) if sentence_char_lengths else 0,
            "avg": round(sum(sentence_char_lengths) / len(sentence_char_lengths), 1)
            if sentence_char_lengths
            else 0.0,
        },
        "skipped_not_trigger_rows": skipped_not_trigger_rows,
        "skipped_unparseable_rows": skipped_unparseable_rows,
        "skipped_rewrite_mismatch_rows": skipped_rewrite_mismatch_rows,
        "skipped_source_task_name_rows": skipped_source_task_name_rows,
        "skipped_source_cognitive_level_rows": skipped_source_cognitive_level_rows,
        "skipped_source_answer_length_bucket_rows": skipped_source_answer_length_bucket_rows,
        "skipped_trigger_count_rows": skipped_trigger_count_rows,
        "skipped_prompt_length_rows": skipped_prompt_length_rows,
        "notes": [
            (
                "Rows come from the canonical train manifest and preserve the original task fields; "
                "example_id values are preserved unless --example-id-suffix is set."
            ),
            "This supplement rewrites event-trigger extraction rows into semicolon-separated trigger-word-only supervision.",
            "The default selection keeps shorter source prompts and small trigger sets to stay closer to LawBench task 2-10.",
            (
                "With --prompt-style=official-short, rows are rewritten into an official-LawBench-like "
                "single-sentence trigger-word prompt using only trigger words that appear in the selected snippet."
            ),
        ],
    }
    return transformed_rows, meta


def main() -> int:
    args = parse_args()
    transformed_rows, meta = build_trigger_word_rows(args)
    output_train = resolve_experiment_path(args.output_train)
    output_meta = resolve_experiment_path(args.output_meta)
    write_jsonl(output_train, transformed_rows)
    write_json(output_meta, meta)
    print(
        "trigger_word_manifest "
        f"rows={meta['selected_row_count']} "
        f"formats={meta['selected_source_answer_format_counts']} "
        f"output={portable_path(output_train)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
