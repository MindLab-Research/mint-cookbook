#!/usr/bin/env python3
"""Materialize local pairwise DPO data for the tinker preference lineup."""

from __future__ import annotations

import json
import random
import re
import hashlib
from pathlib import Path
from typing import Any

from datasets import load_dataset


EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = EXPERIMENT_DIR / "data"
SMOKE_ROWS = 32
ULTRAFEEDBACK_EVAL_ROWS = 1024
ULTRAFEEDBACK_SHUFFLE_SEED = 0
WHITESPACE_RE = re.compile(r"\s+")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def assistant_message(text: str) -> list[dict[str, str]]:
    content = str(text).strip()
    if not content:
        return []
    return [{"role": "assistant", "content": content}]


def normalize_text(text: str) -> str:
    return WHITESPACE_RE.sub(" ", str(text)).strip().lower()


def normalize_context_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for message in messages:
        role = str(message.get("role") or "user").strip()
        content = str(message.get("content") or "").strip()
        if role and content:
            normalized.append({"role": role, "content": content})
    return normalized


def build_prompt_fingerprint(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(
        [{"role": msg["role"], "content": normalize_text(msg["content"])} for msg in messages],
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def filter_prompt_overlap(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    eval_prompt_fingerprints = {build_prompt_fingerprint(row["messages"]) for row in eval_rows}
    filtered_rows = [
        row for row in train_rows if build_prompt_fingerprint(row["messages"]) not in eval_prompt_fingerprints
    ]
    removed = len(train_rows) - len(filtered_rows)
    return filtered_rows, removed


def parse_hhh_transcript_messages(text: str) -> list[dict[str, str]]:
    raw = str(text).strip()
    parts = re.split(r"(Human:|Assistant:)", raw)
    if parts and not parts[0].strip():
        parts = parts[1:]
    messages: list[dict[str, str]] = []
    for index in range(0, len(parts), 2):
        if index + 1 >= len(parts):
            continue
        delimiter = str(parts[index]).strip()
        content = str(parts[index + 1]).strip()
        if not content:
            continue
        if delimiter == "Human:":
            messages.append({"role": "user", "content": content})
        elif delimiter == "Assistant:":
            messages.append({"role": "assistant", "content": content})
    return messages


def build_hhh_pairs(split: str) -> list[dict[str, Any]]:
    dataset = load_dataset("Anthropic/hh-rlhf", split=split)
    rows: list[dict[str, Any]] = []
    skipped = 0
    for index, item in enumerate(dataset):
        chosen_messages = parse_hhh_transcript_messages(item["chosen"])
        rejected_messages = parse_hhh_transcript_messages(item["rejected"])
        if len(chosen_messages) != len(rejected_messages):
            skipped += 1
            continue
        matches = [
            chosen_message == rejected_message
            for chosen_message, rejected_message in zip(chosen_messages, rejected_messages, strict=True)
        ]
        if matches != [True] * (len(matches) - 1) + [False]:
            skipped += 1
            continue
        messages = chosen_messages[:-1]
        chosen = [chosen_messages[-1]]
        rejected = [rejected_messages[-1]]
        if not messages or not chosen or not rejected:
            skipped += 1
            continue
        rows.append(
            {
                "pair_id": f"hhh-{split}-{index:06d}",
                "messages": messages,
                "chosen": chosen,
                "rejected": rejected,
                "group_id": f"hhh-{split}-{index:06d}",
                "source": "hhh",
                "metadata": {"upstream_split": split},
            }
        )
    print(json.dumps({"family": "hhh", "split": split, "kept": len(rows), "skipped": skipped}))
    return rows


def build_helpsteer3_pairs(split: str) -> list[dict[str, Any]]:
    dataset = load_dataset("nvidia/HelpSteer3", "preference", split=split)
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(dataset):
        pref = int(item["overall_preference"])
        if pref == 0:
            continue
        chosen_text = item["response1"] if pref < 0 else item["response2"]
        rejected_text = item["response2"] if pref < 0 else item["response1"]
        messages = normalize_context_messages(item["context"])
        chosen = assistant_message(chosen_text)
        rejected = assistant_message(rejected_text)
        if not messages or not chosen or not rejected:
            continue
        rows.append(
            {
                "pair_id": f"helpsteer3-{split}-{index:06d}",
                "messages": messages,
                "chosen": chosen,
                "rejected": rejected,
                "group_id": f"helpsteer3-{split}-{index:06d}",
                "source": "helpsteer3",
                "metadata": {
                    "upstream_split": split,
                    "domain": item.get("domain"),
                    "language": item.get("language"),
                    "overall_preference": pref,
                },
            }
        )
    return rows


def build_ultrafeedback_pairs() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dataset = load_dataset(
        "argilla/ultrafeedback-binarized-preferences",
        split="train",
    )
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(dataset):
        instruction = str(item["instruction"]).strip()
        chosen_response = str(item["chosen_response"]).strip()
        rejected_response = str(item["rejected_response"]).strip()
        chosen = assistant_message(chosen_response)
        rejected = assistant_message(rejected_response)
        if not instruction or not chosen or not rejected:
            continue
        rows.append(
            {
                "pair_id": f"ultrafeedback-train-{index:06d}",
                "messages": [{"role": "user", "content": instruction}],
                "chosen": chosen,
                "rejected": rejected,
                "group_id": f"ultrafeedback-{index:06d}",
                "source": "ultrafeedback",
                "metadata": {
                    "upstream_split": "train",
                    "source_family": item.get("source"),
                    "chosen_model": item.get("chosen_model"),
                    "chosen_avg_rating": item.get("chosen_avg_rating"),
                    "rejected_avg_rating": item.get("rejected_avg_rating"),
                },
            }
        )
    rng = random.Random(ULTRAFEEDBACK_SHUFFLE_SEED)
    rng.shuffle(rows)
    eval_rows = rows[:ULTRAFEEDBACK_EVAL_ROWS]
    train_rows = rows[ULTRAFEEDBACK_EVAL_ROWS:]
    return train_rows, eval_rows


def write_family_rows(
    *,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    family: str,
) -> None:
    write_jsonl(DATA_DIR / "train" / family / "full.jsonl", train_rows)
    write_jsonl(DATA_DIR / "train" / family / "smoke.jsonl", train_rows[:SMOKE_ROWS])
    write_jsonl(DATA_DIR / "eval" / family / "full.jsonl", eval_rows)
    write_jsonl(DATA_DIR / "eval" / family / "smoke.jsonl", eval_rows[:SMOKE_ROWS])


def main() -> int:
    hhh_train = build_hhh_pairs("train")
    hhh_eval = build_hhh_pairs("test")
    helpsteer3_train = build_helpsteer3_pairs("train")
    helpsteer3_eval = build_helpsteer3_pairs("validation")
    ultrafeedback_train, ultrafeedback_eval = build_ultrafeedback_pairs()

    write_family_rows(train_rows=hhh_train, eval_rows=hhh_eval, family="hhh")
    write_family_rows(
        train_rows=helpsteer3_train,
        eval_rows=helpsteer3_eval,
        family="helpsteer3",
    )
    write_family_rows(
        train_rows=ultrafeedback_train,
        eval_rows=ultrafeedback_eval,
        family="ultrafeedback",
    )

    all_eval_rows = [*hhh_eval, *helpsteer3_eval, *ultrafeedback_eval]
    raw_mix_train = [*hhh_train, *helpsteer3_train, *ultrafeedback_train]
    mix_train, mix_removed_for_eval_overlap = filter_prompt_overlap(raw_mix_train, all_eval_rows)
    write_jsonl(DATA_DIR / "train" / "mix" / "full.jsonl", mix_train)
    write_jsonl(DATA_DIR / "train" / "mix" / "smoke.jsonl", mix_train[:SMOKE_ROWS])

    summary = {
        "hhh_train": len(hhh_train),
        "hhh_eval": len(hhh_eval),
        "helpsteer3_train": len(helpsteer3_train),
        "helpsteer3_eval": len(helpsteer3_eval),
        "ultrafeedback_train": len(ultrafeedback_train),
        "ultrafeedback_eval": len(ultrafeedback_eval),
        "mix_train_raw": len(raw_mix_train),
        "mix_train": len(mix_train),
        "mix_removed_for_eval_prompt_overlap": mix_removed_for_eval_overlap,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
