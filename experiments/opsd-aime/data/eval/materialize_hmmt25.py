#!/usr/bin/env python3
"""Materialize the local HMMT25 eval manifest from the MathArena dataset.

Resolution order for the upstream parquet:
1. explicit ``--input <path>`` (file or directory of parquet shards)
2. the local Hugging Face cache (``HF_HOME`` or ``~/.cache/huggingface``)
3. a direct ``load_dataset("MathArena/hmmt_feb_2025")`` download
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pyarrow.parquet as pq


EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_PATH = EVAL_DIR / "hmmt25.jsonl"
DATASET_REPO = "datasets--MathArena--hmmt_feb_2025"
DATASET_ID = "MathArena/hmmt_feb_2025"


def hf_hub_cache_root() -> Path:
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def load_rows(input_path: str) -> list[dict[str, object]]:
    if input_path:
        table = pq.read_table(input_path)
        return table.to_pylist()
    # Resolve from the local HF cache snapshot if present.
    snapshot_root = hf_hub_cache_root() / DATASET_REPO / "snapshots"
    if snapshot_root.exists():
        snapshots = sorted(p for p in snapshot_root.iterdir() if p.is_dir())
        if snapshots:
            parquets = sorted(snapshots[-1].rglob("*.parquet"))
            if parquets:
                return pq.read_table(parquets[0]).to_pylist()
    # Last resort: download via datasets.
    from datasets import load_dataset

    dataset = load_dataset(DATASET_ID)
    split = next(iter(dataset.values()))
    return list(split)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="",
        help=(
            "Path to the HMMT25 parquet file or shard directory. If omitted, the helper "
            "resolves the dataset from the local Hugging Face cache or downloads it."
        ),
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="Output manifest path.")
    args = parser.parse_args()

    rows = load_rows(args.input)
    output_path = Path(args.output)
    output_rows: list[dict[str, object]] = []
    for row in rows:
        problem_idx = int(row["problem_idx"])
        answer = str(row["answer"]).strip()
        problem = str(row["problem"]).strip()
        problem_types = list(row.get("problem_type") or [])
        if not problem or not answer:
            raise RuntimeError(f"HMMT25 row {problem_idx} is missing problem or answer")
        output_rows.append(
            {
                "ID": f"HMMT25-{problem_idx:02d}",
                "Problem": problem,
                "Answer": answer,
                "source": "MathArena/hmmt_feb_2025",
                "problem_type": problem_types,
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(output_rows)} rows to {output_path}")


if __name__ == "__main__":
    main()
