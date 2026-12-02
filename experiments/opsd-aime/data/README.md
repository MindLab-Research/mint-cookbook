# Data

This experiment keeps train and eval as separate local workflows:
- `data/eval/` owns the frozen AIME 2024/2025/2026 eval artifacts plus the local HMMT25 eval copy
- `data/train/` owns OPSD training artifacts plus the local bootstrap helper

Expected local files:
- `data/eval/aime2024.jsonl` - frozen local AIME24 benchmark copy
- `data/eval/aime2025.jsonl` - frozen local AIME25 eval copy
- `data/eval/aime2026.jsonl` - frozen local AIME26 eval copy
- `data/eval/hmmt25.jsonl` - frozen local HMMT February 2025 eval copy
- `data/eval/smoke.jsonl` - one checked-in row from each AIME year for contract validation
- `data/eval/train_eval_30.jsonl` - fixed periodic-eval proxy manifest with 10 rows from each AIME year
- `data/eval/full.jsonl` - legacy AIME24 compatibility alias; new docs and wrappers should use `aime2024.jsonl`
- `data/train/smoke.jsonl` - tiny checked-in OPSD-shaped train slice
- `data/train/full.jsonl` - local full train artifact generated from the cached OpenThoughts-style OPSD snapshot

Training row shape:

```json
{"id": "...", "question": "...", "solution": "...", "answer": "...", "source": "..."}
```

Evaluation row shape:

```json
{"ID": "2024-I-1", "Problem": "...", "Answer": "204"}
```

## Build periodic proxy eval

The maintained periodic proxy manifest is checked in as:

```text
data/eval/train_eval_30.jsonl
```

It contains exactly one third of each year split: 10 rows from `aime2024.jsonl`,
10 from `aime2025.jsonl`, and 10 from `aime2026.jsonl`. Membership is fixed by
deterministic per-year seeds and is not re-sampled at runtime.

Rebuild it with:

```bash
cd experiments/opsd-aime
uv run python data/eval/build_stable_random_third.py
```

## Materialize HMMT25

The maintained HMMT25 eval copy is materialized from the locally cached
`MathArena/hmmt_feb_2025` parquet blob:

```bash
cd experiments/opsd-aime
uv run python data/eval/materialize_hmmt25.py
```

This manifest is for benchmark-side reporting only. It is not included in
`data/eval/train_eval_30.jsonl`, and it must not be averaged into the
full-AIME primary metric.

## Prepare local training data

Default bootstrap path:

```bash
cd experiments/opsd-aime
uv run python data/train/prepare_train_data.py
```

Normalize an explicit local JSON / JSONL / parquet source instead:

```bash
cd experiments/opsd-aime
uv run python data/train/prepare_train_data.py --input /path/to/upstream.jsonl
```

Useful options:

```bash
uv run python data/train/prepare_train_data.py --input /path/to/upstream.jsonl --limit 200
uv run python data/train/prepare_train_data.py --input /path/to/upstream.jsonl --dedupe-by id
uv run python data/train/prepare_train_data.py --input /path/to/upstream.jsonl --output /tmp/opsd-train.jsonl
```

The default local cache lookup uses the standard Hugging Face cache (`HF_HOME`, or `~/.cache/huggingface` when unset):

```text
<HF cache>/hub/datasets--siyanzhao--Openthoughts_math_30k_opsd/snapshots/<latest>/data/*.parquet
```

Pre-download the dataset with `huggingface-cli download siyanzhao/Openthoughts_math_30k_opsd --repo-type dataset`, or pass `--input` to point at a local copy directly.

Rows without an explicit or inferable final answer are skipped during normalization because the training contract requires every row to carry an `answer` for per-sample correctness diagnostics.
