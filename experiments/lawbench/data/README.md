# LawBench data guide

This directory owns the stable local data contract for `experiments/lawbench/`.
Train-side and eval-side artifacts stay separate under `data/train/` and `data/eval/`.
Checked benchmark claims come only from the eval-side full manifest; train-side variants are local SFT inputs and search aids.

Goal hierarchy for the eval artifacts:

- reportable benchmark target: `data/eval/full.jsonl`
- maintained search proxy: `data/eval/train_eval_1000.jsonl`
- optional cheap prescreen: `data/eval/train_eval_200.jsonl`

For artifact provenance, builder ownership, and the complete manifest registry, see `data/sources.yaml`.
For checked benchmark outcomes, see `../autoresearch_registry.md`.
For attempt outcomes, see `../autoresearch_registry.md`.

## Eval side

Managed eval artifacts:

- `data/eval/raw/lawbench-official/` - upstream raw `<task_id>.json` snapshot
- `data/eval/full.jsonl` - canonical full benchmark manifest
- `data/eval/smoke.jsonl` - fixed 5-task smoke slice for local validation
- `data/eval/train_eval_1000.jsonl` - maintained 1000-row balanced eval slice for proxy trend checks
- `data/eval/train_eval_200.jsonl` - optional 200-row balanced eval slice for cheap prescreen checks only

Materialize them with:

```bash
cd experiments/lawbench
uv sync
uv run --no-sync data/eval/download_eval_raw.py --output-dir data/eval/raw/lawbench-official
uv run --no-sync data/eval/build_eval_manifest.py --official-data-dir data/eval/raw/lawbench-official
uv run --no-sync data/eval/build_eval_manifest.py \
  --official-data-dir data/eval/raw/lawbench-official \
  --smoke \
  --output-eval data/eval/smoke.jsonl \
  --output-meta data/eval/smoke.meta.json
uv run --no-sync data/eval/build_train_eval_manifest.py \
  --input-eval data/eval/full.jsonl \
  --output-eval data/eval/train_eval_1000.jsonl \
  --output-meta data/eval/train_eval_1000.meta.json
uv run --no-sync data/eval/build_train_eval_manifest.py \
  --input-eval data/eval/full.jsonl \
  --output-eval data/eval/train_eval_200.jsonl \
  --output-meta data/eval/train_eval_200.meta.json \
  --rows-per-task 10
```

Canonical explicit eval-data commands:

- `uv run train.py --dry-run --eval-data data/eval/smoke.jsonl`
- `uv run train.py --eval-only --eval-data data/eval/full.jsonl`

Rules:

- `data/eval/full.jsonl` is the only reportable benchmark manifest.
- `data/eval/train_eval_1000.jsonl` is proxy-search evidence only.
- `data/eval/train_eval_200.jsonl` is cheap prescreen evidence only.
- `eval/metrics.json` produced from smoke or proxy manifests does not replace `data/eval/full.jsonl`.

## Train side

Managed train artifacts:

- `data/train/raw/disc-law-sft/` - raw `DISC-Law-SFT` snapshot
- `data/train/full.jsonl` - canonical full train artifact
- `data/train/smoke.jsonl` - checked-in smoke train slice for fast local validation
- `data/train/v1_base_reweighted.jsonl` through `data/train/v7_trigger_words_plus_reading.jsonl` - canonical versioned train manifests for the autoresearch story
- `data/train/v25_legal_consultation_basis.jsonl` - merged legal-consultation-basis composite for the latest autoresearch attempt
- historical aliases `data/train/base_reweighted.jsonl` and `data/train/reweighted_v*.jsonl` remain only for older artifacts and compatibility
- `data/train/document_corrections_v1.jsonl`, `data/train/marriage_disputes_v2.jsonl`, `data/train/trigger_words_v7.jsonl`, `data/train/legal_qa_choice_v1.jsonl`, `data/train/reading_comprehension_v1.jsonl` - task-targeted supplements

Materialize the canonical full train artifact with:

```bash
cd experiments/lawbench
uv run --no-sync data/train/download_train_raw.py --output-dir data/train/raw/disc-law-sft
uv run --no-sync data/train/build_train_manifest.py \
  --source data/train/raw/disc-law-sft/DISC-Law-SFT-Pair.jsonl \
  --source data/train/raw/disc-law-sft/DISC-Law-SFT-Pair-QA-released.jsonl \
  --source data/train/raw/disc-law-sft/DISC-Law-SFT-Triplet-released.jsonl \
  --source data/train/raw/disc-law-sft/DISC-Law-SFT-Triplet-QA-released.jsonl \
  --output-train data/train/full.jsonl \
  --output-meta data/train/full.meta.json
```

Canonical derived-train examples:

```bash
# v1: explicit foundation-stage reweighted base with per-task budget control
uv run --no-sync data/train/build_reweighted_manifest.py \
  --input-train data/train/full.jsonl \
  --output-train data/train/v1_base_reweighted.jsonl \
  --output-meta data/train/v1_base_reweighted.meta.json \
  --recipe-name v1_base_reweighted

# v2: add the document-correction overlay on top of v1
uv run --no-sync data/train/build_composite_manifest.py \
  --input-train data/train/v1_base_reweighted.jsonl \
  --input-train data/train/document_corrections_v1.jsonl \
  --output-train data/train/v2_document_corrections.jsonl \
  --output-meta data/train/v2_document_corrections.meta.json \
  --recipe-name v2_document_corrections

# Later canonical versions continue the same monotonic story
# v3: v1 + doc_corrections + marriage_disputes_v2 -> data/train/v3_marriage_disputes.jsonl
# v4: v1 + trigger_words_v7 -> data/train/v4_trigger_words.jsonl
# v5: v1 + legal_qa_choice_v1 (replace-only) -> data/train/v5_legal_qa_choice.jsonl
# v6: v5 + reading_comprehension_v1 -> data/train/v6_reading_comprehension.jsonl
# v25: v22_weighted_aligned + legal_consultation_basis_v1 -> data/train/v25_legal_consultation_basis.jsonl
```

Derived-train families:

- task-targeted supplements are built by `build_trigger_word_manifest.py`, `build_marriage_dispute_manifest.py`, `build_reading_comprehension_manifest.py`, `build_document_correction_manifest.py`, and `build_short_choice_manifest.py`
- canonical research-version manifests under `data/train/v*.jsonl` are built by `build_reweighted_manifest.py` for the foundation stage and `build_composite_manifest.py` for later overlays, both merging by documented recipe order and `example_id` behavior
- `data/train/build_legal_consultation_basis_manifest.py` builds the high-confidence legal-consultation basis supplement, which is intended to be merged into a larger composite rather than trained standalone at batch size 256

Use `data/sources.yaml` as the machine-readable registry for the complete artifact list, builder ownership, and provenance details.

## Data rules

- `data/train/full.jsonl` and `data/eval/full.jsonl` are separate local artifacts with separate raw snapshots, download scripts, and builders.
- Keep eval-side `example_id` values disjoint from train-side `example_id` values; overlap checks belong to the eval/train contract, not to ad hoc experiment notes.
- `data/train/build_train_manifest.py` performs schema normalization only; it does not deduplicate train rows or filter against eval rows during train artifact generation.
- `data/eval/build_eval_manifest.py` converts the official raw task files into either the frozen full eval manifest or the fixed 5-task smoke slice.
- `data/eval/build_train_eval_manifest.py` derives proxy or prescreen eval slices from the frozen full eval manifest.
- Once benchmark profiling starts, keep `data/eval/full.jsonl` frozen unless the benchmark contract itself changes.
- Recipe outcomes and promotion decisions do not belong in this file; put them in `../autoresearch_registry.md` and `../artifacts/research/`.
