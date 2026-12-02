# Data layout

This experiment keeps one canonical local pair format, but uses a
dataset-family directory layout because it reproduces the tinker-cookbook DPO
dataset lineup instead of one single corpus.

Materialized train artifacts:

- `data/train/hhh/full.jsonl`
- `data/train/helpsteer3/full.jsonl`
- `data/train/ultrafeedback/full.jsonl`
- `data/train/mix/full.jsonl`
- matching `smoke.jsonl` files under each directory

Materialized eval artifacts:

- `data/eval/hhh/full.jsonl`
- `data/eval/helpsteer3/full.jsonl`
- `data/eval/ultrafeedback/full.jsonl`
- matching `smoke.jsonl` files under each directory

Checked-in placeholder family (not materialized):

- `data/train/mock/full.jsonl`, `data/train/mock/smoke.jsonl`
- `data/eval/mock/full.jsonl`, `data/eval/mock/smoke.jsonl`
- hand-written pairs with `source: scaffold_placeholder`, committed directly so
  `--dry-run` and schema checks work right after checkout. The materializer does
  not touch this family, and `mock` runs are never reportable benchmark results.

Builder and provenance files:

- `data/build_tinker_preference_data.py`
- `data/sources.yaml`

Run the local materializer after checkout:

```bash
uv run python data/build_tinker_preference_data.py
```

Current split policy:

- `hhh`: train from upstream `train`, eval from upstream `test`, with the same Human/Assistant conversation parse used by the official tinker builder
- `helpsteer3`: train from upstream `train`, eval from upstream `validation`
- `ultrafeedback`: train/eval split created locally because upstream exposes only `train`, using the official `shuffle(seed=0)` then `take(1024)` holdout pattern
- `mix`: concatenated train file across all three families after removing any train row whose normalized prompt overlaps any held-out eval-family prompt
- `mock`: hand-written `scaffold_placeholder` pairs, committed (not materialized), for credential-free schema/dry-run checks only

Use `--eval-data data/eval/<family>/smoke.jsonl` for dry-run validation and
`--eval-data data/eval/<family>/full.jsonl` for held-out eval. The runtime
stays CLI-driven; `train.py` does not auto-switch dataset families.
