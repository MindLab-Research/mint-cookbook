# autoresearch — gpqa_diamond_grpo

`autoresearch.sh` is the canonical automation wrapper for this experiment.
It runs the same entrypoint documented in `README.md`; it adds no logic of its
own beyond picking a run directory and echoing the exit status.

## What it runs

1. `uv run train.py --dry-run --eval-data data/eval/smoke.csv`
   — credential-free validation of the data, prompt, and scorer wiring.
2. `uv run train.py --eval-only --eval-data data/eval/full.csv --eval-limit 0`
   — the frozen benchmark baseline on a fresh sampler (no training).
3. `uv run train.py --train-data data/train/full.csv --eval-data data/eval/full.csv`
   — GRPO training followed by the same frozen benchmark eval.

Each stage writes into its own `artifacts/runs/<mode>-.../` directory so the
evidence bundles stay separable.

## Which eval path is used where

| Stage | Eval data | Purpose |
| --- | --- | --- |
| dry run | `data/eval/smoke.csv` | wiring validation only |
| baseline | `data/eval/full.csv` | reportable base number |
| periodic (inside training) | `data/eval/full.csv` when `--eval-every-steps > 0` | train-time trend |
| final (inside training) | `data/eval/full.csv` | reportable trained number |

There is no separate smoke *training* dataset: the RL loop reuses the same
198 rows cyclically, so a smoke training run is just the full run with
`--groups-per-batch 8 --group-size 4` and a small `--grpo-steps`.

## Rerunning a checkpoint

`run.json` records `sampler_path`; rerun the frozen benchmark against it with:

```bash
uv run train.py --eval-only \
  --base-model '<sampler_path>' \
  --eval-data data/eval/full.csv
```

## Environment

Set `MINT_BASE_URL` and `MINT_API_KEY` in `.env` (copied from
`../../.env.example`) or export them in the shell.
