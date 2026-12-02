#!/usr/bin/env bash
# Canonical automation wrapper for gpqa_diamond_grpo.
#
# Runs: dry-run validation -> frozen benchmark baseline -> GRPO train + eval.
# Each stage gets its own run directory so the evidence bundles stay separate.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

STAMP="$(date +%Y%m%d-%H%M%S)"
RUNS="$DIR/artifacts/runs"
mkdir -p "$RUNS"

echo "=== [1/3] dry run (no credentials required) ==="
uv run train.py --dry-run --eval-data data/eval/smoke.csv

echo
echo "=== [2/3] frozen benchmark baseline (eval-only) ==="
uv run train.py --eval-only \
  --eval-data data/eval/full.csv \
  --eval-limit 0 \
  --log-path "$RUNS/eval-only-$STAMP" \
  | tee "$RUNS/eval-only-$STAMP.console.log"

echo
echo "=== [3/3] GRPO train + frozen eval ==="
uv run train.py \
  --train-data data/train/full.csv \
  --eval-data data/eval/full.csv \
  --log-path "$RUNS/grpo-$STAMP" \
  | tee "$RUNS/grpo-$STAMP.console.log"

echo
echo "=== done: artifacts under $RUNS ==="
