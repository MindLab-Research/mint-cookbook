#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

LOG_PATH=""
ARGS=()

while (($#)); do
  case "$1" in
    --log-path) LOG_PATH="${2:?missing value for --log-path}"; shift 2 ;;
    --log-path=*)
      LOG_PATH="${1#--log-path=}"
      shift
      ;;
    --)
      shift
      ARGS+=("$@")
      break
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$LOG_PATH" ]]; then
  LOG_PATH="artifacts/runs/sft-control-disc-lawsft-v23recipe-lr1e4-120step-search-qwen3-4b-$(date +%Y%m%d-%H%M%S)"
fi

echo "LOG_PATH=$LOG_PATH" >&2
mkdir -p "$LOG_PATH"
mkdir -p artifacts/research

uv run train.py \
  --base-model Qwen/Qwen3-4B-Instruct-2507 \
  --train-data data/train/full.jsonl \
  --eval-data data/eval/full.jsonl \
  --train-eval-data data/eval/train_eval_1000.jsonl \
  --log-path "$LOG_PATH" \
  --rank 16 \
  --learning-rate 1e-4 \
  --num-epochs 1 \
  --max-steps 120 \
  --batch-size 256 \
  --lr-schedule cosine \
  --eval-every 20 \
  --eval-max-tokens 1024 \
  --max-concurrent-requests 128 \
  --save-every 10 \
  --train-metrics-every 1 \
  --train-print-every 1 \
  --mint-timeout 600 \
  --seed 42 \
  "${ARGS[@]}" 2>&1 | tee "$LOG_PATH/run.log" || true

echo "RUN_DIR=$LOG_PATH" >&2
echo "Review run.json and eval artifacts, then append one complete row to results.tsv." >&2
