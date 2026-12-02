#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

LOG_PATH=""
ARGS=()

while (($#)); do
  case "$1" in
    --log-path)
      LOG_PATH="${2:?missing value for --log-path}"
      shift 2
      ;;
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
  ARGS_STR="${ARGS[*]:-}"
  if [[ "$ARGS_STR" == *smoke* ]]; then
    LOG_PATH="artifacts/smoke/opsd-smoke-$(date +%Y%m%d-%H%M%S)"
  else
    LOG_PATH="artifacts/runs/opsd-v1-vanilla-opsd-qwen3-30b-a3b-$(date +%Y%m%d-%H%M%S)"
  fi
fi

echo "LOG_PATH=$LOG_PATH" >&2
mkdir -p "$LOG_PATH"
mkdir -p artifacts/research

uv run train.py \
  --base-model Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --train-data data/train/full.jsonl \
  --eval-data data/eval/aime2024.jsonl,data/eval/aime2025.jsonl,data/eval/aime2026.jsonl,data/eval/hmmt25.jsonl \
  --train-eval-data data/eval/train_eval_30.jsonl \
  --log-path "$LOG_PATH" \
  --rank 64 \
  --learning-rate 5e-6 \
  --grad-clip 0.1 \
  --train-steps 100 \
  --train-batch-size 32 \
  --train-max-tokens 1024 \
  --train-temperature 1.1 \
  --train-top-p 0.95 \
  --train-top-k 20 \
  --teacher-reason-first \
  --train-eval-num-samples 16 \
  --eval-every 20 \
  --eval-num-samples 32 \
  --eval-temperature 0.6 \
  --eval-top-p 0.95 \
  --eval-top-k -1 \
  --eval-max-tokens 32768 \
  --max-concurrent-requests 128 \
  --save-every 20 \
  --train-metrics-every 1 \
  --train-print-every 1 \
  --mint-timeout 180 \
  --seed 42 \
  "${ARGS[@]}" 2>&1 | tee "$LOG_PATH/run.log"
status=${PIPESTATUS[0]}

echo "RUN_DIR=$LOG_PATH" >&2
echo "Review run.json and eval artifacts, then append one complete row to results.tsv." >&2
exit "$status"
