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
  ARGS_STR="${ARGS[*]:-}"
  if [[ "$ARGS_STR" == *smoke* ]]; then
    LOG_PATH="artifacts/smoke/vitabench-smoke-sft-$(date +%Y%m%d-%H%M%S)"
  else
    LOG_PATH="artifacts/runs/vitabench-sft-$(date +%Y%m%d-%H%M%S)"
  fi
fi

echo "LOG_PATH=$LOG_PATH" >&2
mkdir -p "$LOG_PATH"
mkdir -p artifacts/research

uv run train.py \
  --train-data "data/train/delivery_only.jsonl" \
  --base-model Qwen/Qwen3.6-35B-A3B \
  --user-model zai-org/glm-5.1 \
  --evaluator-model zai-org/glm-5.1 \
  --eval-data "data/eval/delivery/full.jsonl" \
  --seed 42 \
  --eval-max-tokens 0 \
  --eval-max-input-tokens 65536 \
  --eval-temperature 0.0 \
  --eval-top-p 1.0 \
  --max-concurrent-requests 32 \
  --num-epochs 3 \
  --batch-size 32 \
  --rank 16 \
  --learning-rate 2e-5 \
  --max-conversation-messages 50 \
  --train-max-length 32768 \
  --save-every 100 \
  --train-metrics-every 10 \
  --train-print-every 10 \
  --log-path "$LOG_PATH" \
  "${ARGS[@]}" 2>&1 | tee "$LOG_PATH/run.log" || true

echo "RUN_DIR=$LOG_PATH" >&2
echo "Review run.json and eval artifacts, then append one complete row to artifacts/research/results.tsv." >&2
