#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ $# -lt 1 ]; then
  echo "usage: bash autoresearch.sh <hhh|helpsteer3|ultrafeedback> [extra train.py args...]" >&2
  exit 1
fi

FAMILY="$1"
shift

case "$FAMILY" in
  hhh|helpsteer3|ultrafeedback) ;;
  *)
    echo "unknown family: $FAMILY" >&2
    exit 1
    ;;
esac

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
  LOG_PATH="artifacts/runs/autoresearch-${FAMILY}-qwen-qwen3-30b-a3b-instruct-2507-$(date +%Y%m%d-%H%M%S)"
fi

mkdir -p "$LOG_PATH"

uv run train.py \
  --base-model Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --train-data data/train/${FAMILY}/full.jsonl \
  --eval-data data/eval/${FAMILY}/full.jsonl \
  --log-path "$LOG_PATH" \
  --learning-rate 1e-5 \
  --dpo-beta 0.1 \
  --batch-size 256 \
  --num-epochs 1 \
  --max-steps 0 \
  --rank 32 \
  --max-length 8192 \
  --lr-schedule linear \
  --save-every 20 \
  --eval-every 0 \
  --max-concurrent-requests 0 \
  --mint-timeout 600 \
  --drop-partial-batch \
  --allow-train-eval-overlap \
  --skip-final-eval \
  "${ARGS[@]}" 2>&1 | tee "$LOG_PATH/run.log"
