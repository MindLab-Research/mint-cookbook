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
    LOG_PATH="artifacts/smoke/smoke-eval-only-$(date +%Y%m%d-%H%M%S)"
  else
    LOG_PATH="artifacts/runs/eval-only-$(date +%Y%m%d-%H%M%S)"
  fi
fi

exec uv run train.py   --eval-only   --base-model {{BASE_MODEL}}   --eval-data {{FULL_EVAL_PATH}}   --log-path "$LOG_PATH"   --eval-max-tokens {{EVAL_MAX_TOKENS}}   --max-concurrent-requests {{MAX_CONCURRENT_REQUESTS}}   --mint-timeout {{MINT_TIMEOUT}}   --seed {{SEED}}   "${ARGS[@]}" 2>&1
