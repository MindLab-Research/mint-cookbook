#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="$ROOT_DIR/data"
TARGET_DIR="$DATA_DIR/vita/domains"
EVAL_DIR="$DATA_DIR/eval"
STAGING_DIR="$DATA_DIR/.tmp-vita-download"
ARCHIVE_PATH="$STAGING_DIR/vitabench-main.tar.gz"
GITHUB_ARCHIVE_URL="https://github.com/meituan-longcat/vitabench/archive/refs/heads/main.tar.gz"
FORCE=0
SOURCE_OVERRIDE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --force)
      FORCE=1
      shift
      ;;
    --source)
      SOURCE_OVERRIDE="${2:?missing value for --source}"
      shift 2
      ;;
    --target)
      TARGET_DIR="${2:?missing value for --target}"
      shift 2
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

find_package_source() {
  uv run python - <<'INNERPY'
from pathlib import Path
import sys
candidate = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "data" / "vita" / "domains"
print(candidate)
INNERPY
}

write_snapshot_metadata() {
  local source_kind="$1"
  local source_path="$2"
  TARGET_DIR="$TARGET_DIR" SOURCE_KIND="$source_kind" SOURCE_PATH="$source_path" uv run python - <<'INNERPY'
from pathlib import Path
import json
import os
from datetime import datetime, timezone

target_dir = Path(os.environ["TARGET_DIR"])
counts = {}
for domain in ("cross_domain", "delivery", "instore", "ota"):
    task_path = target_dir / domain / "tasks.json"
    if task_path.exists():
        counts[domain] = len(json.loads(task_path.read_text(encoding="utf-8")))
metadata = {
    "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    "source_kind": os.environ["SOURCE_KIND"],
    "source_path": os.environ["SOURCE_PATH"],
    "target_dir": str(target_dir),
    "task_counts": counts,
}
metadata_path = target_dir.parent / "snapshot.json"
metadata_path.parent.mkdir(parents=True, exist_ok=True)
metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(metadata_path)
INNERPY
}

rebuild_eval_task_jsonl() {
  TARGET_DIR="$TARGET_DIR" EVAL_DIR="$EVAL_DIR" uv run python - <<'INNERPY'
from pathlib import Path
import json
import os

target_dir = Path(os.environ["TARGET_DIR"])
eval_dir = Path(os.environ["EVAL_DIR"])

for suite in ("delivery", "instore", "ota", "cross_domain"):
    task_path = target_dir / suite / "tasks.json"
    tasks = json.loads(task_path.read_text(encoding="utf-8"))
    if not isinstance(tasks, list) or not tasks:
        raise SystemExit(f"missing tasks for {suite}: {task_path}")
    suite_dir = eval_dir / suite
    suite_dir.mkdir(parents=True, exist_ok=True)
    full_path = suite_dir / "full.jsonl"
    smoke_path = suite_dir / "smoke.jsonl"
    with full_path.open("w", encoding="utf-8") as handle:
        for row in tasks:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with smoke_path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(tasks[0], ensure_ascii=False) + "\n")
    print(f"{suite} full_rows={len(tasks)} smoke_task_id={tasks[0]['id']}")
INNERPY
}

if [[ -d "$TARGET_DIR/cross_domain" && $FORCE -eq 0 ]]; then
  echo "optional eval cache already materialized at $TARGET_DIR"
  exit 0
fi

SOURCE_DIR=""
SOURCE_KIND=""
if [[ -n "$SOURCE_OVERRIDE" ]]; then
  SOURCE_DIR="$SOURCE_OVERRIDE"
  SOURCE_KIND="override"
else
  PACKAGE_SOURCE="$(find_package_source | tail -n 1)"
  if [[ -f "$PACKAGE_SOURCE/cross_domain/tasks.json" ]]; then
    SOURCE_DIR="$PACKAGE_SOURCE"
    SOURCE_KIND="installed-package"
  else
    mkdir -p "$STAGING_DIR"
    rm -rf "$STAGING_DIR/extracted"
    mkdir -p "$STAGING_DIR/extracted"
    curl -L "$GITHUB_ARCHIVE_URL" -o "$ARCHIVE_PATH"
    tar -xzf "$ARCHIVE_PATH" -C "$STAGING_DIR/extracted"
    SOURCE_DIR="$(find "$STAGING_DIR/extracted" -path '*/data/vita/domains' -type d | head -n 1)"
    SOURCE_KIND="github-archive"
  fi
fi

if [[ -z "$SOURCE_DIR" || ! -f "$SOURCE_DIR/cross_domain/tasks.json" ]]; then
  echo "could not locate official VitaBench task assets" >&2
  exit 1
fi

rm -rf "$TARGET_DIR"
mkdir -p "$(dirname "$TARGET_DIR")"
cp -R "$SOURCE_DIR" "$TARGET_DIR"
SNAPSHOT_METADATA="$(write_snapshot_metadata "$SOURCE_KIND" "$SOURCE_DIR" | tail -n 1)"
REBUILD_OUTPUT="$(rebuild_eval_task_jsonl)"
echo "materialized optional local VitaBench eval cache"
echo "source_kind=$SOURCE_KIND"
echo "source_dir=$SOURCE_DIR"
echo "target_dir=$TARGET_DIR"
echo "$REBUILD_OUTPUT"
echo "snapshot_metadata=$SNAPSHOT_METADATA"
