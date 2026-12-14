"""报告实际使用的渲染包版本，避免客户端各自维护提交号。"""
from importlib import metadata
import json
import os
from pathlib import Path


def source_revision() -> str:
    revision = os.environ.get("MINT_RENDER_REVISION")
    if revision:
        return revision
    try:
        distribution = metadata.distribution("mint-render")
        if Path(distribution.locate_file("mint_render")).resolve() != Path(__file__).parent.resolve():
            return "unknown"
        source = json.loads(distribution.read_text("direct_url.json") or "{}")
        return source.get("vcs_info", {}).get("commit_id") or source.get("archive_info", {}).get("hashes", {}).get("sha256") or "unknown"
    except (metadata.PackageNotFoundError, ValueError):
        return "unknown"
