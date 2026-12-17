"""依赖准备：按 tokenizers.lock.json 把可预览模型的 tokenizer 下到 ``<output>/<org>--<name>``。

- 固定 revision（commit sha），只下锁文件里列出的文件，不下权重，也不下任何 ``*.py``：
  运行期 ``trust_remote_code=False``，不执行模型仓库里的代码
- 下完逐个校验 sha256，与锁文件不一致直接失败，不 "修复"
- 锁文件覆盖 models.py 声明的所有 HF tokenizer；缺一个直接失败
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

from mint_render.models import resolve_model, supported_models


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", default=str(Path(__file__).with_name("tokenizers.lock.json")))
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", action="append", default=[])
    args = parser.parse_args()
    lock = json.loads(Path(args.lock).read_text())
    out = Path(args.output)
    models = [resolve_model(name) for name in args.model] if args.model else supported_models(previewable_only=False)
    needed = {model.tokenizer for model in models if model.tokenizer}
    missing = needed - set(lock)
    if missing:
        sys.exit(f"tokenizers.lock.json is missing: {sorted(missing)}")
    for repo in sorted(needed):
        entry = lock[repo]
        target = out / repo.replace("/", "--")
        for name, digest in entry["files"].items():
            path = Path(hf_hub_download(repo, name, revision=entry["revision"], local_dir=target))
            got = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
            if got != digest:
                sys.exit(f"{repo}/{name}@{entry['revision']}: {got} != locked {digest}")
        print(f"{repo}@{entry['revision'][:12]} -> {target}")


if __name__ == "__main__":
    main()
