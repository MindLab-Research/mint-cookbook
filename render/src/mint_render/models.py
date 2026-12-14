"""模型名称只在此解析为渲染方案；训练上游与模型能力由调用方提供。"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from mint_render.exceptions import RendererError
from mint_render.registry import get_renderer
from mint_render.training import normalize_messages


@dataclass(frozen=True)
class RenderModel:
    name: str
    tokenizer: str
    renderer: str
    aliases: tuple[str, ...] = ()
    reasoning_in_content: bool = False
    image_chunks: bool = False
    previewable: bool = True

    def normalize_messages(self, messages: list[dict[str, Any]], row_label: str = "row", compute: Any = None):
        normalized = normalize_messages(messages, row_label)
        for index, message in enumerate(normalized, 1):
            reasoning = message.get("reasoning_content")
            if reasoning is None:
                message.pop("reasoning_content", None)
                continue
            if message["role"] != "assistant" or not isinstance(reasoning, str):
                raise ValueError(f"{row_label} msg {index}: reasoning_content requires an assistant string")
            content = message["content"]
            if isinstance(content, list) and any(part.get("type") == "thinking" for part in content):
                raise ValueError(f"{row_label} msg {index}: use either reasoning_content or a thinking part, not both")
            if self.reasoning_in_content:
                parts = content if isinstance(content, list) else ([{"type": "text", "text": content}] if content else [])
                message["content"] = [{"type": "thinking", "thinking": reasoning}, *parts]
                del message["reasoning_content"]
        return normalized


_MODELS = (
    RenderModel(
        "Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B", "MindLab/qwen38",
        ("qwen/qwen-3.8-27b", "qwen3.8-27b"),
    ),
    RenderModel(
        "deepseek-ai/DeepSeek-V4.1-Flash-1017", "deepseek-ai/DeepSeek-V4.1-Flash",
        "deepseekv4_1_preserve_thinking",
        ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseek/deepseek-4.1-flash", "deepseek-v4.1-flash",
         "deepseek/deepseek-v4.1-flash", "deepseek-ai/DeepSeek-V4.1-Flash:peft",
         "accounts/fireworks/models/deepseek-v4p1-flash-1017"),
        image_chunks=True,
    ),
    RenderModel(
        "thinkingmachines/Inkling-Small:peft:262144", "", "tml_v0",
        ("thinkingmachines/inkling-small", "inkling-small"), reasoning_in_content=True, previewable=False,
    ),
    RenderModel("mock-model", "Qwen/Qwen3.8-27B", "MindLab/qwen38", ("mock/mock-model",), previewable=False),
)


def supported_models(*, previewable_only: bool = True) -> list[RenderModel]:
    """返回当前库实际认识的模型；该列表不表示模型已部署或允许训练。"""
    return [model for model in _MODELS if not previewable_only or model.previewable]


def resolve_model(model_name: str) -> RenderModel:
    """精确匹配已知名字/alias；数字上下文后缀仅影响渲染解析。"""
    name = model_name.strip().lower()
    candidates = (name, re.sub(r":[1-9][0-9]*k?$", "", name))
    for candidate in candidates:
        for model in _MODELS:
            if candidate in (model.name.lower(), *(alias.lower() for alias in model.aliases)):
                return model
    raise RendererError(f"Unsupported render model: {model_name!r}")


def get_model_renderer(model_name: str, tokenizer: Any, *, train_on_cot: bool = True):
    """统一选择、构造和配置模型渲染器。"""
    model = resolve_model(model_name)
    if model.renderer == "tml_v0":
        from tinker_cookbook.renderers import get_renderer as get_tinker_renderer
        renderer = get_tinker_renderer(model.renderer, tokenizer, model_name=model.name)
    else:
        renderer = get_renderer(model.renderer, tokenizer, model_name=model.name)
    if model.image_chunks:
        renderer.image_chunks = True
    if hasattr(renderer, "supervise_reasoning"):
        renderer.supervise_reasoning = train_on_cot
    elif not train_on_cot:
        import logging
        logging.getLogger(__name__).warning("Renderer %s does not support train_on_cot=False", model.renderer)
    return renderer


@lru_cache(maxsize=16)
def load_model_tokenizer(model_name: str, *, tokenizer_path: str = "") -> Any:
    """从显式目录、统一 tokenizer 根目录或固定 revision 的 HF 缓存加载。"""
    import json
    from transformers import AutoTokenizer

    model = resolve_model(model_name)
    if not model.tokenizer:
        from tinker_cookbook.tokenizer_utils import get_tokenizer
        return get_tokenizer(model.name)
    explicit = tokenizer_path or os.environ.get("MF_TOKENIZER_PATH", "") or os.environ.get("MINT_TOKENIZER_PATH", "")
    root = os.environ.get("MF_TOKENIZER_ROOT", "")
    if explicit or root:
        source = Path(explicit).expanduser() if explicit else Path(root) / model.tokenizer.replace("/", "--")
        if not (source / "tokenizer_config.json").is_file() or not any((source / n).is_file() for n in ("tokenizer.json", "vocab.json")):
            raise RendererError(f"Tokenizer files unavailable: {source}")
        return AutoTokenizer.from_pretrained(str(source), local_files_only=True, trust_remote_code=False)
    lock = json.loads(Path(__file__).with_name("tokenizers.lock.json").read_text())
    return AutoTokenizer.from_pretrained(
        model.tokenizer, revision=lock[model.tokenizer]["revision"], local_files_only=True, trust_remote_code=False,
    )
