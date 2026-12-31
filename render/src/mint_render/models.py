"""模型名称只在此解析为渲染方案；训练上游与模型能力由调用方提供。"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from mint_render.exceptions import RendererError
from mint_render.inkling2 import INKLING2_RENDERER
from mint_render.kimi_k3 import KIMI_K3_RENDERER, KimiK3Tokenizer
from mint_render.muse_glimmer import MUSE_GLIMMER_RENDERER
from mint_render.qwen4 import QWEN4_RENDERER
from mint_render.registry import get_renderer


@dataclass(frozen=True)
class RenderModel:
    name: str
    tokenizer: str
    renderer: str
    aliases: tuple[str, ...] = ()
    reasoning_in_content: bool = False
    image_chunks: bool = False
    previewable: bool = True

    def adapt_messages(self, messages: list[dict[str, Any]], row_label: str = "row") -> list[dict[str, Any]]:
        """将思考字段转换为本渲染器接受的格式，保留调用方的消息。"""
        normalized = [dict(message) for message in messages]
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
        "zai-org/GLM-5.3-Flash", "zai-org/GLM-5.3-Flash", "MindLab/glm53_flash",
        ("GLM-5.3-Flash",),
    ),
    RenderModel(
        "Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B", "MindLab/qwen38",
        ("qwen/qwen-3.8-27b", "qwen3.8-27b"),
    ),
    RenderModel(
        "deepseek-ai/DeepSeek-V4.1-Flash-1017", "deepseek-ai/DeepSeek-V4.1-Flash",
        "deepseekv4_1_preserve_thinking",
        ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseek/deepseek-4.1-flash", "deepseek-v4.1-flash",
         "deepseek/deepseek-v4.1-flash", "deepseek-ai/DeepSeek-V4.1-Flash:peft",
         "deepseek-ai/DeepSeek-V4.1-Flash-1214"),
        image_chunks=True,
    ),
    RenderModel(
        "Qwen/Qwen4-35B-A3B", "Qwen/Qwen4-35B-A3B", QWEN4_RENDERER,
    ),
    RenderModel(
        "meta-models/Muse-Glimmer-30B", "meta-models/Muse-Glimmer-30B", MUSE_GLIMMER_RENDERER,
        ("muse-glimmer-30b", "muse_glimmer"),
    ),
    RenderModel(
        "moonshotai/Kimi-K3", "moonshotai/Kimi-K3", KIMI_K3_RENDERER,
        ("kimi-k3", "kimi_k3"),
    ),
    RenderModel(
        "thinkingmachines/Inkling-2-Small", "thinkingmachines/Inkling-2-Small", INKLING2_RENDERER,
        ("inkling-2-small", "inkling2"),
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
    candidates = (name, re.sub(r":(?:[1-9][0-9]*k?|1m)$", "", name))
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
    elif model.renderer == QWEN4_RENDERER:
        renderer = get_renderer(
            model.renderer, tokenizer, image_processor=getattr(tokenizer, "image_processor", None), model_name=model.name,
        )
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
    if explicit:
        source = Path(explicit).expanduser()
    elif root:
        source = Path(root) / model.tokenizer.replace("/", "--")
    else:
        lock = json.loads(Path(__file__).with_name("tokenizers.lock.json").read_text())
        revision = lock[model.tokenizer]["revision"]
        if model.renderer not in (QWEN4_RENDERER, KIMI_K3_RENDERER):
            return AutoTokenizer.from_pretrained(
                model.tokenizer, revision=revision, local_files_only=True, trust_remote_code=False,
            )
        from huggingface_hub import snapshot_download

        source = Path(snapshot_download(model.tokenizer, revision=revision, local_files_only=True))

    if model.renderer == KIMI_K3_RENDERER:
        return KimiK3Tokenizer(source)
    if model.renderer == QWEN4_RENDERER:
        from mint_render.qwen4_tokenizer import Qwen4Tokenizer

        return Qwen4Tokenizer(source)
    if not (source / "tokenizer_config.json").is_file() or not any((source / n).is_file() for n in ("tokenizer.json", "vocab.json")):
        raise RendererError(f"Tokenizer files unavailable: {source}")
    return AutoTokenizer.from_pretrained(str(source), local_files_only=True, trust_remote_code=False)
