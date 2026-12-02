"""Renderer registry. Adapters register here so importing the package does not cycle."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mint_render.base import (
    ContentPart,
    ImagePart,
    Message,
    ParseTermination,
    RenderContext,
    RenderedMessage,
    Renderer,
    Role,
    TextPart,
    ThinkingPart,
    ToolCall,
    ToolSpec,
    TrainOnWhat,
    UnparsedToolCall,
    ensure_text,
    format_content_as_string,
    get_text_content,
    parse_content_blocks,
    parse_response_for_stop_token,
    parse_think_blocks,
)
from mint_render.exceptions import RendererError
from mint_render.image import ImageProcessor
from mint_render.tokenizer import Tokenizer

_CUSTOM_RENDERER_REGISTRY: dict[str, Callable[[Tokenizer, Any], Renderer]] = {}


def register_renderer(
    name: str,
    factory: Callable[[Tokenizer, Any], Renderer],
) -> None:
    """Register a renderer factory. ``get_renderer`` looks the name up here."""
    _CUSTOM_RENDERER_REGISTRY[name] = factory


def get_registered_renderer_names() -> list[str]:
    return list(_CUSTOM_RENDERER_REGISTRY.keys())


def is_renderer_registered(name: str) -> bool:
    return name in _CUSTOM_RENDERER_REGISTRY


def unregister_renderer(name: str) -> bool:
    if name in _CUSTOM_RENDERER_REGISTRY:
        del _CUSTOM_RENDERER_REGISTRY[name]
        return True
    return False


def get_renderer(
    name: str,
    tokenizer: Tokenizer,
    image_processor: ImageProcessor | None = None,
    model_name: str | None = None,
) -> Renderer:
    """Build a renderer by name.

    Namespaced ``MindLab/*`` renderers come from the custom registry. ``qwen3_5``
    and ``qwen3_5_disable_thinking`` are the vendored parent renderers.
    """

    def _stamp(renderer: Renderer) -> Renderer:
        renderer._renderer_name = name  # type: ignore[attr-defined]
        renderer._model_name = (  # type: ignore[attr-defined]
            model_name if model_name is not None else getattr(tokenizer, "name_or_path", "")
        )
        renderer._has_image_processor = image_processor is not None  # type: ignore[attr-defined]
        return renderer

    if (factory := _CUSTOM_RENDERER_REGISTRY.get(name)) is not None:
        return _stamp(factory(tokenizer, image_processor))

    if name == "qwen3_5":
        from mint_render.qwen3_5 import Qwen3_5Renderer

        return _stamp(Qwen3_5Renderer(tokenizer, image_processor=image_processor))
    if name == "qwen3_5_disable_thinking":
        from mint_render.qwen3_5 import Qwen3_5DisableThinkingRenderer

        return _stamp(
            Qwen3_5DisableThinkingRenderer(tokenizer, image_processor=image_processor)
        )
    raise RendererError(
        f"Unknown renderer: {name}. Register it with register_renderer()."
    )


__all__ = [
    "ContentPart",
    "ImagePart",
    "Message",
    "ParseTermination",
    "RenderContext",
    "RenderedMessage",
    "Renderer",
    "Role",
    "TextPart",
    "ThinkingPart",
    "ToolCall",
    "ToolSpec",
    "TrainOnWhat",
    "UnparsedToolCall",
    "ensure_text",
    "format_content_as_string",
    "get_text_content",
    "parse_content_blocks",
    "parse_response_for_stop_token",
    "parse_think_blocks",
    "register_renderer",
    "unregister_renderer",
    "get_registered_renderer_names",
    "is_renderer_registered",
    "get_renderer",
]
