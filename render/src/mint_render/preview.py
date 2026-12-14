"""统一渲染入口：训练序列、监督权重和预览分段来自同一实现。"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import mint_render
from mint_render.exceptions import RendererError
from mint_render.models import RenderModel, get_model_renderer, load_model_tokenizer, resolve_model
from mint_render.models import supported_models as render_models
from mint_render.segments import original_indices, structured_segments
from mint_render.source import source_revision
from mint_render.supervised import mask_nontext_weights
from mint_render.training import (
    RowInvalidError, apply_tool_prefix, base_supervision_policy, declared_reasoning_effort,
    reasoning_effort_scope, renderer_reasoning_effort, supports_row_reasoning_effort, require_loss_mask, stamp_message_supervision,
)

TRAIN_ON_WHAT_CHOICES = ("all_assistant_messages", "last_assistant_message", "all_messages", "follow_loss_mask")
_render_lock = threading.Lock()

class RenderRequestError(ValueError):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


def supported_models() -> list[dict[str, Any]]:
    return [{"name": model.name, "aliases": list(model.aliases), "renderer": model.renderer, "max_length": 0}
            for model in render_models()]


@lru_cache(maxsize=16)
def _renderer(model_name: str, train_on_cot: bool):
    model = resolve_model(model_name)
    tokenizer = load_model_tokenizer(model_name)
    return model.renderer, get_model_renderer(model_name, tokenizer, train_on_cot=train_on_cot), tokenizer


def _load_renderer(model_name: str, train_on_cot: bool):
    try:
        resolve_model(model_name)
    except RendererError as exc:
        raise RenderRequestError(422, "base_model_unsupported", str(exc)) from exc
    try:
        return _renderer(model_name, train_on_cot)
    except Exception as exc:
        raise RenderRequestError(503, "renderer_unavailable", f"failed to build renderer for {model_name}: {type(exc).__name__}") from exc


def warmup_model(model_name: str, train_on_cot: bool = True) -> None:
    """预加载并验证指定模型，错误遵循预览 API 契约。"""
    _load_renderer(model_name, train_on_cot)


def _prepare_messages(row: dict[str, Any], renderer: Any, model_name: str):
    original = row.get("messages")
    try:
        messages = resolve_model(model_name).normalize_messages(original)
        messages = apply_tool_prefix(renderer, messages, row.get("tools"), row_label="row")
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RowInvalidError(str(exc) or type(exc).__name__) from exc
    return list(original), messages


def _apply_supervision(row, original, messages, policy):
    for message, index in zip(messages, original_indices(original, messages), strict=True):
        message["_preview_index"] = index
    follow = policy == "follow_loss_mask"
    bits = require_loss_mask(row.get("loss_mask"), len(original), "row", required=True) if follow else None
    base = base_supervision_policy(policy)
    if bits is not None or any(message.get("is_copied_context") is True for message in original):
        stamp_message_supervision(messages, original, bits, base)
        return mint_render.TrainOnWhat.CUSTOMIZED
    return mint_render.TrainOnWhat(base)

def _datum_chunks_and_weights(datum: Any) -> tuple[list[Any], list[float]]:
    """还原 Cookbook Datum 的完整序列，包含图像 chunk 和最后一个目标 token。"""
    import tinker

    chunks = list(datum.model_input.chunks)
    targets = datum.loss_fn_inputs["target_tokens"].tolist()
    chunks.append(tinker.EncodedTextChunk(tokens=[int(targets[-1])]))
    return chunks, [0.0, *datum.loss_fn_inputs["weights"].tolist()]


@dataclass(frozen=True)
class RenderOptions:
    base_model: str
    train_on_what: str = "all_assistant_messages"
    train_on_cot: bool = True
    max_length: int = 0


def validate_options(opts: RenderOptions) -> None:
    if not opts.base_model.strip():
        raise RenderRequestError(422, "invalid_base_model", "base_model is required")
    if opts.train_on_what not in TRAIN_ON_WHAT_CHOICES:
        raise RenderRequestError(422, "invalid_train_on_what", f"train_on_what must be one of {', '.join(TRAIN_ON_WHAT_CHOICES)}")
    if opts.max_length < 0:
        raise RenderRequestError(422, "invalid_max_length", "max_length must be nonnegative")


def render_row(row: Any, opts: RenderOptions) -> dict[str, Any]:
    """渲染一行，返回训练视角的分段。

    错误分类：数据问题 → 422 row_invalid / render_failed（原因给用户看）；
    tokenizer / 渲染器构建失败等环境问题 → 503（由调用方报成服务不可用）。
    """
    validate_options(opts)
    if not isinstance(row, dict):
        raise RenderRequestError(422, "row_invalid", "row must be a JSON object")
    # 冷加载（tokenizer / renderer）不占渲染锁：lru_cache 内部可并发初始化同一项，代价只是重复加载一次
    renderer_name, renderer, tokenizer = _load_renderer(opts.base_model, opts.train_on_cot)
    route = resolve_model(opts.base_model)

    try:
        effort = declared_reasoning_effort(row)
    except ValueError as exc:
        raise RenderRequestError(422, "row_invalid", str(exc)) from exc
    # 共享渲染器包含图像处理器等缓存状态，同一实例的渲染串行执行
    with _render_lock:
        try:
            original, messages = _prepare_messages(row, renderer, route.name)
            with reasoning_effort_scope(renderer, effort, messages):
                mode = _apply_supervision(row, original, messages, opts.train_on_what)
                model_input, weights = renderer.build_supervised_example(messages, train_on_what=mode)
                mask_nontext_weights(model_input, weights)
                datum = mint_render.datum_from_model_input_weights(model_input, weights, opts.max_length or None, reduction="none")
                chunks, weights = _datum_chunks_and_weights(datum)
                segments, aligned = structured_segments(renderer, tokenizer, messages, chunks, weights)
                total = sum(chunk.length for chunk in chunks)
                truncated = total < model_input.length
        except RowInvalidError as exc:
            raise RenderRequestError(422, "row_invalid", str(exc)) from exc
        except RenderRequestError:
            raise
        except Exception as exc:  # noqa: BLE001 - 渲染器拒绝这一行（RendererError 等），原因给用户看（训练包 preflight 同口径）
            raise RenderRequestError(422, "render_failed", f"{type(exc).__name__}: {exc}") from exc
    result = _result(route, renderer_name, opts, effort, total, weights, segments, aligned, truncated)
    if effort is not None and not supports_row_reasoning_effort(renderer) and renderer_reasoning_effort(renderer) is None:
        result["warnings"].append("This renderer does not expose reasoning effort; the declared value is not applied.")
    return result


def _result(route: RenderModel, renderer_name: str, opts: RenderOptions, effort: str | int | None,
            total: int, weights: list[float], segments: list[dict[str, Any]], aligned: bool, truncated: bool) -> dict[str, Any]:
    warnings: list[str] = []
    attribution = "renderer-structure"
    if not aligned:
        warnings.append("message structure did not cover the whole sequence; the tail is shown without message labels")
        attribution = "datum-weights"
    supervised = sum(1 for w in weights if w > 0)
    reasoning_tokens = sum(s["tokens"] for s in segments if s["kind"] == "assistant_reasoning")
    effective_max = opts.max_length
    if truncated:
        warnings.append(f"row was clipped to fit max_length={opts.max_length}")
    if supervised == 0:
        warnings.append("no supervised tokens after masking; training would skip this row")
    return {
        "model": route.name,
        "renderer": renderer_name,
        "renderer_source": f"MindLab-Research/mint-cookbook@{source_revision()}",
        "train_on_what": opts.train_on_what,
        "train_on_cot": opts.train_on_cot,
        "max_length": effective_max,
        "reasoning_effort": effort,
        "truncated": truncated,
        "attribution": attribution,
        "segments": segments,
        "stats": {
            "total_tokens": total,
            "supervised_tokens": supervised,
            "supervised_ratio": round(supervised / total, 4) if total else 0.0,
            "reasoning_tokens": reasoning_tokens,
        },
        "warnings": warnings,
    }
