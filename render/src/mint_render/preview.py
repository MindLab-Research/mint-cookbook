"""Collect message attribution during supervised rendering, then apply the actual datum weights."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import tinker

if TYPE_CHECKING:
    from mint_render.base import Message, RenderedMessage, Renderer, TrainOnWhat


@dataclass(frozen=True)
class RenderPreview:
    """Segments describe the retained sequence, including the final prediction target."""

    segments: list[dict[str, Any]]
    aligned: bool
    truncated: bool
    total_tokens: int
    supervised_tokens: int
    reasoning_tokens: int


# Keep preview metadata local to this call, even when callers cache renderer instances.
_active_preview: ContextVar[_Preview | None] = ContextVar("mint_render_preview", default=None)


def render_preview(
    messages: list[Message],
    renderer: Renderer,
    *,
    train_on_what: TrainOnWhat,
    max_length: int | None = None,
    original_messages: list[Message] | None = None,
) -> RenderPreview:
    """Render prepared messages once and label the same tokens used for training.

    Pass original_messages when tool declarations have changed the message indices.
    Synthetic template turns have no source index. Input messages are left untouched.
    """
    from mint_render.supervised import datum_from_model_input_weights, mask_nontext_weights

    original = messages if original_messages is None else original_messages
    indexed = [
        {**message, "_preview_index": index}
        for message, index in zip(messages, _original_indices(original, messages), strict=True)
    ]
    preview = _Preview(renderer)
    token = _active_preview.set(preview)
    try:
        model_input, weights = renderer.build_supervised_example(indexed, train_on_what=train_on_what)
    finally:
        _active_preview.reset(token)

    mask_nontext_weights(model_input, weights)
    datum = datum_from_model_input_weights(model_input, weights, max_length, reduction="none")
    # Targets and weights are shifted by one position. Restore the last token and
    # the initial zero weight before comparing against the full template.
    chunks = list(datum.model_input.chunks)
    targets = datum.loss_fn_inputs["target_tokens"].tolist()
    chunks.append(tinker.EncodedTextChunk(tokens=[int(targets[-1])]))
    loss = [0.0, *datum.loss_fn_inputs["weights"].tolist()]
    segments, aligned = _structured_segments(renderer.tokenizer, preview.parts, preview.marker, chunks, loss)
    return RenderPreview(
        segments=segments,
        aligned=aligned,
        truncated=len(loss) < model_input.length,
        total_tokens=len(loss),
        supervised_tokens=sum(weight > 0 for weight in loss),
        reasoning_tokens=sum(s["tokens"] for s in segments if s["kind"] == "assistant_reasoning"),
    )


_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def _reasoning_text(message: dict[str, Any]) -> str:
    """消息的 CoT 文本：reasoning_content 或开头的 thinking part。"""
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()
    content = message.get("content")
    if isinstance(content, list):
        text = "".join(str(p.get("thinking", "")) for p in content if isinstance(p, dict) and p.get("type") == "thinking")
        if text.strip():
            return text.strip()
    if isinstance(content, str):
        from mint_render.reasoning_source import split_serving_fragment

        try:
            split = split_serving_fragment(content)
        except Exception:  # noqa: BLE001 - 畸形标记由渲染器自己报
            split = None
        if split is not None and split[0].strip():
            return split[0].strip()
    return ""


def _skip_newlines(text: str, pos: int) -> int:
    while pos < len(text) and text[pos] == "\n":
        pos += 1
    return pos


def _think_body_cuts(decoded: str, body_start: int, reasoning: str, after: str) -> list[tuple[int, str]]:
    """从 ``body_start``（``<think>`` 之后）起：[思维链正文][``</think>``+换行][余下]。

    正文边界由渲染器写入的思维链原文确定：渲染器在 ``<think>`` 之后紧跟（可有换行）放 reasoning，
    所以只在这个位置匹配，不做全文子串搜索——reasoning 恰好是模板文本的子串时也不会命中模板。
    找不到 reasoning（渲染器改写了空白等）时不切思维链，整段按 ``after`` 处理，不猜。
    """
    cuts: list[tuple[int, str]] = []
    start = _skip_newlines(decoded, body_start)
    if start > 0:
        cuts.append((start, "special"))
    if reasoning and decoded.startswith(reasoning, start):
        pos = start + len(reasoning)
        cuts.append((pos, "assistant_reasoning"))
        close = decoded.find(_THINK_CLOSE, pos)
        if close >= 0 and not decoded[pos:close].strip():
            cuts.append((_skip_newlines(decoded, close + len(_THINK_CLOSE)), "special"))
    cuts.append((len(decoded), after))
    return cuts


def _assistant_header_cuts(decoded: str, reasoning: str) -> list[tuple[int, str]]:
    """assistant header：模板标记；train_on_cot=False 时 ``<think>…</think>`` 被渲染器移进 header（loss=0）。"""
    open_at = decoded.find(_THINK_OPEN)
    if open_at < 0:
        return [(len(decoded), "special")]
    return _think_body_cuts(decoded, open_at + len(_THINK_OPEN), reasoning, "special")


def _assistant_output_cuts(decoded: str, reasoning: str, reasoning_in_output: bool) -> list[tuple[int, str]]:
    """assistant output：思维链只在它确实留在 output 里时才切（train_on_cot=True）。

    train_on_cot=False 时思维链已在 header，output 全是回答——即便回答本身以 ``</think>`` 开头，
    那也是数据里的正文，不能当模板标记。
    """
    if not (reasoning_in_output and reasoning):
        return [(len(decoded), "assistant_content")]
    return _think_body_cuts(decoded, 0, reasoning, "assistant_content")


def _original_indices(original: list[dict[str, Any]], rendered: list[dict[str, Any]]) -> list[int | None]:
    """渲染用消息（加了工具声明前缀）的下标 → 原始行 messages 的下标。

    工具前缀会替换首条 system 并插入 tool_declare 等消息；它们不对应原始行里的任何一条（None）。
    其余消息与原始行按顺序一一对应，从末尾对齐。
    """
    mapping: list[int | None] = [None] * len(rendered)
    offset = len(rendered) - len(original)
    for i in range(len(rendered)):
        j = i - offset
        if 0 <= j < len(original) and rendered[i].get("role") == str(original[j].get("role", "")).strip():
            mapping[i] = j
    # 原始行首条 system 被并进工具前缀时，前缀里那条 system 就是它
    if original and original[0].get("role") == "system" and mapping and 0 not in mapping:
        for i, m in enumerate(rendered[: max(offset + 1, 1)]):
            if m.get("role") == "system":
                mapping[i] = 0
                break
    return mapping


@dataclass(frozen=True)
class _Span:
    end: int
    kind: str
    message_index: int | None


def _text(chunks: list[Any], tokenizer: Any, image_marker: str) -> str:
    return "".join(tokenizer.decode(chunk.tokens) if chunk.type == "encoded_text" else image_marker for chunk in chunks if chunk)


def _display_parts(label: str, text: str, message: dict[str, Any], supervise_reasoning: bool) -> list[tuple[str, str]]:
    if message.get("role") != "assistant":
        return [("special" if label == "header" else "context", text)]
    reasoning = _reasoning_text(message)
    # Match the exact source instead of splitting on reserved spellings in a reply.
    prefix = message.get("_thinking_prefix")
    body = message.get("reasoning_content")
    if message.get("_atem_reasoning"):
        prefix = ("" if supervise_reasoning else "<|start|>assistant") + " to=self<|message|>"
        body = message["_atem_reasoning"]
    if reasoning and body and prefix is not None and (label == "output") == supervise_reasoning:
        if text.startswith(prefix + body):
            tail = text[len(prefix) + len(body):]
            return [("special", prefix), ("assistant_reasoning", body),
                    ("assistant_content" if supervise_reasoning else "special", tail)]
    cuts = _assistant_header_cuts(text, reasoning) if label == "header" else _assistant_output_cuts(text, reasoning, supervise_reasoning)
    parts = []
    start = 0
    for end, kind in cuts:
        if end > start:
            parts.append((kind, text[start:end]))
        start = end
    return parts


class _Preview:
    def __init__(self, renderer: Renderer):
        self.tokenizer = renderer.tokenizer
        self.supervise = getattr(renderer, "supervise_reasoning", True)
        self.marker = "[image]"
        self.parts: list[tuple[str, int | None, str]] = []
        if renderer._bos_tokens:
            self.parts.append(("special", None, self.tokenizer.decode(renderer._bos_tokens)))

    def record_text(self, message: Message, label: str, text: str) -> None:
        for kind, value in _display_parts(label, text, message, self.supervise):
            self.parts.append((kind, message.get("_preview_index"), value))

    def record_message(self, message: Message, rendered: RenderedMessage, is_last: bool) -> None:
        self.record_text(message, "header", _text([rendered.header], self.tokenizer, self.marker))
        self.record_text(message, "output", _text(rendered.output, self.tokenizer, self.marker))
        if is_last and rendered.stop_overlap:
            text = _text([rendered.stop_overlap], self.tokenizer, self.marker)
            self.parts.append(("special", message.get("_preview_index"), text))
        if rendered.trailer:
            self.record_text(message, "header", self.tokenizer.decode(rendered.trailer.tokens))


def _structured_segments(
    tokenizer: Any,
    parts: list[tuple[str, int | None, str]],
    marker: str,
    chunks: list[Any],
    weights: list[float],
) -> tuple[list[dict[str, Any]], bool]:
    from mint_render.deepseek_v4_1 import _vocab_nbytes

    spans: list[_Span] = []
    position = 0
    for kind, midx, text in parts:
        position += len(text.encode("utf-8"))
        if text:
            spans.append(_Span(position, kind, midx))
    expected = "".join(text for _kind, _midx, text in parts)
    visible = _text(chunks, tokenizer, marker)
    aligned = expected.startswith(visible)
    if not aligned:
        spans = [_Span(len(visible.encode("utf-8")), "other", None)]
    if not spans:
        return [], aligned
    segments: list[dict[str, Any]] = []
    span_index = 0
    byte_position = 0
    offset = 0
    special = set(getattr(tokenizer, "all_special_tokens", ()))
    token_bytes = getattr(tokenizer, "decode_single_token_bytes", None)
    for chunk in chunks:
        if chunk.type != "encoded_text":
            while span_index < len(spans) - 1 and byte_position >= spans[span_index].end:
                span_index += 1
            span = spans[span_index]
            segments.append({"kind": "image", "text": "[image]", "loss": 0.0, "tokens": chunk.length, "message_index": span.message_index})
            byte_position += len(marker.encode("utf-8"))
            offset += chunk.length
            continue
        # ByteLevel 长度来自 Cookbook，避免中文 token 的独立解码产生替换字符。
        run: list[int] = []
        run_key = None
        for token_id in chunk.tokens:
            while span_index < len(spans) - 1 and byte_position >= spans[span_index].end:
                span_index += 1
            span = spans[span_index]
            decoded = tokenizer.decode([token_id])
            size = len(token_bytes(token_id)) if token_bytes else _vocab_nbytes(tokenizer, token_id)
            byte_position += size if size is not None else len(decoded.encode("utf-8"))
            kind = "special" if span.kind in ("context", "other") and decoded in special else span.kind
            key = (kind, span.message_index, float(weights[offset]))
            if run and key != run_key:
                _append_segment(segments, tokenizer, run, run_key)
                run = []
            run.append(int(token_id))
            run_key = key
            offset += 1
        if run:
            _append_segment(segments, tokenizer, run, run_key)
    return segments, aligned


def _append_segment(segments: list[dict[str, Any]], tokenizer: Any, tokens: list[int], key: tuple[str, int | None, float]) -> None:
    kind, index, weight = key
    segments.append({"kind": kind, "text": tokenizer.decode(tokens), "loss": weight, "tokens": len(tokens), "message_index": index})
