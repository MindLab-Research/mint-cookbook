"""为实际渲染输出标注分段类型和原始消息位置。

DeepSeek 的消息合并与模板分段使用锁定版本 Cookbook 的内部接口。
这里只生成预览标签和原消息下标，不构造模板或计算监督权重。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import mint_render
from mint_render import deepseek_v4_1 as deepseek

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


def original_indices(original: list[dict[str, Any]], rendered: list[dict[str, Any]]) -> list[int | None]:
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
class Span:
    end: int
    kind: str
    message_index: int | None


def _text(chunks: list[Any], tokenizer: Any, image_marker: str) -> str:
    return "".join(tokenizer.decode(chunk.tokens) if chunk.type == "encoded_text" else image_marker for chunk in chunks if chunk)


def _display_parts(label: str, text: str, message: dict[str, Any], supervise_reasoning: bool) -> list[tuple[str, str]]:
    if message.get("role") != "assistant":
        return [("special" if label == "header" else "context", text)]
    reasoning = _reasoning_text(message)
    cuts = _assistant_header_cuts(text, reasoning) if label == "header" else _assistant_output_cuts(text, reasoning, supervise_reasoning)
    parts = []
    start = 0
    for end, kind in cuts:
        if end > start:
            parts.append((kind, text[start:end]))
        start = end
    return parts


def _cookbook_parts(renderer: Any, tokenizer: Any, messages: list[dict[str, Any]]) -> tuple[list[tuple[str, int | None, str]], str]:
    """读取与 Cookbook 编码相同的消息整形和 header/output 文本。"""
    parts: list[tuple[str, int | None, str]] = []
    if renderer._bos_tokens:
        parts.append(("special", None, tokenizer.decode(renderer._bos_tokens)))
    supervise = renderer.supervise_reasoning
    if isinstance(renderer, mint_render.DeepSeekV41FlashRenderer):
        marker = deepseek._IMAGE
        users: deque[int | None] = deque()
        tools: dict[str, deque[int | None]] = {}
        for message in messages:
            if message["role"] == "tool":
                tools.setdefault(message.get("tool_call_id", ""), deque()).append(message.get("_preview_index"))
        for message in messages:
            if message["role"] == "user":
                content = message["content"]
                users.extend([message.get("_preview_index")] * (len(content) if isinstance(content, list) else 1))
        state, prepared = renderer._bind(messages)
        token = deepseek._RENDER_STATE.set(state)
        try:
            for index, message in enumerate(prepared):
                header, output, _records = renderer._parts_for_message(index)
                midx = message.get("_preview_index")
                for kind, text in _display_parts("header", "".join(t for t, _ in header), message, supervise):
                    parts.append((kind, midx, text))
                text = "".join(t for t, _ in output)
                blocks = message.get("content_blocks") or []
                if message["role"] == "user" and blocks:
                    cursor = 0
                    previous = midx
                    for block in blocks:
                        source = tools[block.get("tool_use_id", "")].popleft() if block.get("type") == "tool_result" else users.popleft()
                        block_text = "".join(t for t, _ in deepseek._block_segments(block))
                        start = text.find(block_text, cursor)
                        if start < 0:
                            raise ValueError("Cookbook user block does not match preview output")
                        parts.append(("context", previous, text[cursor:start]))
                        parts.append(("context", source, block_text))
                        cursor = start + len(block_text)
                        previous = source
                    parts.append(("context", previous, text[cursor:]))
                else:
                    parts.extend((kind, midx, value) for kind, value in _display_parts("output", text, message, supervise))
        finally:
            deepseek._RENDER_STATE.reset(token)
        return parts, marker

    marker = "[image]"
    prepared = renderer._normalize_messages(messages)
    last_user = max((i for i, m in enumerate(prepared) if m["role"] == "user"), default=-1)
    for index, message in enumerate(prepared):
        context = mint_render.RenderContext(
            idx=index,
            is_last=index == len(prepared) - 1,
            prev_message=prepared[index - 1] if index else None,
            next_message=prepared[index + 1] if index + 1 < len(prepared) else None,
            last_user_index=last_user,
        )
        rendered = renderer.render_message(message, context)
        for label, chunks in [("header", [rendered.header]), ("output", rendered.output)]:
            text = _text(chunks, tokenizer, marker)
            parts.extend((kind, message.get("_preview_index"), value) for kind, value in _display_parts(label, text, message, supervise))
        if context.is_last and rendered.stop_overlap:
            parts.append(("special", message.get("_preview_index"), _text([rendered.stop_overlap], tokenizer, marker)))
    return parts, marker


def structured_segments(
    renderer: Any, tokenizer: Any, messages: list[dict[str, Any]], chunks: list[Any], weights: list[float]
) -> tuple[list[dict[str, Any]], bool]:
    parts, marker = _cookbook_parts(renderer, tokenizer, messages)
    spans: list[Span] = []
    position = 0
    for kind, midx, text in parts:
        position += len(text.encode("utf-8"))
        if text:
            spans.append(Span(position, kind, midx))
    expected = "".join(text for _kind, _midx, text in parts)
    visible = _text(chunks, tokenizer, marker)
    aligned = expected.startswith(visible)
    if not aligned:
        spans = [Span(len(visible.encode("utf-8")), "other", None)]
    if not spans:
        return [], aligned
    segments: list[dict[str, Any]] = []
    span_index = 0
    byte_position = 0
    offset = 0
    special = set(tokenizer.all_special_tokens)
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
            size = deepseek._vocab_nbytes(tokenizer, token_id)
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
