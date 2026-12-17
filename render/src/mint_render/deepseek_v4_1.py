"""DeepSeek-V4.1-Flash renderer.

The published ``deepseek-ai/DeepSeek-V4.1-Flash-1017`` checkpoint has no chat
template. Prompt text follows ``encoding/encoding.py`` ``encode_messages``:
each image is still one ``<｜deepseek_image｜>``. Pixels and the token span
follow ``inference/image_processor.py`` ``prepare_vl_inputs``. The expanded
ids stay in the text chunks. Patches and token types are recorded on
``image_inputs``. No ``ImageChunk`` is emitted.

``image_chunks=True`` is the training wire format. The placeholder stays one
token in the text, then the datum replaces it with an ``ImageChunk``. The
grid size is the training package's visual-token count. Only PNG and JPEG
data URIs are accepted. The default remains the expanded-id audit path.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import math
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any
from urllib.request import urlopen

import tinker
from mint_render.exceptions import RendererError
from mint_render.preview import _active_preview, _Preview
from mint_render.registry import (
    Message,
    ParseTermination,
    RenderContext,
    Renderer,
    ToolCall,
    ToolSpec,
    TrainOnWhat,
    register_renderer,
)
from mint_render.base import (
    RenderedMessage,
    UnparsedToolCall,
    parse_response_for_stop_token,
    parse_think_blocks,
)
from mint_render.tokenizer import Tokenizer

from mint_render.reasoning_source import split_serving_fragment

DEEPSEEK_V4_1_FLASH_RENDERER = "MindLab/deepseek_v4_1_flash"
DEEPSEEK_V4_1_FLASH_DISABLE_THINKING_RENDERER = (
    "MindLab/deepseek_v4_1_flash_disable_thinking"
)
DEEPSEEK_V4_1_PRESERVE_THINKING_RENDERER = "deepseekv4_1_preserve_thinking"
DEEPSEEK_V4_1_REASONING_EFFORTS = ("low", "high", "max")

_BOS = "<｜begin▁of▁sentence｜>"
_EOS = "<｜end▁of▁sentence｜>"
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_DSML = "｜DSML｜"
_USER = "<｜User｜>"
_ASSISTANT = "<｜Assistant｜>"
_SYSTEM = "<｜System｜>"
_LATEST_REMINDER = "<｜latest_reminder｜>"
_IMAGE = "<｜deepseek_image｜>"
# deepseek-ai/DeepSeek-V4.1-Flash-1017 config.json vision_config.
_IMAGE_TOKEN_ID = 129264
_VISION_PATCH_SIZE = 14
_VISION_DOWNSAMPLE_RATIO = 3
_VISION_MAX_N_TOKEN = 1024
_VISION_MIN_PIXELS = 295936
_VISION_MAX_WH_RATIO = None
_TYPE_TEXT = -1
_TYPE_IMAGE_START, _TYPE_IMAGE, _TYPE_IMAGE_NEW_LINE, _TYPE_IMAGE_END = range(4)

_TASK_TOKENS = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}

_EFFORT_TEMPLATE = (
    "Reasoning Effort: {budget} "
    "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
)
_EFFORT_BUDGETS = {"low": 50, "high": 75, "max": 100}

_TOOLS_TEMPLATE = """## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<{dsml} calls>" block like the following:

<{dsml} calls>
<{dsml} invoke name="$TOOL_NAME">
<{dsml} parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{dsml} parameter>
...
</{dsml} invoke>
<{dsml} invoke name="$TOOL_NAME2">
...
</{dsml} invoke>
</{dsml} calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by {think_open}), you MUST output your complete reasoning inside {think_open}...{think_close} BEFORE any tool calls or final response.

Otherwise, output directly after {think_close} with tool calls or final response.

### Available Tool Schemas

{tool_schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"""

_RESPONSE_FORMAT = (
    "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}"
)
_CALLS_OPEN = f"<{_DSML} calls>"
_CALLS_CLOSE = f"</{_DSML} calls>"
_CALLS_BLOCK_RE = re.compile(
    rf"(?:\n\n)?{re.escape(_CALLS_OPEN)}.*?{re.escape(_CALLS_CLOSE)}", re.DOTALL
)
_INVOKE_RE = re.compile(
    rf'<{re.escape(_DSML)} invoke name="(.*?)">\n(.*?)</{re.escape(_DSML)} invoke>',
    re.DOTALL,
)
_PARAM_RE = re.compile(
    rf'<{re.escape(_DSML)} parameter name="(.*?)" string="(true|false)">(.*?)</{re.escape(_DSML)} parameter>',
    re.DOTALL,
)

_RENDER_EFFORT: ContextVar[str | int | None] = ContextVar(
    "mint_deepseek_v4_1_effort", default=None
)


class _RenderState:
    def __init__(
        self, messages: list[dict[str, Any]], last_user_index: int, drop_thinking: bool
    ) -> None:
        self.messages = messages
        self.last_user_index = last_user_index
        self.drop_thinking = drop_thinking


_RENDER_STATE: ContextVar[_RenderState | None] = ContextVar(
    "mint_deepseek_v4_1_render_state", default=None
)
# True while the outer build_* is collecting image_inputs. The base class
# calls build_generation_prompt again to zero the prefix, and that nested
# call must not replace the outer list.
_IMAGE_BUILD: ContextVar[bool] = ContextVar("mint_deepseek_v4_1_image_build", default=False)


def _bpe_ids_without_added_tokens(tokenizer: Tokenizer, text: str) -> list[int] | None:
    """Byte-level BPE of ``text``, skipping the added-token matcher.

    Same path as GLM-5.2 / GLM-5.3. Hugging Face ``split_special_tokens`` only
    splits tokens flagged ``special: true``. DeepSeek registers ``<think>`` and
    ``</think>`` as added tokens with ``special: false``, so ``encode`` still
    emits them as one id inside user text, reasoning, and tool results.
    """
    backend = getattr(tokenizer, "backend_tokenizer", None)
    model = getattr(backend, "model", None) if backend is not None else None
    tokenize = getattr(model, "tokenize", None)
    if backend is None or tokenize is None:
        return None
    normalizer = getattr(backend, "normalizer", None)
    if normalizer is not None:
        text = normalizer.normalize_str(text)
    pre_tokenizer = getattr(backend, "pre_tokenizer", None)
    if pre_tokenizer is not None:
        pieces = [piece for piece, _ in pre_tokenizer.pre_tokenize_str(text)]
    else:
        pieces = [text]
    return [int(token.id) for piece in pieces for token in tokenize(piece)]


def _encode_body_ids(tokenizer: Tokenizer, text: str) -> list[int]:
    """Encode data text so every added token is an ordinary BPE piece."""
    if not text:
        return []
    piece = _bpe_ids_without_added_tokens(tokenizer, text)
    if piece is None:
        return list(tokenizer.encode(text, add_special_tokens=False))
    return piece


def _decode_ids(tokenizer: Tokenizer, ids: list[int]) -> str:
    try:
        return tokenizer.decode(ids, skip_special_tokens=False)
    except TypeError:
        return tokenizer.decode(ids)


def _byte_level_tables() -> tuple[dict[int, str], dict[int, int]]:
    """GPT-2 / Hugging Face ByteLevel alphabet and its reverse.

    DeepSeek tokens are pieces of this alphabet. One token can cover a
    proper prefix of a code point, so token boundaries are byte offsets,
    not Python character indexes.
    """
    cached = getattr(_byte_level_tables, "cached", None)
    if cached is not None:
        return cached
    alphabet = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    characters = alphabet[:]
    extra = 0
    for byte in range(256):
        if byte not in alphabet:
            alphabet.append(byte)
            characters.append(256 + extra)
            extra += 1
    encoder = {byte: chr(character) for byte, character in zip(alphabet, characters, strict=True)}
    decoder = {character: byte for byte, character in zip(alphabet, characters, strict=True)}
    cached = (encoder, decoder)
    _byte_level_tables.cached = cached  # type: ignore[attr-defined]
    return cached


def _byte_level_spelling(raw: bytes) -> str:
    encoder, _decoder = _byte_level_tables()
    return "".join(encoder[byte] for byte in raw)


def _spelling_nbytes(spelling: str) -> int | None:
    _encoder, decoder = _byte_level_tables()
    try:
        return len(bytes(decoder[ord(character)] for character in spelling))
    except KeyError:
        return None


def _vocab_nbytes(tokenizer: Tokenizer, token_id: int) -> int | None:
    """UTF-8 bytes of one vocab token, or None when it is not ByteLevel."""
    cache = getattr(tokenizer, "_mint_token_nbytes", None)
    if cache is None:
        cache = {}
        try:
            setattr(tokenizer, "_mint_token_nbytes", cache)
        except (AttributeError, TypeError):
            cache = None
    if cache is not None and token_id in cache:
        stored = cache[token_id]
        return stored if stored >= 0 else None
    backend = getattr(tokenizer, "backend_tokenizer", None)
    model = getattr(backend, "model", None) if backend is not None else None
    id_to_token = getattr(model, "id_to_token", None)
    if id_to_token is None and backend is not None:
        id_to_token = getattr(backend, "id_to_token", None)
    size: int | None = None
    if id_to_token is not None:
        spelling = id_to_token(int(token_id))
        if isinstance(spelling, str) and spelling:
            size = _spelling_nbytes(spelling)
    if cache is not None:
        cache[token_id] = size if size is not None else -1
    return size


def _added_token_table(tokenizer: Tokenizer) -> tuple[re.Pattern[str] | None, dict[str, int]]:
    """Longest-first added-token matcher, the same strings ``encode`` would cut on."""
    cached = getattr(tokenizer, "_mint_added_token_table", None)
    if cached is not None:
        return cached
    pairs: list[tuple[str, int]] = []
    backend = getattr(tokenizer, "backend_tokenizer", None)
    decoder = getattr(backend, "get_added_tokens_decoder", None) if backend is not None else None
    if decoder is not None:
        for token_id, token in decoder().items():
            content = getattr(token, "content", "")
            if content:
                pairs.append((content, int(token_id)))
    else:
        token_by_text = getattr(tokenizer, "_token_by_text", {})
        for spelling in getattr(tokenizer, "_specials", ()):
            if spelling in token_by_text:
                pairs.append((spelling, int(token_by_text[spelling])))
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    pattern = re.compile("|".join(re.escape(text) for text, _ in pairs)) if pairs else None
    table = (pattern, {text: token_id for text, token_id in pairs})
    try:
        setattr(tokenizer, "_mint_added_token_table", table)
    except (AttributeError, TypeError):
        pass
    return table


def _gap_byte_lengths(tokenizer: Tokenizer, gap: str, ids: list[int]) -> list[int]:
    """UTF-8 byte length of each id. A token may end inside a code point."""
    if not ids:
        return []
    expected = len(gap.encode("utf-8"))
    vocab = [_vocab_nbytes(tokenizer, token_id) for token_id in ids]
    if all(size is not None for size in vocab) and sum(vocab) == expected:  # type: ignore[arg-type]
        return [int(size) for size in vocab]
    parts: list[str] = []
    for token_id in ids:
        try:
            parts.append(_decode_ids(tokenizer, [token_id]))
        except (TypeError, ValueError, OverflowError):
            parts = []
            break
    if parts and "".join(parts) == gap:
        return [len(part.encode("utf-8")) for part in parts]
    previous = 0
    lengths: list[int] = []
    for index in range(len(ids)):
        found = None
        target = ids[: index + 1]
        for end in range(previous + 1, len(gap) + 1):
            if list(tokenizer.encode(gap[:end], add_special_tokens=False)) == target:
                found = end
                break
        if found is None:
            raise RendererError("DeepSeek V4.1 could not align BPE tokens with the prompt text")
        lengths.append(len(gap[previous:found].encode("utf-8")))
        previous = found
    if previous != len(gap):
        raise RendererError("DeepSeek V4.1 could not align BPE tokens with the prompt text")
    return lengths


def _gap_token_spans(
    tokenizer: Tokenizer, gap: str, ids: list[int], base: int
) -> list[tuple[int, int, int]]:
    """Byte spans of one BPE gap. ``end`` is an exclusive UTF-8 offset."""
    if not gap:
        return []
    spans: list[tuple[int, int, int]] = []
    cursor = base
    for token_id, size in zip(ids, _gap_byte_lengths(tokenizer, gap, ids), strict=True):
        spans.append((token_id, cursor, cursor + size))
        cursor += size
    return spans


def _encode_with_body_spans(
    tokenizer: Tokenizer, text: str, body_spans: list[tuple[int, int]]
) -> list[tuple[int, int, int]]:
    """One BPE pass. Added tokens inside ``body_spans`` stay ordinary pieces.

    ``body_spans`` are Python character offsets. Returned token spans are
    UTF-8 byte offsets, because a ByteLevel token need not end on a code point.
    """
    if not text:
        return []
    pattern, token_ids = _added_token_table(tokenizer)
    kept: list[tuple[int, int, int]] = []
    if pattern is not None:
        for match in pattern.finditer(text):
            start, end = match.start(), match.end()
            if any(left <= start and end <= right for left, right in body_spans):
                continue
            kept.append((start, end, token_ids[match.group()]))
    located: list[tuple[int, int, int]] = []
    cursor = 0
    byte_cursor = 0
    for start, end, token_id in kept:
        gap = text[cursor:start]
        located.extend(
            _gap_token_spans(tokenizer, gap, _encode_body_ids(tokenizer, gap), byte_cursor)
        )
        byte_cursor += len(gap.encode("utf-8"))
        token_bytes = len(text[start:end].encode("utf-8"))
        located.append((token_id, byte_cursor, byte_cursor + token_bytes))
        byte_cursor += token_bytes
        cursor = end
    tail = text[cursor:]
    located.extend(
        _gap_token_spans(tokenizer, tail, _encode_body_ids(tokenizer, tail), byte_cursor)
    )
    return located


def _to_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps(value, ensure_ascii=True)


def _budget(effort: str | int) -> int:
    if type(effort) is int and 1 <= effort <= 100:
        return effort
    if type(effort) is str and effort in _EFFORT_BUDGETS:
        return _EFFORT_BUDGETS[effort]
    allowed = ", ".join(DEEPSEEK_V4_1_REASONING_EFFORTS)
    raise ValueError(
        "DeepSeek V4.1 reasoning_effort must be an int in [1, 100] or one of "
        f"{allowed}"
    )


def _split_tool_name(name: str, namespace: str | None = None) -> tuple[str | None, str]:
    prefix, separator, bare_name = name.partition("::")
    if separator:
        if namespace not in (None, prefix):
            raise RendererError(f"Conflicting tool namespaces: {namespace} != {prefix}")
        namespace, name = prefix, bare_name
    if "::" in name:
        raise RendererError(f"Tool name must not contain '::': {name}")
    if namespace is not None and "::" in namespace:
        raise RendererError(f"Tool namespace must not contain '::': {namespace}")
    return namespace, name


def _tool_name_for_encoding(tool: Mapping[str, Any]) -> str:
    namespace = tool.get("namespace")
    if isinstance(namespace, dict):
        namespace_name = namespace.get("name")
        if not isinstance(namespace_name, str):
            raise RendererError("DeepSeek V4.1 tool namespace is missing a string name")
        namespace = namespace_name
    if namespace is not None and not isinstance(namespace, str):
        raise RendererError("DeepSeek V4.1 tool namespace must be a string or object")
    raw_name = tool.get("name")
    if not isinstance(raw_name, str):
        raise RendererError("DeepSeek V4.1 tool is missing a string name")
    namespace, name = _split_tool_name(raw_name, namespace)
    return name if namespace is None else f"{namespace}::{name}"


def _bare_tool_spec(tool: Any) -> dict[str, Any]:
    """Accept a bare ToolSpec or an OpenAI wrapped tool, and return the function body."""
    if not isinstance(tool, Mapping):
        raise RendererError("DeepSeek V4.1 tool spec must be a mapping")
    function = tool.get("function")
    if isinstance(function, Mapping):
        spec = dict(function)
        if tool.get("namespace") is not None:
            spec["namespace"] = tool["namespace"]
        return spec
    return dict(tool)


def _openai_visible_text(content: Any) -> str:
    """Flatten string or text parts for ``to_openai_message``. Rendering does not use this."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    pieces: list[str] = []
    for part in content:
        if isinstance(part, str):
            pieces.append(part)
            continue
        if not isinstance(part, Mapping) or part.get("type") == "thinking":
            continue
        if part.get("type") not in (None, "text") or "text" not in part:
            continue
        text = part.get("text")
        pieces.append(text if isinstance(text, str) else "")
    return "".join(pieces)


def _tools_from_openai(tools: list[Any]) -> list[dict[str, Any]]:
    functions: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, Mapping) or "function" not in tool:
            raise RendererError("DeepSeek V4.1 tools must be OpenAI function declarations")
        function = dict(tool["function"])
        if tool.get("namespace") is not None:
            function["namespace"] = tool["namespace"]
        function["name"] = _tool_name_for_encoding(function)
        namespace = function.pop("namespace", None)
        if isinstance(namespace, dict) and namespace.get("description"):
            function["description"] = (
                namespace["description"] + "\n" + (function.get("description") or "")
            )
        functions.append(function)
    return functions


def _render_tools(tools: list[Any]) -> str:
    schemas = "\n".join(_to_json(tool) for tool in _tools_from_openai(tools))
    return _TOOLS_TEMPLATE.format(
        tool_schemas=schemas,
        dsml=_DSML,
        think_open=_THINK_OPEN,
        think_close=_THINK_CLOSE,
    )


def _as_openai_tool_call(tool_call: Any) -> dict[str, Any]:
    function = getattr(tool_call, "function", None)
    if isinstance(tool_call, ToolCall) or function is not None:
        return {
            "type": "function",
            "id": getattr(tool_call, "id", None) or "",
            "function": {
                "name": function.name,
                "arguments": function.arguments,
            },
        }
    if isinstance(tool_call, Mapping) and isinstance(tool_call.get("function"), Mapping):
        return dict(tool_call)
    raise RendererError("DeepSeek V4.1 tool call must be a ToolCall or OpenAI function call")


def _tool_calls_from_openai(tool_calls: list[Any]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for raw in tool_calls:
        tool_call = _as_openai_tool_call(raw)
        function = tool_call["function"]
        namespace, name = _split_tool_name(
            str(function["name"]),
            tool_call.get("namespace") or function.get("namespace"),
        )
        call: dict[str, Any] = {"name": name, "arguments": function.get("arguments")}
        if namespace is not None:
            call["namespace"] = namespace
        calls.append(call)
    return calls


def _argument_fields(tool_call: Mapping[str, Any]) -> list[tuple[str, str, bool]]:
    """One DSML parameter per object key. JSON strings are parsed, not rejected."""
    arguments = tool_call.get("arguments")
    if not isinstance(arguments, dict):
        for _ in range(2):
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    break
            else:
                break
        if not isinstance(arguments, dict):
            arguments = {"arguments": tool_call.get("arguments")}
    fields = []
    for key, value in arguments.items():
        is_string = isinstance(value, str)
        rendered = value if is_string else _to_json(value)
        fields.append((str(key), rendered, is_string))
    return fields


def _tool_call_segments(tool_calls: list[Any]) -> list[tuple[str, bool]]:
    """Only an authored ``｜DSML｜`` is one ``encode``. The gap around it is body BPE.

    Official ``encode`` cuts at that added token and merges inside the gap, so
    ``}</`` and ``>`` plus a newline stay one token. Cutting the gap at ``<`` or ``>`` blocks
    those merges. A ``｜DSML｜`` or ``<think>`` inside a name, key, or value is
    still part of the gap, so it stays ordinary BPE instead of another shell id.
    """
    segments: list[tuple[str, bool]] = [
        ("\n\n<", False),
        (_DSML, True),
        (" calls>\n", False),
    ]
    calls = _tool_calls_from_openai(tool_calls)
    for index, tool_call in enumerate(calls):
        if index:
            segments.append(("\n", False))
        segments.append(("<", False))
        segments.append((_DSML, True))
        segments.append((' invoke name="', False))
        segments.append((_tool_name_for_encoding(tool_call), False))
        segments.append(('">\n', False))
        fields = _argument_fields(tool_call)
        for field_index, (key, rendered, is_string) in enumerate(fields):
            if field_index:
                segments.append(("\n", False))
            segments.append(("<", False))
            segments.append((_DSML, True))
            segments.append((' parameter name="', False))
            segments.append((key, False))
            segments.append((f'" string="{str(is_string).lower()}">', False))
            if rendered:
                segments.append((rendered, False))
            segments.append(("</", False))
            segments.append((_DSML, True))
            segments.append((" parameter>", False))
        segments.append(("\n</", False))
        segments.append((_DSML, True))
        segments.append((" invoke>", False))
    segments.append(("\n</", False))
    segments.append((_DSML, True))
    segments.append((" calls>", False))
    return segments


def _coerce_part(part: Any) -> Any:
    if isinstance(part, str):
        return {"type": "text", "text": part}
    if isinstance(part, Mapping) and part.get("type") is None and "text" in part:
        text = part.get("text")
        return {"type": "text", "text": text if isinstance(text, str) else ""}
    return part


def _validate_no_image_token(message: Mapping[str, Any]) -> None:
    # Re-preparing an already expanded message would see the placeholder we
    # wrote into the text. The first pass already rejected a raw placeholder.
    if "_deepseek_images" in message:
        return
    content = message.get("content")
    if isinstance(content, str) and _IMAGE in content:
        raise RendererError(
            f"Message content contains image special token '{_IMAGE}'. "
            "Images should be provided as image content blocks."
        )
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and _IMAGE in reasoning:
        raise RendererError(f"reasoning_content contains image special token '{_IMAGE}'")


def _is_image_block(block: Any) -> bool:
    return isinstance(block, Mapping) and block.get("type") in ("image", "image_url")


def _extract_image(block: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize one image block into the record ``load_image_bytes`` reads.

    Official records use ``source``, ``url``, or ``data``. Cookbook ``ImagePart``
    puts the same payload under ``image`` (a path, data URI, URL, or PIL image).
    """
    record: dict[str, Any] = {"type": "image"}
    if block.get("type") == "image_url":
        image_url = block.get("image_url")
        if isinstance(image_url, str):
            record["url"] = image_url
        else:
            record["url"] = (image_url or {}).get("url", "")
    else:
        for key in ("source", "url", "data", "image"):
            if key in block:
                record[key] = block[key]
    if not any(record.get(key) for key in ("source", "url", "data", "image")):
        raise RendererError("Image block does not contain a valid source")
    return record


def _process_image_blocks(blocks: list[Any]) -> tuple[list[Any], list[dict[str, Any]]]:
    processed: list[Any] = []
    images: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, Mapping):
            processed.append(block)
            continue
        if _is_image_block(block):
            placeholder = {"type": "text", "text": _IMAGE}
            if "_preview_index" in block:
                placeholder["_preview_index"] = block["_preview_index"]
            processed.append(placeholder)
            images.append(_extract_image(block))
            continue
        if block.get("type") == "tool_result" and isinstance(block.get("content"), list):
            copied = dict(block)
            nested, nested_images = _process_image_blocks(
                [_coerce_part(part) for part in block["content"]]
            )
            copied["content"] = nested
            processed.append(copied)
            images.extend(nested_images)
            continue
        if block.get("type") == "text":
            text = block.get("text") or ""
            if _IMAGE in text:
                raise RendererError(
                    f"Text block contains image placeholder '{_IMAGE}'. "
                    "Images should be separate content blocks."
                )
        processed.append(block)
    return processed, images


def _process_images(message: dict[str, Any]) -> None:
    # SFT rebuilds the generation prefix from messages this function already
    # normalized. Those text blocks contain the placeholder we wrote. Walking
    # them again would reject that placeholder and drop the image records.
    if "_deepseek_images" in message:
        return
    content = message.get("content")
    if isinstance(content, list) and "content_blocks" not in message:
        message["content_blocks"] = [_coerce_part(part) for part in content]
    if message.get("content_blocks"):
        blocks, images = _process_image_blocks(message["content_blocks"])
        message["content_blocks"] = blocks
        message["_deepseek_images"] = images
        if not isinstance(message.get("content"), str):
            texts = [
                block.get("text", "")
                for block in message["content_blocks"]
                if isinstance(block, Mapping) and block.get("type") == "text"
            ]
            message["content"] = "\n\n".join(texts)
    else:
        message["_deepseek_images"] = []


def _image_records(message: Mapping[str, Any]) -> list[dict[str, Any]]:
    records = message.get("_deepseek_images") or []
    return list(records)


class _VisionArgs:
    """1017 vision fields. ``prepare_vl_inputs`` reads these attribute names."""

    image_token_id = _IMAGE_TOKEN_ID
    vision_patch_size = _VISION_PATCH_SIZE
    vision_downsample_ratio = _VISION_DOWNSAMPLE_RATIO
    vision_max_n_token = _VISION_MAX_N_TOKEN
    vision_min_pixels = _VISION_MIN_PIXELS
    vision_max_wh_ratio = _VISION_MAX_WH_RATIO


_VISION = _VisionArgs()


@dataclass
class DeepSeekImageInput:
    """One image span in the expanded token sequence.

    ``start`` is the index of ``IMAGE_START`` in that sequence. ``patches`` is
    ``(n_vit_h * n_vit_w, 3, 14, 14)`` bfloat16. ``types`` is the span's token
    types, not the whole sequence.
    """

    start: int
    patches: Any
    n_vit_h: int
    n_vit_w: int
    types: Any


def _num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def _llm_grid(best_height: int, best_width: int) -> tuple[int, int]:
    patch = _VISION.vision_patch_size
    downsample = _VISION.vision_downsample_ratio
    return math.ceil((best_height // patch) / downsample), math.ceil(
        (best_width // patch) / downsample
    )


def _solve_resize_ratio(height: float, width: float) -> tuple[int, int]:
    """Largest aspect-preserving pixel size whose token grid still fits."""
    patch = _VISION.vision_patch_size
    downsample = _VISION.vision_downsample_ratio
    max_n_token = _VISION.vision_max_n_token
    ratio = height / width
    max_w_float = math.sqrt((max_n_token - 2) / ratio + 0.25) - 0.5
    max_h_float = max_w_float * ratio
    cell = patch * downsample
    if max_w_float < 1.0:
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return (
        math.floor(height * beta / patch) * patch,
        math.floor(width * beta / patch) * patch,
    )


def _safe_resize(
    height: float, width: float, best_height: int, best_width: int
) -> tuple[int, int, int, int]:
    patch = _VISION.vision_patch_size
    downsample = _VISION.vision_downsample_ratio
    max_n_token = _VISION.vision_max_n_token
    n_llm_h, n_llm_w = _llm_grid(best_height, best_width)
    if _num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = _solve_resize_ratio(height, width)
        n_llm_h, n_llm_w = _llm_grid(best_height, best_width)
        if _num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
            raise RendererError(
                f"Image still uses {_num_image_tokens(n_llm_h, n_llm_w)} tokens "
                f"after shrinking to the {max_n_token} token budget"
            )
    return n_llm_h, n_llm_w, best_height, best_width


def _load_image_bytes(record: Mapping[str, Any]) -> bytes:
    """Load image bytes from raw/base64 data, an Anthropic source, URL, or path."""
    data = record.get("data")
    if isinstance(data, bytes):
        return data
    if isinstance(data, str):
        return base64.b64decode(data)

    source = record.get("source")
    if isinstance(source, dict):
        if source.get("data") is not None:
            return base64.b64decode(source["data"])
        if source.get("url"):
            return _load_image_bytes({"url": source["url"]})

    image = record.get("image")
    if image is not None:
        if isinstance(image, str):
            return _load_image_bytes({"url": image})
        if isinstance(image, bytes):
            return image
        try:
            from PIL import Image
        except ImportError as exc:
            raise RendererError("DeepSeek V4.1 images require pillow") from exc
        if isinstance(image, Image.Image):
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            return buffer.getvalue()

    url = record.get("url")
    if isinstance(url, str) and url:
        if url.startswith("data:"):
            header, _, payload = url.partition(",")
            if ";base64" not in header:
                raise RendererError(f"Unsupported data URL encoding: {header}")
            return base64.b64decode(payload)
        if url.startswith(("http://", "https://")):
            with urlopen(url, timeout=30) as response:
                return response.read()
        with open(url, "rb") as file:
            return file.read()

    raise RendererError(f"Cannot load image from record: {list(record.keys())}")


def _plan_image_grid(width: float, height: float) -> tuple[int, int, int, int]:
    """Resize plan for an image of the given original size."""
    patch = _VISION.vision_patch_size
    max_wh_ratio = _VISION.vision_max_wh_ratio
    if max_wh_ratio is not None and width > height * max_wh_ratio:
        width = height * max_wh_ratio
    if 0 < width * height < _VISION.vision_min_pixels:
        ratio = (_VISION.vision_min_pixels / (width * height)) ** 0.5
        width = int(width * ratio)
        height = int(height * ratio)
    best_width = math.ceil(width / patch) * patch
    best_height = math.ceil(height / patch) * patch
    return _safe_resize(height, width, best_height, best_width)


def _load_image(record: Mapping[str, Any]) -> tuple[Any, int, int, int, int]:
    """Load one image record into ViT patches and the LLM grid size."""
    try:
        import numpy as np
        import torch
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise RendererError(
            "DeepSeek V4.1 images require pillow, numpy, and torch"
        ) from exc

    patch = _VISION.vision_patch_size
    try:
        raw = _load_image_bytes(record)
        with Image.open(io.BytesIO(raw)) as source:
            image = source.convert("RGB")
    except (OSError, ValueError) as exc:
        raise RendererError(f"DeepSeek V4.1 could not load image: {exc}") from exc

    n_llm_h, n_llm_w, best_height, best_width = _plan_image_grid(image.width, image.height)
    n_vit_h, n_vit_w = best_height // patch, best_width // patch
    max_wh_ratio = _VISION.vision_max_wh_ratio
    if max_wh_ratio is not None and image.width >= max_wh_ratio * image.height:
        image = image.resize((best_width, best_height))
    else:
        image = ImageOps.pad(image, (best_width, best_height), color=(127, 127, 127))
    pixels = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255
    pixels = ((pixels - 0.5) / 0.5).to(torch.bfloat16)
    patches = (
        pixels.reshape(3, n_vit_h, patch, n_vit_w, patch)
        .permute(1, 3, 0, 2, 4)
        .reshape(n_vit_h * n_vit_w, 3, patch, patch)
    )
    return patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w


def _image_token_types(n_llm_h: int, n_llm_w: int) -> Any:
    """Aligner grid in reading order, one ``IMAGE_NEW_LINE`` per row."""
    import torch

    types = [_TYPE_IMAGE_START]
    types += ([_TYPE_IMAGE] * n_llm_w + [_TYPE_IMAGE_NEW_LINE]) * n_llm_h
    types.append(_TYPE_IMAGE_END)
    return torch.tensor(types, dtype=torch.int64)


def _stamp_block(block: Any, message: Mapping[str, Any]) -> Any:
    """Keep supervision and source indices through tool merging and sorting."""
    if not isinstance(block, Mapping) or ("trainable" not in message and "_preview_index" not in message):
        return block
    stamped = dict(block)
    if "trainable" in message:
        stamped["_trainable"] = bool(message["trainable"])
    if "_preview_index" in message:
        stamped["_preview_index"] = message["_preview_index"]
    return stamped


def _merge_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for message in messages:
        message = copy.deepcopy(message)
        role = message.get("role")
        if role == "tool":
            content = message.get("content", "")
            if message.get("content_blocks") and not isinstance(message.get("content"), str):
                content = message["content_blocks"]
            tool_block = _stamp_block(
                {
                    "type": "tool_result",
                    "tool_use_id": message.get("tool_call_id", ""),
                    "content": content,
                },
                message,
            )
            if (
                merged
                and merged[-1].get("role") == "user"
                and "content_blocks" in merged[-1]
            ):
                merged[-1]["content_blocks"].append(tool_block)
            else:
                entry: dict[str, Any] = {"role": "user", "content_blocks": [tool_block]}
                if "trainable" in message:
                    entry["trainable"] = bool(message["trainable"])
                merged.append(entry)
            continue
        if role == "user":
            content_blocks = message.get("content_blocks")
            if content_blocks is None:
                content = message.get("content", "")
                content_blocks = (
                    content
                    if isinstance(content, list)
                    else [{"type": "text", "text": content}]
                )
            content_blocks = [_stamp_block(block, message) for block in content_blocks]
            if (
                merged
                and merged[-1].get("role") == "user"
                and "content_blocks" in merged[-1]
                and merged[-1].get("task") is None
            ):
                merged[-1]["content_blocks"].extend(content_blocks)
            else:
                message["content_blocks"] = content_blocks
                merged.append(message)
            continue
        merged.append(message)
    return merged


def _record_preview(
    preview: _Preview,
    message: dict[str, Any],
    header: list[tuple[str, bool]],
    output: list[tuple[str, bool]],
) -> None:
    preview.marker = _IMAGE
    preview.record_text(message, "header", "".join(text for text, _ in header))
    blocks = message.get("content_blocks") if message["role"] == "user" else None
    if not blocks:
        preview.record_text(message, "output", "".join(text for text, _ in output))
        return

    # Merged turns keep the source of each block. Separators belong to the
    # previous block, as in _output_segment_weights. The final block owns the suffix.
    cursor = 0
    for i, block in enumerate(blocks):
        end = len(output) if i == len(blocks) - 1 else cursor + len(_block_segments(block)) + 1
        text = "".join(piece for piece, _ in output[cursor:end])
        source = block.get("_preview_index") if isinstance(block, Mapping) else None
        preview.parts.append(("context", source, text))
        cursor = end


def _output_segment_weights(
    message: Mapping[str, Any], output: list[tuple[str, bool]], output_weight: float
) -> list[float]:
    """One weight per output segment. Mixed ``_trainable`` flags split a merged turn.

    The ``\\n\\n`` between blocks keeps the previous block's weight. A token that
    BPE merges across that boundary stays with the later piece, so a few boundary
    bytes can follow the next block. The block bodies themselves keep their flags.
    """
    blocks = message.get("content_blocks") or []
    stamped = [
        block
        for block in blocks
        if isinstance(block, Mapping) and "_trainable" in block
    ]
    if not stamped:
        return [output_weight] * len(output)
    weights: list[float] = []
    previous = output_weight
    for index, block in enumerate(blocks):
        if isinstance(block, Mapping) and "_trainable" in block:
            weight = float(block["_trainable"])
        else:
            weight = output_weight
        segments = _block_segments(block)
        if index:
            weights.append(previous)
        weights.extend([weight] * len(segments))
        previous = weight
    while len(weights) < len(output):
        weights.append(output_weight)
    if len(weights) != len(output):
        raise RendererError(
            "DeepSeek merged user turn weights do not match its output segments"
        )
    return weights


def _messages_have_reasoning(messages: list[Any]) -> bool:
    """True when an assistant turn carries reasoning_content or a thinking part."""
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        if "reasoning_content" in message and message.get("reasoning_content") is not None:
            return True
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == "thinking" for part in content
        ):
            return True
    return False


def _visual_tokens(width: int, height: int) -> int:
    """Training-package grid.

    Same geometry as Fireworks Cookbook's ``DeepseekV41ImageTokenCounter``
    (Apache-2.0):
    https://github.com/fw-ai/cookbook/blob/72c34d2b111f0d80e9d4317eeb78c2f165864fa5/training/renderer/deepseek_v41.py
    The license text is ``LICENSE.fireworks-cookbook`` at the render package root.
    """
    patch, downsample = _VISION_PATCH_SIZE, _VISION_DOWNSAMPLE_RATIO
    min_pixels, max_tokens = _VISION_MIN_PIXELS, _VISION_MAX_N_TOKEN
    if width * height < min_pixels:
        scale = math.sqrt(min_pixels / (width * height))
        width, height = int(width * scale), int(height * scale)

    cols = math.ceil(math.ceil(width / patch) / downsample)
    rows = math.ceil(math.ceil(height / patch) / downsample)
    if rows * (cols + 1) + 2 > max_tokens:
        ratio = height / width
        col_limit = math.sqrt((max_tokens - 2) / ratio + 0.25) - 0.5
        row_limit = col_limit * ratio
        if col_limit < 1:
            cols, rows = 1, (max_tokens - 2) // 2
        elif row_limit < 1:
            cols, rows = max_tokens - 3, 1
        else:
            cell = patch * downsample
            scale = min(
                math.floor(col_limit) * cell / width, math.floor(row_limit) * cell / height
            )
            cols = math.ceil(math.floor(width * scale / patch) / downsample)
            rows = math.ceil(math.floor(height * scale / patch) / downsample)
    return rows * (cols + 1) + 2


def _image_chunk_bytes(record: Mapping[str, Any]) -> bytes:
    payload: Any = None
    for key in ("image", "url", "source", "data"):
        if record.get(key):
            payload = record[key]
            break
    if isinstance(payload, (bytes, bytearray)):
        return bytes(payload)
    if isinstance(payload, str) and payload.startswith("data:"):
        _, _, encoded = payload.partition(",")
        try:
            return base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError) as exc:
            raise RendererError("DeepSeek V4.1 image data URI is not valid base64") from exc
    raise RendererError("DeepSeek V4.1 image chunks need a PNG or JPEG data URI")


def _image_chunk(record: Mapping[str, Any]) -> tinker.types.ImageChunk:
    from PIL import Image

    raw = _image_chunk_bytes(record)
    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        if image.format not in ("PNG", "JPEG"):
            raise RendererError("DeepSeek V4.1 images must be PNG or JPEG")
        width, height = image.size
        image_format = "png" if image.format == "PNG" else "jpeg"
    return tinker.types.ImageChunk(
        data=raw,
        format=image_format,
        expected_tokens=_visual_tokens(width, height),
    )


def _sort_tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    last_order: dict[str, int] = {}
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            last_order = {}
            for index, tool_call in enumerate(message["tool_calls"]):
                call = _as_openai_tool_call(tool_call)
                tool_id = call.get("id") or ""
                if tool_id:
                    last_order[str(tool_id)] = index
        elif message.get("role") == "user" and message.get("content_blocks"):
            tool_blocks = [
                block
                for block in message["content_blocks"]
                if isinstance(block, Mapping) and block.get("type") == "tool_result"
            ]
            if len(tool_blocks) > 1 and last_order:
                sorted_blocks = sorted(
                    tool_blocks,
                    key=lambda block: last_order.get(str(block.get("tool_use_id", "")), 0),
                )
                cursor = 0
                rewritten = []
                for block in message["content_blocks"]:
                    if isinstance(block, Mapping) and block.get("type") == "tool_result":
                        rewritten.append(sorted_blocks[cursor])
                        cursor += 1
                    else:
                        rewritten.append(block)
                message["content_blocks"] = rewritten
    return messages


def _find_last_user_index(messages: list[dict[str, Any]]) -> int:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        role = message.get("role")
        if role == "user" or (role == "system" and index > 0):
            blocks = message.get("content_blocks")
            if blocks and not any(
                isinstance(block, Mapping) and block.get("type") in ("text", "image", "image_url")
                for block in blocks
            ):
                continue
            return index
    return -1


def _user_body(message: Mapping[str, Any]) -> str:
    return "".join(text for text, _atomic in _content_segments(message))


def _content_segments(message: Mapping[str, Any]) -> list[tuple[str, bool]]:
    """Text pieces of one message. True means a renderer-authored image placeholder.

    Ordinary text, including a literal ``<think>`` inside a tool result, stays
    unmarked so it can take the body BPE path.
    """
    blocks = message.get("content_blocks")
    if not blocks:
        content = message.get("content")
        if isinstance(content, str) and content:
            return [(content, False)]
        return []
    parts = [_block_segments(block) for block in blocks]
    segments: list[tuple[str, bool]] = []
    for index, part in enumerate(parts):
        if index:
            segments.append(("\n\n", False))
        segments.extend(part)
    return segments


def _block_segments(block: Any) -> list[tuple[str, bool]]:
    if not isinstance(block, Mapping):
        return [(str(block), False)]
    block_type = block.get("type")
    if block_type == "text":
        text = block.get("text") or ""
        return [(text, text == _IMAGE)]
    if block_type == "tool_result":
        return [
            ("<tool_result>", False),
            *_tool_inner_segments(block.get("content", "")),
            ("</tool_result>", False),
        ]
    return [(f"[Unsupported {block_type}]", False)]


def _tool_inner_segments(content: Any) -> list[tuple[str, bool]]:
    if isinstance(content, list):
        nested = [_nested_text_segments(part) for part in content]
        segments: list[tuple[str, bool]] = []
        for index, part in enumerate(nested):
            if index:
                segments.append(("\n\n", False))
            segments.extend(part)
        return segments
    if isinstance(content, str):
        return [(content, False)] if content else []
    if content is None:
        return []
    return [(str(content), False)]


def _nested_text_segments(nested: Any) -> list[tuple[str, bool]]:
    if isinstance(nested, Mapping) and nested.get("type") == "text":
        text = nested.get("text") or ""
        return [(text, text == _IMAGE)]
    kind = nested.get("type") if isinstance(nested, Mapping) else type(nested).__name__
    return [(f"[Unsupported {kind}]", False)]


def _normalize_assistant(message: dict[str, Any]) -> None:
    if message.get("role") != "assistant":
        return
    if "reasoning_content" in message and message.get("reasoning_content") is None:
        message.pop("reasoning_content")
    content = message.get("content")
    has_field = "reasoning_content" in message
    if has_field and not isinstance(message.get("reasoning_content"), str):
        raise RendererError("DeepSeek V4.1 reasoning_content must be a string")
    if isinstance(content, list):
        reasoning_parts: list[str] = []
        kept: list[Any] = []
        for part in content:
            if isinstance(part, Mapping) and part.get("type") == "thinking":
                reasoning = part.get("thinking")
                if not isinstance(reasoning, str):
                    raise RendererError(
                        "DeepSeek V4.1 ThinkingPart requires a string 'thinking' field"
                    )
                reasoning_parts.append(reasoning)
                continue
            kept.append(part)
        if reasoning_parts:
            if has_field:
                raise RendererError(
                    "use either reasoning_content or ThinkingPart for DeepSeek V4.1 "
                    "reasoning, not both"
                )
            message["reasoning_content"] = "".join(reasoning_parts)
            message["content"] = kept
            return
    if has_field:
        return
    fragment = split_serving_fragment(message.get("content"))
    if fragment is not None:
        message["reasoning_content"] = fragment[0]
        message["content"] = fragment[1]


def _fold_tool_declare(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = list(messages)
    for index, message in enumerate(result):
        if message.get("role") != "tool_declare":
            continue
        try:
            tools = json.loads(message.get("content") or "[]")
        except json.JSONDecodeError as exc:
            raise RendererError(
                f"DeepSeek V4.1 tool_declare content must be JSON: {exc}"
            ) from exc
        if not isinstance(tools, list):
            raise RendererError("DeepSeek V4.1 tool_declare content must be a JSON list")
        if index == 0:
            result[0] = {"role": "system", "content": "", "tools": tools}
        elif index == 1 and result[0].get("role") == "system":
            if result[0].get("tools"):
                raise RendererError(
                    "DeepSeek V4.1 received tools both on the system message and as tool_declare"
                )
            result[0] = {**result[0], "tools": tools}
            del result[index]
            return _fold_tool_declare(result)
        else:
            raise RendererError(
                "DeepSeek V4.1 tool declarations must come first or right after the "
                "first system message; use create_conversation_prefix_with_tools"
            )
    return result


def _prepare_messages(messages: list[Message]) -> tuple[list[dict[str, Any]], int, bool]:
    prepared = [copy.deepcopy(dict(message)) for message in messages]
    for message in prepared:
        _normalize_assistant(message)
        _validate_no_image_token(message)
    prepared = _fold_tool_declare(prepared)
    has_tools = any(message.get("tools") for message in prepared)
    prepared = _merge_tool_messages(prepared)
    prepared = _sort_tool_results(prepared)
    for message in prepared:
        _process_images(message)
    return prepared, _find_last_user_index(prepared), has_tools


def _think_token(index: int, *, thinking: bool, drop: bool, last_user_index: int) -> str:
    if thinking and (not drop or index >= last_user_index):
        return _THINK_OPEN
    return _THINK_CLOSE


def _split_transition(
    message: Mapping[str, Any],
    index: int,
    messages: list[dict[str, Any]],
    *,
    thinking: bool,
    drop: bool,
    last_user_index: int,
) -> tuple[str, str]:
    """Return ``(stays_on_message, assistant_scaffold)`` for the official transition."""
    if index + 1 < len(messages) and messages[index + 1].get("role") not in (
        "assistant",
        "latest_reminder",
    ):
        return "", ""
    task = message.get("task")
    if task is not None:
        if task not in _TASK_TOKENS:
            raise RendererError(
                f"Invalid task: {task!r}. Valid tasks are: {list(_TASK_TOKENS)}"
            )
        if task != "action":
            return _TASK_TOKENS[task], ""
        think = _THINK_OPEN if thinking else _THINK_CLOSE
        return "", _ASSISTANT + think + _TASK_TOKENS["action"]
    role = message.get("role")
    if role == "user" or (role == "system" and index > 0):
        think = _think_token(
            index, thinking=thinking, drop=drop, last_user_index=last_user_index
        )
        return "", _ASSISTANT + think
    return "", ""


class DeepSeekV41FlashRenderer(Renderer):
    """DeepSeek-V4.1-Flash renderer in thinking mode.

    ``reasoning_effort`` selects the numeric budget on the first system line.
    Default ``high`` (75). ``enable_thinking=False`` is official chat mode:
    no budget line, and the assistant header ends in ``</think>``.

    Historical reasoning is dropped unless tools are declared or
    ``strip_thinking_from_history`` is False. ``supervise_reasoning`` only
    moves an existing think span between header and output.

    Image blocks stay one placeholder in the prompt string. The token
    sequence expands each placeholder into the 1017 image span. ``image_inputs``
    lists those spans in order for the sequence just built.

    ``image_chunks=True`` leaves the placeholder as one token and emits an
    ``ImageChunk`` instead of that span. ``reasoning_effort='none'`` inside
    ``reasoning_effort_scope`` is chat mode for that one render.
    """

    supports_streaming = False
    reasoning_efforts = DEEPSEEK_V4_1_REASONING_EFFORTS

    def __init__(
        self,
        tokenizer: Tokenizer,
        *,
        reasoning_effort: str | int = "high",
        enable_thinking: bool = True,
        supervise_reasoning: bool = True,
        strip_thinking_from_history: bool = True,
        image_chunks: bool = False,
    ) -> None:
        super().__init__(tokenizer)
        self._budget = _budget(reasoning_effort)
        self.reasoning_effort: str | int = reasoning_effort
        self.enable_thinking = bool(enable_thinking)
        self.disables_thinking = not self.enable_thinking
        self.supervise_reasoning = bool(supervise_reasoning)
        self.strip_thinking_from_history = bool(strip_thinking_from_history)
        self.image_chunks = bool(image_chunks)
        self.image_inputs: list[DeepSeekImageInput] = []
        self._chunk_records: list[dict[str, Any]] = []
        self._bos = self._encode(_BOS)
        (self._eos_token,) = self._encode(_EOS)

    def _encode(self, text: str) -> list[int]:
        if not text:
            return []
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def _encode_segments(self, segments: list[tuple[str, bool]]) -> list[int]:
        """Atomic pieces use ``encode``. Adjacent body pieces use GLM's body BPE.

        ``tokenizer.encode`` still matches added tokens whose ``special`` flag
        is false, so a ``<think>`` written by the user would become one id.
        Body text is the normalizer, pre-tokenizer, and BPE model only.
        Role markers, the think scaffold, EOS, and image placeholders are
        atomic. Inside a tool call only the authored ``｜DSML｜`` is atomic;
        ``<``, ``>``, and the newlines we insert stay in the neighboring body
        span so BPE can merge them with the name or value. A control spelling
        inside user text, reasoning, a tool result, a tool name, or a parameter
        key or value is body text, including ``<think>``, ``</think>``, role
        markers, EOS, and ``｜DSML｜``.
        """
        ids: list[int] = []
        body: list[str] = []

        def flush() -> None:
            text = "".join(body)
            body.clear()
            if text:
                ids.extend(_encode_body_ids(self.tokenizer, text))

        for text, atomic in segments:
            if not text:
                continue
            if atomic:
                flush()
                ids.extend(self._encode(text))
            else:
                body.append(text)
        flush()
        return ids

    def _rendered(
        self,
        header: list[tuple[str, bool]],
        output: list[tuple[str, bool]],
        records: list[dict[str, Any]] | None = None,
    ) -> RenderedMessage:
        header_ids = self._encode_segments(header)
        output_ids = self._encode_segments(output)
        if records:
            header_ids, output_ids = self._expand_message_tokens(
                header_ids, output_ids, records
            )
        return RenderedMessage(
            header=tinker.EncodedTextChunk(tokens=header_ids) if header_ids else None,
            output=[tinker.EncodedTextChunk(tokens=output_ids)] if output_ids else [],
        )

    def _expand_message_tokens(
        self,
        header_ids: list[int],
        output_ids: list[int],
        records: list[dict[str, Any]],
    ) -> tuple[list[int], list[int]]:
        placeholder = self._encode(_IMAGE)
        if placeholder != [_IMAGE_TOKEN_ID]:
            raise RendererError(
                f"Tokenizer id for '{_IMAGE}' is {placeholder}, expected [{_IMAGE_TOKEN_ID}]"
            )
        pending = iter(records)
        header_ids = self._replace_image_tokens(header_ids, pending)
        output_ids = self._replace_image_tokens(output_ids, pending)
        if any(True for _ in pending):
            raise RendererError(
                f"Found fewer image tokens than the {len(records)} image records"
            )
        return header_ids, output_ids

    def _replace_image_tokens(self, token_ids: list[int], pending: Iterator[dict[str, Any]]) -> list[int]:
        if self.image_chunks:
            for token in token_ids:
                if token != _IMAGE_TOKEN_ID:
                    continue
                try:
                    record = next(pending)
                except StopIteration as exc:
                    raise RendererError("Found more image tokens than image records") from exc
                self._chunk_records.append(record)
            return list(token_ids)
        expanded: list[int] = []
        for token in token_ids:
            if token != _IMAGE_TOKEN_ID:
                expanded.append(token)
                continue
            try:
                record = next(pending)
            except StopIteration as exc:
                raise RendererError("Found more image tokens than image records") from exc
            patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = _load_image(record)
            types = _image_token_types(n_llm_h, n_llm_w)
            self.image_inputs.append(
                DeepSeekImageInput(
                    start=-1,
                    patches=patches,
                    n_vit_h=n_vit_h,
                    n_vit_w=n_vit_w,
                    types=types,
                )
            )
            expanded.extend([_IMAGE_TOKEN_ID] * int(types.shape[0]))
        return expanded

    def _place_image_starts(self, model_input: tinker.ModelInput) -> None:
        if not self.image_inputs:
            return
        tokens = model_input.to_ints()
        cursor = 0
        for item in self.image_inputs:
            width = int(item.types.shape[0])
            found = None
            limit = len(tokens) - width + 1
            while cursor < limit:
                if tokens[cursor : cursor + width] == [_IMAGE_TOKEN_ID] * width:
                    found = cursor
                    break
                cursor += 1
            if found is None:
                raise RendererError("expanded image span is missing from the token sequence")
            item.start = found
            cursor = found + width

    def _check_image_coverage(self, model_input: tinker.ModelInput) -> None:
        """Reject a finished sequence whose image tokens have no span records."""
        present = sum(token == _IMAGE_TOKEN_ID for token in model_input.to_ints())
        covered = sum(int(item.types.shape[0]) for item in self.image_inputs)
        if present != covered:
            raise RendererError(
                f"DeepSeek V4.1 image tokens ({present}) do not match "
                f"recorded spans ({covered})"
            )

    @property
    def _thinking(self) -> bool:
        return self.enable_thinking and self._current_effort() != "none"

    @property
    def _bos_tokens(self) -> list[int]:
        return list(self._bos)

    @property
    def has_extension_property(self) -> bool:
        return not (self._thinking and self.strip_thinking_from_history)

    def get_stop_sequences(self) -> list[int]:
        return [self._eos_token]

    def _current_effort(self) -> str | int:
        override = _RENDER_EFFORT.get()
        return self.reasoning_effort if override is None else override

    def check_row_reasoning_effort(self, effort: Any, messages: list[Any]) -> None:
        """Reject a chat-mode row that still carries reasoning. Other values must be a budget."""
        if effort == "none":
            if _messages_have_reasoning(messages):
                raise ValueError(
                    "reasoning_effort=none cannot be combined with reasoning_content"
                )
            return
        _budget(effort)

    @contextmanager
    def reasoning_effort_scope(self, effort: Any) -> Iterator[None]:
        """Use this budget for one render, then restore the constructor value.

        ``none`` is chat mode for this render: no budget line, and the assistant
        header ends in ``</think>``. Named efforts and integers ``1``–``100`` only
        change the budget line.
        """
        if effort != "none":
            _budget(effort)
        token = _RENDER_EFFORT.set(effort)
        try:
            yield
        finally:
            _RENDER_EFFORT.reset(token)

    def _opening(self, index: int, role: str) -> str:
        if index != 0:
            return ""
        effort = _budget(self._current_effort()) if self._thinking else None
        effort_line = _EFFORT_TEMPLATE.format(budget=effort) if effort is not None else ""
        if effort_line or role == "system":
            return _SYSTEM + effort_line
        return ""

    def _state(self) -> _RenderState:
        state = _RENDER_STATE.get()
        if state is None:
            raise RendererError(
                "DeepSeek V4.1 render_message was called outside build_generation_prompt "
                "or build_supervised_example"
            )
        return state

    def _message_extra(
        self,
        message: Mapping[str, Any],
        index: int,
        messages: list[dict[str, Any]],
        *,
        drop: bool,
        last_user_index: int,
    ) -> str:
        stay, scaffold = _split_transition(
            message,
            index,
            messages,
            thinking=self._thinking,
            drop=drop,
            last_user_index=last_user_index,
        )
        next_role = messages[index + 1]["role"] if index + 1 < len(messages) else None
        if next_role == "latest_reminder":
            return stay + scaffold
        if next_role in ("assistant", None):
            return stay
        return ""

    def render_message(self, message: Message, ctx: RenderContext) -> RenderedMessage:
        header, output, records = self._parts_for_message(ctx.idx)
        return self._rendered(header, output, records)

    def _parts_for_message(
        self, index: int
    ) -> tuple[list[tuple[str, bool]], list[tuple[str, bool]], list[dict[str, Any]]]:
        state = self._state()
        messages = state.messages
        current = messages[index]
        role = current.get("role")
        opening = self._opening(index, str(role))
        extra = self._message_extra(
            current,
            index,
            messages,
            drop=state.drop_thinking,
            last_user_index=state.last_user_index,
        )

        if role == "system":
            output = _content_segments(current)
            header = opening if index == 0 else _SYSTEM
            # The effort line already ends with two newlines and lives in the
            # header encode. An empty system body puts the next block's
            # separator against those newlines. Official BPE merges that into
            # one token, so the separator has to join the header string.
            fold_separator = not output and header.endswith("\n\n")
            if current.get("tools"):
                tools_text = _render_tools(current["tools"])
                if fold_separator:
                    header += "\n\n"
                    output.append((tools_text, True))
                    fold_separator = False
                else:
                    output.append(("\n\n" + tools_text, True))
            # Official ``if response_format`` skips empty values such as [].
            if current.get("response_format"):
                prefix, _schema = _RESPONSE_FORMAT.split("{schema}")
                if fold_separator:
                    header += "\n\n"
                    output.append((prefix, True))
                    fold_separator = False
                else:
                    output.append(("\n\n" + prefix, True))
                output.append((_to_json(current["response_format"]), False))
            if extra:
                output.append((extra, True))
            return [(header, True)], output, _image_records(current)

        if role == "user":
            output = _content_segments(current)
            if extra:
                output.append((extra, True))
            return [(opening + _USER, True)], output, _image_records(current)

        if role == "latest_reminder":
            output = _content_segments(current)
            if extra:
                output.append((extra, True))
            return (
                [(opening + _LATEST_REMINDER, True)],
                output,
                _image_records(current),
            )

        if role != "assistant":
            raise RendererError(f"Unsupported role for DeepSeek V4.1: {role!r}")

        scaffold = ""
        if index > 0:
            _stay, scaffold = _split_transition(
                messages[index - 1],
                index - 1,
                messages,
                thinking=self._thinking,
                drop=state.drop_thinking,
                last_user_index=state.last_user_index,
            )
        previous_task = index > 0 and messages[index - 1].get("task") is not None
        think: list[tuple[str, bool]] = []
        if self._thinking and not previous_task:
            if not state.drop_thinking or index > state.last_user_index:
                reasoning = current.get("reasoning_content") or ""
                if reasoning:
                    think.append((reasoning, False))
                think.append((_THINK_CLOSE, True))
        answer = _content_segments(current)
        if current.get("tool_calls"):
            answer.extend(_tool_call_segments(current["tool_calls"]))
        if not current.get("wo_eos", False):
            answer.append((_EOS, True))
        header = [(opening + scaffold, True)]
        records = _image_records(current)
        if think and self.supervise_reasoning:
            return header, [*think, *answer], records
        if think:
            return [*header, *think], answer, records
        return header, answer, records

    def _bind(self, messages: list[Message]) -> tuple[_RenderState, list[dict[str, Any]]]:
        prepared, last_user_index, has_tools = _prepare_messages(messages)
        if self.image_chunks:
            for message in prepared:
                if message.get("_deepseek_images") and message.get("role") != "user":
                    raise RendererError(
                        "DeepSeek V4.1 training images must be in user messages"
                    )
        drop = self._thinking and self.strip_thinking_from_history and not has_tools
        return _RenderState(prepared, last_user_index, drop), prepared

    def _suffix_text(self, role: str) -> str:
        state = _RENDER_STATE.get()
        if role != "assistant":
            markers = {
                "user": _USER,
                "system": _SYSTEM,
                "latest_reminder": _LATEST_REMINDER,
            }
            if role not in markers:
                raise RendererError(f"unsupported DeepSeek V4.1 generation role: {role!r}")
            return markers[role]
        if state is None or not state.messages:
            return ""
        last_index = len(state.messages) - 1
        _stay, scaffold = _split_transition(
            state.messages[last_index],
            last_index,
            state.messages,
            thinking=self._thinking,
            drop=state.drop_thinking,
            last_user_index=state.last_user_index,
        )
        return scaffold

    def _get_generation_suffix(self, role: str, ctx: RenderContext) -> list[int]:
        del ctx
        return self._encode(self._suffix_text(role))

    def _turn_weights(
        self, messages: list[dict[str, Any]], train_on_what: TrainOnWhat
    ) -> list[tuple[float, float]]:
        """Header and output loss weights, matching the cookbook base class."""
        last_user_idx = max(
            (idx for idx, message in enumerate(messages) if message["role"] == "user"),
            default=-1,
        )
        rows: list[tuple[float, float]] = []  # 0.0 or 1.0, one pair per message
        for idx, message in enumerate(messages):
            if train_on_what == TrainOnWhat.CUSTOMIZED:
                assert "trainable" in message, (
                    "When using CUSTOMIZED train_on_what, each message must have a trainable field: True if loss is applied on this message, False otherwise"
                )
            else:
                assert "trainable" not in message, (
                    "When using non-CUSTOMIZED train_on_what, each message must not have a trainable field. Either change train_on_what to CUSTOMIZED or remove the trainable field from the message"
                )
            is_last_message = idx == len(messages) - 1
            is_assistant = message["role"] == "assistant"
            is_user_or_system = message["role"] in ["user", "system"]
            is_after_last_user = last_user_idx == -1 or idx > last_user_idx
            header_weight = float(train_on_what == TrainOnWhat.ALL_TOKENS)
            if train_on_what == TrainOnWhat.LAST_ASSISTANT_MESSAGE:
                output_has_weight = is_last_message and is_assistant
            elif train_on_what == TrainOnWhat.LAST_ASSISTANT_TURN:
                output_has_weight = is_assistant and is_after_last_user
            elif train_on_what == TrainOnWhat.ALL_ASSISTANT_MESSAGES:
                output_has_weight = is_assistant
            elif train_on_what == TrainOnWhat.ALL_MESSAGES:
                output_has_weight = True
            elif train_on_what == TrainOnWhat.ALL_TOKENS:
                output_has_weight = True
            elif train_on_what == TrainOnWhat.ALL_USER_AND_SYSTEM_MESSAGES:
                output_has_weight = is_user_or_system
            elif train_on_what == TrainOnWhat.CUSTOMIZED:
                output_has_weight = bool(message.get("trainable", False))
            else:
                raise RendererError(f"Unknown train_on_what: {train_on_what}")
            rows.append((header_weight, float(output_has_weight)))
        return rows

    def _stitched_pieces(
        self,
        messages: list[dict[str, Any]],
        weights: list[tuple[float, float]] | None,
        suffix: str,
        prefill: str | None,
    ) -> tuple[list[list[int]], list[float]]:
        """Encode the whole prompt once, then give each piece the tokens that end in it.

        Official ``encode`` merges across message boundaries. Token ends are
        UTF-8 byte offsets: a ByteLevel piece may stop inside a code point.
        A token that covers two pieces stays on the later piece, so the id
        sequence matches and the earlier piece has no token for those bytes.
        """
        pieces: list[tuple[str, bool, float]] = []
        records: list[dict[str, Any]] = []
        self._chunk_records = []
        if self._bos_tokens:
            pieces.append((_BOS, False, 0.0))
        preview = _active_preview.get()
        for index, message in enumerate(messages):
            header_weight, output_weight = (0.0, 0.0) if weights is None else weights[index]
            header, output, message_records = self._parts_for_message(index)
            if preview is not None:
                _record_preview(preview, message, header, output)
            records.extend(message_records)
            segment_weights = _output_segment_weights(message, output, output_weight)
            for text, atomic in header:
                if text:
                    pieces.append((text, not atomic, header_weight))
            for (text, atomic), weight in zip(output, segment_weights, strict=True):
                if text:
                    pieces.append((text, not atomic, weight))
        if suffix:
            pieces.append((suffix, False, 0.0))
        if prefill:
            pieces.append((prefill, False, 0.0))

        text = "".join(piece for piece, _body, _weight in pieces)
        body_spans: list[tuple[int, int]] = []
        piece_bytes: list[tuple[int, int]] = []
        char_cursor = 0
        byte_cursor = 0
        for piece, is_body, _weight in pieces:
            char_start = char_cursor
            char_cursor += len(piece)
            byte_start = byte_cursor
            byte_cursor += len(piece.encode("utf-8"))
            piece_bytes.append((byte_start, byte_cursor))
            if is_body:
                body_spans.append((char_start, char_cursor))
        located = _encode_with_body_spans(self.tokenizer, text, body_spans)
        buckets: list[list[int]] = [[] for _ in pieces]
        owner = 0
        last_piece = len(pieces) - 1
        for token_id, start, end in located:
            point = end - 1 if end > start else start
            while owner < last_piece and point >= piece_bytes[owner][1]:
                owner += 1
            buckets[owner].append(token_id)

        if records:
            placeholder = self._encode(_IMAGE)
            if placeholder != [_IMAGE_TOKEN_ID]:
                raise RendererError(
                    f"Tokenizer id for '{_IMAGE}' is {placeholder}, expected [{_IMAGE_TOKEN_ID}]"
                )
        pending = iter(records)
        expanded_buckets: list[list[int]] = []
        expanded_weights: list[float] = []
        for token_ids, (_piece, _body, weight) in zip(buckets, pieces, strict=True):
            expanded = self._replace_image_tokens(token_ids, pending)
            if not expanded:
                continue
            expanded_buckets.append(expanded)
            expanded_weights.extend([weight] * len(expanded))
        if any(True for _ in pending):
            raise RendererError(
                f"Found fewer image tokens than the {len(records)} image records"
            )
        return expanded_buckets, expanded_weights

    def _model_input_from_buckets(
        self, buckets: list[list[int]], weights: list[float]
    ) -> tuple[tinker.ModelInput, list[float]]:
        if not self.image_chunks:
            chunks = [
                tinker.EncodedTextChunk(tokens=bucket) for bucket in buckets if bucket
            ]
            return tinker.ModelInput(chunks=chunks), weights
        records = iter(self._chunk_records)
        chunks: list[Any] = []
        spliced: list[float] = []
        cursor = 0
        seen = 0
        for bucket in buckets:
            if not bucket:
                continue
            start = 0
            for index, token in enumerate(bucket):
                if token != _IMAGE_TOKEN_ID:
                    continue
                if index > start:
                    piece = bucket[start:index]
                    chunks.append(tinker.EncodedTextChunk(tokens=piece))
                    spliced.extend(weights[cursor : cursor + len(piece)])
                    cursor += len(piece)
                try:
                    record = next(records)
                except StopIteration as exc:
                    raise RendererError("Found more image tokens than image records") from exc
                image = _image_chunk(record)
                chunks.append(image)
                cursor += 1
                span = int(image.length)
                if span != int(image.expected_tokens):
                    raise RendererError(
                        "DeepSeek V4.1 image chunk length does not match expected_tokens"
                    )
                spliced.extend([0.0] * span)
                seen += 1
                start = index + 1
            if start < len(bucket):
                piece = bucket[start:]
                chunks.append(tinker.EncodedTextChunk(tokens=piece))
                spliced.extend(weights[cursor : cursor + len(piece)])
                cursor += len(piece)
        if cursor != len(weights) or seen != len(self._chunk_records):
            raise RendererError("DeepSeek V4.1 renderer did not preserve all images")
        return tinker.ModelInput(chunks=chunks), spliced

    def build_generation_prompt(
        self,
        messages: list[Message],
        role: str = "assistant",
        prefill: str | None = None,
    ) -> tinker.ModelInput:
        """Token prefix a sampler would see for these messages.

        SFT does not send this return value to a sampler.
        ``build_supervised_example`` calls it while building the training
        datum and sets this prefix's loss weights to 0. The prefix tokens
        stay in the sequence; loss starts after them.
        """
        nested = _IMAGE_BUILD.get()
        saved = self.image_inputs
        self.image_inputs = []
        image_flag = _IMAGE_BUILD.set(True)
        try:
            state, prepared = self._bind(messages)
            token = _RENDER_STATE.set(state)
            try:
                buckets, flat_weights = self._stitched_pieces(
                    prepared, None, self._suffix_text(role), prefill
                )
                result, _flat = self._model_input_from_buckets(buckets, flat_weights)
            finally:
                _RENDER_STATE.reset(token)
            if nested:
                # This call only measures the prefix. Keep the supervised
                # sequence's records. If that list is still empty, keep the
                # spans this prefix just expanded instead of putting the empty
                # list back.
                if saved:
                    self.image_inputs = saved
            elif not self.image_chunks:
                self._place_image_starts(result)
                self._check_image_coverage(result)
            return result
        except Exception:
            if not nested:
                self.image_inputs = []
            else:
                self.image_inputs = saved or self.image_inputs
            raise
        finally:
            _IMAGE_BUILD.reset(image_flag)

    def build_supervised_example(
        self,
        messages: list[Message],
        train_on_what: TrainOnWhat = TrainOnWhat.LAST_ASSISTANT_MESSAGE,
    ) -> tuple[tinker.ModelInput, torch.Tensor]:
        self.image_inputs = []
        image_flag = _IMAGE_BUILD.set(True)
        try:
            state, prepared = self._bind(messages)
            token = _RENDER_STATE.set(state)
            try:
                import torch

                buckets, weights = self._stitched_pieces(
                    prepared,
                    self._turn_weights(prepared, train_on_what),
                    "",
                    None,
                )
                model_input, weights = self._model_input_from_buckets(buckets, weights)
                result = (
                    model_input,
                    torch.tensor(weights, dtype=torch.float32),
                )
            finally:
                _RENDER_STATE.reset(token)
            if not self.image_chunks:
                self._place_image_starts(result[0])
                self._check_image_coverage(result[0])
            return result
        except Exception:
            self.image_inputs = []
            raise
        finally:
            _IMAGE_BUILD.reset(image_flag)

    def parse_response(self, response: list[int]) -> tuple[Message, ParseTermination]:
        if self._thinking:
            (think_open,) = self._encode(_THINK_OPEN)
            (think_close,) = self._encode(_THINK_CLOSE)
            if think_close in response and (not response or response[0] != think_open):
                response = [think_open, *response]
        message, termination = parse_response_for_stop_token(
            response, self.tokenizer, self._eos_token
        )
        if not termination.is_clean:
            return message, termination
        content = message["content"]
        if not isinstance(content, str):
            return message, termination
        block = _CALLS_BLOCK_RE.search(content)
        tool_calls, unparsed = self._parse_tool_calls(block.group(0)) if block else ([], [])
        if block:
            after = content[block.end() :]
            if after.strip():
                unparsed.append(
                    UnparsedToolCall(raw_text=after, error="Invalid DSML: output after calls block")
                )
            content = content[: block.start()]
        if _CALLS_OPEN in content and _CALLS_CLOSE not in content:
            unparsed.append(
                UnparsedToolCall(raw_text=content, error="Invalid DSML: unterminated calls block")
            )
        if tool_calls:
            message["tool_calls"] = tool_calls
        if unparsed:
            message["unparsed_tool_calls"] = unparsed
        if self._thinking:
            content = content.removeprefix(_THINK_OPEN)
            if _THINK_CLOSE in content:
                reasoning, content = content.split(_THINK_CLOSE, 1)
                parts: list[Any] = [{"type": "thinking", "thinking": reasoning}]
                if content:
                    parts.append({"type": "text", "text": content})
                message["content"] = parts
            else:
                message["content"] = [{"type": "thinking", "thinking": content}]
                termination = ParseTermination.MALFORMED
        else:
            parts = parse_think_blocks(content)
            message["content"] = parts if parts is not None else content
        return message, termination

    def _parse_tool_calls(self, block: str) -> tuple[list[ToolCall], list[UnparsedToolCall]]:
        body = block.removeprefix("\n\n").removeprefix(_CALLS_OPEN).removesuffix(_CALLS_CLOSE)
        invokes = list(_INVOKE_RE.finditer(body))
        if not invokes or _INVOKE_RE.sub("", body).strip():
            return [], [UnparsedToolCall(raw_text=block, error="Invalid DSML: malformed invoke")]
        tool_calls: list[ToolCall] = []
        unparsed: list[UnparsedToolCall] = []
        for invoke in invokes:
            name, params_text = invoke.group(1), invoke.group(2)
            arguments: dict[str, Any] = {}
            try:
                if not name.strip():
                    raise ValueError("empty function name")
                if _PARAM_RE.sub("", params_text).strip():
                    raise ValueError("text outside parameters")
                for param in _PARAM_RE.finditer(params_text):
                    key, is_string, value = param.groups()
                    if not key.strip():
                        raise ValueError("empty parameter name")
                    if key in arguments:
                        raise ValueError(f"duplicate parameter {key!r}")
                    arguments[key] = value if is_string == "true" else json.loads(value)
            except (json.JSONDecodeError, ValueError) as exc:
                unparsed.append(
                    UnparsedToolCall(raw_text=invoke.group(0), error=f"Invalid DSML: {exc}")
                )
                continue
            tool_calls.append(
                ToolCall(
                    function=ToolCall.FunctionBody(
                        name=name, arguments=json.dumps(arguments, ensure_ascii=False)
                    )
                )
            )
        return tool_calls, unparsed

    def to_openai_message(self, message: Message) -> dict[str, Any]:
        result: dict[str, Any] = {"role": message["role"]}
        raw = dict(message)
        if message["role"] == "assistant":
            _normalize_assistant(raw)
            result["content"] = _openai_visible_text(raw.get("content"))
            if "reasoning_content" in raw:
                result["reasoning_content"] = raw["reasoning_content"]
        else:
            content = message.get("content")
            if isinstance(content, str) or isinstance(content, list):
                result["content"] = _openai_visible_text(content)
            else:
                result["content"] = _user_body(dict(message))
        if message.get("tool_calls"):
            result["tool_calls"] = []
            for tool_call in message["tool_calls"]:
                call = _as_openai_tool_call(tool_call)
                function = dict(call["function"])
                arguments = function.get("arguments")
                parsed: Any = arguments
                if isinstance(arguments, str):
                    try:
                        parsed = json.loads(arguments)
                    except json.JSONDecodeError:
                        parsed = {"arguments": arguments}
                if not isinstance(parsed, dict):
                    parsed = {"arguments": arguments}
                result["tool_calls"].append(
                    {
                        "type": "function",
                        "id": call.get("id") or "",
                        "function": {"name": function.get("name"), "arguments": parsed},
                    }
                )
        if message["role"] == "tool":
            if "tool_call_id" in message:
                result["tool_call_id"] = message["tool_call_id"]
            if "name" in message:
                result["name"] = message["name"]
        return result

    def create_conversation_prefix_with_tools(
        self, tools: list[ToolSpec], system_prompt: str = ""
    ) -> list[Message]:
        if not system_prompt and not tools:
            return []
        message: dict[str, Any] = {"role": "system", "content": system_prompt}
        if tools:
            message["tools"] = [
                {"type": "function", "function": _bare_tool_spec(tool)} for tool in tools
            ]
        return [message]  # type: ignore[list-item]

    def __reduce__(self) -> tuple:
        renderer_name = getattr(self, "_renderer_name", None)
        model_name = getattr(self, "_model_name", None)
        if renderer_name is None or model_name is None:
            return super().__reduce__()
        return (
            _unpickle_deepseek_renderer,
            (
                renderer_name,
                model_name,
                getattr(self, "_has_image_processor", False),
                self.supervise_reasoning,
                self.reasoning_effort,
                self.enable_thinking,
                self.strip_thinking_from_history,
                self.image_chunks,
            ),
        )


class DeepSeekV41FlashDisableThinkingRenderer(DeepSeekV41FlashRenderer):
    """Chat mode. Official ``thinking_mode='chat'``, not a ``disable_thinking`` field."""

    disables_thinking = True

    def __init__(
        self,
        tokenizer: Tokenizer,
        *,
        supervise_reasoning: bool = True,
        strip_thinking_from_history: bool = True,
        image_chunks: bool = False,
    ) -> None:
        super().__init__(
            tokenizer,
            reasoning_effort="high",
            enable_thinking=False,
            supervise_reasoning=supervise_reasoning,
            strip_thinking_from_history=strip_thinking_from_history,
            image_chunks=image_chunks,
        )


def _unpickle_deepseek_renderer(
    renderer_name: str,
    model_name: str,
    has_image_processor: bool,
    supervise_reasoning: bool,
    reasoning_effort: str | int,
    enable_thinking: bool,
    strip_thinking_from_history: bool,
    image_chunks: bool,
) -> DeepSeekV41FlashRenderer:
    from mint_render.base import _unpickle_renderer

    renderer = _unpickle_renderer(renderer_name, model_name, has_image_processor)
    renderer.supervise_reasoning = bool(supervise_reasoning)
    renderer.reasoning_effort = reasoning_effort
    renderer.enable_thinking = bool(enable_thinking)
    renderer.disables_thinking = not renderer.enable_thinking
    renderer.strip_thinking_from_history = bool(strip_thinking_from_history)
    renderer.image_chunks = bool(image_chunks)
    if reasoning_effort != "none":
        renderer._budget = _budget(reasoning_effort)
    return renderer


def register_deepseek_v4_1_renderers() -> None:
    """Register MinT's DeepSeek-V4.1-Flash text renderers."""
    register_renderer(
        DEEPSEEK_V4_1_FLASH_RENDERER,
        lambda tokenizer, image_processor=None: DeepSeekV41FlashRenderer(tokenizer),
    )
    register_renderer(
        DEEPSEEK_V4_1_FLASH_DISABLE_THINKING_RENDERER,
        lambda tokenizer, image_processor=None: DeepSeekV41FlashDisableThinkingRenderer(
            tokenizer
        ),
    )
    register_renderer(
        DEEPSEEK_V4_1_PRESERVE_THINKING_RENDERER,
        lambda tokenizer, image_processor=None: DeepSeekV41FlashRenderer(
            tokenizer, strip_thinking_from_history=False
        ),
    )


register_deepseek_v4_1_renderers()


__all__ = [
    "DEEPSEEK_V4_1_FLASH_DISABLE_THINKING_RENDERER",
    "DEEPSEEK_V4_1_FLASH_RENDERER",
    "DEEPSEEK_V4_1_PRESERVE_THINKING_RENDERER",
    "DEEPSEEK_V4_1_REASONING_EFFORTS",
    "DeepSeekV41FlashDisableThinkingRenderer",
    "DeepSeekV41FlashRenderer",
    "register_deepseek_v4_1_renderers",
]
