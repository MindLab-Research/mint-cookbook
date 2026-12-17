"""Qwen4 renderer: segment encoding, tight think blocks, and multimodal placeholders.

Protocol segments recognize control tokens. Message text does not, so a literal
``<think>`` or ``<|image_pad|>`` in user text stays ordinary BPE. See
``CONTRACT.md``.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import tinker
import torch

from mint_render.base import (
    Message,
    ParseTermination,
    RenderContext,
    RenderedMessage,
    Renderer,
    Role,
    ToolCall,
    ToolSpec,
    TrainOnWhat,
    image_to_chunk,
)
from mint_render.exceptions import RendererError
from mint_render.preview import _active_preview
from mint_render.reasoning_source import split_serving_fragment
from mint_render.registry import register_renderer

QWEN4_RENDERER = "MindLab/qwen4"
QWEN4_DISABLE_THINKING_RENDERER = "MindLab/qwen4_disable_thinking"
QWEN4_REASONING_EFFORTS = ("xhigh", "high", "low", "off")

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
VIDEO_PAD = "<|video_pad|>"
AUDIO_START = "<|audio_start|>"
AUDIO_END = "<|audio_end|>"
AUDIO_PAD = "<|audio_pad|>"

# The words `<tools></tools>` belong in the prose. The opening tag is a separate line.
_TOOLS_INTRO = (
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
)
_TOOLS_FORMAT = "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
_TOOLS_EXAMPLE = (
    "<function={function-name}>\n"
    "<parameter={parameter-name}>\n"
    "{parameter-value}\n"
    "</parameter>\n"
    "</function>\n"
)

_TOOLCALL_RE = re.compile(
    rf"{re.escape(TOOL_CALL_OPEN)}\r?\n<function=(?P<name>.*?)>\r?\n"
    rf"(?P<body>.*?)</function>\r?\n{re.escape(TOOL_CALL_CLOSE)}",
    re.DOTALL,
)
_PARAMETER_RE = re.compile(
    r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>",
    re.DOTALL,
)

# (enable_thinking, reasoning_effort) -> effective effort. None is a conflict.
_THINKING_MAPPING: dict[tuple[bool | None, str], str | None] = {
    (None, "off"): "off",
    (None, "low"): "low",
    (None, "high"): "high",
    (None, "xhigh"): "xhigh",
    (False, "off"): "off",
    (False, "low"): None,
    (False, "high"): None,
    (False, "xhigh"): None,
    (True, "off"): None,
    (True, "low"): "low",
    (True, "high"): "high",
    (True, "xhigh"): "xhigh",
}

_RENDER_EFFORT: ContextVar[str | None] = ContextVar("mint_qwen4_effort", default=None)
_SUPPORTED_ROLES = ("system", "user", "assistant", "tool")


@dataclass
class _Segment:
    """One encode boundary. Empty text is kept so trim can see media edges."""

    text: str = ""
    allow_special: bool = False
    trainable: bool = False
    tag: str = ""
    image_source: Any = None
    video_ref: Any = None
    video_replacement: str | None = None

    @property
    def preview_kind(self) -> str:
        if self.tag == "asst/think-body":
            return "assistant_reasoning"
        if self.tag in ("asst/content", "tc/body"):
            return "assistant_content"
        return "special" if self.allow_special else "context"


@dataclass
class _Piece:
    chunk: Any
    trainable: bool
    message_index: int | None


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _as_ints(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [int(item) for item in value]


def _reasoning_to_text(reasoning: Any) -> str:
    """Collapse official ``reasoning_content`` forms to think-block text."""
    if reasoning is None:
        return ""
    if isinstance(reasoning, str):
        return reasoning
    if isinstance(reasoning, list):
        parts: list[str] = []
        for part in reasoning:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") in (None, "text"):
                parts.append(str(part.get("text", "")))
            else:
                parts.append(_as_text(part))
        return "".join(parts)
    return _as_text(reasoning)


def _thinking_texts(content: Any) -> list[str]:
    if not isinstance(content, list):
        return []
    texts: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "thinking" or "thinking" in part:
            thinking = part.get("thinking")
            if not isinstance(thinking, str):
                raise RendererError("Qwen4 ThinkingPart requires a string 'thinking' field")
            texts.append(thinking)
    return texts


def _drop_thinking(content: Any) -> Any:
    if not isinstance(content, list):
        return content
    return [
        part
        for part in content
        if not (
            isinstance(part, dict)
            and (part.get("type") == "thinking" or "thinking" in part)
        )
    ]


def _assistant_reasoning_and_visible(message: dict[str, Any]) -> tuple[str, Any]:
    """Return unstripped reasoning and the visible content.

    ``reasoning_content`` and ThinkingPart together are an error. A serving
    leftover is promoted first; Qwen4 then strips it at render time.
    """
    content = message.get("content", "")
    thinking = _thinking_texts(content)
    has_field = "reasoning_content" in message
    if has_field and thinking:
        raise RendererError(
            "use either reasoning_content or ThinkingPart for Qwen4 reasoning, not both"
        )
    if has_field:
        return _reasoning_to_text(message.get("reasoning_content")), _drop_thinking(content)
    if thinking:
        return "".join(thinking), _drop_thinking(content)
    fragment = split_serving_fragment(content)
    if fragment is not None:
        return fragment
    return "", content


def _image_source(part: dict[str, Any]) -> Any:
    if part.get("type") == "image_url":
        info = part.get("image_url")
        if isinstance(info, dict):
            return info.get("url")
        return info if isinstance(info, str) else None
    for key in ("image", "url", "path"):
        if key in part and part[key] is not None:
            return part[key]
    return None


def _video_ref(part: dict[str, Any]) -> Any:
    if part.get("type") == "video_url":
        info = part.get("video_url", part.get("url"))
        if isinstance(info, dict):
            return info.get("url")
        return info
    for key in ("video", "url", "path"):
        if key in part and part[key] is not None:
            return part[key]
    return None


def _frame_timestamps(
    indices: list[int], fps: float, temporal_patch_size: int, anchor: str
) -> list[float]:
    """Midpoint timestamps for each temporal patch, matching Qwen4's processor."""
    frames = list(indices)
    if len(frames) % temporal_patch_size != 0:
        frames.extend(frames[-1] for _ in range(temporal_patch_size - len(frames) % temporal_patch_size))
    raw = [index / fps for index in frames]
    if anchor == "start":
        return [raw[index] for index in range(0, len(raw), temporal_patch_size)]
    return [
        (raw[index] + raw[index + temporal_patch_size - 1]) / 2
        for index in range(0, len(raw), temporal_patch_size)
    ]


def _video_replacement(part: dict[str, Any]) -> str | None:
    """Expanded pad text, or None when the single placeholder pad should stay."""
    grid = part.get("video_grid_thw")
    if grid is None:
        return None
    values = _as_ints(grid)
    if len(values) != 3:
        raise RendererError("Qwen4 video_grid_thw must have 3 items")
    num_frames, height, width = values
    if num_frames < 1:
        raise RendererError("Qwen4 video_grid_thw frame count must be positive")
    merge = int(part.get("merge_size", 2))
    temporal = int(part.get("temporal_patch_size", 2))
    if merge < 1 or temporal < 1:
        raise RendererError("Qwen4 video merge_size and temporal_patch_size must be positive")
    fps = float(part.get("fps", part.get("video_fps", 24)))
    anchor = str(part.get("timestamp_anchor", "midpoint"))
    indices = part.get("frames_indices")
    frame_indices = (
        list(range(num_frames * temporal)) if indices is None else _as_ints(indices)
    )
    if not frame_indices:
        raise RendererError("Qwen4 video timestamps need frame indices")
    times = _frame_timestamps(frame_indices, fps, temporal, anchor)
    if len(times) != num_frames:
        raise RendererError(
            f"Qwen4 video timestamp count {len(times)} does not match {num_frames} frames"
        )
    frame_seqlen = (height * width) // (merge**2)
    frames: list[str] = []
    for timestamp in times:
        frames.append(
            f"<{timestamp:.1f} seconds>{VISION_START}{VIDEO_PAD * frame_seqlen}{VISION_END}"
        )
    return "".join(frames)


def _parse_parameters(body: str) -> dict[str, Any]:
    arguments: dict[str, Any] = {}
    for parameter in _PARAMETER_RE.finditer(body):
        key = parameter.group("key")
        value = parameter.group("value")
        try:
            arguments[key] = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            arguments[key] = value
    return arguments


class Qwen4Renderer(Renderer):
    """Qwen4 thinking renderer. Default effort is ``high``."""

    reasoning_efforts = QWEN4_REASONING_EFFORTS
    supports_streaming = False

    def __init__(
        self,
        tokenizer: Any,
        image_processor: Any = None,
        reasoning_effort: str = "high",
        enable_thinking: bool | None = None,
        supervise_reasoning: bool = True,
        preserve_thinking: bool = True,
    ):
        super().__init__(tokenizer)
        self.image_processor = image_processor
        self._check_effort(reasoning_effort)
        self._normalize_controls(enable_thinking, reasoning_effort)
        if not isinstance(preserve_thinking, bool):
            raise RendererError("Qwen4 preserve_thinking must be a bool")
        self.reasoning_effort = reasoning_effort
        self.enable_thinking = enable_thinking
        self.supervise_reasoning = bool(supervise_reasoning)
        self.preserve_thinking = preserve_thinking
        self.mm_inputs: list[Any] = []
        self.reorder_tool_results = True
        self.strict_arguments = True
        self._control_ids: dict[str, int] = {}

    @property
    def has_extension_property(self) -> bool:
        """History keeps its think blocks unless ``preserve_thinking`` is false."""
        return self.preserve_thinking

    def _check_effort(self, effort: Any) -> None:
        if effort not in self.reasoning_efforts:
            allowed = ", ".join(self.reasoning_efforts)
            raise RendererError(
                f"{type(self).__name__} reasoning_effort must be one of {allowed}"
            )

    @classmethod
    def _normalize_controls(cls, enable_thinking: bool | None, reasoning_effort: str) -> str:
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise RendererError("Qwen4 enable_thinking must be True, False, or None")
        mapped = _THINKING_MAPPING.get((enable_thinking, reasoning_effort))
        if mapped is None:
            raise RendererError(
                "conflict thinking settings: "
                f"enable_thinking={enable_thinking!r} reasoning_effort={reasoning_effort!r}"
            )
        return mapped

    def check_row_reasoning_effort(self, effort: Any, messages: list[Any]) -> None:
        del messages
        self._check_effort(effort)

    @contextmanager
    def reasoning_effort_scope(self, effort: Any) -> Iterator[None]:
        """Use this effort for one render, then restore the constructor value."""
        self._check_effort(effort)
        self._normalize_controls(self.enable_thinking, effort)
        token = _RENDER_EFFORT.set(effort)
        try:
            yield
        finally:
            _RENDER_EFFORT.reset(token)

    def _effort(self) -> str:
        override = _RENDER_EFFORT.get()
        effort = self.reasoning_effort if override is None else override
        return self._normalize_controls(self.enable_thinking, effort)

    def get_stop_sequences(self) -> list[int]:
        return [self._control_id(IM_END)]

    def _ids(self, text: str, allow_special: bool) -> list[int]:
        if not text:
            return []
        tokenize = getattr(self.tokenizer, "tokenize_segment", None)
        if tokenize is not None:
            return [int(token) for token in tokenize(text, allow_special=allow_special)]
        if not allow_special:
            raise RendererError(
                "Qwen4 data segments require tokenize_segment(text, allow_special=False). "
                "Pass a Qwen4 tokenizer."
            )
        return [int(token) for token in self.tokenizer.encode(text, add_special_tokens=False)]

    def _control_id(self, token: str) -> int:
        cached = self._control_ids.get(token)
        if cached is not None:
            return cached
        encoded = self._ids(token, True)
        if len(encoded) != 1:
            raise RendererError(f"{token!r} must encode to one control token ID")
        self._control_ids[token] = encoded[0]
        return encoded[0]

    def _decode(self, token_ids: list[int]) -> str:
        if not token_ids:
            return ""
        decode = getattr(self.tokenizer, "decode", None)
        if decode is None:
            raise RendererError("Qwen4 parse requires tokenizer.decode")
        return decode(token_ids)

    def _sp(
        self,
        segments: list[_Segment],
        text: str,
        tag: str,
        trainable: bool = False,
    ) -> None:
        if not text:
            return
        segments.append(
            _Segment(text=text, allow_special=True, trainable=trainable, tag=tag)
        )

    def _dt(
        self,
        segments: list[_Segment],
        text: str,
        tag: str,
        trainable: bool = False,
    ) -> None:
        if not text:
            return
        segments.append(
            _Segment(text=text, allow_special=False, trainable=trainable, tag=tag)
        )

    def _normalize_messages(
        self, messages: list[Message], *, preserve_thinking: bool
    ) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = copy.deepcopy(messages)
        for message in msgs:
            if message.get("role") == "developer":
                message["role"] = "system"
            role = message.get("role")
            if role not in _SUPPORTED_ROLES:
                raise RendererError(
                    f"unsupported message role: {role!r}, expected {_SUPPORTED_ROLES}"
                )
            if "reasoning_content" not in message and "reasoning" in message:
                message["reasoning_content"] = message["reasoning"]
                del message["reasoning"]
            if role == "assistant":
                reasoning, visible = _assistant_reasoning_and_visible(message)
                message["reasoning_content"] = reasoning
                message["content"] = visible
        if not preserve_thinking:
            last_user = next(
                (index for index in range(len(msgs) - 1, -1, -1) if msgs[index].get("role") == "user"),
                -1,
            )
            for index, message in enumerate(msgs):
                if index < last_user and message.get("role") == "assistant":
                    message["reasoning_content"] = ""
        if self.reorder_tool_results:
            msgs = self._reorder_tool_results(msgs)
        return msgs

    def _render_content(
        self,
        segments: list[_Segment],
        content: Any,
        tag: str,
        *,
        trainable: bool,
    ) -> None:
        if content is None:
            return
        if isinstance(content, str):
            self._dt(segments, content, tag, trainable=trainable)
            return
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    self._dt(segments, part, tag, trainable=trainable)
                    continue
                if not isinstance(part, dict):
                    raise RendererError(f"unsupported content part: {part!r}")
                part_type = part.get("type")
                if part_type == "text" or (part_type is None and "text" in part):
                    self._dt(segments, str(part.get("text", "")), tag, trainable=trainable)
                elif part_type in ("image", "image_url"):
                    self._append_image(segments, part)
                elif part_type in ("video", "video_url"):
                    self._append_video(segments, part)
                elif part_type in ("audio", "audio_url"):
                    self._sp(
                        segments,
                        f"{AUDIO_START}{AUDIO_PAD}{AUDIO_END}",
                        f"{tag}/audio",
                    )
                else:
                    raise RendererError(f"unsupported content part type: {part_type!r}")
            return
        self._dt(segments, _as_text(content), tag, trainable=trainable)

    def _append_image(self, segments: list[_Segment], part: dict[str, Any]) -> None:
        source = _image_source(part)
        if source is None:
            raise RendererError("Qwen4 image part is missing image data")
        self._sp(segments, VISION_START, "image/start")
        segments.append(_Segment(image_source=source, tag="image"))
        self._sp(segments, VISION_END, "image/end")

    def _append_video(self, segments: list[_Segment], part: dict[str, Any]) -> None:
        ref = _video_ref(part)
        if ref is None:
            raise RendererError("Qwen4 video part is missing video data")
        segments.append(
            _Segment(
                text=f"{VISION_START}{VIDEO_PAD}{VISION_END}",
                allow_special=True,
                trainable=False,
                tag="video",
                video_ref=ref,
                video_replacement=_video_replacement(part),
            )
        )

    def _render_system(
        self, segments: list[_Segment], message: dict[str, Any], tools: list[dict] | None
    ) -> None:
        self._sp(segments, f"{IM_START}system\n", "sys/role")
        content_segments: list[_Segment] = []
        self._render_content(content_segments, message.get("content"), "sys/content", trainable=False)
        segments.extend(content_segments)
        if tools:
            if any(segment.text for segment in content_segments):
                self._sp(segments, "\n\n", "sys/sep")
            self._render_tools_block(segments, tools)
        self._sp(segments, f"{IM_END}\n", "sys/role")

    def _render_user(self, segments: list[_Segment], message: dict[str, Any]) -> None:
        self._sp(segments, f"{IM_START}user\n", "user/role")
        self._render_content(segments, message.get("content"), "user/content", trainable=False)
        self._sp(segments, f"{IM_END}\n", "user/role")

    def _render_tool(self, segments: list[_Segment], message: dict[str, Any]) -> None:
        self._sp(segments, f"{IM_START}tool\n", "tool/role")
        self._render_content(segments, message.get("content"), "tool/content", trainable=False)
        self._sp(segments, f"\n{IM_END}\n", "tool/role")

    def _trim_content(self, segments: list[_Segment]) -> None:
        """Strip only the outer data-text edges, stopping at media or protocol."""
        for segment in segments:
            if not segment.text:
                continue
            if segment.allow_special:
                break
            segment.text = segment.text.lstrip()
            if segment.text:
                break
        for segment in reversed(segments):
            if not segment.text:
                continue
            if segment.allow_special:
                break
            segment.text = segment.text.rstrip()
            if segment.text:
                break

    def _render_assistant(
        self, segments: list[_Segment], message: dict[str, Any], *, thinking_off: bool
    ) -> None:
        self._sp(segments, f"{IM_START}assistant\n", "asst/role")
        content_block: list[_Segment] = []
        self._render_content(
            content_block, message.get("content"), "asst/content", trainable=True
        )
        self._trim_content(content_block)
        reasoning = _reasoning_to_text(message.get("reasoning_content")).strip()
        self._sp(segments, THINK_OPEN, "asst/think-open")
        self._dt(
            segments,
            reasoning,
            "asst/think-body",
            trainable=self.supervise_reasoning,
        )
        close_trainable = not (thinking_off and not reasoning)
        if not self.supervise_reasoning:
            close_trainable = False
        self._sp(segments, THINK_CLOSE, "asst/think-close", trainable=close_trainable)
        segments.extend(content_block)
        for tool_call in message.get("tool_calls") or []:
            segments.extend(self._tool_call_segments(tool_call, trainable=True))
        self._sp(segments, IM_END, "asst/end", trainable=True)
        self._sp(segments, "\n", "asst/nl")

    def _tool_call_segments(self, tool_call: Any, *, trainable: bool) -> list[_Segment]:
        name, arguments = _tool_call_fields(tool_call)
        pairs = self._normalize_arguments(arguments)
        body = [f"<function={name}>\n"]
        for key, value in pairs:
            body.append(f"<parameter={_as_text(key)}>\n{_as_text(value)}\n</parameter>\n")
        body.append("</function>\n")
        return [
            _Segment(
                text=f"{TOOL_CALL_OPEN}\n",
                allow_special=True,
                trainable=trainable,
                tag="tc/open",
            ),
            _Segment(text="".join(body), allow_special=False, trainable=trainable, tag="tc/body"),
            _Segment(text=TOOL_CALL_CLOSE, allow_special=True, trainable=trainable, tag="tc/close"),
        ]

    def _normalize_arguments(self, arguments: Any) -> list[tuple[Any, Any]]:
        if arguments is None:
            return []
        if isinstance(arguments, str):
            stripped = arguments.strip()
            if stripped == "":
                return []
            try:
                arguments = json.loads(stripped)
            except json.JSONDecodeError:
                if self.strict_arguments:
                    raise RendererError(f"tool arguments not valid JSON: {arguments!r}") from None
                return [("", arguments)]
        if isinstance(arguments, dict):
            return list(arguments.items())
        if isinstance(arguments, list):
            pairs: list[tuple[Any, Any]] = []
            for item in arguments:
                if isinstance(item, dict):
                    pairs.extend(item.items())
                elif self.strict_arguments:
                    raise RendererError(f"list argument element must be dict, got {item!r}")
            return pairs
        if self.strict_arguments:
            raise RendererError(f"unsupported arguments type: {type(arguments).__name__}")
        return [("", arguments)]

    def _render_tools_block(self, segments: list[_Segment], tools: list[dict]) -> None:
        self._sp(segments, _TOOLS_INTRO, "tools/prose")
        for tool in tools:
            self._dt(segments, json.dumps(tool, ensure_ascii=False), "tools/schema")
            self._sp(segments, "\n", "tools/sep")
        self._sp(segments, _TOOLS_FORMAT, "tools/prose2")
        self._sp(segments, f"{TOOL_CALL_OPEN}\n", "tools/ex")
        self._dt(segments, _TOOLS_EXAMPLE, "tools/ex")
        self._sp(segments, TOOL_CALL_CLOSE, "tools/ex")

    def create_conversation_prefix_with_tools(
        self, tools: list[ToolSpec], system_prompt: str = ""
    ) -> list[Message]:
        """Carry tool definitions to the effort turn without flattening them into user text."""
        if not tools and not system_prompt:
            return []
        message: dict[str, Any] = {"role": "system", "content": system_prompt}
        if tools:
            message["tools"] = tools
        return [message]  # type: ignore[list-item]

    def _normalize_tools(self, tools: list[Any] | None) -> list[dict]:
        if not tools:
            return []
        normalized: list[dict] = []
        for tool in tools:
            if isinstance(tool, dict) and tool.get("type") == "function" and "function" in tool:
                normalized.append(tool)
            elif isinstance(tool, dict) and "function" in tool:
                normalized.append({"type": "function", "function": tool["function"]})
            elif isinstance(tool, dict):
                normalized.append({"type": "function", "function": tool})
            else:
                raise RendererError(f"unsupported tool spec: {tool!r}")
        return normalized

    def _reorder_tool_results(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Reorder a fully matched tool run to the preceding assistant call order."""
        output: list[dict[str, Any]] = []
        id_index: dict[str, tuple[int, Any]] = {}
        index = 0
        count = len(messages)
        while index < count:
            message = messages[index]
            role = message.get("role")
            if role == "assistant":
                id_index = _tool_call_id_index(message.get("tool_calls"))
                output.append(message)
                index += 1
                continue
            if role != "tool":
                output.append(message)
                index += 1
                continue
            run: list[tuple[int | None, int, dict[str, Any]]] = []
            offset = 0
            unresolved = False
            while index < count and messages[index].get("role") == "tool":
                tool_message = messages[index]
                call_id = tool_message.get("tool_call_id", tool_message.get("id"))
                matched = id_index.get(str(call_id)) if call_id is not None else None
                if matched is None:
                    unresolved = True
                    run.append((None, offset, tool_message))
                else:
                    run.append((matched[0], offset, tool_message))
                offset += 1
                index += 1
            if unresolved:
                output.extend(item[2] for item in run)
            else:
                run.sort(key=lambda item: (item[0], item[1]))
                output.extend(item[2] for item in run)
        return output

    def _generation_suffix(self, role: Role, effort: str) -> list[_Segment]:
        segments: list[_Segment] = []
        if role != "assistant":
            self._sp(segments, f"{IM_START}{role}\n", "gen")
            return segments
        self._sp(segments, f"{IM_START}assistant\n", "gen")
        self._sp(segments, THINK_OPEN, "gen")
        if effort == "off":
            self._sp(segments, THINK_CLOSE, "gen")
        return segments

    def _encode_conversation(
        self,
        messages: list[Message],
        tools: list[Any] | None,
        *,
        add_generation_prompt: bool,
        prefill: str | None,
        role: Role,
    ) -> tuple[list[dict[str, Any]], list[list[_Segment]], list[_Segment]]:
        effort = self._effort()
        rendered = self._normalize_messages(messages, preserve_thinking=self.preserve_thinking)
        if rendered and rendered[0]["role"] == "system" and rendered[0].get("tools"):
            if tools:
                raise RendererError("Qwen4 received tools both in the prefix and as an argument")
            tools = rendered[0].pop("tools")
            if not rendered[0].get("content"):
                rendered.pop(0)
        rendered.insert(0, {"role": "system", "content": f"Reasoning effort is set to {effort}."})
        tools_norm = self._normalize_tools(tools)
        per_message: list[list[_Segment]] = []
        for index, message in enumerate(rendered):
            segments: list[_Segment] = []
            message_role = message.get("role")
            if message_role == "system":
                self._render_system(segments, message, tools_norm if index == 0 and tools_norm else None)
            elif message_role == "user":
                self._render_user(segments, message)
            elif message_role == "assistant":
                self._render_assistant(segments, message, thinking_off=effort == "off")
            elif message_role == "tool":
                self._render_tool(segments, message)
            else:
                raise RendererError(f"unsupported message role: {message_role!r}")
            per_message.append(segments)
        suffix: list[_Segment] = []
        if add_generation_prompt:
            suffix.extend(self._generation_suffix(role, effort))
            if prefill:
                self._dt(suffix, prefill, "prefill")
        return rendered, per_message, suffix

    def _emit_segment(self, segment: _Segment) -> list[Any]:
        if segment.image_source is not None:
            if self.image_processor is None:
                raise RendererError("Qwen4 image parts require an image processor")
            return [image_to_chunk(segment.image_source, self.image_processor)]
        if segment.video_ref is not None:
            self.mm_inputs.append(segment.video_ref)
            ids = self._expand_video_pad(self._ids(segment.text, True), segment.video_replacement)
        else:
            if not segment.text:
                return []
            ids = self._ids(segment.text, segment.allow_special)
        if not ids:
            return []
        return [tinker.types.EncodedTextChunk(tokens=ids)]

    def _expand_video_pad(self, ids: list[int], replacement: str | None) -> list[int]:
        if replacement is None:
            return ids
        pad_id = self._control_id(VIDEO_PAD)
        if ids.count(pad_id) != 1:
            raise RendererError("Qwen4 video placeholder must contain one video pad token")
        expanded = self._ids(replacement, True)
        output: list[int] = []
        for token_id in ids:
            if token_id == pad_id:
                output.extend(expanded)
            else:
                output.append(token_id)
        return output

    def _pieces(
        self,
        messages: list[Message],
        tools: list[Any] | None,
        *,
        add_generation_prompt: bool,
        prefill: str | None,
        role: Role,
    ) -> tuple[list[_Piece], list[dict[str, Any]]]:
        self.mm_inputs = []
        try:
            rendered, per_message, suffix = self._encode_conversation(
                messages,
                tools,
                add_generation_prompt=add_generation_prompt,
                prefill=prefill,
                role=role,
            )
            pieces: list[_Piece] = []
            preview = _active_preview.get()
            for index, segments in enumerate(per_message):
                for segment in segments:
                    if preview is not None:
                        text = preview.marker if segment.image_source is not None else segment.text
                        preview.parts.append((segment.preview_kind, rendered[index].get("_preview_index"), text))
                    for chunk in self._emit_segment(segment):
                        pieces.append(
                            _Piece(
                                chunk=chunk,
                                trainable=bool(segment.trainable and segment.image_source is None),
                                message_index=index,
                            )
                        )
            for segment in suffix:
                for chunk in self._emit_segment(segment):
                    pieces.append(
                        _Piece(chunk=chunk, trainable=False, message_index=None)
                    )
            return pieces, rendered
        except Exception:
            self.mm_inputs = []
            raise

    def render_message(self, message: Message, ctx: RenderContext) -> RenderedMessage:
        """Render one message. Loss splits live on ``build_supervised_example``."""
        del ctx
        pieces, _rendered = self._pieces(
            [message],
            None,
            add_generation_prompt=False,
            prefill=None,
            role="assistant",
        )
        # Drop the synthetic effort system; callers that want the full
        # conversation use build_generation_prompt.
        output = [piece.chunk for piece in pieces if piece.message_index != 0]
        return RenderedMessage(header=None, output=output)

    def build_generation_prompt(
        self,
        messages: list[Message],
        role: Role = "assistant",
        prefill: str | None = None,
        tools: list[Any] | None = None,
    ) -> tinker.ModelInput:
        pieces, _rendered = self._pieces(
            messages,
            tools,
            add_generation_prompt=True,
            prefill=prefill,
            role=role,
        )
        return tinker.ModelInput(chunks=[piece.chunk for piece in pieces])

    def build_supervised_example(
        self,
        messages: list[Message],
        train_on_what: TrainOnWhat = TrainOnWhat.LAST_ASSISTANT_MESSAGE,
        tools: list[Any] | None = None,
    ) -> tuple[tinker.ModelInput, torch.Tensor]:
        self._check_train_flags(messages, train_on_what)
        pieces, rendered = self._pieces(
            messages,
            tools,
            add_generation_prompt=False,
            prefill=None,
            role="assistant",
        )
        last_user = max(
            (index for index, message in enumerate(rendered) if message.get("role") == "user"),
            default=-1,
        )
        weights: list[int] = []
        chunks: list[Any] = []
        count = len(rendered)
        for piece in pieces:
            if piece.message_index is None:
                continue
            message = rendered[piece.message_index]
            selected = _message_selected(
                message,
                piece.message_index,
                count=count,
                last_user=last_user,
                train_on_what=train_on_what,
            )
            weight = 1 if piece.trainable and selected else 0
            chunks.append(piece.chunk)
            weights.extend([weight] * piece.chunk.length)
        return tinker.ModelInput(chunks=chunks), torch.tensor(weights)

    def _check_train_flags(self, messages: list[Message], train_on_what: TrainOnWhat) -> None:
        for message in messages:
            if train_on_what == TrainOnWhat.CUSTOMIZED:
                if "trainable" not in message:
                    raise RendererError(
                        "CUSTOMIZED train_on_what requires a trainable field on every message"
                    )
            elif "trainable" in message:
                raise RendererError(
                    "trainable is only valid when train_on_what is CUSTOMIZED"
                )

    def _normalize_response_tokens(self, response: list[int]) -> list[int]:
        """Put the prefilled think control tokens back in front of a sample."""
        open_id = self._control_id(THINK_OPEN)
        if response and response[0] == open_id:
            return list(response)
        close_id = self._control_id(THINK_CLOSE)
        if self._effort() == "off":
            return [open_id, close_id, *response]
        return [open_id, *response]

    def parse_response(self, response: list[int]) -> tuple[Message, ParseTermination]:
        """Parse assistant ids on control-token boundaries. Incomplete blocks raise."""
        ids = self._normalize_response_tokens(list(response))
        im_end = self._control_id(IM_END)
        think_open = self._control_id(THINK_OPEN)
        think_close = self._control_id(THINK_CLOSE)
        tool_open = self._control_id(TOOL_CALL_OPEN)
        tool_close = self._control_id(TOOL_CALL_CLOSE)
        termination = ParseTermination.MALFORMED
        if im_end in ids:
            ids = ids[: ids.index(im_end)]
            termination = ParseTermination.STOP_SEQUENCE

        def decode(start: int, end: int) -> str:
            return self._decode(ids[start:end])

        def close_after(token_id: int, start: int, label: str) -> int:
            try:
                return ids.index(token_id, start)
            except ValueError:
                raise RendererError(f"incomplete assistant block: missing {label}") from None

        reasoning: str | None = None
        start = 0
        if ids and ids[0] == think_open:
            close = close_after(think_close, 1, THINK_CLOSE)
            reasoning = decode(1, close)
            start = close + 1
        first_tool = next(
            (index for index in range(start, len(ids)) if ids[index] == tool_open),
            len(ids),
        )
        message: dict[str, Any] = {"role": "assistant", "content": decode(start, first_tool)}
        if reasoning is not None:
            message["reasoning_content"] = reasoning
        tool_calls: list[ToolCall] = []
        position = first_tool
        while position < len(ids):
            close = close_after(tool_close, position + 1, TOOL_CALL_CLOSE)
            matched = _TOOLCALL_RE.fullmatch(
                TOOL_CALL_OPEN + decode(position + 1, close) + TOOL_CALL_CLOSE
            )
            if matched is None:
                raise RendererError("invalid tool-call function/parameter markup")
            tool_calls.append(
                ToolCall(
                    function=ToolCall.FunctionBody(
                        name=matched.group("name"),
                        arguments=json.dumps(
                            _parse_parameters(matched.group("body")),
                            ensure_ascii=False,
                        ),
                    )
                )
            )
            position = next(
                (index for index in range(close + 1, len(ids)) if ids[index] == tool_open),
                len(ids),
            )
        if tool_calls:
            message["tool_calls"] = tool_calls
        return message, termination  # type: ignore[return-value]


class Qwen4DisableThinkingRenderer(Qwen4Renderer):
    """Qwen4 with ``reasoning_effort='off'``. The off sentence is still written."""

    def __init__(
        self,
        tokenizer: Any,
        image_processor: Any = None,
        reasoning_effort: str = "off",
        enable_thinking: bool | None = None,
        supervise_reasoning: bool = True,
        preserve_thinking: bool = True,
    ):
        super().__init__(
            tokenizer,
            image_processor=image_processor,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            supervise_reasoning=supervise_reasoning,
            preserve_thinking=preserve_thinking,
        )


def _tool_call_fields(tool_call: Any) -> tuple[str, Any]:
    if isinstance(tool_call, ToolCall):
        return tool_call.function.name, tool_call.function.arguments
    if isinstance(tool_call, dict):
        if isinstance(tool_call.get("function"), dict):
            function = tool_call["function"]
            return function.get("name", ""), function.get("arguments")
        return tool_call.get("name", ""), tool_call.get("arguments")
    raise RendererError(f"unsupported tool call: {tool_call!r}")


def _tool_call_id_index(tool_calls: Any) -> dict[str, tuple[int, Any]]:
    index: dict[str, tuple[int, Any]] = {}
    if not isinstance(tool_calls, list):
        return index
    for position, tool_call in enumerate(tool_calls, start=1):
        if isinstance(tool_call, ToolCall):
            call_id = tool_call.id
            name = tool_call.function.name
        elif isinstance(tool_call, dict):
            call_id = tool_call.get("id")
            function = tool_call.get("function")
            name = function.get("name") if isinstance(function, dict) else tool_call.get("name")
        else:
            continue
        if call_id is None:
            continue
        key = str(call_id)
        if key not in index:
            index[key] = (position, name)
    return index


def _message_selected(
    message: dict[str, Any],
    index: int,
    *,
    count: int,
    last_user: int,
    train_on_what: TrainOnWhat,
) -> bool:
    is_last = index == count - 1
    is_assistant = message.get("role") == "assistant"
    is_user_or_system = message.get("role") in ("user", "system")
    is_after_last_user = last_user == -1 or index > last_user
    if train_on_what == TrainOnWhat.LAST_ASSISTANT_MESSAGE:
        return is_last and is_assistant
    if train_on_what == TrainOnWhat.LAST_ASSISTANT_TURN:
        return bool(is_assistant and is_after_last_user)
    if train_on_what == TrainOnWhat.ALL_ASSISTANT_MESSAGES:
        return bool(is_assistant)
    if train_on_what == TrainOnWhat.ALL_MESSAGES:
        return True
    if train_on_what == TrainOnWhat.ALL_TOKENS:
        return True
    if train_on_what == TrainOnWhat.ALL_USER_AND_SYSTEM_MESSAGES:
        return bool(is_user_or_system)
    if train_on_what == TrainOnWhat.CUSTOMIZED:
        return bool(message.get("trainable", False))
    raise RendererError(f"Unknown train_on_what: {train_on_what}")


def register_qwen4_renderers() -> None:
    """Register the MinT Qwen4 renderers."""
    register_renderer(
        QWEN4_RENDERER,
        lambda tokenizer, image_processor=None: Qwen4Renderer(
            tokenizer, image_processor=image_processor
        ),
    )
    register_renderer(
        QWEN4_DISABLE_THINKING_RENDERER,
        lambda tokenizer, image_processor=None: Qwen4DisableThinkingRenderer(
            tokenizer, image_processor=image_processor
        ),
    )


register_qwen4_renderers()


__all__ = [
    "QWEN4_DISABLE_THINKING_RENDERER",
    "QWEN4_REASONING_EFFORTS",
    "QWEN4_RENDERER",
    "Qwen4DisableThinkingRenderer",
    "Qwen4Renderer",
    "register_qwen4_renderers",
]
