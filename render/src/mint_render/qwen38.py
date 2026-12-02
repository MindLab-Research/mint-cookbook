"""Qwen3.8 renderer: Qwen3.5 think contract plus the official 3.8 template deltas.

Think blocks, leftover splits, and ``supervise_reasoning`` stay on
``Qwen35ReasoningRenderer``. This class only adds what the Qwen3.8 chat
template changes: a reasoning-effort sentence in the system message, dropping
an empty system message, and JSON ``true`` / ``null`` tool arguments.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, cast

from mint_render.base import Message, RenderContext, Role, TextPart, ToolCall
from mint_render.qwen35 import Qwen35ReasoningRenderer
from mint_render.registry import register_renderer

QWEN38_RENDERER = "MindLab/qwen38"
QWEN38_DISABLE_THINKING_RENDERER = "MindLab/qwen38_disable_thinking"
QWEN38_REASONING_EFFORTS = ("xhigh", "medium", "low")

# Official Qwen3.8 chat template. ``medium`` adds no sentence.
REASONING_EFFORT_INSTRUCTIONS: dict[str, str] = {
    "xhigh": (
        "Reasoning effort is set to xhigh. Please think carefully through the task, "
        "validate key assumptions, consider plausible alternatives, and prioritize "
        "correctness, consistency, and clarity in the final answer."
    ),
    "medium": "",
    "low": (
        "Reasoning effort is set to low. Keep your thinking brief and focused, moving "
        "directly to the conclusion without unnecessary elaboration."
    ),
}

_RENDER_EFFORT: ContextVar[str | None] = ContextVar("mint_qwen38_effort", default=None)


class Qwen38ReasoningRenderer(Qwen35ReasoningRenderer):
    """Qwen3.8 thinking renderer. Default effort is ``xhigh``."""

    reasoning_efforts = QWEN38_REASONING_EFFORTS
    disables_thinking = False

    def __init__(
        self,
        tokenizer: Any,
        image_processor: Any = None,
        reasoning_effort: str = "xhigh",
        supervise_reasoning: bool = True,
        strip_thinking_from_history: bool = False,
        **kwargs: Any,
    ):
        self._check_effort(reasoning_effort)
        super().__init__(
            tokenizer,
            image_processor=image_processor,
            supervise_reasoning=supervise_reasoning,
            strip_thinking_from_history=strip_thinking_from_history,
            **kwargs,
        )
        self.reasoning_effort = reasoning_effort

    def _check_effort(self, effort: Any) -> None:
        if effort not in self.reasoning_efforts:
            allowed = ", ".join(self.reasoning_efforts)
            raise ValueError(
                f"{type(self).__name__} reasoning_effort must be one of {allowed}"
            )

    def check_row_reasoning_effort(self, effort: Any, messages: list[Any]) -> None:
        del messages
        self._check_effort(effort)

    @contextmanager
    def reasoning_effort_scope(self, effort: Any) -> Iterator[None]:
        """Use this effort for one render, then restore the constructor value."""
        self._check_effort(effort)
        token = _RENDER_EFFORT.set(effort)
        try:
            yield
        finally:
            _RENDER_EFFORT.reset(token)

    def _current_effort(self) -> str:
        override = _RENDER_EFFORT.get()
        if override is None:
            return self.reasoning_effort
        return override

    @property
    def _reasoning_instructions(self) -> str:
        if self.disables_thinking:
            return ""
        return REASONING_EFFORT_INSTRUCTIONS[self._current_effort()]

    def _normalize_messages(self, messages: list[Message]) -> list[Message]:
        """Prepend the effort sentence and drop an empty system message.

        Idempotent: a system message that already starts with the sentence is
        left alone. A synthetic system message copies ``trainable`` when the
        conversation uses it.
        """
        instructions = self._reasoning_instructions
        if messages and messages[0]["role"] == "system":
            first, rest = messages[0], list(messages[1:])
            content: Any = first.get("content", "")
            if isinstance(content, list):
                texts = [
                    part["text"]
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                if len(texts) == len(content):
                    content = "".join(texts)
                else:
                    if not instructions:
                        return list(messages)
                    parts = list(content)
                    if (
                        isinstance(parts[0], dict)
                        and parts[0].get("type") == "text"
                        and str(parts[0].get("text", "")).startswith(instructions)
                    ):
                        return list(messages)
                    parts = [TextPart(type="text", text=f"{instructions}\n\n")] + parts
                    return [cast(Message, {**first, "content": parts})] + rest
            if not isinstance(content, str):
                content = "" if content is None else str(content)
            content = content.strip()
            if not content and not instructions:
                return rest
            if instructions and not (
                content == instructions or content.startswith(f"{instructions}\n\n")
            ):
                content = f"{instructions}\n\n{content}" if content else instructions
            return [cast(Message, {**first, "content": content})] + rest
        if instructions:
            synthetic: dict[str, Any] = {"role": "system", "content": instructions}
            if any("trainable" in message for message in messages):
                synthetic["trainable"] = False
            return [cast(Message, synthetic)] + list(messages)
        return list(messages)

    def build_generation_prompt(self, messages: list[Message], *args: Any, **kwargs: Any):
        return super().build_generation_prompt(self._normalize_messages(messages), *args, **kwargs)

    def build_supervised_example(self, messages: list[Message], *args: Any, **kwargs: Any):
        return super().build_supervised_example(
            self._normalize_messages(messages), *args, **kwargs
        )

    def _format_tool_call_xml(self, tool_call: ToolCall) -> str:
        """Non-string arguments use JSON, so booleans and null are ``true`` / ``null``."""
        args = json.loads(tool_call.function.arguments) if tool_call.function.arguments else {}
        lines = [f"<tool_call>\n<function={tool_call.function.name}>"]
        for param_name, param_value in args.items():
            value_str = param_value if isinstance(param_value, str) else json.dumps(param_value)
            lines.append(f"<parameter={param_name}>\n{value_str}\n</parameter>")
        lines.append("</function>\n</tool_call>")
        return "\n".join(lines)


class Qwen38DisableThinkingRenderer(Qwen38ReasoningRenderer):
    """Qwen3.8 with thinking off. No effort sentence; the generation prefix closes the think block."""

    disables_thinking = True

    def _get_generation_suffix(self, role: Role, ctx: RenderContext) -> list[int]:
        maybe_newline = "\n" if ctx.idx > 0 else ""
        header_str = f"{maybe_newline}<|im_start|>{role}\n<think>\n\n</think>\n\n"
        return self.tokenizer.encode(header_str, add_special_tokens=False)


def register_qwen38_renderers() -> None:
    """Register the MinT Qwen3.8 renderers."""
    register_renderer(
        QWEN38_RENDERER,
        lambda tokenizer, image_processor=None: Qwen38ReasoningRenderer(
            tokenizer, image_processor=image_processor
        ),
    )
    register_renderer(
        QWEN38_DISABLE_THINKING_RENDERER,
        lambda tokenizer, image_processor=None: Qwen38DisableThinkingRenderer(
            tokenizer, image_processor=image_processor
        ),
    )


register_qwen38_renderers()


__all__ = [
    "QWEN38_DISABLE_THINKING_RENDERER",
    "QWEN38_REASONING_EFFORTS",
    "QWEN38_RENDERER",
    "Qwen38DisableThinkingRenderer",
    "Qwen38ReasoningRenderer",
    "REASONING_EFFORT_INSTRUCTIONS",
    "register_qwen38_renderers",
]
