"""Renderer contract: messages -> prompt tokens, sampled tokens -> parsed response.

Everything that turns text into tokens (and back) lives in this package. Task and rollout code only ever
sees the ``Renderer`` protocol. There is deliberately no incremental "extend the prompt" method: a
multi-turn runner re-renders or appends as its agent requires, and ``rl.types.Trajectory.from_calls``
recovers the token-level segments from what was actually sent.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

Message = Mapping[str, Any]  # {"role": "user" | "assistant" | "system" | ..., "content": str}


class RenderError(ValueError):
    """The rendered prompt violates the renderer's own contract (e.g. two BOS tokens)."""


@dataclass(frozen=True)
class ParsedResponse:
    """A sampled response split into reasoning and visible content."""

    content: str  # what a grader should read: the text after the reasoning block
    reasoning: str | None  # text inside the reasoning block, None when there is none
    thinking_closed: bool  # False only when a reasoning block was opened and never closed (truncated)
    stop_seen: bool  # the response ends with one of the renderer's stop tokens
    raw_text: str


@runtime_checkable
class Renderer(Protocol):
    """What a rollout needs from a chat format.

    ``contract_id`` names the exact prompt format (template, thinking mode, ...): two runs are only
    comparable when it matches. ``vocab_size`` bounds the token ids ``sanitize_topk_head`` may use as pads.
    """

    contract_id: str
    stop_token_ids: Sequence[int]
    vocab_size: int

    def render_prompt(self, messages: Sequence[Message], **kwargs: Any) -> list[int]:
        """Tokens of the conversation up to where the model starts generating."""
        ...

    def decode(self, token_ids: Sequence[int]) -> str: ...

    def parse_response(self, token_ids: Sequence[int]) -> ParsedResponse: ...


def split_thinking(text: str, *, open_tag: str, close_tag: str,
                   starts_in_thinking: bool) -> tuple[str | None, str, bool]:
    """``(reasoning, content, thinking_closed)`` for a decoded response.

    ``starts_in_thinking``: the prompt already opened the reasoning block (thinking chat templates do),
    so a response without ``close_tag`` is an unfinished thought and has no visible content.
    """
    if close_tag in text:
        reasoning, _, content = text.partition(close_tag)
        return reasoning.split(open_tag, 1)[-1], content, True
    if starts_in_thinking or open_tag in text:
        return text.split(open_tag, 1)[-1], "", False
    return None, text, True
