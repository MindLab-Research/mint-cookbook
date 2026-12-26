"""Inkling 2 text SFT using the pinned chat template, independent of Inkling v0."""
from __future__ import annotations

import re

import tinker

from mint_render._text_sft import TextSFTRenderer, context, text_reply
from mint_render.base import RenderedMessage, TrainOnWhat
from mint_render.exceptions import RendererError
from mint_render.registry import register_renderer

INKLING2_RENDERER = "inkling2"
_THOUGHT = "<|message_model|><|content_thinking|>"
_END = "<|end_message|>"
_STOP = "<|content_model_end_sampling|>"
_EMPTY = {"role": "user", "content": ""}


def _quote(value):
    """Distinguish reserved spellings in the payload from actual template markers."""
    if isinstance(value, str):
        return value.replace("<|", "<|~")
    if isinstance(value, list):
        return [_quote(v) for v in value]
    if isinstance(value, dict):
        return {_quote(k): _quote(v) for k, v in value.items()}
    return value


class Inkling2Renderer(TextSFTRenderer):
    reasoning_effort = "high"  # The pinned template maps high to 0.9.

    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        self._control = {t.content: i for i, t in tokenizer.added_tokens_decoder.items() if t.special}
        markers = sorted(self._control, key=len, reverse=True)
        self._markers = re.compile("(" + "|".join(map(re.escape, markers)) + ")")
        self._empty = self._template(_EMPTY)
        user = "<|message_user|><|content_text|>" + _END
        self._effort = self._empty.removesuffix(user)
        if not self._effort or self._empty == self._effort or _STOP not in self._control:
            raise RendererError("Unexpected Inkling 2 template")

    def _template(self, message, tools=None):
        return self.tokenizer.apply_chat_template(
            [_quote(message)], tools=_quote(tools), tokenize=False,
            add_generation_prompt=False, reasoning_effort=self.reasoning_effort,
        )

    def _encode(self, wire):
        ids = []
        for part in self._markers.split(wire):
            if part in self._control:
                ids.append(self._control[part])
            elif part:
                ids.extend(self.tokenizer.encode(
                    part.replace("<|~", "<|"), add_special_tokens=False, split_special_tokens=True,
                ))
        return ids

    def _frame(self, turns, tools, customized):
        names = {}
        for turn in turns:
            for call in turn.get("tool_calls", []):
                if call["id"]:
                    names[call["id"]] = call["function"]["name"]
            if turn["role"] == "tool" and not turn.get("name"):
                turn["name"] = names.get(turn.get("tool_call_id"), "")
        # The template emits effort once, after the initial system messages.
        first = next((i for i, m in enumerate(turns) if m["role"] != "system"), len(turns))
        turns.insert(first, context(self._encode(self._effort), customized))
        if tools:
            declaration = self._template(_EMPTY, tools)
            if not declaration.endswith(self._empty):
                raise RendererError("Unexpected Inkling 2 tool declaration")
            turns.insert(0, context(self._encode(declaration.removesuffix(self._empty)), customized))
        return turns

    def render_message(self, message, ctx):
        if "_context" in message:
            return RenderedMessage(header=message["_context"], output=[])
        wire = self._template({k: v for k, v in message.items() if not k.startswith("_")})
        body = wire.removesuffix(self._effort) if message["role"] == "system" else wire.removeprefix(self._effort)
        if body == wire:
            raise RendererError("Missing Inkling 2 effort marker")
        header = None
        if message.get("reasoning_content"):
            message["_thinking_prefix"] = _THOUGHT
            thought = _THOUGHT + _quote(message["reasoning_content"]) + _END
            if not body.startswith(thought):
                raise RendererError("Unexpected Inkling 2 reasoning span")
            if not self.supervise_reasoning:
                header = tinker.EncodedTextChunk(tokens=self._encode(thought))
                body = body.removeprefix(thought)
        return RenderedMessage(header=header, output=[tinker.EncodedTextChunk(tokens=self._encode(body))])

    def build_supervised_example(self, messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE):
        # Every part of each actual message carries loss, including its role.
        # The generated effort and tool declaration never carry loss.
        if train_on_what == TrainOnWhat.ALL_TOKENS:
            train_on_what = TrainOnWhat.ALL_MESSAGES
        return super().build_supervised_example(messages, train_on_what)

    def _get_generation_suffix(self, role, ctx):
        return []

    def get_stop_sequences(self):
        return [self._control[_STOP]]

    def parse_response(self, response):
        return text_reply(
            self.tokenizer, self._normalize_response_tokens(list(response)),
            thinking_start=self._encode(_THOUGHT), thinking_end=[self._control[_END]],
            text_start=self._encode("<|message_model|><|content_text|>"),
            text_end=[self._control[_END], self._control[_STOP]],
        )


register_renderer(INKLING2_RENDERER, lambda tokenizer, _: Inkling2Renderer(tokenizer))
