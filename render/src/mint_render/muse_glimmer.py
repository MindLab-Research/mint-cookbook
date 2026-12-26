"""Text SFT adapter for the pinned Muse Glimmer ATEM chat template.

Use the template for serialization and the local Renderer for supervision.
"""
from __future__ import annotations

import json
from typing import Any

import tinker

from mint_render.base import (
    Message, RenderContext, RenderedMessage, Renderer, ToolCall, TrainOnWhat,
    parse_response_for_stop_token,
)
from mint_render.exceptions import RendererError
from mint_render.registry import register_renderer

MUSE_GLIMMER_RENDERER = "muse_glimmer"
_ASSISTANT = "<|start|>assistant"
_EOT = "<|eot|>"
_EMPTY_SYSTEM = {"role": "system", "content": ""}
_EMPTY_USER = {"role": "user", "content": ""}


def _tool(call: ToolCall | dict) -> dict:
    data = call.model_dump() if isinstance(call, ToolCall) else call
    fn = data["function"]
    args = fn.get("arguments", {})
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict):
        raise ValueError("Muse tool arguments must be an object")
    return {**data, "function": {**fn, "arguments": args}}


def _prepare(messages: list[Message]) -> list[Message]:
    """Resolve cross-message fields without modifying the user's rows."""
    result = []
    names = {}
    for source in messages:
        message = dict(source)
        content = message.get("content")
        if isinstance(content, list):
            if any(part["type"] not in ("text", "thinking") for part in content):
                raise ValueError("Muse Glimmer SFT supports text only")
            thoughts = "".join(p["thinking"] for p in content if p["type"] == "thinking")
            if thoughts:
                if message["role"] != "assistant" or message.get("reasoning_content"):
                    raise ValueError("Muse Glimmer requires one assistant reasoning source")
                message["reasoning_content"] = thoughts
            message["content"] = "".join(p["text"] for p in content if p["type"] == "text")
        if message.get("reasoning_content"):
            message["_atem_reasoning"] = message["reasoning_content"]
        if message.get("tool_calls"):
            calls = [_tool(c) for c in message["tool_calls"]]
            names.update((c["id"], c["function"]["name"]) for c in calls if c.get("id"))
            message["tool_calls"] = calls
        if message["role"] == "tool" and not message.get("name"):
            message["name"] = names.get(message.get("tool_call_id"), "")
        result.append(message)
    if not any(m["role"] == "system" for m in result):
        result.insert(0, {**_EMPTY_SYSTEM, "_default_system": True})
    if any("trainable" in m for m in messages) and result[0].get("_default_system"):
        result[0]["trainable"] = False
    return result


class MuseGlimmerRenderer(Renderer):
    supervise_reasoning = True

    def __init__(self, tokenizer: Any):
        super().__init__(tokenizer)
        if not getattr(tokenizer, "chat_template", None):
            raise RendererError("Muse Glimmer requires its ATEM chat template")
        # A fixed system turn suppresses the implicit system when rendering
        # individual messages. Strip by position, never split on user text.
        self._prefix = self._template([_EMPTY_SYSTEM])
        self._stop = tokenizer.encode(_EOT, add_special_tokens=False)
        if len(self._stop) != 1 or not self._prefix.startswith(tokenizer.bos_token + "<|start|>system"):
            raise RendererError("Unexpected Muse Glimmer tokenizer")

    def _template(self, messages, tools=None) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=False,
        )

    @property
    def _bos_tokens(self):
        return [self.tokenizer.bos_token_id]

    def get_stop_sequences(self):
        return self._stop

    def parse_response(self, response):
        return parse_response_for_stop_token(response, self.tokenizer, self._stop[0])

    def create_conversation_prefix_with_tools(self, tools, system_prompt=""):
        return [{"role": "system", "content": system_prompt, "_default_system": not system_prompt,
                 "_tools": [{"type": "function", "function": tool} for tool in tools]}]

    def build_supervised_example(self, messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE):
        turns = _prepare(messages)
        if train_on_what == TrainOnWhat.ALL_ASSISTANT_MESSAGES:
            # Supervise each assistant span in the *final* ATEM serialization.
            # Consecutive tool calls can change an earlier EOT to EOM, so do
            # not assume each separately rendered prefix is still identical.
            if any("trainable" in turn for turn in turns):
                raise ValueError("Explicit trainable flags require customized supervision")
            for turn in turns:
                turn["trainable"] = turn["role"] == "assistant"
            train_on_what = TrainOnWhat.CUSTOMIZED
        return super().build_supervised_example(turns, train_on_what)

    def build_generation_prompt(self, messages, role="assistant", prefill=None):
        return super().build_generation_prompt(_prepare(messages), role, prefill)

    def _encode(self, text):
        return tinker.EncodedTextChunk(tokens=self.tokenizer.encode(text, add_special_tokens=False))

    def render_message(self, message: Message, ctx: RenderContext) -> RenderedMessage:
        role = message["role"]
        if role == "system":
            header = "<|start|>system<|message|>"
            if message.get("_default_system"):
                text = self._template([_EMPTY_USER], message.get("_tools"))
                text = text.removesuffix("<|start|>user<|message|>" + _EOT)
            else:
                text = self._template([message], message.get("_tools"))
            text = text.removeprefix(self.tokenizer.bos_token)
        else:
            text = self._template([_EMPTY_SYSTEM, message]).removeprefix(self._prefix)
            if role == "assistant":
                header = _ASSISTANT
                # The last ATEM call continues with EOM inside the same turn.
                if message.get("tool_calls") and ctx.next_message and ctx.next_message["role"] == role:
                    text = text.removesuffix(_EOT) + "<|eom|>"
                if not self.supervise_reasoning and message.get("reasoning_content"):
                    header += " to=self<|message|>" + message["reasoning_content"] + "<|eom|>" + _ASSISTANT
            elif role == "tool":
                name = message.get("name") or message.get("tool_call_id") or ""
                header = f"<|start|>tool {name}<|message|>"
            elif role == "user":
                header = "<|start|>user<|message|>"
            else:
                raise ValueError(f"Unsupported Muse Glimmer role {role!r}")
        if not text.startswith(header):
            raise RendererError("Unexpected Muse Glimmer ATEM message header")
        return RenderedMessage(header=self._encode(header), output=[self._encode(text[len(header):])])


register_renderer(MUSE_GLIMMER_RENDERER, lambda tokenizer, _: MuseGlimmerRenderer(tokenizer))
