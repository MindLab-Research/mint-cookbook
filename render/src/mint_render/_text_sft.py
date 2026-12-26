"""Text-only message preparation shared by the K3 and Inkling 2 protocols."""

from __future__ import annotations

import json
from abc import abstractmethod

import tinker

from mint_render.base import Message, ParseTermination, Renderer, ToolCall, TrainOnWhat
from mint_render.exceptions import RendererError


def _tool_call(call: ToolCall | dict) -> dict:
    data = call.model_dump() if isinstance(call, ToolCall) else call
    fn = data["function"]
    args = fn.get("arguments", {})
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return {"type": "function", "id": data.get("id"),
            "function": {"name": fn["name"], "arguments": args}}


def _text_message(source: Message) -> dict:
    """Copy only protocol fields. Never interpret input as pre-rendered control tokens."""
    msg = {k: source[k] for k in (
        "role", "name", "tool_call_id", "reasoning_content", "trainable", "_preview_index"
    ) if k in source}
    if msg["role"] not in ("system", "user", "assistant", "tool"):
        raise RendererError(f"Unsupported text SFT role: {msg['role']}")
    content = source.get("content", "")
    if content is None and source.get("tool_calls"):
        content = ""
    if isinstance(content, list):
        if any(p["type"] not in ("text", "thinking") for p in content):
            raise ValueError("Text SFT cannot encode media")
        thought = "".join(p["thinking"] for p in content if p["type"] == "thinking")
        if thought:
            if msg.get("reasoning_content"):
                raise ValueError("Use only one reasoning source")
            msg["reasoning_content"] = thought
        content = "".join(p["text"] for p in content if p["type"] == "text")
    if not isinstance(content, str):
        raise ValueError("Text SFT requires text content")
    msg["content"] = content
    if source.get("tool_calls"):
        msg["tool_calls"] = [_tool_call(call) for call in source["tool_calls"]]
    if (msg.get("reasoning_content") or msg.get("tool_calls")) and msg["role"] != "assistant":
        raise ValueError("Only assistant messages can contain reasoning or tool calls")
    return msg


def context(tokens: list[int], customized: bool) -> dict:
    message = {"role": "system", "content": "", "_context": tinker.EncodedTextChunk(tokens=tokens)}
    if customized:
        message["trainable"] = False
    return message


def text_reply(tokenizer, ids, *, thinking_start, thinking_end, text_start, text_end):
    """Decode a plain assistant completion using token boundaries, never payload strings."""
    malformed = ({"role": "assistant", "content": tokenizer.decode(ids)}, ParseTermination.MALFORMED)
    parts = []
    if ids[:len(thinking_start)] == thinking_start:
        start = len(thinking_start)
        if thinking_end[0] not in ids[start:]:
            return malformed
        end = ids.index(thinking_end[0], start)
        if ids[end:end + len(thinking_end)] != thinking_end:
            return malformed
        if end > start:
            parts.append({"type": "thinking", "thinking": tokenizer.decode(ids[start:end])})
        ids = ids[end + len(thinking_end):]
    if ids[:len(text_start)] != text_start or ids[-len(text_end):] != text_end:
        return malformed
    body = ids[len(text_start):-len(text_end)]
    if text_end[0] in body:
        return malformed
    text = tokenizer.decode(body)
    content = [*parts, {"type": "text", "text": text}] if parts else text
    return {"role": "assistant", "content": content}, ParseTermination.STOP_SEQUENCE


class TextSFTRenderer(Renderer):
    supervise_reasoning = True

    @property
    def has_extension_property(self):
        return True

    def create_conversation_prefix_with_tools(self, tools, system_prompt=""):
        return [{"role": "system", "content": system_prompt, "_tools": tools}]

    @abstractmethod
    def _frame(self, turns: list[dict], tools: list[dict] | None, customized: bool) -> list[dict]:
        """Insert model context without shifting per-message supervision flags."""

    def _prepare(self, messages):
        tools = messages[0].get("_tools") if messages else None
        if tools and not messages[0].get("content"):
            messages = messages[1:]
        turns = [_text_message(m) for m in messages]
        return self._frame(turns, tools, any("trainable" in m for m in turns))

    def build_generation_prompt(self, messages, role="assistant", prefill=None):
        if role != "assistant":
            raise RendererError("Only assistant generation is supported")
        return super().build_generation_prompt(self._prepare(messages), role, prefill)

    def build_supervised_example(self, messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE):
        return super().build_supervised_example(self._prepare(messages), train_on_what)
