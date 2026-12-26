"""Kimi K3 text protocol. Only locked vocabulary data is read from the checkpoint."""
from __future__ import annotations

import json
import re
from pathlib import Path

import tinker
from tiktoken import Encoding
from tiktoken.load import load_tiktoken_bpe

from mint_render._text_sft import TextSFTRenderer, context, text_reply
from mint_render.base import RenderedMessage
from mint_render.exceptions import RendererError
from mint_render.registry import register_renderer

KIMI_K3_RENDERER = "kimi_k3"
# K3 pre-tokenization rules (moonshotai/Kimi-K3, tokenization_kimi.py).
_UPPER = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]"
_LOWER = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]"
_LEAD = r"[^\r\n\p{L}\p{N}]?"
_SUFFIX = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
_PATTERN = (
    rf"[\p{{Han}}]+|{_LEAD}{_UPPER}*{_LOWER}+{_SUFFIX}|{_LEAD}{_UPPER}+{_LOWER}*{_SUFFIX}|"
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# Wire-level system message emitted by the K3 max-effort template.
_EFFORT = (
    "`thinking_effort` guides on how much to think in your thinking channel (not including the response "
    "channel), supported values include `low`, `medium`, `high`, and `max`.\n"
    "Now the system is invoked with `thinking_effort=max`."
)
_STOP = "<|close|>message<|sep|>"


def _pieces(text: str):
    """Match K3's BPE boundaries for long inputs, including long runs of spaces."""
    for offset in range(0, len(text), 400_000):
        block = text[offset:offset + 400_000]
        start = 0
        if len(block) > 25_000:
            for run in re.finditer(r"\s+|\S+", block):
                for end in range(run.start() + 25_000, run.end(), 25_000):
                    yield block[start:end]
                    start = end
        yield block[start:]


class KimiK3Tokenizer:
    def __init__(self, source: Path):
        try:
            cfg = json.loads((source / "tokenizer_config.json").read_text())
            ranks = load_tiktoken_bpe(str(source / "tiktoken.model"))
            named = cfg["added_tokens_decoder"]
            self.vocab_size = len(ranks) + 256
            self.special = {
                named[str(i)]["content"] if str(i) in named else f"<|reserved_token_{i}|>": i
                for i in range(len(ranks), self.vocab_size)
            }
            self._bpe = Encoding(
                name="kimi_k3", pat_str=_PATTERN, mergeable_ranks=ranks,
                special_tokens=self.special, explicit_n_vocab=self.vocab_size,
            )
            self.all_special_tokens = list(self.special)
            self.bos_token_id = self.special[cfg["bos_token"]]
            self.eos_token_id = self.special[cfg["eos_token"]]
            self.pad_token_id = self.special[cfg["pad_token"]]
        except (OSError, ValueError, KeyError) as exc:
            raise RendererError("Invalid Kimi K3 tokenizer files") from exc

    def encode(self, text, *, add_special_tokens=False):
        # Even a literal control spelling in a user's data must stay ordinary.
        return [token for piece in _pieces(text) for token in self._bpe.encode_ordinary(piece)]

    def decode(self, token_ids, *, skip_special_tokens=False):
        ids = [token_ids] if isinstance(token_ids, int) else token_ids
        if skip_special_tokens:
            ids = [i for i in ids if not self._bpe.is_special_token(i)]
        return self._bpe.decode(ids)

    def decode_single_token_bytes(self, token_id: int):
        return self._bpe.decode_single_token_bytes(token_id)


_ARGUMENT_TYPES = {
    str: "string", int: "number", float: "number", bool: "boolean",
    dict: "object", list: "array", type(None): "null",
}


def _argument_type(value: object) -> str:
    kind = _ARGUMENT_TYPES.get(type(value))
    if kind is None:
        raise ValueError(f"Unsupported Kimi K3 tool argument type: {type(value).__name__}")
    return kind


class KimiK3Renderer(TextSFTRenderer):
    reasoning_effort = "max"

    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        self._text = tokenizer.encode
        self._end = tokenizer.special["<|end_of_msg|>"]
        self._effort = self._system("thinking-effort", _EFFORT)

    def _tag(self, tag, *, close=False, **attrs):
        # Attributes are independently encoded segments. Joining first changes BPE.
        special = self.tokenizer.special
        tokens = [special["<|close|>" if close else "<|open|>"], *self._text(tag)]
        for key, value in attrs.items():
            escaped = str(value).replace("&", "&amp;").replace('"', "&quot;")
            for part in (" " + key, '="', escaped, '"'):
                tokens.extend(self._text(part))
        return [*tokens, special["<|sep|>"]]

    def _system(self, kind, text):
        return [*self._tag("message", role="system", type=kind), *self._text(text),
                *self._tag("message", close=True), self._end]

    def _frame(self, turns, tools, customized):
        preamble = []
        if tools:
            specs = [{"type": "function", "function": tool} for tool in tools]
            schema = json.dumps(specs, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            preamble = self._system(
                "tool-declare", "# Tools\nHere are the available tools, described in JSONSchema.\n\n"
                f"```json\n{schema}\n```",
            )
        result = [context(preamble + self._effort, customized)]
        calls = {}
        responses = []
        for turn in turns:
            if turn["role"] == "tool":
                key = turn.get("tool_call_id")
                if key not in calls:
                    raise ValueError("Expected a unique tool result for a preceding K3 call")
                index, name = calls.pop(key)
                responses.append({**turn, "_index": index, "name": name})
                continue
            result.extend(sorted(responses, key=lambda t: t["_index"]))
            responses.clear()
            calls = {}
            for i, call in enumerate(turn.get("tool_calls", []), 1):
                if call["id"] in calls:
                    raise ValueError("Duplicate tool call ID")
                calls[call["id"]] = (i, call["function"]["name"])
            result.append(turn)
        return result + sorted(responses, key=lambda t: t["_index"])

    def _calls(self, calls):
        tokens = self._tag("tools")
        for index, call in enumerate(calls, 1):
            fn = call["function"]
            tokens += self._tag("call", tool=fn["name"], index=index)
            for key, value in fn["arguments"].items():
                tokens += self._tag("argument", key=key, type=_argument_type(value))
                tokens += self._text(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
                tokens += self._tag("argument", close=True)
            tokens += self._tag("call", close=True)
        return tokens + self._tag("tools", close=True)

    def render_message(self, message, ctx):
        if "_context" in message:
            return RenderedMessage(header=message["_context"], output=[])
        role = message["role"]
        attrs = {}
        if role == "tool":
            attrs = {"tool": message["name"], "index": message["_index"]}
        elif message.get("name"):
            attrs = {"name": message["name"]}
        header = self._tag("message", role=role, **attrs)
        output = self._text(message["content"])
        if role == "assistant":
            header += self._tag("think")
            thought = self._text(message.get("reasoning_content") or "") + self._tag("think", close=True)
            if message.get("reasoning_content"):
                message["_thinking_prefix"] = "" if self.supervise_reasoning else self.tokenizer.decode(header)
                if not self.supervise_reasoning:
                    header += thought
                    thought = []
            output = thought + self._tag("response") + output + self._tag("response", close=True)
            if message.get("tool_calls"):
                output += self._calls(message["tool_calls"])
        output += self._tag("message", close=True)
        return RenderedMessage(
            header=tinker.EncodedTextChunk(tokens=header), output=[tinker.EncodedTextChunk(tokens=output)],
            trailer=tinker.EncodedTextChunk(tokens=[self._end]),
        )

    def _get_generation_suffix(self, role, ctx):
        return self._tag("message", role=role) + self._tag("think")

    def get_stop_sequences(self):
        return [_STOP]

    def parse_response(self, response):
        return text_reply(
            self.tokenizer, self._normalize_response_tokens(list(response)),
            thinking_start=[], thinking_end=self._tag("think", close=True),
            text_start=self._tag("response"),
            text_end=self._tag("response", close=True) + self._tag("message", close=True),
        )


register_renderer(KIMI_K3_RENDERER, lambda tokenizer, _: KimiK3Renderer(tokenizer))
