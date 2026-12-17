"""Two renderers: ``HFChatRenderer`` (real chat templates) and ``SimpleTextRenderer`` (offline, no deps)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from .protocol import Message, ParsedResponse, RenderError, split_thinking

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
# ``thinking_mode`` values that switch reasoning off / on. DeepSeek's template takes "thinking" and "chat".
THINKING_OFF = ("", "off", "none", "non-thinking", "chat")
THINKING_ON = ("thinking",)
# A MinT model id may end in a deployment suffix (``org/Model:512K``); the Hugging Face repository does not.
DEPLOYMENT_SUFFIX = re.compile(r":[A-Za-z0-9]+$")


class HFChatRenderer:
    """Renders with a Hugging Face tokenizer's chat template.

    ``transformers`` is imported only when a model name is given (install the ``hf`` extra); tests pass
    a tokenizer object instead. A name may be a MinT model id: its deployment suffix (``:512K``) is dropped
    before the tokenizer is loaded. ``thinking_mode`` / ``reasoning_effort`` are forwarded to the template as
    DeepSeek's thinking templates expect (``thinking_mode="thinking"`` or ``"chat"``,
    ``reasoning_effort="max"``); with thinking on, such a template leaves the reasoning block open at the
    end of the prompt, so the response has no ``<think>`` of its own.

    ``starts_in_thinking`` says whether that is the case, because it decides how a response without
    ``</think>`` is read: an unfinished thought (no visible answer) or a plain answer. Templates disagree
    on the default (DeepSeek thinks unless told ``"chat"``; others never open the block in the prompt), so
    it is resolved in this order: the ``starts_in_thinking`` argument; an explicit off / on switch
    (``thinking_mode``, ``enable_thinking`` / ``thinking`` in ``template_kwargs``,
    ``reasoning_effort="none"``); otherwise one probe render, looking at how the generation prompt ends.
    """

    def __init__(self, tokenizer: Any, *, thinking_mode: str | None = None, reasoning_effort: str | None = None,
                 template_kwargs: dict[str, Any] | None = None, extra_stop_tokens: Sequence[str] = (),
                 starts_in_thinking: bool | None = None):
        if isinstance(tokenizer, str):
            try:
                from transformers import AutoTokenizer  # lazy: keeps the core install light
            except ImportError as exc:
                raise ImportError("HFChatRenderer needs `transformers` to load a chat template by model name: "
                                  "install the hf extra with `uv sync --extra hf`") from exc

            name = DEPLOYMENT_SUFFIX.sub("", tokenizer)
            tokenizer = AutoTokenizer.from_pretrained(name)
        else:
            name = getattr(tokenizer, "name_or_path", type(tokenizer).__name__)
        self.tokenizer = tokenizer
        self.thinking_mode, self.reasoning_effort = thinking_mode, reasoning_effort
        self._template_kwargs = dict(template_kwargs or {})
        if thinking_mode is not None:
            self._template_kwargs["thinking_mode"] = thinking_mode
        if reasoning_effort is not None:
            self._template_kwargs["reasoning_effort"] = reasoning_effort
        self.contract_id = f"hf-chat:{name}:thinking={thinking_mode}:effort={reasoning_effort}"
        stop = [tokenizer.eos_token_id] if getattr(tokenizer, "eos_token_id", None) is not None else []
        for token in extra_stop_tokens:
            token_id = tokenizer.convert_tokens_to_ids(token)
            if isinstance(token_id, int) and token_id >= 0 and token_id not in stop:
                stop.append(token_id)
        self.stop_token_ids: list[int] = stop
        self.vocab_size = len(tokenizer)
        self._starts_in_thinking = starts_in_thinking if starts_in_thinking is not None else self._declared_thinking()

    def _declared_thinking(self) -> bool | None:
        """What the template arguments say outright about thinking; ``None`` when they leave it to the template."""
        switches = [self._template_kwargs.get(key) for key in ("enable_thinking", "thinking")]
        mode = self.thinking_mode
        if mode is False or mode in THINKING_OFF or False in switches or self.reasoning_effort == "none":
            return False
        if mode is True or mode in THINKING_ON or True in switches:
            return True
        return None

    def _probe_thinking(self) -> bool:
        """Render a one-message prompt and report whether its generation prompt ends inside ``<think>``."""
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": "ping"}], tokenize=False, add_generation_prompt=True, **self._template_kwargs)
        if not isinstance(rendered, str):  # a tokenizer that returned ids anyway
            rendered = self.decode(rendered["input_ids"] if hasattr(rendered, "keys") else rendered)
        return rendered.rstrip().endswith(THINK_OPEN)

    @property
    def starts_in_thinking(self) -> bool:
        if self._starts_in_thinking is None:  # probed once, on first use
            self._starts_in_thinking = self._probe_thinking()
        return self._starts_in_thinking

    def render_prompt(self, messages: Sequence[Message], **kwargs: Any) -> list[int]:
        rendered = self.tokenizer.apply_chat_template(
            list(messages), tokenize=True, add_generation_prompt=True, **{**self._template_kwargs, **kwargs}
        )
        if hasattr(rendered, "keys"):  # newer transformers return a BatchEncoding
            rendered = rendered["input_ids"]
        ids = [int(t) for t in rendered]
        self._check_single_bos(ids)
        return ids

    def _check_single_bos(self, ids: list[int]) -> None:
        """A template that writes BOS plus a tokenizer that adds it again yields two: refuse, do not train on it."""
        bos = getattr(self.tokenizer, "bos_token_id", None)
        if bos is None:
            return
        count = ids.count(bos)
        if count > 1 or (count == 1 and ids[0] != bos):
            raise RenderError(f"prompt has {count} BOS token(s) (id {bos}); expected at most one, at position 0")

    def decode(self, token_ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(token_ids), skip_special_tokens=False)

    def parse_response(self, token_ids: Sequence[int]) -> ParsedResponse:
        ids = list(token_ids)
        stop_seen = bool(ids) and ids[-1] in self.stop_token_ids
        text = self.decode(ids[:-1] if stop_seen else ids)
        reasoning, content, closed = split_thinking(
            text, open_tag=THINK_OPEN, close_tag=THINK_CLOSE, starts_in_thinking=self.starts_in_thinking
        )
        return ParsedResponse(content=content.strip(), reasoning=reasoning, thinking_closed=closed,
                              stop_seen=stop_seen, raw_text=text)


class SimpleTextRenderer:
    """Deterministic character-level renderer with no dependencies, for offline tests and toy tasks.

    Vocabulary: a few special tokens (roles, ``<think>`` / ``</think>``), then ``extra_specials`` (each
    one token, for a task that wants a multi-character marker to be atomic), printable ASCII and newline.
    It knows nothing about any task: no answer markers, no sampling priors.
    """

    SPECIALS = ("<pad>", "<bos>", "<eos>", "<system>", "<user>", "<assistant>", THINK_OPEN, THINK_CLOSE, "<unk>")

    def __init__(self, thinking: bool = False, extra_specials: Sequence[str] = ()):
        chars = [chr(c) for c in range(32, 127)] + ["\n"]
        extras = list(dict.fromkeys(extra_specials))
        clash = [token for token in extras if token in self.SPECIALS or len(token) < 2]
        if clash:
            raise ValueError(f"extra_specials must be new multi-character tokens, got {clash}")
        self._specials = [*self.SPECIALS, *extras]
        self._tokens: list[str] = [*self._specials, *chars]
        self._ids = {token: i for i, token in enumerate(self._tokens)}
        self._by_length = sorted(self._specials, key=len, reverse=True)
        self.thinking = thinking
        suffix = f":specials={','.join(extras)}" if extras else ""
        self.contract_id = f"simple-text:v2:thinking={thinking}{suffix}"
        self.stop_token_ids: list[int] = [self._ids["<eos>"]]
        self.vocab_size = len(self._tokens)

    def token_id(self, token: str) -> int:
        return self._ids[token]

    def encode(self, text: str) -> list[int]:
        ids, i = [], 0
        while i < len(text):
            special = next((s for s in self._by_length if text.startswith(s, i)), None)
            if special is not None:
                ids.append(self._ids[special])
                i += len(special)
            else:
                ids.append(self._ids.get(text[i], self._ids["<unk>"]))
                i += 1
        return ids

    def render_prompt(self, messages: Sequence[Message], *, thinking: bool | None = None, **_: Any) -> list[int]:
        ids = [self._ids["<bos>"]]
        for message in messages:
            ids.append(self._ids.get(f"<{message['role']}>", self._ids["<user>"]))
            ids.extend(self.encode(str(message["content"])))
        opened = self.thinking if thinking is None else thinking
        return [*ids, self._ids["<assistant>"], *([self._ids[THINK_OPEN]] if opened else [])]

    def decode(self, token_ids: Sequence[int]) -> str:
        return "".join(self._tokens[t] if 0 <= t < len(self._tokens) else "<unk>" for t in token_ids)

    def parse_response(self, token_ids: Sequence[int]) -> ParsedResponse:
        ids = list(token_ids)
        stop_seen = bool(ids) and ids[-1] in self.stop_token_ids
        text = self.decode(ids[:-1] if stop_seen else ids)
        reasoning, content, closed = split_thinking(
            text, open_tag=THINK_OPEN, close_tag=THINK_CLOSE, starts_in_thinking=self.thinking
        )
        return ParsedResponse(content=content.strip(), reasoning=reasoning, thinking_closed=closed,
                              stop_seen=stop_seen, raw_text=text)
