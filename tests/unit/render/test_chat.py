"""render.chat: SimpleTextRenderer (offline) and HFChatRenderer (against a stub tokenizer)."""

from __future__ import annotations

import inspect

import pytest

from mint_cookbook.render import HFChatRenderer, RenderError, SimpleTextRenderer
from mint_cookbook.render import chat as chat_module

# ===== SimpleTextRenderer =====


def test_simple_renderer_round_trips_text_and_marks_roles():
    renderer = SimpleTextRenderer()
    prompt = renderer.render_prompt([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}])
    assert renderer.decode(prompt) == "<bos><system>Be brief.<user>2+2?<assistant>"
    assert prompt.count(renderer.token_id("<bos>")) == 1 and all(0 <= t < renderer.vocab_size for t in prompt)
    assert renderer.encode("a\tb") == [renderer.token_id("a"), renderer.token_id("<unk>"), renderer.token_id("b")]
    assert renderer.decode([renderer.vocab_size + 5]) == "<unk>"


def test_simple_renderer_parses_a_response_and_its_stop_token():
    renderer = SimpleTextRenderer()
    parsed = renderer.parse_response([*renderer.encode(" 4 "), renderer.stop_token_ids[0]])
    assert (parsed.content, parsed.reasoning, parsed.thinking_closed, parsed.stop_seen) == ("4", None, True, True)
    assert parsed.raw_text == " 4 "
    assert not renderer.parse_response(renderer.encode("4")).stop_seen
    assert renderer.parse_response([]).content == ""


def test_simple_renderer_thinking_mode_opens_the_block_in_the_prompt():
    renderer = SimpleTextRenderer(thinking=True)
    prompt = renderer.render_prompt([{"role": "user", "content": "q"}])
    assert renderer.decode(prompt).endswith("<assistant><think>")
    assert renderer.decode(renderer.render_prompt([{"role": "user", "content": "q"}], thinking=False)
                           ).endswith("<assistant>")
    done = renderer.parse_response(renderer.encode("because</think>42"))
    assert (done.reasoning, done.content, done.thinking_closed) == ("because", "42", True)
    cut = renderer.parse_response(renderer.encode("because"))
    assert (cut.reasoning, cut.content, cut.thinking_closed) == ("because", "", False)


def test_extra_specials_are_single_tokens_and_part_of_the_contract():
    plain, marked = SimpleTextRenderer(), SimpleTextRenderer(extra_specials=["<<ans>>", "<<ans>>", "[END]"])
    assert marked.vocab_size == plain.vocab_size + 2
    assert marked.encode("x<<ans>>7[END]") == [marked.token_id("x"), marked.token_id("<<ans>>"), marked.token_id("7"),
                                              marked.token_id("[END]")]
    assert marked.decode(marked.encode("x<<ans>>7[END]")) == "x<<ans>>7[END]"
    assert len(plain.encode("<<ans>>")) == 7
    assert plain.contract_id == "simple-text:v2:thinking=False"
    assert marked.contract_id == "simple-text:v2:thinking=False:specials=<<ans>>,[END]"
    with pytest.raises(ValueError, match="extra_specials"):
        SimpleTextRenderer(extra_specials=["<eos>"])
    with pytest.raises(ValueError, match="extra_specials"):
        SimpleTextRenderer(extra_specials=["x"])


def test_the_simple_renderer_knows_nothing_about_any_task():
    """No answer markers and no sampling priors: those belong to the task that wants them."""
    source = inspect.getsource(chat_module)
    assert "boxed" not in source and "transition_bias" not in source
    assert not hasattr(SimpleTextRenderer, "fake_transition_bias")


# ===== HFChatRenderer, against a stub tokenizer =====


class StubTokenizer:
    """Character-level stand-in for a Hugging Face tokenizer with a chat template."""

    name_or_path = "stub/model"
    SPECIAL = {"<s>": 0, "</s>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4}

    def __init__(self, *, think_by_default: bool = False, double_bos: bool = False, batch_encoding: bool = False):
        self.bos_token_id, self.eos_token_id = 0, 1
        self.think_by_default, self.double_bos, self.batch_encoding = think_by_default, double_bos, batch_encoding
        self.template_calls: list[dict] = []
        self._by_id = {v: k for k, v in self.SPECIAL.items()}

    def __len__(self) -> int:
        return 300

    def convert_tokens_to_ids(self, token: str):
        return self.SPECIAL.get(token)

    def _encode(self, text: str) -> list[int]:
        ids, i = [], 0
        while i < len(text):
            special = next((s for s in self.SPECIAL if text.startswith(s, i)), None)
            ids.append(self.SPECIAL[special] if special else 10 + ord(text[i]))
            i += len(special) if special else 1
        return ids

    def decode(self, ids, skip_special_tokens=False) -> str:
        return "".join(self._by_id.get(t, chr(t - 10) if t >= 10 else "?") for t in ids)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kwargs):
        self.template_calls.append(kwargs)
        mode = kwargs.get("thinking_mode")
        thinks = mode == "thinking" or (mode is None and self.think_by_default)
        text = "<s>" + "".join(f"[{m['role']}]{m['content']}" for m in messages) + "[assistant]"
        text += "<think>" if thinks else ""
        if not tokenize:
            return text
        ids = self._encode(text)
        ids = [0, *ids] if self.double_bos else ids
        return {"input_ids": ids} if self.batch_encoding else ids


MESSAGES = [{"role": "user", "content": "hi"}]


def test_hf_renderer_renders_with_the_template_and_forwards_thinking_arguments():
    tokenizer = StubTokenizer()
    renderer = HFChatRenderer(tokenizer, thinking_mode="thinking", reasoning_effort="max",
                              template_kwargs={"custom": 1})
    prompt = renderer.render_prompt(MESSAGES, extra=2)
    assert tokenizer.decode(prompt) == "<s>[user]hi[assistant]<think>"
    assert tokenizer.template_calls[-1] == {"custom": 1, "thinking_mode": "thinking", "reasoning_effort": "max",
                                            "extra": 2}
    assert renderer.contract_id == "hf-chat:stub/model:thinking=thinking:effort=max"
    assert renderer.vocab_size == 300 and renderer.stop_token_ids == [1]


def test_hf_renderer_accepts_a_batch_encoding_and_extra_stop_tokens():
    renderer = HFChatRenderer(StubTokenizer(batch_encoding=True), extra_stop_tokens=["<|im_end|>", "<missing>", "</s>"])
    assert renderer.render_prompt(MESSAGES)[0] == 0
    assert renderer.stop_token_ids == [1, 2]


def test_hf_renderer_refuses_a_double_bos():
    with pytest.raises(RenderError, match="2 BOS"):
        HFChatRenderer(StubTokenizer(double_bos=True)).render_prompt(MESSAGES)


@pytest.mark.parametrize(("kwargs", "tokenizer_kwargs", "expected", "probes"), [
    ({"thinking_mode": "thinking"}, {}, True, 0),
    ({"thinking_mode": "chat"}, {"think_by_default": True}, False, 0),
    ({"template_kwargs": {"enable_thinking": False}}, {"think_by_default": True}, False, 0),
    ({"template_kwargs": {"thinking": True}}, {}, True, 0),
    ({"reasoning_effort": "none"}, {"think_by_default": True}, False, 0),
    ({"starts_in_thinking": True}, {}, True, 0),
    ({}, {"think_by_default": True}, True, 1),  # nothing declared: one probe render decides
    ({}, {}, False, 1),
])
def test_starts_in_thinking_is_declared_or_probed_once(kwargs, tokenizer_kwargs, expected, probes):
    tokenizer = StubTokenizer(**tokenizer_kwargs)
    renderer = HFChatRenderer(tokenizer, **kwargs)
    assert renderer.starts_in_thinking is expected and renderer.starts_in_thinking is expected
    assert len(tokenizer.template_calls) == probes


def test_hf_renderer_reads_an_unclosed_response_by_whether_the_prompt_opened_the_block():
    tokenizer = StubTokenizer()
    thinking = HFChatRenderer(tokenizer, thinking_mode="thinking")
    cut = thinking.parse_response(tokenizer._encode("still thinking"))
    assert (cut.content, cut.reasoning, cut.thinking_closed, cut.stop_seen) == ("", "still thinking", False, False)
    done = thinking.parse_response([*tokenizer._encode("why</think> 42 "), 1])
    assert (done.content, done.reasoning, done.thinking_closed, done.stop_seen) == ("42", "why", True, True)
    plain = HFChatRenderer(tokenizer, thinking_mode="chat").parse_response(tokenizer._encode("42"))
    assert (plain.content, plain.reasoning, plain.thinking_closed) == ("42", None, True)


@pytest.mark.parametrize(("model_id", "repository"), [
    ("org/Model:512K", "org/Model"), ("org/Model", "org/Model"), ("org/Model-v1.5:1M", "org/Model-v1.5"),
])
def test_a_deployment_suffix_is_not_part_of_the_tokenizer_repository(model_id, repository):
    assert chat_module.DEPLOYMENT_SUFFIX.sub("", model_id) == repository


def test_loading_by_name_without_the_hf_extra_says_how_to_install_it(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_transformers(name, *args, **kwargs):
        if name == "transformers":
            raise ImportError("No module named 'transformers'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_transformers)
    with pytest.raises(ImportError, match="uv sync --extra hf"):
        HFChatRenderer("org/Model:512K")
