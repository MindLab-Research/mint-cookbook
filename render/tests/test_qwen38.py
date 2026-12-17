"""Qwen3.8 template deltas: effort sentence, empty system, JSON true/null."""

import json

import pytest

from mint_render import ToolCall, TrainOnWhat, render_preview
from mint_render.qwen35 import Qwen35ReasoningRenderer
from mint_render.qwen38 import (
    QWEN38_DISABLE_THINKING_RENDERER,
    QWEN38_RENDERER,
    REASONING_EFFORT_INSTRUCTIONS,
    Qwen38DisableThinkingRenderer,
    Qwen38ReasoningRenderer,
)
from mint_render.registry import get_renderer

XHIGH = REASONING_EFFORT_INSTRUCTIONS["xhigh"]
LOW = REASONING_EFFORT_INSTRUCTIONS["low"]


class _CharTokenizer:
    def encode(self, text, add_special_tokens=False, **_):
        del add_special_tokens
        return [ord(ch) for ch in text]

    def decode(self, tokens):
        return "".join(chr(int(token)) for token in tokens)


def test_preview_clips_to_datum_including_last_target():
    renderer = Qwen38ReasoningRenderer(_CharTokenizer(), reasoning_effort="medium")
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    result = render_preview(messages, renderer, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES, max_length=20)
    assert result.truncated and result.aligned
    assert result.total_tokens == sum(s["tokens"] for s in result.segments) == 20
    assert result.supervised_tokens == 0
    assert {s["message_index"] for s in result.segments} == {0}


def _prompt(renderer, messages) -> str:
    return renderer.tokenizer.decode(renderer.build_generation_prompt(messages).to_ints())


def test_xhigh_inserts_system_when_missing():
    renderer = Qwen38ReasoningRenderer(_CharTokenizer())
    prompt = _prompt(renderer, [{"role": "user", "content": "hi"}])
    assert prompt.startswith(f"<|im_start|>system\n{XHIGH}<|im_end|>\n")


def test_existing_system_is_prefixed():
    renderer = Qwen38ReasoningRenderer(_CharTokenizer())
    prompt = _prompt(
        renderer,
        [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "hi"},
        ],
    )
    assert prompt.startswith(f"<|im_start|>system\n{XHIGH}\n\nBe terse.<|im_end|>\n")


def test_medium_and_nonthink_add_no_sentence():
    medium = Qwen38ReasoningRenderer(_CharTokenizer(), reasoning_effort="medium")
    disabled = Qwen38DisableThinkingRenderer(_CharTokenizer())
    messages = [{"role": "user", "content": "hi"}]
    for renderer in (medium, disabled):
        prompt = _prompt(renderer, messages)
        assert prompt.startswith("<|im_start|>user\n")
        assert "Reasoning effort" not in prompt


def test_empty_system_disappears_for_medium():
    renderer = Qwen38ReasoningRenderer(_CharTokenizer(), reasoning_effort="medium")
    prompt = _prompt(
        renderer,
        [{"role": "system", "content": "  "}, {"role": "user", "content": "hi"}],
    )
    assert prompt.startswith("<|im_start|>user\n")


def test_empty_system_keeps_only_the_instruction():
    renderer = Qwen38ReasoningRenderer(_CharTokenizer())
    prompt = _prompt(
        renderer,
        [{"role": "system", "content": ""}, {"role": "user", "content": "hi"}],
    )
    assert prompt.startswith(f"<|im_start|>system\n{XHIGH}<|im_end|>\n")


def test_effort_scope_switches_one_render():
    renderer = Qwen38ReasoningRenderer(_CharTokenizer())
    messages = [{"role": "user", "content": "hi"}]
    with renderer.reasoning_effort_scope("low"):
        scoped = _prompt(renderer, messages)
    after = _prompt(renderer, messages)
    assert scoped.startswith(f"<|im_start|>system\n{LOW}<|im_end|>\n")
    assert after.startswith(f"<|im_start|>system\n{XHIGH}<|im_end|>\n")


def test_unknown_effort_raises():
    with pytest.raises(ValueError, match="reasoning_effort"):
        Qwen38ReasoningRenderer(_CharTokenizer(), reasoning_effort="high")


def test_nonthink_generation_prefix_closes_the_think_block():
    renderer = Qwen38DisableThinkingRenderer(_CharTokenizer())
    prompt = _prompt(renderer, [{"role": "user", "content": "hi"}])
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_tool_arguments_use_json_true_and_null():
    payload = json.dumps({"flag": True, "missing": None, "name": "a"})
    call = ToolCall.model_validate(
        {"id": "call_1", "function": {"name": "f", "arguments": payload}}
    )
    qwen38 = Qwen38ReasoningRenderer(_CharTokenizer())._format_tool_call_xml(call)
    qwen35 = Qwen35ReasoningRenderer(_CharTokenizer())._format_tool_call_xml(call)
    assert "<parameter=flag>\ntrue\n</parameter>" in qwen38
    assert "<parameter=missing>\nnull\n</parameter>" in qwen38
    assert "<parameter=name>\na\n</parameter>" in qwen38
    assert "<parameter=flag>\nTrue\n</parameter>" in qwen35
    assert "<parameter=missing>\nNone\n</parameter>" in qwen35


def test_qwen35_does_not_inject_an_effort_sentence():
    renderer = Qwen35ReasoningRenderer(_CharTokenizer())
    prompt = _prompt(renderer, [{"role": "user", "content": "hi"}])
    assert prompt.startswith("<|im_start|>user\n")
    assert "Reasoning effort" not in prompt


def test_registered_names():
    tokenizer = _CharTokenizer()
    thinking = get_renderer(QWEN38_RENDERER, tokenizer)
    disabled = get_renderer(QWEN38_DISABLE_THINKING_RENDERER, tokenizer)
    assert isinstance(thinking, Qwen38ReasoningRenderer)
    assert thinking.reasoning_effort == "xhigh"
    assert isinstance(disabled, Qwen38DisableThinkingRenderer)
    assert disabled.disables_thinking is True
