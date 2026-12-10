"""Qwen string and token checks against the official chat template.

String checks use a reversible tokenizer, so a whitespace or tool-block change
shows up without a Hugging Face download. When the Qwen3.5 tokenizer fixture is
present, the same messages are compared to ``apply_chat_template`` at token
level.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mint_render import Qwen35ReasoningRenderer, ToolCall, TrainOnWhat

_SPECIALS = ("<|im_start|>", "<|im_end|>", "</think>", "<think>")


class _CharTokenizer:
    name_or_path = "qwen-char"

    def encode(self, text, add_special_tokens=False, **_):
        del add_special_tokens
        result: list[int] = []
        pos = 0
        while pos < len(text):
            special = next((item for item in _SPECIALS if text.startswith(item, pos)), None)
            if special is None:
                result.append(ord(text[pos]))
                pos += 1
            else:
                result.append(0x110000 + _SPECIALS.index(special))
                pos += len(special)
        return result

    def decode(self, tokens):
        by_id = {0x110000 + index: item for index, item in enumerate(_SPECIALS)}
        return "".join(by_id[int(token)] if int(token) in by_id else chr(int(token)) for token in tokens)


def _tool(name: str = "lookup", arguments: str = '{"q": "x"}') -> ToolCall:
    return ToolCall(function=ToolCall.FunctionBody(name=name, arguments=arguments))


def _render(messages, *, supervise: bool = True, generate: bool = False) -> str:
    renderer = Qwen35ReasoningRenderer(_CharTokenizer(), supervise_reasoning=supervise)
    if generate:
        model_input = renderer.build_generation_prompt(messages)
        return renderer.tokenizer.decode(model_input.to_ints())
    model_input, _weights = renderer.build_supervised_example(
        messages, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES
    )
    return renderer.tokenizer.decode(model_input.to_ints())


def _supervised(messages, *, supervise: bool):
    renderer = Qwen35ReasoningRenderer(_CharTokenizer(), supervise_reasoning=supervise)
    model_input, weights = renderer.build_supervised_example(
        messages, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES
    )
    ids = model_input.to_ints()
    weight_list = weights.tolist() if hasattr(weights, "tolist") else list(weights)
    return ids, weight_list


def test_user_and_assistant_text_is_trimmed():
    text = _render(
        [
            {"role": "user", "content": "  hello  "},
            {"role": "assistant", "content": "  answer  "},
        ]
    )
    assert "<|im_start|>user\nhello<|im_end|>" in text
    assert "  hello" not in text
    assert text.endswith("answer<|im_end|>") or "\nanswer<|im_end|>" in text
    assert "  answer" not in text


def test_reasoning_content_is_trimmed_like_official_template():
    text = _render(
        [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "reasoning_content": "\n  step 1\n  ",
                "content": "  answer  ",
            },
        ]
    )
    assert "<think>\nstep 1\n</think>\n\nanswer<|im_end|>" in text

    whitespace_only = _render(
        [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "reasoning_content": " \n ",
                "content": "answer",
            },
        ]
    )
    assert "<think>\n</think>\n\nanswer<|im_end|>" in whitespace_only


def test_top_level_exports():
    import mint_render

    for name in (
        "DataValidationError",
        "RendererError",
        "compute_mean_nll",
        "get_image_processor",
        "get_registered_renderer_names",
        "get_registered_tokenizer_names",
        "get_renderer",
        "get_tokenizer",
        "is_renderer_registered",
        "is_tokenizer_registered",
        "register_renderer",
        "register_tokenizer",
        "unregister_renderer",
        "unregister_tokenizer",
    ):
        assert hasattr(mint_render, name), f"missing export: {name}"


def test_consecutive_tool_responses_share_one_user_block():
    text = _render(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "ok", "tool_calls": [_tool()]},
            {"role": "tool", "content": "  one  "},
            {"role": "tool", "content": "two"},
        ]
    )
    assert text.count("<|im_start|>user") == 2
    start = text.rindex("<|im_start|>user")
    block = text[start : text.index("<|im_end|>", start) + len("<|im_end|>")]
    assert "<tool_response>\none\n</tool_response>" in block
    assert "<tool_response>\ntwo\n</tool_response>" in block
    assert block.count("<|im_start|>") == 1
    assert block.count("<|im_end|>") == 1


def test_tool_call_blank_line_follows_visible_content():
    with_text = _render(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "hi", "tool_calls": [_tool()]},
        ]
    )
    empty = _render(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [_tool()]},
        ],
        supervise=False,
    )
    assert "hi\n\n<tool_call>\n<function=lookup>" in with_text
    assert "</think>\n\n<tool_call>\n<function=lookup>" in empty
    assert "</think>\n\n\n\n<tool_call>" not in empty


def test_disabled_cot_keeps_empty_think_block_out_of_loss():
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "ANSWER"},
    ]
    ids, weights = _supervised(messages, supervise=False)
    text = _CharTokenizer().decode(ids)
    assert "<think>\n\n</think>\n\nANSWER" in text
    trained = _CharTokenizer().decode(token for token, weight in zip(ids, weights) if weight == 1.0)
    assert "</think>" not in trained
    assert "ANSWER" in trained


def _official_tokenizer():
    env = os.environ.get("QWEN35_TOKENIZER")
    candidates = [Path(env)] if env else []
    for parent in Path(__file__).resolve().parents:
        candidates.append(parent / "MindForge" / "tests" / "fixtures" / "tokenizers" / "qwen35")
    for path in candidates:
        if path is not None and (path / "tokenizer.json").is_file():
            transformers = pytest.importorskip("transformers")
            return transformers.AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
    pytest.skip("official Qwen3.5 tokenizer fixture not available")


def _official_text(tokenizer, messages) -> str:
    payload = []
    for message in messages:
        copied = dict(message)
        tool_calls = copied.get("tool_calls")
        if tool_calls:
            copied["tool_calls"] = [
                {
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": __import__("json").loads(call.function.arguments),
                    },
                }
                for call in tool_calls
            ]
        payload.append(copied)
    return tokenizer.apply_chat_template(payload, tokenize=False, add_generation_prompt=False)


def test_official_tokenizer_matches_trimmed_and_grouped_tokens():
    tokenizer = _official_tokenizer()
    renderer = Qwen35ReasoningRenderer(tokenizer, supervise_reasoning=False)
    messages = [
        {"role": "user", "content": "  hello  "},
        {"role": "assistant", "content": "ok", "tool_calls": [_tool()]},
        {"role": "tool", "content": "  one  "},
        {"role": "tool", "content": "two"},
    ]
    official = _official_text(tokenizer, messages)
    model_input, _weights = renderer.build_supervised_example(
        messages, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES
    )
    rendered = tokenizer.decode(model_input.to_ints())
    # The template writes a newline after the final <|im_end|>. The renderer
    # puts that newline on the next header, so a conversation that ends here
    # has no extra trailing newline.
    if official.endswith("\n") and rendered + "\n" == official:
        official = official[:-1]
    assert rendered == official
    assert model_input.to_ints() == tokenizer.encode(official, add_special_tokens=False)
