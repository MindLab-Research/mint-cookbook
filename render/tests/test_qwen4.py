"""Qwen4 segment encoding, loss mask, and multimodal placeholders."""

from __future__ import annotations

import json

import pytest
from PIL import Image
from tinker.types import ImageChunk

from mint_render import (
    QWEN4_DISABLE_THINKING_RENDERER,
    QWEN4_RENDERER,
    ToolCall,
    TrainOnWhat,
    Qwen4Renderer,
    get_renderer,
    render_preview,
)
from mint_render.exceptions import RendererError
from mint_render.qwen4 import (
    AUDIO_END,
    AUDIO_PAD,
    AUDIO_START,
    THINK_CLOSE,
    THINK_OPEN,
    VIDEO_PAD,
    VISION_END,
    VISION_START,
)

IM_START = 248045
IM_END = 248046
VISION_START_ID = 248053
VISION_END_ID = 248054
IMAGE_PAD_ID = 248056
VIDEO_PAD_ID = 248057
TOOL_CALL_OPEN_ID = 248058
TOOL_CALL_CLOSE_ID = 248059
THINK_OPEN_ID = 248068
THINK_CLOSE_ID = 248069
AUDIO_START_ID = 248070
AUDIO_END_ID = 248071
AUDIO_PAD_ID = 248072
_LITERAL = 50_000

_CONTROLS = {
    "<|im_start|>": IM_START,
    "<|im_end|>": IM_END,
    "<|vision_start|>": VISION_START_ID,
    "<|vision_end|>": VISION_END_ID,
    "<|image_pad|>": IMAGE_PAD_ID,
    "<|video_pad|>": VIDEO_PAD_ID,
    "<tool_call>": TOOL_CALL_OPEN_ID,
    "</tool_call>": TOOL_CALL_CLOSE_ID,
    "<think>": THINK_OPEN_ID,
    "</think>": THINK_CLOSE_ID,
    "<|audio_start|>": AUDIO_START_ID,
    "<|audio_end|>": AUDIO_END_ID,
    "<|audio_pad|>": AUDIO_PAD_ID,
}
_KEYS = sorted(_CONTROLS, key=len, reverse=True)


class _SegmentTokenizer:
    """Specials are atomic only when ``allow_special`` is true."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        self.calls.append((text, allow_special))
        ids: list[int] = []
        index = 0
        while index < len(text):
            matched = False
            for key in _KEYS:
                if text.startswith(key, index):
                    control = _CONTROLS[key]
                    ids.append(control if allow_special else _LITERAL + control)
                    index += len(key)
                    matched = True
                    break
            if not matched:
                ids.append(ord(text[index]))
                index += 1
        return ids

    def decode(self, token_ids, **_kwargs) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        inverse = {value: key for key, value in _CONTROLS.items()}
        literal = {_LITERAL + value: key for key, value in _CONTROLS.items()}
        parts: list[str] = []
        for token_id in token_ids:
            if token_id in inverse:
                parts.append(inverse[token_id])
            elif token_id in literal:
                parts.append(literal[token_id])
            else:
                parts.append(chr(int(token_id)))
        return "".join(parts)


class _PatchCounter:
    merge_size = 2

    def get_number_of_image_patches(self, height, width, images_kwargs=None):
        del height, width, images_kwargs
        return 16


def _prompt(renderer, messages, **kwargs):
    return renderer.build_generation_prompt(messages, **kwargs).to_ints()


def _text(renderer, messages, **kwargs) -> str:
    return renderer.tokenizer.decode(_prompt(renderer, messages, **kwargs))


def _chunk_rows(model, weights):
    rows = []
    offset = 0
    flat = weights.tolist()
    for chunk in model.chunks:
        span = flat[offset : offset + chunk.length]
        tokens = list(chunk.tokens) if hasattr(chunk, "tokens") else None
        rows.append((chunk, tokens, span))
        offset += chunk.length
    assert offset == len(flat)
    return rows


@pytest.mark.parametrize("cot", [True, False])
def test_preview_records_one_pass_with_actual_loss_weights(monkeypatch, cot):
    renderer = Qwen4Renderer(_SegmentTokenizer(), supervise_reasoning=cot)
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "reasoning_content": "why", "content": "a"},
    ]
    policy = TrainOnWhat.ALL_ASSISTANT_MESSAGES
    expected, weights = renderer.build_supervised_example(messages, train_on_what=policy)
    encode = renderer._encode_conversation
    calls = []

    def count(*args, **kwargs):
        calls.append(1)
        return encode(*args, **kwargs)

    monkeypatch.setattr(renderer, "_encode_conversation", count)
    result = render_preview(messages, renderer, train_on_what=policy)
    assert len(calls) == 1
    assert result.aligned and not result.truncated
    assert result.segments[0]["message_index"] is None
    assert result.total_tokens == expected.length
    assert [s["loss"] for s in result.segments for _ in range(s["tokens"])] == weights.tolist()
    reasoning = next(s for s in result.segments if s["kind"] == "assistant_reasoning")
    assert (reasoning["text"], reasoning["message_index"], reasoning["loss"]) == ("why", 1, float(cot))
    assert all("_preview_index" not in message for message in messages)


def test_high_inserts_a_separate_system_turn():
    tokenizer = _SegmentTokenizer()
    renderer = Qwen4Renderer(tokenizer)
    text = _text(
        renderer,
        [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "hi"}],
    )
    assert text.startswith(
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        "<|im_start|>system\nBe terse."
    )
    assert "Reasoning effort is set to high.\n\nBe terse." not in text


def test_off_still_writes_the_sentence_and_a_tight_prefill():
    tokenizer = _SegmentTokenizer()
    renderer = get_renderer(QWEN4_DISABLE_THINKING_RENDERER, tokenizer)
    ids = _prompt(renderer, [{"role": "user", "content": "hi"}])
    assert "Reasoning effort is set to off." in tokenizer.decode(ids)
    assert ids[-2:] == [THINK_OPEN_ID, THINK_CLOSE_ID]


def test_unknown_effort_and_conflicting_thinking_raise():
    tokenizer = _SegmentTokenizer()
    with pytest.raises(RendererError):
        Qwen4Renderer(tokenizer, reasoning_effort="max")
    with pytest.raises(RendererError):
        Qwen4Renderer(tokenizer, enable_thinking=False, reasoning_effort="high")


def test_effort_scope_covers_one_render():
    tokenizer = _SegmentTokenizer()
    renderer = Qwen4Renderer(tokenizer)
    messages = [{"role": "user", "content": "hi"}]
    with renderer.reasoning_effort_scope("low"):
        assert "Reasoning effort is set to low." in _text(renderer, messages)
    assert "Reasoning effort is set to high." in _text(renderer, messages)


def test_preserve_thinking_false_keeps_empty_control_tokens():
    tokenizer = _SegmentTokenizer()
    kept = Qwen4Renderer(tokenizer)
    stripped = Qwen4Renderer(tokenizer, preserve_thinking=False)
    messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "SECRET"},
        {"role": "user", "content": "q2"},
    ]
    assert "SECRET" in _text(kept, messages)
    hidden = _text(stripped, messages)
    assert "SECRET" not in hidden
    assert f"{THINK_OPEN}{THINK_CLOSE}a1" in hidden


def test_supervise_reasoning_changes_weights_only():
    tokenizer = _SegmentTokenizer()
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "ANSWER", "reasoning_content": "REASON"},
    ]
    supervised = Qwen4Renderer(tokenizer, supervise_reasoning=True)
    masked = Qwen4Renderer(tokenizer, supervise_reasoning=False)
    left_input, left_weights = supervised.build_supervised_example(messages)
    right_input, right_weights = masked.build_supervised_example(messages)
    assert left_input.to_ints() == right_input.to_ints()
    assert _prompt(supervised, [{"role": "user", "content": "q"}]) == _prompt(
        masked, [{"role": "user", "content": "q"}]
    )

    def weight_for(model, weights, tokens):
        for _chunk, chunk_tokens, span in _chunk_rows(model, weights):
            if chunk_tokens == tokens:
                return span
        raise AssertionError(tokens)

    reason = [ord(char) for char in "REASON"]
    assert weight_for(left_input, left_weights, reason) == [1] * len(reason)
    assert weight_for(right_input, right_weights, reason) == [0] * len(reason)
    assert weight_for(left_input, left_weights, [THINK_CLOSE_ID]) == [1]
    assert weight_for(right_input, right_weights, [THINK_CLOSE_ID]) == [0]
    assert weight_for(left_input, left_weights, [THINK_OPEN_ID]) == [0]
    assert weight_for(left_input, left_weights, [IM_END]) == [1]
    assert weight_for(left_input, left_weights, [ord("\n")]) == [0]


def test_generation_prompt_is_the_supervised_prefix():
    tokenizer = _SegmentTokenizer()
    renderer = Qwen4Renderer(tokenizer)
    messages = [{"role": "user", "content": "hi"}]
    prompt = _prompt(renderer, messages)
    model, _weights = renderer.build_supervised_example(
        [*messages, {"role": "assistant", "content": "ANSWER", "reasoning_content": "REASON"}]
    )
    assert model.to_ints()[: len(prompt)] == prompt


def test_user_text_does_not_become_control_tokens():
    tokenizer = _SegmentTokenizer()
    renderer = Qwen4Renderer(tokenizer)
    ids = _prompt(renderer, [{"role": "user", "content": "see <think> <|image_pad|>"}])
    assert ids.count(THINK_OPEN_ID) == 1
    assert ids[-1] == THINK_OPEN_ID
    assert IMAGE_PAD_ID not in ids
    assert _LITERAL + THINK_OPEN_ID in ids
    assert _LITERAL + IMAGE_PAD_ID in ids
    assert all(allow is False for text, allow in tokenizer.calls if "<think>" in text and "see" in text)


def test_prefill_is_a_data_segment():
    tokenizer = _SegmentTokenizer()
    renderer = Qwen4Renderer(tokenizer)
    ids = _prompt(renderer, [{"role": "user", "content": "hi"}], prefill="<think>")
    assert ids.count(THINK_OPEN_ID) == 1
    assert ids[-1] == _LITERAL + THINK_OPEN_ID


@pytest.mark.parametrize("system", ["", "Answer briefly."])
def test_tool_prefix_preserves_official_effort_turn_and_supervision(system):
    renderer = Qwen4Renderer(_SegmentTokenizer())
    tools = [{"name": "weather", "parameters": {"type": "object"}}]
    turns = [{"role": "user", "content": "weather?"}, {"role": "assistant", "content": "sunny"}]
    prefix = renderer.create_conversation_prefix_with_tools(tools, system_prompt=system)
    original = [{"role": "system", "content": system}] if system else []
    expected, labels = renderer.build_supervised_example(original + turns, tools=tools)
    actual, weights = renderer.build_supervised_example(prefix + turns)
    assert actual.to_ints() == expected.to_ints()
    assert weights.tolist() == labels.tolist()
    with pytest.raises(RendererError, match="both"):
        renderer.build_generation_prompt(prefix + turns, tools=tools)


def test_tool_call_body_is_one_data_segment_and_json_literals():
    tokenizer = _SegmentTokenizer()
    renderer = Qwen4Renderer(tokenizer)
    call = ToolCall(
        id="1",
        function=ToolCall.FunctionBody(
            name="bash",
            arguments=json.dumps({"flag": True, "missing": None, "name": "a"}),
        ),
    )
    _prompt(
        renderer,
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "go", "tool_calls": [call]},
        ],
    )
    bodies = [text for text, allow in tokenizer.calls if "<function=bash>" in text]
    assert bodies == [
        "<function=bash>\n"
        "<parameter=flag>\ntrue\n</parameter>\n"
        "<parameter=missing>\nnull\n</parameter>\n"
        "<parameter=name>\na\n</parameter>\n"
        "</function>\n"
    ]
    assert ("<function=bash>", False) not in [(text, allow) for text, allow in tokenizer.calls]
    assert any(text == "<tool_call>\n" and allow for text, allow in tokenizer.calls)


def test_tool_results_are_their_own_role_and_reorder_only_when_ids_match():
    tokenizer = _SegmentTokenizer()
    renderer = Qwen4Renderer(tokenizer)
    calls = [
        ToolCall(id="1", function=ToolCall.FunctionBody(name="first", arguments="{}")),
        ToolCall(id="2", function=ToolCall.FunctionBody(name="second", arguments="{}")),
    ]
    swapped = _text(
        renderer,
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a", "tool_calls": calls},
            {"role": "tool", "content": "RESULT_B", "tool_call_id": "2"},
            {"role": "tool", "content": "RESULT_A", "tool_call_id": "1"},
        ],
    )
    assert "<|im_start|>tool\n" in swapped
    assert "<tool_response>" not in swapped
    assert swapped.index("RESULT_A") < swapped.index("RESULT_B")

    tokenizer.calls.clear()
    unresolved = _text(
        renderer,
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a", "tool_calls": calls},
            {"role": "tool", "content": "RESULT_B", "tool_call_id": "2"},
            {"role": "tool", "content": "RESULT_A"},
        ],
    )
    assert unresolved.index("RESULT_B") < unresolved.index("RESULT_A")


def test_parse_round_trips_control_ids_and_rejects_a_truncated_tool_call():
    tokenizer = _SegmentTokenizer()
    renderer = Qwen4Renderer(tokenizer)

    def protocol(text: str) -> list[int]:
        return tokenizer.tokenize_segment(text, allow_special=True)

    def data(text: str) -> list[int]:
        return tokenizer.tokenize_segment(text, allow_special=False)

    body = (
        protocol(THINK_OPEN)
        + data("because")
        + protocol(THINK_CLOSE)
        + data("answer")
        + protocol("<tool_call>\n")
        + data("<function=bash>\n<parameter=flag>\ntrue\n</parameter>\n</function>\n")
        + protocol("</tool_call>")
        + protocol("<|im_end|>")
    )
    message, termination = renderer.parse_response(body)
    assert termination.is_stop_sequence
    assert message["reasoning_content"] == "because"
    assert message["content"] == "answer"
    assert message["tool_calls"][0].function.name == "bash"
    assert json.loads(message["tool_calls"][0].function.arguments) == {"flag": True}

    literal = (
        protocol(THINK_OPEN)
        + data("because")
        + protocol(THINK_CLOSE)
        + data("see <think>")
        + protocol("<|im_end|>")
    )
    message, _termination = renderer.parse_response(literal)
    assert message["reasoning_content"] == "because"
    assert message["content"] == "see <think>"

    truncated = (
        data("because")
        + protocol(THINK_CLOSE)
        + protocol("<tool_call>\n")
        + data("<function=bash>\n</function>\n")
    )
    with pytest.raises(RendererError, match="</tool_call>"):
        renderer.parse_response(truncated)


def test_leftover_is_tight_and_a_copied_think_stays_data():
    tokenizer = _SegmentTokenizer()
    renderer = Qwen4Renderer(tokenizer)
    leftover, _weights = renderer.build_supervised_example(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "REASON</think>ANSWER"},
        ]
    )
    leftover_ids = leftover.to_ints()
    assert "<think>REASON</think>ANSWER" in tokenizer.decode(leftover_ids)
    assert _LITERAL + THINK_CLOSE_ID not in leftover_ids

    copied, _weights = renderer.build_supervised_example(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "see <think>x</think> please"},
        ]
    )
    copied_ids = copied.to_ints()
    assert copied_ids.count(THINK_OPEN_ID) == 1
    assert copied_ids.count(THINK_CLOSE_ID) == 1
    assert "<think></think>see <think>x</think> please" in tokenizer.decode(copied_ids)


def test_malformed_thinking_and_two_sources_fail():
    tokenizer = _SegmentTokenizer()
    renderer = Qwen4Renderer(tokenizer)
    with pytest.raises(RendererError):
        renderer.build_supervised_example(
            [
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "content": [{"type": "thinking", "thinking": 1}, {"type": "text", "text": "a"}],
                },
            ]
        )
    with pytest.raises(RendererError):
        renderer.build_supervised_example(
            [
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "reasoning_content": "R",
                    "content": [
                        {"type": "thinking", "thinking": "T"},
                        {"type": "text", "text": "a"},
                    ],
                },
            ]
        )


def test_image_is_a_chunk_between_vision_tokens():
    tokenizer = _SegmentTokenizer()
    renderer = Qwen4Renderer(tokenizer, image_processor=_PatchCounter())
    image = Image.new("RGB", (4, 4), "red")
    model, weights = renderer.build_supervised_example(
        [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "left"},
                    {"type": "image", "image": image},
                    {"type": "text", "text": "right"},
                ],
            },
        ]
    )
    rows = _chunk_rows(model, weights)
    image_at = next(index for index, (chunk, _tokens, _span) in enumerate(rows) if isinstance(chunk, ImageChunk))
    chunk, _tokens, span = rows[image_at]
    assert chunk.expected_tokens == 4
    assert span == [0, 0, 0, 0]
    assert rows[image_at - 1][1] == [VISION_START_ID]
    assert rows[image_at - 1][2] == [0]
    assert rows[image_at + 1][1] == [VISION_END_ID]
    assert rows[image_at + 1][2] == [0]
    assert ("left", False) in tokenizer.calls
    assert ("right", False) in tokenizer.calls
    assert (VISION_START, True) in tokenizer.calls
    assert (VISION_END, True) in tokenizer.calls


def test_image_without_processor_raises():
    tokenizer = _SegmentTokenizer()
    renderer = Qwen4Renderer(tokenizer)
    image = Image.new("RGB", (4, 4), "red")
    with pytest.raises(RendererError, match="image processor"):
        renderer.build_generation_prompt(
            [{"role": "user", "content": [{"type": "image", "image": image}]}]
        )


def test_video_placeholder_and_token_space_expansion():
    tokenizer = _SegmentTokenizer()
    renderer = Qwen4Renderer(tokenizer)
    plain = _text(
        renderer,
        [{"role": "user", "content": [{"type": "video", "video": "clip.mp4"}, {"type": "text", "text": "go"}]}],
    )
    assert f"{VISION_START}{VIDEO_PAD}{VISION_END}" in plain
    assert renderer.mm_inputs == ["clip.mp4"]

    expanded = _text(
        renderer,
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "before"},
                    {
                        "type": "video",
                        "video": "clip.mp4",
                        "video_grid_thw": [1, 2, 2],
                        "fps": 24,
                        "frames_indices": [0],
                        "temporal_patch_size": 1,
                        "merge_size": 2,
                    },
                    {"type": "text", "text": "after"},
                ],
            }
        ],
    )
    assert (
        f"{VISION_START}<0.0 seconds>{VISION_START}{VIDEO_PAD}{VISION_END}{VISION_END}"
        in expanded
    )
    assert expanded.index("before") < expanded.index("<0.0 seconds>")
    assert expanded.index("<0.0 seconds>") < expanded.index("after")
    replacements = [
        (text, allow) for text, allow in tokenizer.calls if text.startswith("<0.0 seconds>")
    ]
    assert replacements == [(f"<0.0 seconds>{VISION_START}{VIDEO_PAD}{VISION_END}", True)]
    assert renderer.mm_inputs == ["clip.mp4"]


def test_audio_tokens_and_unknown_part():
    tokenizer = _SegmentTokenizer()
    renderer = Qwen4Renderer(tokenizer)
    text = _text(
        renderer,
        [{"role": "user", "content": [{"type": "audio", "audio": "clip.wav"}, {"type": "text", "text": "go"}]}],
    )
    assert f"{AUDIO_START}{AUDIO_PAD}{AUDIO_END}" in text
    with pytest.raises(RendererError, match="unsupported content part"):
        renderer.build_generation_prompt(
            [{"role": "user", "content": [{"type": "file", "file": "x"}]}]
        )


def test_registered_name_defaults_to_high():
    tokenizer = _SegmentTokenizer()
    renderer = get_renderer(QWEN4_RENDERER, tokenizer)
    assert isinstance(renderer, Qwen4Renderer)
    assert "Reasoning effort is set to high." in _text(renderer, [{"role": "user", "content": "hi"}])


def test_data_segments_reject_a_tokenizer_without_tokenize_segment():
    class _EncodeOnly:
        def encode(self, text, add_special_tokens=False):
            del text, add_special_tokens
            return [1]

    renderer = Qwen4Renderer(_EncodeOnly())
    with pytest.raises(RendererError, match="tokenize_segment"):
        renderer.build_generation_prompt([{"role": "user", "content": "hi"}])


def test_all_tokens_still_masks_the_think_opener():
    tokenizer = _SegmentTokenizer()
    renderer = Qwen4Renderer(tokenizer)
    model, weights = renderer.build_supervised_example(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "ANSWER", "reasoning_content": "REASON"},
        ],
        train_on_what=TrainOnWhat.ALL_TOKENS,
    )
    for _chunk, tokens, span in _chunk_rows(model, weights):
        if tokens == [THINK_OPEN_ID]:
            assert span == [0]
            return
    raise AssertionError("think opener missing")


def test_developer_role_is_a_system_turn():
    tokenizer = _SegmentTokenizer()
    renderer = Qwen4Renderer(tokenizer)
    text = _text(renderer, [{"role": "developer", "content": "Be terse."}, {"role": "user", "content": "hi"}])
    assert "<|im_start|>developer" not in text
    assert "<|im_start|>system\nBe terse." in text


def test_customized_train_flag_is_required():
    tokenizer = _SegmentTokenizer()
    renderer = Qwen4Renderer(tokenizer)
    with pytest.raises(RendererError):
        renderer.build_supervised_example(
            [{"role": "user", "content": "q"}],
            train_on_what=TrainOnWhat.CUSTOMIZED,
        )
