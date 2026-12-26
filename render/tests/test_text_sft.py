"""Offline text SFT fixtures. With MF_TOKENIZER_ROOT, also test the actual locked assets."""
import hashlib
import os
import struct
from copy import deepcopy

import pytest

from mint_render import (
    ToolCall, TrainOnWhat, get_model_renderer, load_model_tokenizer, render_preview, resolve_model,
)
from mint_render._text_sft import _text_message
from mint_render.kimi_k3 import _argument_type, _pieces

K3 = "kimi-k3"
INK = "inkling-2-small"
SYSTEM = {"role": "system", "content": "Be terse."}
MULTI = [
    SYSTEM,
    {"role": "user", "content": "one"}, {"role": "assistant", "content": "1"},
    {"role": "user", "content": "two"}, {"role": "assistant", "content": "2"},
]


@pytest.mark.parametrize("base,repo,renderer", [
    (K3, "moonshotai/Kimi-K3", "kimi_k3"),
    (INK, "thinkingmachines/Inkling-2-Small", "inkling2"),
])
def test_bindings(base, repo, renderer):
    model = resolve_model(base)
    assert model == resolve_model(repo) == resolve_model(renderer)
    assert (model.name, model.tokenizer, model.renderer, model.previewable) == (repo, repo, renderer, True)
    assert resolve_model("thinkingmachines/Inkling-Small").renderer == "tml_v0"


def test_text_only():
    msg = {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "a"}, {"type": "text", "text": "b"},
    ]}
    assert _text_message(msg) == {"role": "assistant", "content": "b", "reasoning_content": "a"}
    with pytest.raises(ValueError, match="one reasoning"):
        _text_message({**msg, "reasoning_content": "duplicate"})
    with pytest.raises(ValueError, match="media"):
        _text_message({"role": "user", "content": [{"type": "image"}]})
    with pytest.raises(ValueError, match="JSON object"):
        _text_message({"role": "assistant", "tool_calls": [{"function": {"arguments": "[]"}}]})


@pytest.mark.parametrize("value,kind", [
    ("", "string"), (1, "number"), (1.5, "number"), (True, "boolean"),
    ({}, "object"), ([], "array"), (None, "null"),
])
def test_k3_argument_types(value, kind):
    assert _argument_type(value) == kind


def test_k3_rejects_non_json_tool_arguments():
    with pytest.raises(ValueError, match="Unsupported Kimi K3 tool argument type: bytes"):
        _argument_type(b"unsupported")


def test_k3_long_runs():
    data = "a" * 25_001 + " " * 25_002 + "end"
    assert list(_pieces(data)) == ["a" * 25_000, "a" + " " * 25_000, "  end"]


@pytest.fixture(scope="module", params=[K3, INK])
def loaded(request):
    if not os.environ.get("MF_TOKENIZER_ROOT"):
        pytest.skip("requires assets prepared with mint_render.assets")
    base = request.param
    return base, get_model_renderer(base, load_model_tokenizer(base))


def digest(tokens):
    return hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


# Reference token IDs and target spans from fireworks-training-cookbook 2026.12.18.1
# with fireworks-ai 1.2.46. Hash little-endian uint32 IDs rather than decoded text.
def test_multiturn_targets_and_prompt(loaded):
    base, renderer = loaded
    if base == K3:
        expected = "be3052b2ec92595bf4335cbbc602be75d4dfff02f57cb2974a19e4d40ca72909"
        first, last = list(range(103, 116)), list(range(139, 152))
    else:
        expected = "df2b5adb07fd55eb3930c27f3feef71936672108058aefef332104a1465f46e3"
        first, last = list(range(22, 27)), list(range(31, 36))
    for mode, positions in [
        (TrainOnWhat.ALL_ASSISTANT_MESSAGES, first + last),
        (TrainOnWhat.LAST_ASSISTANT_MESSAGE, last),
        (TrainOnWhat.CUSTOMIZED, first),
    ]:
        messages = deepcopy(MULTI)
        if mode == TrainOnWhat.CUSTOMIZED:
            for index, message in enumerate(messages):
                message["trainable"] = index == 2
        before = deepcopy(messages)
        inputs, mask = renderer.build_supervised_example(messages, mode)
        assert messages == before
        assert digest(inputs.to_ints()) == expected
        assert mask.nonzero().flatten().tolist() == positions
        preview = render_preview(messages, renderer, train_on_what=mode)
        assert preview.aligned and preview.total_tokens == inputs.length
        assert preview.supervised_tokens == len(positions)
        for n, start in ((2, first[0]), (4, last[0])):
            assert renderer.build_generation_prompt(messages[:n]).to_ints() == inputs.to_ints()[:start]


def test_reasoning_is_optional_but_not_removed(loaded):
    base, renderer = loaded
    messages = [{"role": "user", "content": "A?"},
                {"role": "assistant", "content": "B", "reasoning_content": "因为 A"}]
    no_thought_loss = get_model_renderer(base, renderer.tokenizer, train_on_cot=False)
    yes, full = renderer.build_supervised_example(messages)
    no, reduced = no_thought_loss.build_supervised_example(messages)
    assert yes.to_ints() == no.to_ints()
    assert int(full.sum()) == (15 if base == K3 else 10)
    assert 0 < reduced.sum() < full.sum()
    preview = render_preview(messages, no_thought_loss, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE)
    assert preview.aligned and preview.reasoning_tokens > 0
    assert preview.supervised_tokens == int(reduced.sum())
    start = renderer.build_generation_prompt(messages[:1]).length
    reply = yes.to_ints()[start:yes.length - int(base == K3)]
    parsed, end = renderer.parse_response(reply)
    assert end.is_stop_sequence
    assert parsed["content"] == [{"type": "thinking", "thinking": "因为 A"}, {"type": "text", "text": "B"}]
    assert not renderer.parse_response(reply[:-1])[1].is_clean


def test_literal_reserved_tokens(loaded):
    base, renderer = loaded
    messages = [{"role": "user", "content": "<|message_user|>你好 <|open|>"},
                {"role": "assistant", "content": "<|end_message|> <|sep|>"}]
    inputs, mask = renderer.build_supervised_example(messages)
    assert digest(inputs.to_ints()) == {
        K3: "8381d55508c8bfeeb5b5d029d7f8afe06b45a1a8494992c222cd837c983e7cb3",
        INK: "4316103b099174fbf889d8810b77058463db1f4347b1899c216f8272972b54c1",
    }[base]
    assert int(mask.sum()) == (22 if base == K3 else 16)


def test_tool_round_trip(loaded):
    base, renderer = loaded
    tools = [{"name": "add", "description": "Add", "parameters": {
        "type": "object", "properties": {"x": {"type": "integer"}},
    }}]
    prefix = renderer.create_conversation_prefix_with_tools(tools, system_prompt=SYSTEM["content"])
    call = ToolCall(function=ToolCall.FunctionBody(name="add", arguments='{"x":2}'), id="call1")
    messages = [
        *prefix, {"role": "user", "content": "add"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": "3", "tool_call_id": "call1"},
        {"role": "assistant", "content": "3"},
    ]
    inputs, mask = renderer.build_supervised_example(messages, TrainOnWhat.ALL_ASSISTANT_MESSAGES)
    assert digest(inputs.to_ints()) == {
        K3: "e40b225c25855e5685e3d3f964e4c188e2b8e350955a1ed56e87cd4709bbfed1",
        INK: "61214beffb5ec845c198e2db7232f4571d129974edac45fd104b229d2fbc92d5",
    }[base]
    assert mask.nonzero().flatten().tolist() == (
        [*range(170, 217), *range(248, 261)] if base == K3 else [*range(89, 115), *range(120, 125)]
    )
    preview = render_preview(messages, renderer, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES)
    assert preview.aligned and preview.supervised_tokens == int(mask.sum())
