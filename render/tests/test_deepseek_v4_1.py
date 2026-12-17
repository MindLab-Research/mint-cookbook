"""DeepSeek-V4.1-Flash renderer against encoding.py, image_processor.py, and Cookbook."""

from __future__ import annotations

import base64
import copy
import importlib.util
import io
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any, ClassVar

import pytest

pytest.importorskip(
    "mint_render",
    reason="install mint-render[test] to run DeepSeek renderer tests",
)

from mint_render.exceptions import RendererError
from mint_render import Message, ToolCall, TrainOnWhat, get_renderer, render_preview

from mint_render.deepseek_v4_1 import (
    DEEPSEEK_V4_1_FLASH_DISABLE_THINKING_RENDERER,
    DEEPSEEK_V4_1_FLASH_RENDERER,
    DEEPSEEK_V4_1_PRESERVE_THINKING_RENDERER,
    DeepSeekV41FlashDisableThinkingRenderer,
    DeepSeekV41FlashRenderer,
    _IMAGE_BUILD,
    _byte_level_spelling,
    _prepare_messages,
    _visual_tokens,
)

_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
# Pinned revision. resolve/main moves, and a skipped download must not count as a pass.
_REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
_RAW = f"https://huggingface.co/{_REPO}/resolve/{_REVISION}"
_CACHE = Path.home() / ".cache" / "mint-deepseek-v4-1-flash-1017" / _REVISION
_SPECIALS = (
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜latest_reminder｜>",
    "<｜deepseek_image｜>",
    "<｜Assistant｜>",
    "<｜System｜>",
    "<｜action｜>",
    "<｜authority｜>",
    "<｜domain｜>",
    "<｜query｜>",
    "<｜title｜>",
    "<｜read_url｜>",
    "<｜User｜>",
    "<think>",
    "</think>",
    "｜DSML｜",
)


class CharacterTokenizer:
    """Reversible tokenizer. DeepSeek special tokens stay atomic."""

    name_or_path = _REPO
    _specials: ClassVar[tuple[str, ...]] = tuple(
        sorted(_SPECIALS, key=len, reverse=True)
    )
    # 1017 config image_token_id. Other specials stay outside the Unicode range.
    _token_by_text: ClassVar[dict[str, int]] = {
        text: (129264 if text == "<｜deepseek_image｜>" else 0x110000 + index)
        for index, text in enumerate(_specials)
    }
    _text_by_token: ClassVar[dict[int, str]] = {
        token: text for text, token in _token_by_text.items()
    }
    unk_token_id = None

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self._token_by_text.get(token)

    def encode(self, text: str, add_special_tokens: bool = False, **_: Any) -> list[int]:
        del add_special_tokens
        result: list[int] = []
        position = 0
        while position < len(text):
            special = next(
                (item for item in self._specials if text.startswith(item, position)),
                None,
            )
            if special is None:
                result.append(ord(text[position]))
                position += 1
            else:
                result.append(self._token_by_text[special])
                position += len(special)
        return result

    def decode(self, tokens: list[int]) -> str:
        return "".join(
            self._text_by_token[token] if token in self._text_by_token else chr(token)
            for token in tokens
        )


def _download(name: str) -> Path:
    destination = _CACHE / name
    if destination.is_file() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(f"{_RAW}/{name}", destination)
    except OSError as exc:
        pytest.fail(
            f"{_REPO}@{_REVISION} {name} is not available: {exc}",
            pytrace=False,
        )
    return destination


def _encoder():
    path = _download("encoding/encoding.py")
    spec = importlib.util.spec_from_file_location("dsv41_encoding", path)
    if spec is None or spec.loader is None:
        pytest.fail("could not load encoding.py", pytrace=False)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cases(encoder, index: int) -> list[dict[str, Any]]:
    path = _download(f"encoding/tests/test_input_{index}.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = [data]
    elif data and isinstance(data[0], dict) and "role" in data[0]:
        data = [{"messages": data}]
    cases = []
    for case in data:
        messages = json.loads(json.dumps(case["messages"]))
        if "tools" in case:
            messages[0]["tools"] = case["tools"]
        cases.append(
            {
                "messages": messages,
                "thinking_mode": case.get("thinking_mode"),
                "reasoning_effort": case.get("reasoning_effort"),
            }
        )
    return cases


def _text(renderer: DeepSeekV41FlashRenderer, messages: list[Any], *, generate: bool) -> str:
    if generate:
        model_input = renderer.build_generation_prompt(messages)
        return renderer.tokenizer.decode(model_input.to_ints())
    model_input, _weights = renderer.build_supervised_example(messages)
    return renderer.tokenizer.decode(model_input.to_ints())


def _official(encoder, messages: list[Any], *, thinking: bool, effort: Any) -> str:
    return encoder.encode_messages(
        messages,
        thinking_mode="thinking" if thinking else "chat",
        reasoning_effort=effort,
    )


@pytest.fixture(scope="module")
def encoder():
    return _encoder()


@pytest.fixture
def tokenizer() -> CharacterTokenizer:
    return CharacterTokenizer()


def test_registers_two_names(tokenizer: CharacterTokenizer) -> None:
    thinking = get_renderer(DEEPSEEK_V4_1_FLASH_RENDERER, tokenizer)
    chat = get_renderer(DEEPSEEK_V4_1_FLASH_DISABLE_THINKING_RENDERER, tokenizer)
    preserved = get_renderer(DEEPSEEK_V4_1_PRESERVE_THINKING_RENDERER, tokenizer)
    assert isinstance(thinking, DeepSeekV41FlashRenderer)
    assert thinking.enable_thinking
    assert thinking.strip_thinking_from_history is True
    assert isinstance(chat, DeepSeekV41FlashDisableThinkingRenderer)
    assert chat.disables_thinking
    assert isinstance(preserved, DeepSeekV41FlashRenderer)
    assert preserved.strip_thinking_from_history is False
    assert preserved.image_chunks is False
    assert thinking.get_stop_sequences() == [tokenizer.encode("<｜end▁of▁sentence｜>")[0]]


def test_preserve_thinking_keeps_history(tokenizer: CharacterTokenizer) -> None:
    messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2", "reasoning_content": "r2"},
    ]
    renderer = get_renderer(DEEPSEEK_V4_1_PRESERVE_THINKING_RENDERER, tokenizer)
    text = _text(renderer, messages, generate=False)
    assert "r1" in text and "r2" in text


def test_none_effort_is_chat_for_one_render(tokenizer: CharacterTokenizer) -> None:
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    messages = [{"role": "user", "content": "q"}]
    with renderer.reasoning_effort_scope("none"):
        chat = _text(renderer, messages, generate=True)
    assert "Reasoning Effort" not in chat
    assert chat.endswith("<｜Assistant｜></think>")
    restored = _text(renderer, messages, generate=True)
    assert "Reasoning Effort: 75 " in restored
    assert restored.endswith("<｜Assistant｜><think>")
    assert renderer.reasoning_effort == "high"
    renderer.check_row_reasoning_effort("none", [{"role": "assistant", "content": "Hi"}])
    with pytest.raises(ValueError, match="cannot be combined with reasoning_content"):
        renderer.check_row_reasoning_effort(
            "none",
            [{"role": "assistant", "content": "A", "reasoning_content": "R"}],
        )


def test_image_chunks_replace_placeholder(tokenizer: CharacterTokenizer) -> None:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (255, 0, 0)).save(buffer, format="PNG")
    raw = buffer.getvalue()
    uri = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    renderer = DeepSeekV41FlashRenderer(tokenizer, image_chunks=True)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": uri},
                {"type": "text", "text": "what"},
            ],
        },
        {"role": "assistant", "content": "ok"},
    ]
    model_input, weights = renderer.build_supervised_example(
        messages, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES
    )
    images = [chunk for chunk in model_input.chunks if chunk.type == "image"]
    assert len(images) == 1
    assert images[0].format == "png"
    assert images[0].expected_tokens == _visual_tokens(8, 8)
    assert int(images[0].length) == int(images[0].expected_tokens)
    assert int(weights.shape[0]) == sum(int(chunk.length) for chunk in model_input.chunks)
    text_tokens: list[int] = []
    offset = 0
    for chunk in model_input.chunks:
        if chunk.type == "image":
            assert set(weights[offset : offset + int(chunk.length)].tolist()) == {0}
        else:
            text_tokens.extend(chunk.tokens)
        offset += int(chunk.length)
    assert tokenizer.encode("<｜deepseek_image｜>")[0] not in text_tokens
    assert renderer.image_inputs == []


@pytest.mark.parametrize("index", [1, 2, 3, 4, 5])
def test_matches_encoding_py_and_golden_files(
    encoder, tokenizer: CharacterTokenizer, index: int, tmp_path: Path
) -> None:
    case = _cases(encoder, index)[0]
    expected = _download(f"encoding/tests/test_output_{index}.txt").read_text(encoding="utf-8")
    thinking = (case.get("thinking_mode") or "chat") == "thinking"
    effort = case.get("reasoning_effort") or "high"
    official = _official(encoder, case["messages"], thinking=thinking, effort=effort)
    assert official == expected
    renderer = DeepSeekV41FlashRenderer(
        tokenizer, enable_thinking=thinking, reasoning_effort=effort
    )
    ends_with_assistant = case["messages"][-1]["role"] == "assistant"
    if _message_has_image(case["messages"]):
        # The published repo does not ship examples/images. The golden file is the
        # placeholder string; pixels are compared on local stand-ins of those urls.
        located = _retarget_missing_images(case["messages"], tmp_path)
        _assert_matches_prepare_vl(
            renderer,
            located,
            encoder,
            _image_processor(encoder),
            tokenizer,
            generate=not ends_with_assistant,
            thinking=thinking,
            effort=effort,
            expected_prompt=official,
        )
    else:
        assert _text(renderer, case["messages"], generate=not ends_with_assistant) == official


def test_integer_budget_and_rejects_unknown(tokenizer: CharacterTokenizer) -> None:
    renderer = DeepSeekV41FlashRenderer(tokenizer, reasoning_effort=42)
    text = _text(renderer, [{"role": "user", "content": "q"}], generate=True)
    assert "Reasoning Effort: 42 " in text
    assert text.endswith("<｜Assistant｜><think>")
    for effort in ("medium", "none", "minimal", "xhigh", 0, 101, 1.5, True, False):
        with pytest.raises(ValueError):
            DeepSeekV41FlashRenderer(tokenizer, reasoning_effort=effort)  # type: ignore[arg-type]


def test_reasoning_effort_scope_restores_default(tokenizer: CharacterTokenizer) -> None:
    renderer = DeepSeekV41FlashRenderer(tokenizer, reasoning_effort="high")
    messages = [{"role": "user", "content": "q"}]
    with renderer.reasoning_effort_scope("max"):
        scoped = _text(renderer, messages, generate=True)
    restored = _text(renderer, messages, generate=True)
    assert "Reasoning Effort: 100 " in scoped
    assert "Reasoning Effort: 75 " in restored


def test_json_string_arguments_match_encoder(
    encoder, tokenizer: CharacterTokenizer
) -> None:
    messages = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "look it up",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "c1",
                    "function": {
                        "name": "lookup",
                        "arguments": json.dumps({"query": "value", "limit": 2}),
                    },
                }
            ],
        },
    ]
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    assert _text(renderer, messages, generate=False) == _official(
        encoder, messages, thinking=True, effort="high"
    )
    broken = json.loads(json.dumps(messages))
    broken[1]["tool_calls"][0]["function"]["arguments"] = "not-json"
    rendered = _text(renderer, broken, generate=False)
    assert 'parameter name="arguments" string="true">not-json' in rendered
    assert rendered == _official(encoder, broken, thinking=True, effort="high")


def test_preview_tracks_tool_indices_after_merge_and_sort(tokenizer):
    renderer = get_renderer(DEEPSEEK_V4_1_PRESERVE_THINKING_RENDERER, tokenizer)
    messages = [
        {"role": "user", "content": "lookup"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": key, "type": "function", "function": {"name": "lookup", "arguments": {"query": key}}}
            for key in ("b", "a")
        ]},
        {"role": "tool", "tool_call_id": "a", "content": "result a"},
        {"role": "tool", "tool_call_id": "b", "content": "result b"},
        {"role": "assistant", "content": "done"},
    ]
    result = render_preview(messages, renderer, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES)
    assert result.aligned
    assert [s["message_index"] for s in result.segments if "result " in s["text"]] == [3, 2]


def test_tool_results_follow_call_order_and_keep_reasoning(
    encoder, tokenizer: CharacterTokenizer
) -> None:
    messages = [
        {"role": "user", "content": "q1"},
        {
            "role": "assistant",
            "content": "a1",
            "reasoning_content": "r1",
            "tool_calls": [
                {
                    "id": "b",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": {"query": "b"}},
                },
                {
                    "id": "a",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": {"query": "a"}},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "result a"},
        {"role": "tool", "tool_call_id": "b", "content": "result b"},
        {"role": "assistant", "content": "a2", "reasoning_content": "r2"},
    ]
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    text = _text(renderer, messages, generate=False)
    assert text == _official(encoder, messages, thinking=True, effort="high")
    assert text.index("result b") < text.index("result a")
    assert "r1" in text and "r2" in text


def test_history_reasoning_dropped_without_tools(
    encoder, tokenizer: CharacterTokenizer
) -> None:
    messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2", "reasoning_content": "r2"},
    ]
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    text = _text(renderer, messages, generate=False)
    assert text == _official(encoder, messages, thinking=True, effort="high")
    assert "r1" not in text and "r2" in text
    kept = DeepSeekV41FlashRenderer(tokenizer, strip_thinking_from_history=False)
    kept_text = _text(kept, messages, generate=False)
    assert kept_text == encoder.encode_messages(
        messages,
        thinking_mode="thinking",
        reasoning_effort="high",
        drop_thinking=False,
    )


def test_tools_keep_history_reasoning(encoder, tokenizer: CharacterTokenizer) -> None:
    tool = {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a value",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    }
    messages = [
        {"role": "system", "content": "sys", "tools": [tool]},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2", "reasoning_content": "r2"},
    ]
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    text = _text(renderer, messages, generate=False)
    assert "r1" in text and "## Tools" in text
    assert text == _official(encoder, messages, thinking=True, effort="high")


def test_supervise_reasoning_changes_mask_not_tokens(tokenizer: CharacterTokenizer) -> None:
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "ANSWER", "reasoning_content": "REASON"},
    ]
    supervised = DeepSeekV41FlashRenderer(tokenizer)
    masked = DeepSeekV41FlashRenderer(tokenizer, supervise_reasoning=False)
    supervised_ids = supervised.build_supervised_example(messages)[0].to_ints()
    masked_ids = masked.build_supervised_example(messages)[0].to_ints()
    assert supervised_ids == masked_ids
    _model, weights = supervised.build_supervised_example(messages)
    trained = tokenizer.decode(
        [token for token, weight in zip(supervised_ids, weights.tolist(), strict=True) if weight]
    )
    assert trained.startswith("REASON</think>ANSWER")
    _masked_model, masked_weights = masked.build_supervised_example(messages)
    masked_trained = tokenizer.decode(
        [token for token, weight in zip(masked_ids, masked_weights.tolist(), strict=True) if weight]
    )
    assert masked_trained.startswith("ANSWER")
    assert "REASON" not in masked_trained
    plain = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "ANSWER"}]
    plain_ids = supervised.build_supervised_example(plain)[0].to_ints()
    plain_false = masked.build_supervised_example(plain)[0].to_ints()
    assert plain_ids == plain_false
    prompt = supervised.build_generation_prompt([{"role": "user", "content": "q"}]).to_ints()
    prompt_false = masked.build_generation_prompt([{"role": "user", "content": "q"}]).to_ints()
    assert prompt == prompt_false


def test_serving_fragment_matches_reasoning_field(
    encoder, tokenizer: CharacterTokenizer
) -> None:
    field = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "ANSWER", "reasoning_content": "REASON"},
    ]
    fragment = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "REASON</think>ANSWER"},
    ]
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    assert _text(renderer, fragment, generate=False) == _text(renderer, field, generate=False)
    assert _text(renderer, field, generate=False) == _official(
        encoder, field, thinking=True, effort="high"
    )
    both = [
        {
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "REASON"}],
            "reasoning_content": "OTHER",
        }
    ]
    with pytest.raises(RendererError):
        renderer.build_supervised_example(
            [{"role": "user", "content": "q"}, *both]
        )


def test_chat_mode_omits_reasoning_and_effort(
    encoder, tokenizer: CharacterTokenizer
) -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "ANSWER", "reasoning_content": "REASON"},
    ]
    renderer = DeepSeekV41FlashDisableThinkingRenderer(tokenizer)
    text = _text(renderer, messages, generate=False)
    assert "Reasoning Effort:" not in text
    assert "REASON" not in text
    assert "<｜Assistant｜></think>ANSWER<｜end▁of▁sentence｜>" in text
    assert text == _official(encoder, messages, thinking=False, effort="max")
    prompt = _text(renderer, messages[:-1], generate=True)
    assert prompt.endswith("<｜Assistant｜></think>")


class _OfficialVision:
    """Same fields as 1017 config.json, independent of the renderer constants."""

    image_token_id = 129264
    vision_patch_size = 14
    vision_downsample_ratio = 3
    vision_max_n_token = 1024
    vision_min_pixels = 295936
    vision_max_wh_ratio = None
    vision_enabled = True


def _image_processor(encoder):
    import sys

    import numpy  # noqa: F401 — official processor imports it; missing dep must fail, not skip
    import torch  # noqa: F401

    sys.modules["encoding"] = encoder
    path = _download("inference/image_processor.py")
    spec = importlib.util.spec_from_file_location("dsv41_image_processor", path)
    if spec is None or spec.loader is None:
        pytest.fail("could not load image_processor.py", pytrace=False)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _png(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> None:
    from PIL import Image

    Image.new("RGB", size, color).save(path)


def _png_b64(size: tuple[int, int], color: tuple[int, int, int]) -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _collapse_image_spans(tokens: list[int], image_inputs: list[Any]) -> list[int]:
    collapsed: list[int] = []
    cursor = 0
    for item in image_inputs:
        width = int(item.types.shape[0])
        collapsed.extend(tokens[cursor : item.start])
        collapsed.append(129264)
        cursor = item.start + width
    collapsed.extend(tokens[cursor:])
    return collapsed


def _message_has_image(messages: list[Any]) -> bool:
    def walk(parts: Any) -> bool:
        if not isinstance(parts, list):
            return False
        for part in parts:
            if not isinstance(part, dict):
                continue
            if part.get("type") in ("image", "image_url"):
                return True
            if part.get("type") == "tool_result" and walk(part.get("content")):
                return True
        return False

    return any(walk(message.get("content")) or walk(message.get("content_blocks")) for message in messages)


def _retarget_missing_images(messages: list[Any], directory: Path) -> list[Any]:
    """Point image urls that are not local files at generated PNGs."""
    located = copy.deepcopy(messages)
    counter = 0
    sizes = ((10, 20), (18, 9), (8, 30))
    colors = ((12, 34, 56), (9, 8, 7), (1, 2, 3))

    def walk(parts: Any) -> None:
        nonlocal counter
        if not isinstance(parts, list):
            return
        for part in parts:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "tool_result":
                walk(part.get("content"))
                continue
            if part.get("type") != "image_url":
                continue
            image_url = part.get("image_url")
            path = image_url.get("url") if isinstance(image_url, dict) else image_url
            if isinstance(path, str) and Path(path).is_file():
                continue
            dest = directory / f"stand-in-{counter}.png"
            _png(dest, sizes[counter % len(sizes)], colors[counter % len(colors)])
            counter += 1
            if isinstance(image_url, dict):
                image_url["url"] = str(dest)
            else:
                part["image_url"] = {"url": str(dest)}

    for message in located:
        walk(message.get("content"))
        walk(message.get("content_blocks"))
    return located


def _assert_matches_prepare_vl(
    renderer: DeepSeekV41FlashRenderer,
    messages: list[Any],
    encoder,
    processor,
    tokenizer: CharacterTokenizer,
    *,
    generate: bool,
    thinking: bool = True,
    effort: Any = "high",
    expected_prompt: str | None = None,
) -> None:
    import torch

    prompt, media = encoder.encode_messages(
        messages,
        thinking_mode="thinking" if thinking else "chat",
        reasoning_effort=effort,
        return_multi_modal_data=True,
    )
    if expected_prompt is not None:
        assert prompt == expected_prompt
    tokens, types, official_images = processor.prepare_vl_inputs(
        prompt, media["images"], tokenizer, _OfficialVision()
    )
    if generate:
        model_input = renderer.build_generation_prompt(messages)
    else:
        model_input, _weights = renderer.build_supervised_example(
            [*messages, {"role": "assistant", "content": "ok"}]
        )
        prompt, media = encoder.encode_messages(
            [*messages, {"role": "assistant", "content": "ok"}],
            thinking_mode="thinking" if thinking else "chat",
            reasoning_effort=effort,
            return_multi_modal_data=True,
        )
        tokens, types, official_images = processor.prepare_vl_inputs(
            prompt, media["images"], tokenizer, _OfficialVision()
        )
    got = model_input.to_ints()
    assert got == tokens
    assert official_images is not None
    assert len(renderer.image_inputs) == len(official_images)
    full_types = [-1] * len(got)
    for ours, official in zip(renderer.image_inputs, official_images, strict=True):
        assert ours.start == official.start
        assert ours.n_vit_h == official.n_vit_h
        assert ours.n_vit_w == official.n_vit_w
        assert torch.equal(ours.types, official.types)
        assert torch.equal(ours.patches, official.patches)
        span = ours.types.tolist()
        full_types[ours.start : ours.start + len(span)] = span
    assert full_types == types
    assert tokenizer.decode(_collapse_image_spans(got, renderer.image_inputs)) == prompt
    assert all(getattr(chunk, "type", None) != "image" for chunk in model_input.chunks)


def _compare_expanded(
    renderer: DeepSeekV41FlashRenderer,
    messages: list[Any],
    encoder,
    processor,
    tokenizer: CharacterTokenizer,
    *,
    thinking: bool,
    effort: Any,
    drop_thinking: bool = True,
    generate: bool = False,
):
    """Match one full render to ``prepare_vl_inputs``, without appending a turn."""
    import torch

    prompt, media = encoder.encode_messages(
        messages,
        thinking_mode="thinking" if thinking else "chat",
        reasoning_effort=effort,
        drop_thinking=drop_thinking,
        return_multi_modal_data=True,
    )
    tokens, types, official_images = processor.prepare_vl_inputs(
        prompt, media["images"], tokenizer, _OfficialVision()
    )
    if generate:
        model_input = renderer.build_generation_prompt(messages)
        weights = None
    else:
        model_input, weights = renderer.build_supervised_example(messages)
    got = model_input.to_ints()
    assert got == tokens
    assert official_images is not None
    assert len(renderer.image_inputs) == len(official_images)
    full_types = [-1] * len(got)
    for ours, official in zip(renderer.image_inputs, official_images, strict=True):
        assert ours.start == official.start
        assert torch.equal(ours.types, official.types)
        assert torch.equal(ours.patches, official.patches)
        span = ours.types.tolist()
        full_types[ours.start : ours.start + len(span)] = span
    assert full_types == types
    assert tokenizer.decode(_collapse_image_spans(got, renderer.image_inputs)) == prompt
    return model_input, weights, prompt


def _image_user(path: Path, text: str) -> dict[str, Any]:
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": str(path)}},
        ],
    }


def test_supervised_image_reprepare_keeps_spans(
    tokenizer: CharacterTokenizer, tmp_path: Path
) -> None:
    """SFT feeds already-normalized messages back into the generation prefix."""
    import torch

    image = tmp_path / "sft.png"
    _png(image, (10, 20), (12, 34, 56))
    messages = [
        _image_user(image, "see"),
        {"role": "assistant", "content": "ANSWER", "reasoning_content": "REASON"},
    ]
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    model_input, _weights = renderer.build_supervised_example(messages)
    assert renderer.image_inputs
    kept_start = renderer.image_inputs[0].start
    kept_patches = renderer.image_inputs[0].patches.clone()
    assert kept_start >= 0

    prepared, _last, _tools = _prepare_messages(messages)
    placeholder = next(
        block
        for block in prepared[0]["content_blocks"]
        if isinstance(block, dict) and block.get("text") == "<｜deepseek_image｜>"
    )
    assert placeholder["type"] == "text"
    flag = _IMAGE_BUILD.set(True)
    try:
        prefix = renderer.build_generation_prompt(prepared[:-1])
    finally:
        _IMAGE_BUILD.reset(flag)
    assert renderer.image_inputs[0].start == kept_start
    assert torch.equal(renderer.image_inputs[0].patches, kept_patches)
    assert prefix.to_ints() == model_input.to_ints()[: len(prefix.to_ints())]


def test_cookbook_image_key_matches_image_url(
    tokenizer: CharacterTokenizer, tmp_path: Path
) -> None:
    import torch
    from PIL import Image

    image = tmp_path / "part.png"
    pil = Image.new("RGB", (10, 20), (12, 34, 56))
    pil.save(image)
    text = {"type": "text", "text": "see"}
    by_url = [
        {"role": "user", "content": [text, {"type": "image_url", "image_url": {"url": str(image)}}]}
    ]
    by_path = [
        {"role": "user", "content": [text, {"type": "image", "image": str(image)}]}
    ]
    by_pil = [
        {"role": "user", "content": [text, {"type": "image", "image": pil}]}
    ]
    renders = []
    for messages in (by_url, by_path, by_pil):
        renderer = DeepSeekV41FlashRenderer(tokenizer)
        renders.append(renderer.build_generation_prompt(messages).to_ints())
        assert len(renderer.image_inputs) == 1
    assert renders[0] == renders[1] == renders[2]
    path_renderer = DeepSeekV41FlashRenderer(tokenizer)
    path_renderer.build_generation_prompt(by_path)
    pil_renderer = DeepSeekV41FlashRenderer(tokenizer)
    pil_renderer.build_generation_prompt(by_pil)
    assert torch.equal(path_renderer.image_inputs[0].patches, pil_renderer.image_inputs[0].patches)


def _assert_same_image_span(left: DeepSeekV41FlashRenderer, right: DeepSeekV41FlashRenderer) -> None:
    import torch

    assert len(left.image_inputs) == len(right.image_inputs) == 1
    assert left.image_inputs[0].start >= 0
    assert right.image_inputs[0].start >= 0
    assert torch.equal(left.image_inputs[0].patches, right.image_inputs[0].patches)
    assert torch.equal(left.image_inputs[0].types, right.image_inputs[0].types)
    width = int(left.image_inputs[0].types.shape[0])
    assert width == int(right.image_inputs[0].types.shape[0])
    assert width > 1


def test_latest_reminder_image_expands(
    tokenizer: CharacterTokenizer, tmp_path: Path
) -> None:
    image = tmp_path / "reminder.png"
    _png(image, (10, 20), (12, 34, 56))
    user = DeepSeekV41FlashRenderer(tokenizer)
    reminder = DeepSeekV41FlashRenderer(tokenizer)
    user.build_generation_prompt([_image_user(image, "see")])
    reminder.build_generation_prompt(
        [
            {
                "role": "latest_reminder",
                "content": [
                    {"type": "text", "text": "see"},
                    {"type": "image", "image": str(image)},
                ],
            }
        ]
    )
    _assert_same_image_span(user, reminder)
    supervised = DeepSeekV41FlashRenderer(tokenizer)
    model_input, _weights = supervised.build_supervised_example(
        [
            {
                "role": "latest_reminder",
                "content": [{"type": "image", "image": str(image)}],
            },
            {"role": "assistant", "content": "ANSWER", "reasoning_content": "REASON"},
        ]
    )
    assert supervised.image_inputs[0].start >= 0
    width = int(supervised.image_inputs[0].types.shape[0])
    assert model_input.to_ints().count(129264) == width


def test_tool_result_image_expands(
    tokenizer: CharacterTokenizer, tmp_path: Path
) -> None:
    image = tmp_path / "tool.png"
    _png(image, (10, 20), (12, 34, 56))
    user = DeepSeekV41FlashRenderer(tokenizer)
    tool = DeepSeekV41FlashRenderer(tokenizer)
    user.build_generation_prompt([_image_user(image, "")])
    tool.build_generation_prompt(
        [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "look", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": [{"type": "image", "image": str(image)}],
            },
        ]
    )
    _assert_same_image_span(user, tool)
    supervised = DeepSeekV41FlashRenderer(tokenizer)
    model_input, _weights = supervised.build_supervised_example(
        [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "look", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": [{"type": "image", "image": str(image)}],
            },
            {"role": "assistant", "content": "ANSWER", "reasoning_content": "REASON"},
        ]
    )
    assert supervised.image_inputs[0].start >= 0
    width = int(supervised.image_inputs[0].types.shape[0])
    assert model_input.to_ints().count(129264) == width


def _assert_recorded_spans(renderer: DeepSeekV41FlashRenderer, model_input: Any) -> None:
    assert renderer.image_inputs
    ids = model_input.to_ints()
    covered = 0
    previous = -1
    for item in renderer.image_inputs:
        assert item.start > previous
        width = int(item.types.shape[0])
        assert width > 1
        assert ids[item.start : item.start + width] == [129264] * width
        covered += width
        previous = item.start
    assert ids.count(129264) == covered


def _assistant_image(path: Path) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "ANSWER"},
            {"type": "image", "image": str(path)},
        ],
        "reasoning_content": "REASON",
    }


def test_train_modes_keep_images_before_and_inside_the_turn(
    tokenizer: CharacterTokenizer, tmp_path: Path
) -> None:
    """``all_assistant_messages`` does not rebuild the prefix.

    ``last_assistant_message`` does, and that prefix stops before the trained
    assistant turn, so an image on that turn has to survive from the first render.
    """
    import torch

    user_path = tmp_path / "user.png"
    assistant_path = tmp_path / "assistant.png"
    _png(user_path, (10, 20), (12, 34, 56))
    _png(assistant_path, (8, 16), (7, 8, 9))
    modes = (
        TrainOnWhat.ALL_ASSISTANT_MESSAGES,
        TrainOnWhat.LAST_ASSISTANT_MESSAGE,
    )
    # Weight 0: the image is context. Weight 1: it sits in the trained assistant turn.
    conversations = (
        (
            [
                _image_user(user_path, "see"),
                {"role": "assistant", "content": "ANSWER", "reasoning_content": "REASON"},
            ],
            (0,),
        ),
        (
            [
                {"role": "user", "content": "see"},
                _assistant_image(assistant_path),
            ],
            (1,),
        ),
        (
            [
                _image_user(user_path, "see"),
                _assistant_image(assistant_path),
            ],
            (0, 1),
        ),
    )

    for messages, trained in conversations:
        rendered: list[tuple[list[int], list[Any]]] = []
        for mode in modes:
            renderer = DeepSeekV41FlashRenderer(tokenizer)
            model_input, weights = renderer.build_supervised_example(messages, mode)
            _assert_recorded_spans(renderer, model_input)
            assert len(renderer.image_inputs) == len(trained)
            rendered.append(
                (
                    model_input.to_ints(),
                    [item.patches for item in renderer.image_inputs],
                )
            )
            for item, is_trained in zip(renderer.image_inputs, trained, strict=True):
                width = int(item.types.shape[0])
                span = weights[item.start : item.start + width]
                assert int(span.sum().item()) == (width if is_trained else 0)
        assert rendered[0][0] == rendered[1][0]
        for left, right in zip(rendered[0][1], rendered[1][1], strict=True):
            assert torch.equal(left, right)


def test_image_spans_match_prepare_vl_inputs(encoder, tokenizer: CharacterTokenizer, tmp_path: Path) -> None:
    processor = _image_processor(encoder)
    image = tmp_path / "one.png"
    # 10x20 is below min_pixels and not a multiple of patch 14, so the plan pads.
    _png(image, (10, 20), (12, 34, 56))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "see"},
                {"type": "image_url", "image_url": {"url": str(image)}},
            ],
        }
    ]
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    _assert_matches_prepare_vl(
        renderer, messages, encoder, processor, tokenizer, generate=True
    )
    assert renderer.image_inputs[0].n_vit_h * 14 != 10
    assert renderer.image_inputs[0].n_vit_w * 14 != 20
    supervised = DeepSeekV41FlashRenderer(tokenizer)
    _assert_matches_prepare_vl(
        supervised, messages, encoder, processor, tokenizer, generate=False
    )


def test_two_images_match_prepare_vl_inputs(encoder, tokenizer: CharacterTokenizer, tmp_path: Path) -> None:
    processor = _image_processor(encoder)
    image = tmp_path / "left.png"
    _png(image, (8, 30), (1, 2, 3))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "left"},
                {"type": "image_url", "image_url": {"url": str(image)}},
                {"type": "text", "text": "right"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": _png_b64((18, 9), (9, 8, 7)),
                    },
                },
            ],
        }
    ]
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    _assert_matches_prepare_vl(
        renderer, messages, encoder, processor, tokenizer, generate=True
    )
    assert len(renderer.image_inputs) == 2
    assert renderer.image_inputs[0].start < renderer.image_inputs[1].start


def test_image_chat_mode_omits_reasoning(
    encoder, tokenizer: CharacterTokenizer, tmp_path: Path
) -> None:
    processor = _image_processor(encoder)
    image = tmp_path / "chat.png"
    _png(image, (10, 20), (12, 34, 56))
    seen = [
        _image_user(image, "see"),
        {"role": "assistant", "content": "ANSWER", "reasoning_content": "REASON"},
    ]
    renderer = DeepSeekV41FlashDisableThinkingRenderer(tokenizer)
    _model, _weights, prompt = _compare_expanded(
        renderer,
        seen,
        encoder,
        processor,
        tokenizer,
        thinking=False,
        effort="high",
        generate=False,
    )
    assert "REASON" not in prompt
    assert "Reasoning Effort:" not in prompt
    assert "<｜Assistant｜></think>ANSWER" in prompt
    _prompt_input, _prompt_weights, generation = _compare_expanded(
        renderer,
        seen[:1],
        encoder,
        processor,
        tokenizer,
        thinking=False,
        effort="high",
        generate=True,
    )
    assert generation.endswith("<｜Assistant｜></think>")
    assert len(renderer.image_inputs) == 1


def test_image_low_effort_matches_prepare_vl(
    encoder, tokenizer: CharacterTokenizer, tmp_path: Path
) -> None:
    processor = _image_processor(encoder)
    image = tmp_path / "low.png"
    _png(image, (8, 30), (1, 2, 3))
    messages = [
        _image_user(image, "see"),
        {"role": "assistant", "content": "ANSWER", "reasoning_content": "REASON"},
    ]
    renderer = DeepSeekV41FlashRenderer(tokenizer, reasoning_effort="low")
    _model, _weights, prompt = _compare_expanded(
        renderer,
        messages,
        encoder,
        processor,
        tokenizer,
        thinking=True,
        effort="low",
        generate=False,
    )
    assert "Reasoning Effort: 50 " in prompt
    assert "REASON" in prompt
    _prompt_input, _prompt_weights, generation = _compare_expanded(
        renderer,
        messages[:1],
        encoder,
        processor,
        tokenizer,
        thinking=True,
        effort="low",
        generate=True,
    )
    assert "Reasoning Effort: 50 " in generation
    assert generation.endswith("<｜Assistant｜><think>")


def test_image_history_reasoning_drop(
    encoder, tokenizer: CharacterTokenizer, tmp_path: Path
) -> None:
    processor = _image_processor(encoder)
    image = tmp_path / "hist.png"
    _png(image, (18, 9), (9, 8, 7))
    messages = [
        _image_user(image, "q1"),
        {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2", "reasoning_content": "r2"},
    ]
    dropped = DeepSeekV41FlashRenderer(tokenizer)
    _model, _weights, prompt = _compare_expanded(
        dropped,
        messages,
        encoder,
        processor,
        tokenizer,
        thinking=True,
        effort="high",
        drop_thinking=True,
        generate=False,
    )
    assert "r1" not in prompt and "r2" in prompt
    dropped_start = dropped.image_inputs[0].start
    kept = DeepSeekV41FlashRenderer(tokenizer, strip_thinking_from_history=False)
    _kept_model, _kept_weights, kept_prompt = _compare_expanded(
        kept,
        messages,
        encoder,
        processor,
        tokenizer,
        thinking=True,
        effort="high",
        drop_thinking=False,
        generate=False,
    )
    assert "r1" in kept_prompt and "r2" in kept_prompt
    assert kept.image_inputs[0].start == dropped_start
    assert kept.image_inputs[0].patches.shape == dropped.image_inputs[0].patches.shape


def test_image_supervise_reasoning_keeps_spans(
    encoder, tokenizer: CharacterTokenizer, tmp_path: Path
) -> None:
    processor = _image_processor(encoder)
    image = tmp_path / "mask.png"
    _png(image, (10, 20), (4, 5, 6))
    messages = [
        _image_user(image, "see"),
        {"role": "assistant", "content": "ANSWER", "reasoning_content": "REASON"},
    ]
    supervised = DeepSeekV41FlashRenderer(tokenizer)
    masked = DeepSeekV41FlashRenderer(tokenizer, supervise_reasoning=False)
    model_input, weights, prompt = _compare_expanded(
        supervised,
        messages,
        encoder,
        processor,
        tokenizer,
        thinking=True,
        effort="high",
        generate=False,
    )
    masked_input, masked_weights, _masked_prompt = _compare_expanded(
        masked,
        messages,
        encoder,
        processor,
        tokenizer,
        thinking=True,
        effort="high",
        generate=False,
    )
    ids = model_input.to_ints()
    assert masked_input.to_ints() == ids
    assert supervised.image_inputs[0].start == masked.image_inputs[0].start
    span = supervised.image_inputs[0]
    image_weights = weights[span.start : span.start + int(span.types.shape[0])]
    assert image_weights.sum().item() == 0
    masked_image_weights = masked_weights[span.start : span.start + int(span.types.shape[0])]
    assert masked_image_weights.sum().item() == 0
    trained = tokenizer.decode(
        [token for token, weight in zip(ids, weights.tolist(), strict=True) if weight]
    )
    assert trained.startswith("REASON</think>ANSWER")
    masked_trained = tokenizer.decode(
        [
            token
            for token, weight in zip(ids, masked_weights.tolist(), strict=True)
            if weight
        ]
    )
    assert masked_trained.startswith("ANSWER")
    assert "REASON" not in masked_trained
    assert "REASON" in prompt
    generation = supervised.build_generation_prompt(messages[:1]).to_ints()
    generation_masked = masked.build_generation_prompt(messages[:1]).to_ints()
    assert generation == generation_masked


class _BpePiece:
    def __init__(self, token_id: int) -> None:
        self.id = token_id


class _CharBpe:
    """One id per character, never an added-token id."""

    def tokenize(self, text: str) -> list[_BpePiece]:
        return [_BpePiece(ord(character)) for character in text]


class _PlainBackend:
    normalizer = None
    pre_tokenizer = None
    model = _CharBpe()


class _BodyBpeTokenizer(CharacterTokenizer):
    """encode() keeps DeepSeek control strings atomic; body BPE does not."""

    def __init__(self) -> None:
        self.backend_tokenizer = _PlainBackend()


def test_literal_think_in_body_is_not_an_added_token() -> None:
    """User text, reasoning, and tool results take the GLM body-BPE path."""
    tokenizer = _BodyBpeTokenizer()
    think = tokenizer._token_by_text["<think>"]
    think_end = tokenizer._token_by_text["</think>"]
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    messages = [
        {"role": "user", "content": "字面量 <think> 不是指令。"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "look", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "结果里有 <think>"},
        {
            "role": "assistant",
            "content": "答案里有 <think>",
            "reasoning_content": "推理里写 <think>",
        },
    ]
    ids = renderer.build_supervised_example(messages)[0].to_ints()
    # Two scaffolds: a tool-result-only turn is not the last user, so both
    # assistants open a structural <think>. The four literals stay characters.
    assert ids.count(think) == 2
    assert ids.count(think_end) == 2
    literal = [ord(character) for character in "<think>"]
    found = sum(ids[index : index + len(literal)] == literal for index in range(len(ids)))
    assert found == 4


def test_added_tokens_in_body_are_not_delimiters() -> None:
    """Every added token in data is body BPE. Only renderer-authored shells stay atomic."""
    tokenizer = _BodyBpeTokenizer()
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    token_id = tokenizer._token_by_text
    quoted = " ".join(
        token
        for token in _SPECIALS
        if token != "<｜deepseek_image｜>"
    )
    messages = [
        {"role": "system", "content": "quote <｜User｜> <think>"},
        {"role": "user", "content": quoted},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "reason </think> <｜Assistant｜>",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "<｜User｜>",
                        "arguments": json.dumps(
                            {
                                "note": "｜DSML｜ <｜Assistant｜> <think>",
                                "shot": "<｜deepseek_image｜>",
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": "</think> <｜end▁of▁sentence｜>",
        },
    ]
    ids = renderer.build_supervised_example(messages)[0].to_ints()
    # One system line, two user turns, one assistant scaffold, one EOS,
    # and six DSML shells: calls, invoke, two parameter tags, invoke end, calls end.
    # Two parameters, so parameter open/close adds four, not two: 2 + 2 + 4 = 8.
    assert ids.count(token_id["<｜System｜>"]) == 1
    assert ids.count(token_id["<｜User｜>"]) == 2
    assert ids.count(token_id["<｜Assistant｜>"]) == 1
    assert ids.count(token_id["<｜end▁of▁sentence｜>"]) == 1
    assert ids.count(token_id["<think>"]) == 1
    assert ids.count(token_id["</think>"]) == 1
    assert ids.count(token_id["｜DSML｜"]) == 8
    assert ids.count(token_id["<｜deepseek_image｜>"]) == 0
    for spelling in (
        "<｜latest_reminder｜>",
        "<｜action｜>",
        "<｜authority｜>",
        "<｜domain｜>",
        "<｜query｜>",
        "<｜title｜>",
        "<｜read_url｜>",
    ):
        assert ids.count(token_id[spelling]) == 0


class _ByteToken:
    def __init__(self, token_id: int) -> None:
        self.id = token_id


class _SplitCodePointModel:
    """ByteLevel vocab that stores a 4-byte code point as 3 bytes plus 1 byte."""

    def __init__(self) -> None:
        self._spelling_by_id: dict[int, str] = {}

    def _id_for(self, raw: bytes) -> int:
        spelling = _byte_level_spelling(raw)
        token_id = 50_000 + len(self._spelling_by_id)
        existing = next(
            (stored for stored, text in self._spelling_by_id.items() if text == spelling),
            None,
        )
        if existing is not None:
            return existing
        self._spelling_by_id[token_id] = spelling
        return token_id

    def tokenize(self, text: str) -> list[_ByteToken]:
        raw = text.encode("utf-8")
        tokens: list[_ByteToken] = []
        index = 0
        while index < len(raw):
            if raw[index] >= 0xF0 and index + 4 <= len(raw):
                tokens.append(_ByteToken(self._id_for(raw[index : index + 3])))
                tokens.append(_ByteToken(self._id_for(raw[index + 3 : index + 4])))
                index += 4
            else:
                tokens.append(_ByteToken(self._id_for(raw[index : index + 1])))
                index += 1
        return tokens

    def id_to_token(self, token_id: int) -> str:
        return self._spelling_by_id[int(token_id)]


class _SplitCodePointTokenizer(CharacterTokenizer):
    def __init__(self) -> None:
        model = _SplitCodePointModel()
        self.backend_tokenizer = _PlainBackend()
        self.backend_tokenizer.model = model
        self.model = model


def test_token_inside_a_code_point_still_renders() -> None:
    """A ByteLevel token may end before the code point does. Rendering must not raise."""
    tokenizer = _SplitCodePointTokenizer()
    emoji = "\U0001f642"
    expected = [token.id for token in tokenizer.model.tokenize(emoji)]
    assert len(expected) == 2
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    messages = [
        {"role": "user", "content": f"see {emoji}"},
        {"role": "assistant", "content": "ok"},
    ]
    supervised = renderer.build_supervised_example(messages)[0].to_ints()
    generated = renderer.build_generation_prompt(messages[:1]).to_ints()
    for ids in (supervised, generated):
        start = 0
        for token_id in expected:
            start = ids.index(token_id, start) + 1


def test_empty_system_keeps_tool_separator_with_effort_line() -> None:
    """Blank lines between an empty system and the tools block stay one encode.

    The effort line ends with two newlines in the header. The tools separator
    is two more. Official BPE merges ``)\\n\\n\\n\\n`` only when those four
    newlines are in the same string.
    """

    class _NewlineMergeTokenizer(CharacterTokenizer):
        merged = 900001

        def encode(self, text: str, add_special_tokens: bool = False, **_: Any) -> list[int]:
            needle = ")\n\n\n\n"
            at = text.find(needle)
            if at < 0:
                return super().encode(text, add_special_tokens=add_special_tokens)
            return (
                super().encode(text[:at], add_special_tokens=add_special_tokens)
                + [self.merged]
                + self.encode(text[at + len(needle) :], add_special_tokens=add_special_tokens)
            )

    tokenizer = _NewlineMergeTokenizer()
    tool = {
        "type": "function",
        "function": {
            "name": "look",
            "description": "see",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    empty = renderer.build_supervised_example(
        [
            {"role": "system", "content": "", "tools": [tool]},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "ok", "reasoning_content": "r"},
        ]
    )[0].to_ints()
    assert empty.count(tokenizer.merged) == 1
    prose = renderer.build_supervised_example(
        [
            {"role": "system", "content": "hello", "tools": [tool]},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "ok", "reasoning_content": "r"},
        ]
    )[0].to_ints()
    assert tokenizer.merged not in prose


def test_tool_declaration_keeps_format_tokens() -> None:
    """The tools template is one encode, same exception as GLM's tool declaration."""
    tokenizer = _BodyBpeTokenizer()
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    messages = [
        {
            "role": "system",
            "content": "quote <｜User｜>",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "look",
                        "description": "see <think>",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        },
        {"role": "user", "content": "q"},
    ]
    ids = renderer.build_supervised_example(messages)[0].to_ints()
    # The quote in system prose is body BPE, so it does not add a user id.
    # The declaration is one encode: both instruction <think>s and the
    # description's <think> stay added tokens.
    assert ids.count(tokenizer._token_by_text["<｜User｜>"]) == 1
    assert ids.count(tokenizer._token_by_text["｜DSML｜"]) > 0
    assert ids.count(tokenizer._token_by_text["<think>"]) == 3


def test_raw_image_placeholder_is_rejected(tokenizer: CharacterTokenizer) -> None:
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    with pytest.raises(RendererError):
        renderer.build_generation_prompt(
            [{"role": "user", "content": "hi <｜deepseek_image｜>"}]
        )
    assert renderer.image_inputs == []


def test_image_load_failure_clears_image_inputs(tokenizer: CharacterTokenizer, tmp_path: Path) -> None:
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    missing = tmp_path / "missing.png"
    with pytest.raises(RendererError):
        renderer.build_generation_prompt(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": str(missing)}},
                    ],
                }
            ]
        )
    assert renderer.image_inputs == []


def test_placeholder_id_must_match_image_token(tokenizer: CharacterTokenizer, tmp_path: Path) -> None:
    image = tmp_path / "one.png"
    _png(image, (4, 4), (0, 0, 0))

    class WrongId(CharacterTokenizer):
        def encode(self, text: str, add_special_tokens: bool = False, **_: Any) -> list[int]:
            return [1 if token == 129264 else token for token in super().encode(text)]

    renderer = DeepSeekV41FlashRenderer(WrongId())
    with pytest.raises(RendererError, match="129264"):
        renderer.build_generation_prompt(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": str(image)}},
                    ],
                }
            ]
        )
    assert renderer.image_inputs == []


def test_text_prompt_leaves_image_inputs_empty(tokenizer: CharacterTokenizer) -> None:
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    messages = [{"role": "user", "content": "q"}]
    before = renderer.build_generation_prompt(messages).to_ints()
    assert renderer.image_inputs == []
    again = renderer.build_generation_prompt(messages).to_ints()
    assert again == before


def test_prefix_with_tools_matches_encoder(encoder, tokenizer: CharacterTokenizer) -> None:
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    tools = [
        {
            "name": "lookup",
            "description": "Look up a value",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        }
    ]
    messages = renderer.create_conversation_prefix_with_tools(tools, system_prompt="sys")
    messages.append({"role": "user", "content": "q"})
    assert _text(renderer, messages, generate=True) == _official(
        encoder, messages, thinking=True, effort="high"
    )


def _cookbook_renderer(tokenizer: CharacterTokenizer, *, effort: str, thinking: bool, strip: bool):
    cookbook = Path(__file__).resolve().parents[3] / "tinker-cookbook"
    module_path = cookbook / "tinker_cookbook" / "renderers" / "deepseek_v4_1.py"
    if not module_path.is_file():
        pytest.skip("tinker-cookbook deepseek_v4_1.py is not in the workspace")
    cookbook_root = str(cookbook)
    if cookbook_root not in sys.path:
        sys.path.insert(0, cookbook_root)
    import tinker_cookbook.renderers.base as base

    if not hasattr(base, "detect_unterminated_tool_block"):
        base.detect_unterminated_tool_block = lambda *_args, **_kwargs: None  # type: ignore[attr-defined]
    spec = importlib.util.spec_from_file_location("cookbook_deepseek_v4_1", module_path)
    if spec is None or spec.loader is None:
        pytest.skip("could not load Cookbook DeepSeek renderer")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not thinking:
        return module.DeepSeekV4_1DisableThinkingRenderer(tokenizer)
    if effort == "low":
        return module.DeepSeekV4_1LowReasoningRenderer(tokenizer, strip_thinking_from_history=strip)
    if effort == "max":
        return module.DeepSeekV4_1MaxReasoningRenderer(tokenizer, strip_thinking_from_history=strip)
    return module.DeepSeekV4_1Renderer(tokenizer, strip_thinking_from_history=strip)


def _cookbook_text(renderer: Any, messages: list[Any]) -> str:
    model_input, _weights = renderer.build_supervised_example(list(messages))
    return renderer.tokenizer.decode(model_input.to_ints())


def _thinking(reasoning: str, answer: str, **extra: Any) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": reasoning},
            {"type": "text", "text": answer},
        ],
    }
    message.update(extra)
    return message


def test_cookbook_matches_shared_text_and_differs_on_1017_extensions(
    tokenizer: CharacterTokenizer,
) -> None:
    """Cookbook text renderer compared on ThinkingPart messages.

    Cookbook does not read ``reasoning_content``. It also treats a tool-result
    user turn as the last user turn, so it drops reasoning that encoding.py keeps.
    """
    simple = [
        {"role": "user", "content": "q1"},
        _thinking("r1", "a1"),
        {"role": "user", "content": "q2"},
        _thinking("r2", "a2"),
    ]
    ours = DeepSeekV41FlashRenderer(tokenizer)
    cookbook = _cookbook_renderer(tokenizer, effort="high", thinking=True, strip=True)
    assert _cookbook_text(cookbook, simple) == _text(ours, simple, generate=False)
    low = DeepSeekV41FlashRenderer(tokenizer, reasoning_effort="low")
    cookbook_low = _cookbook_renderer(tokenizer, effort="low", thinking=True, strip=True)
    assert _cookbook_text(cookbook_low, simple[:2]) == _text(low, simple[:2], generate=False)
    assert "Reasoning Effort: 50 " in _text(low, simple[:2], generate=False)
    chat_messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    chat = DeepSeekV41FlashDisableThinkingRenderer(tokenizer)
    cookbook_chat = _cookbook_renderer(tokenizer, effort="high", thinking=False, strip=True)
    assert _cookbook_text(cookbook_chat, chat_messages) == _text(chat, chat_messages, generate=False)
    field_only = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a2", "reasoning_content": "r2"},
    ]
    assert "r2" in _text(ours, field_only, generate=False)
    assert "r2" not in _cookbook_text(cookbook, field_only)

    tool_call = ToolCall(
        id="c1",
        function=ToolCall.FunctionBody(
            name="lookup", arguments=json.dumps({"query": "value", "limit": 2})
        ),
    )
    tool_messages = [
        Message(role="system", content="sys"),
        Message(
            role="tool_declare",
            content=json.dumps(
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "description": "Look up a value",
                            "parameters": {
                                "type": "object",
                                "properties": {"query": {"type": "string"}},
                            },
                        },
                    }
                ]
            ),
        ),
        Message(role="user", content="q"),
        _thinking("r", "done", tool_calls=[tool_call]),
    ]
    assert _cookbook_text(cookbook, tool_messages) == _text(ours, tool_messages, generate=False)

    integer = DeepSeekV41FlashRenderer(tokenizer, reasoning_effort=42)
    assert "Reasoning Effort: 42 " in _text(integer, simple[:2], generate=False)
    assert "Reasoning Effort: 42 " not in _cookbook_text(cookbook, simple[:2])

    tool_turn = [
        {"role": "user", "content": "q1"},
        _thinking("r1", "a1", tool_calls=[tool_call]),
        {"role": "tool", "content": "value", "tool_call_id": "c1"},
        _thinking("r2", "a2"),
    ]
    ours_tool_turn = _text(ours, tool_turn, generate=False)
    cookbook_tool_turn = _cookbook_text(cookbook, tool_turn)
    assert "r1" in ours_tool_turn
    assert "r1" not in cookbook_tool_turn
    assert "r2" in ours_tool_turn and "r2" in cookbook_tool_turn


def test_openai_conversion_keeps_visible_answer(tokenizer: CharacterTokenizer) -> None:
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    converted = renderer.to_openai_message(
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "REASON"},
                {"type": "text", "text": "ANSWER"},
            ],
        }
    )
    assert converted["content"] == "ANSWER"
    assert converted["reasoning_content"] == "REASON"

    user = renderer.to_openai_message(
        {
            "role": "user",
            "content": [{"type": "text", "text": "第一段"}, {"text": "第二段"}],
        }
    )
    assert user["content"] == "第一段第二段"


def test_wrapped_tool_prefix_matches_bare_spec(tokenizer: CharacterTokenizer) -> None:
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    bare = {
        "name": "lookup",
        "description": "Look up a value",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
    }
    wrapped = {"type": "function", "function": dict(bare)}
    bare_prefix = renderer.create_conversation_prefix_with_tools([bare], system_prompt="sys")
    wrapped_prefix = renderer.create_conversation_prefix_with_tools(
        [wrapped], system_prompt="sys"
    )
    assert bare_prefix[0]["tools"] == wrapped_prefix[0]["tools"]
    bare_prefix.append({"role": "user", "content": "q"})
    wrapped_prefix.append({"role": "user", "content": "q"})
    assert _text(renderer, bare_prefix, generate=True) == _text(
        renderer, wrapped_prefix, generate=True
    )


def test_tool_missing_name_raises(tokenizer: CharacterTokenizer) -> None:
    renderer = DeepSeekV41FlashRenderer(tokenizer)
    missing = renderer.create_conversation_prefix_with_tools(
        [{"description": "no name"}], system_prompt="sys"
    )
    missing.append({"role": "user", "content": "q"})
    with pytest.raises(RendererError, match="missing a string name"):
        renderer.build_generation_prompt(missing)

    namespace = renderer.create_conversation_prefix_with_tools(
        [{"name": "lookup", "namespace": {}}], system_prompt="sys"
    )
    namespace.append({"role": "user", "content": "q"})
    with pytest.raises(RendererError, match="namespace is missing a string name"):
        renderer.build_generation_prompt(namespace)
