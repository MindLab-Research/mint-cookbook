"""Flash inherits GLM-5.2 text; images use official Glm5Next expansion."""

from __future__ import annotations

import base64
import io
import sys
from types import SimpleNamespace
from typing import Any, ClassVar
from urllib.error import URLError

import pytest

pytest.importorskip(
    "mint_render",
    reason="install mindlab-toolkit[test] to run GLM renderer tests",
)
pytest.importorskip("PIL")

from PIL import Image
from tinker.types import ImageChunk
from mint_render.exceptions import RendererError
from mint_render import Message, get_renderer

from mint_render import (
    GLM53_FLASH_MODEL_ID,
    GLM53_FLASH_RENDERER,
    GLM52Renderer,
    GLM53FlashRenderer,
    load_glm53_flash_image_processor,
)
from mint_render.glm52 import _TOOL_CONTEXT_KEY
from mint_render.glm53_flash import (
    _IMAGE_URL_TIMEOUT_SECONDS,
    _MAX_VIDEO_URL_BYTES,
    _VIDEO_URL_TIMEOUT_SECONDS,
    _decode_video_frames,
    _ManualRedirectHandler,
    _official_image,
    _video_source,
)


class FlashTokenizer:
    """Character tokenizer with GLM role tokens and official media wrappers."""

    name_or_path = "zai-org/GLM-5.3-Flash-test-tokenizer"
    _specials: ClassVar[tuple[str, ...]] = (
        "<|endoftext|>",
        "<|observation|>",
        "<|assistant|>",
        "<|system|>",
        "<|user|>",
        "[gMASK]",
        "<sop>",
        "<|begin_of_image|>",
        "<|image|>",
        "<|end_of_image|>",
        "<|begin_of_video|>",
        "<|video|>",
        "<|end_of_video|>",
        "<|begin_of_audio|>",
        "<|end_of_audio|>",
    )
    _token_by_text: ClassVar[dict[str, int]] = {
        text: 0x110000 + index for index, text in enumerate(_specials)
    }
    _text_by_token: ClassVar[dict[int, str]] = {
        token: text for text, token in _token_by_text.items()
    }

    def encode(
        self, text: str, add_special_tokens: bool = False, **_: Any
    ) -> list[int]:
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


class _StubPixels:
    shape = (16,)

    def numel(self) -> int:
        return 16


class StubImageProcessor:
    merge_size = 2
    calls = 0

    def get_number_of_image_patches(
        self, height: int, width: int, images_kwargs: dict[str, Any] | None = None
    ) -> int:
        del height, width, images_kwargs
        return 16

    def __call__(self, images: Any, return_tensors: str = "pt") -> dict[str, Any]:
        del images, return_tensors
        self.calls += 1
        return {
            "pixel_values": _StubPixels(),
            "image_grid_thw": [[1, 4, 4]],
        }


@pytest.fixture
def tokenizer() -> FlashTokenizer:
    return FlashTokenizer()


def _decode(tokenizer: FlashTokenizer, model_input: Any) -> str:
    return tokenizer.decode(model_input.to_ints())


def _rgb(size: tuple[int, int] = (64, 64)) -> Image.Image:
    return Image.new("RGB", size, (10, 20, 30))


def test_text_only_matches_glm52(tokenizer: FlashTokenizer):
    messages = [
        Message(role="user", content="question"),
        Message(
            role="assistant",
            content=[
                {"type": "thinking", "thinking": "reason"},
                {"type": "text", "text": "answer"},
            ],
        ),
    ]
    glm = GLM52Renderer(tokenizer)
    flash = GLM53FlashRenderer(tokenizer)
    glm_ids, glm_w = glm.build_supervised_example(list(messages))
    flash_ids, flash_w = flash.build_supervised_example(list(messages))
    assert flash_ids.to_ints() == glm_ids.to_ints()
    assert flash_w.tolist() == glm_w.tolist()
    assert _decode(tokenizer, flash.build_generation_prompt(messages[:1])) == _decode(
        tokenizer, glm.build_generation_prompt(messages[:1])
    )


def test_flash_registered_name(tokenizer: FlashTokenizer):
    renderer = get_renderer(
        GLM53_FLASH_RENDERER, tokenizer, model_name=tokenizer.name_or_path
    )
    assert isinstance(renderer, GLM53FlashRenderer)


def test_image_requires_official_processor(tokenizer: FlashTokenizer):
    renderer = GLM53FlashRenderer(tokenizer)
    with pytest.raises(RendererError, match="Glm5NextImageProcessor"):
        renderer.build_generation_prompt(
            [
                Message(
                    role="user",
                    content=[
                        {"type": "text", "text": "see "},
                        {"type": "image", "image": _rgb()},
                    ],
                )
            ]
        )


def test_image_expands_official_token_count(tokenizer: FlashTokenizer):
    renderer = GLM53FlashRenderer(tokenizer, image_processor=StubImageProcessor())
    prompt = renderer.build_generation_prompt(
        [
            Message(
                role="user",
                content=[
                    {"type": "text", "text": "see "},
                    {"type": "image", "image": _rgb()},
                ],
            )
        ]
    )
    decoded = _decode(tokenizer, prompt)
    expected = "<|begin_of_image|>" + "<|image|>" * 4 + "<|end_of_image|>"
    assert f"see {expected}" in decoded
    assert "<reminder>" not in decoded
    assert renderer.mm_inputs[0]["message_index"] == 0
    assert renderer.mm_inputs[0]["num_image_tokens"] == 4
    assert renderer.mm_inputs[0]["features"]["pixel_values"].numel() == 16


def test_image_url_uses_same_expansion(tokenizer: FlashTokenizer):
    renderer = GLM53FlashRenderer(tokenizer, image_processor=StubImageProcessor())
    prompt = renderer.build_generation_prompt(
        [
            Message(
                role="user",
                content=[
                    {"type": "image_url", "image_url": {"url": _rgb()}},
                ],
            )
        ]
    )
    decoded = _decode(tokenizer, prompt)
    assert decoded.count("<|image|>") == 4


def test_text_images_and_text_keep_source_order(tokenizer: FlashTokenizer):
    renderer = GLM53FlashRenderer(tokenizer, image_processor=StubImageProcessor())
    prompt = renderer.build_generation_prompt(
        [
            Message(
                role="user",
                content=[
                    {"type": "text", "text": "左"},
                    {"type": "image", "image": _rgb((8, 8))},
                    {"type": "text", "text": "中"},
                    {"type": "image", "image": _rgb((16, 12))},
                    {"type": "text", "text": "右"},
                ],
            )
        ]
    )
    decoded = _decode(tokenizer, prompt)
    first = "<|begin_of_image|>" + "<|image|>" * 4 + "<|end_of_image|>"
    assert decoded.index("左") < decoded.index(first) < decoded.index("中")
    assert decoded.index("中") < decoded.index(first, decoded.index("中")) < decoded.index("右")
    assert [record["size"] for record in renderer.mm_inputs] == [(8, 8), (16, 12)]
    assert [record["message_index"] for record in renderer.mm_inputs] == [0, 0]


def test_audio_stays_template_placeholder(tokenizer: FlashTokenizer):
    part = {"type": "audio", "audio": "https://example.test/d.wav"}
    renderer = GLM53FlashRenderer(tokenizer)
    prompt = renderer.build_generation_prompt(
        [Message(role="user", content=[{"type": "text", "text": "see "}, part])]
    )
    assert "see <|begin_of_audio|><|end_of_audio|>" in _decode(tokenizer, prompt)


def test_video_is_sampled_into_ordered_image_chunks(
    tokenizer: FlashTokenizer, monkeypatch: pytest.MonkeyPatch
):
    class FakeFrame:
        def __init__(self, index: int):
            self.index = index

        def to_image(self) -> Image.Image:
            return Image.new("RGB", (64, 64), (self.index, 20, 30))

    class FakeStream:
        type = "video"
        frames = 5

    class FakeContainer:
        streams: ClassVar[list[FakeStream]] = [FakeStream()]

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def decode(self, _stream: Any):
            return iter(FakeFrame(index) for index in range(5))

    monkeypatch.setitem(
        sys.modules,
        "av",
        SimpleNamespace(open=lambda source: FakeContainer()),
    )
    renderer = GLM53FlashRenderer(
        tokenizer,
        image_processor=StubImageProcessor(),
        video_max_frames=3,
    )
    prompt = renderer.build_generation_prompt(
        [
            Message(
                role="user",
                content=[
                    {"type": "text", "text": "see "},
                    {"type": "video", "video": b"fake-video"},
                    {"type": "text", "text": "after"},
                ],
            )
        ]
    )
    chunks = [chunk for chunk in prompt.chunks if isinstance(chunk, ImageChunk)]
    assert len(chunks) == 3
    assert [chunk.expected_tokens for chunk in chunks] == [4, 4, 4]
    assert all(chunk.format == "jpeg" for chunk in chunks)
    assert all(chunk.data.startswith(b"\xff\xd8") for chunk in chunks)
    expected_frames = []
    for index in (0, 2, 4):
        encoded = io.BytesIO()
        Image.new("RGB", (64, 64), (index, 20, 30)).save(
            encoded, format="JPEG", quality=90
        )
        expected_frames.append(encoded.getvalue())
    assert [chunk.data for chunk in chunks] == expected_frames
    image_positions = [
        index for index, chunk in enumerate(prompt.chunks) if isinstance(chunk, ImageChunk)
    ]
    assert image_positions == list(range(image_positions[0], image_positions[0] + 3))
    assert tokenizer.decode(prompt.chunks[image_positions[0] - 1].tokens) == "see "
    assert tokenizer.decode(prompt.chunks[image_positions[-1] + 1].tokens) == "after"
    assert all(
        not isinstance(chunk, ImageChunk)
        for chunk in prompt.chunks[: image_positions[0] - 1]
    )
    assert "<|begin_of_video|>" not in tokenizer.decode(
        prompt.chunks[image_positions[0] - 1].tokens
    )
    wire = prompt.model_dump(mode="json", exclude_none=True)
    assert [chunk["type"] for chunk in wire["chunks"]][image_positions[0] : image_positions[-1] + 1] == [
        "image",
        "image",
        "image",
    ]
    assert [
        wire["chunks"][position]
        for position in image_positions
    ] == [
        {
            "data": base64.b64encode(data).decode("ascii"),
            "format": "jpeg",
            "expected_tokens": 4,
            "type": "image",
        }
        for data in expected_frames
    ]
    assert wire["chunks"][image_positions[0] - 1] == {
        "tokens": tokenizer.encode("see "),
        "type": "encoded_text",
    }
    assert wire["chunks"][image_positions[-1] + 1] == {
        "tokens": tokenizer.encode("after"),
        "type": "encoded_text",
    }
    assert renderer.mm_inputs == []

    supervised, weights = renderer.build_supervised_example(
        [
            Message(
                role="user",
                content=[{"type": "video", "video": b"fake-video"}],
            ),
            Message(role="assistant", content="done"),
        ]
    )
    assert sum(isinstance(chunk, ImageChunk) for chunk in supervised.chunks) == 3
    assert len(weights) == supervised.length


@pytest.mark.parametrize("metadata_frames", [0, 1])
def test_video_decode_uses_actual_frame_count(
    metadata_frames: int,
    monkeypatch: pytest.MonkeyPatch,
):
    class FakeFrame:
        def __init__(self, index: int):
            self.index = index

        def to_image(self) -> Image.Image:
            return Image.new("RGB", (64, 64), (self.index, 20, 30))

    class FakeStream:
        type = "video"
        frames = metadata_frames

    class FakeContainer:
        streams: ClassVar[list[FakeStream]] = [FakeStream()]

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def decode(self, _stream: Any):
            return iter(FakeFrame(index) for index in range(5))

    monkeypatch.setitem(
        sys.modules,
        "av",
        SimpleNamespace(open=lambda source: FakeContainer()),
    )
    frames = _decode_video_frames(b"fake-video", 3)
    assert [frame.getpixel((0, 0))[0] for frame in frames] == [0, 2, 4]


@pytest.mark.parametrize(
    ("metadata_frames", "decoded_frames"),
    [(6, (5, 2)), (1, (2, 3))],
)
def test_video_decode_rejects_changed_second_pass(
    metadata_frames: int,
    decoded_frames: tuple[int, int],
    monkeypatch: pytest.MonkeyPatch,
):
    class FakeFrame:
        def to_image(self) -> Image.Image:
            return Image.new("RGB", (64, 64))

    class FakeStream:
        type = "video"
        frames = metadata_frames

    class FakeContainer:
        streams: ClassVar[list[FakeStream]] = [FakeStream()]
        opens = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def decode(self, _stream: Any):
            count = decoded_frames[FakeContainer.opens]
            FakeContainer.opens += 1
            return iter(FakeFrame() for _ in range(count))

    monkeypatch.setitem(
        sys.modules,
        "av",
        SimpleNamespace(open=lambda source: FakeContainer()),
    )
    with pytest.raises(RendererError, match="changed while sampling"):
        _decode_video_frames(b"fake-video", 3)


def test_video_url_has_timeout_and_response_size_limit(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[tuple[str, float]] = []

    class FakeResponse:
        status = 200
        headers: ClassVar[dict[str, str]] = {
            "Content-Length": str(_MAX_VIDEO_URL_BYTES + 1)
        }

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self, _size: int) -> bytes:
            raise AssertionError("oversized response must be rejected before reading")

    def fake_urlopen(url: str, *, timeout: float):
        calls.append((url, timeout))
        return FakeResponse()

    monkeypatch.setattr("mint_render.glm53_flash._open_video_url", fake_urlopen)
    with pytest.raises(RendererError, match="exceeds"):
        _video_source(
            {
                "type": "video_url",
                "video_url": {"url": "https://example.test/video.mp4"},
            }
        )
    assert calls[0][0] == "https://example.test/video.mp4"
    assert calls[0][1] == pytest.approx(_VIDEO_URL_TIMEOUT_SECONDS, abs=1e-3)


def test_video_url_has_a_total_download_deadline(monkeypatch: pytest.MonkeyPatch):
    clock = iter([100.0, 100.0, 131.0])

    class FakeResponse:
        status = 200
        headers: ClassVar[dict[str, str]] = {}

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self, _size: int) -> bytes:
            return b"one-byte"

    monkeypatch.setattr("mint_render.glm53_flash.time.monotonic", lambda: next(clock))
    monkeypatch.setattr(
        "mint_render.glm53_flash._open_video_url",
        lambda _url, *, timeout: FakeResponse(),
    )
    with pytest.raises(RendererError, match="download timed out"):
        _video_source(
            {
                "type": "video_url",
                "video_url": {"url": "https://example.test/video.mp4"},
            }
        )


def test_video_url_applies_remaining_deadline_to_socket_read(
    monkeypatch: pytest.MonkeyPatch,
):
    timeouts: list[float] = []

    class FakeSocket:
        def settimeout(self, timeout: float) -> None:
            timeouts.append(timeout)

    class FakeResponse:
        status = 200
        headers: ClassVar[dict[str, str]] = {}
        fp = SimpleNamespace(raw=SimpleNamespace(_sock=FakeSocket()))

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self, _size: int) -> bytes:
            raise TimeoutError("socket read timeout")

    clock = iter([100.0, 129.0, 129.0])
    monkeypatch.setattr("mint_render.glm53_flash.time.monotonic", lambda: next(clock))
    monkeypatch.setattr(
        "mint_render.glm53_flash._open_video_url",
        lambda _url, *, timeout: FakeResponse(),
    )
    with pytest.raises(RendererError, match="download timed out"):
        _video_source(
            {
                "type": "video_url",
                "video_url": {"url": "https://example.test/video.mp4"},
            }
        )
    assert timeouts == [pytest.approx(1.0)]


def test_video_url_redirects_share_the_same_deadline(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[tuple[str, float]] = []

    class RedirectResponse:
        status = 302
        headers: ClassVar[dict[str, str]] = {"Location": "/video.mp4"}

        def close(self) -> None:
            pass

    class FinalResponse:
        status = 200
        headers: ClassVar[dict[str, str]] = {}
        reads = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self, _size: int) -> bytes:
            FinalResponse.reads += 1
            return b"video" if FinalResponse.reads == 1 else b""

    responses = iter([RedirectResponse(), FinalResponse()])
    monkeypatch.setattr(
        "mint_render.glm53_flash._open_video_url",
        lambda url, *, timeout: (calls.append((url, timeout)) or next(responses)),
    )
    monkeypatch.setattr("mint_render.glm53_flash.time.monotonic", lambda: 100.0)
    assert _video_source(
        {
            "type": "video_url",
            "video_url": {"url": "https://example.test/redirect"},
        }
    ) == b"video"
    assert calls == [
        ("https://example.test/redirect", _VIDEO_URL_TIMEOUT_SECONDS),
        ("https://example.test/video.mp4", _VIDEO_URL_TIMEOUT_SECONDS),
    ]


def test_video_url_redirect_handler_matches_urllib_signature():
    response = object()
    assert (
        _ManualRedirectHandler().http_error_302(None, response, 302, "", {})
        is response
    )


def test_video_url_rejects_non_http_redirect(monkeypatch: pytest.MonkeyPatch):
    class RedirectResponse:
        status = 302
        headers: ClassVar[dict[str, str]] = {"Location": "file:///etc/passwd"}

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        "mint_render.glm53_flash._open_video_url",
        lambda _url, *, timeout: RedirectResponse(),
    )
    with pytest.raises(RendererError, match=r"must target http\(s\)"):
        _video_source(
            {
                "type": "video_url",
                "video_url": {"url": "https://example.test/redirect"},
            }
        )


def test_video_url_connection_timeout_is_a_renderer_timeout(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        "mint_render.glm53_flash._open_video_url",
        lambda _url, *, timeout: (_ for _ in ()).throw(
            URLError(TimeoutError("connect timeout"))
        ),
    )
    with pytest.raises(RendererError, match="download timed out"):
        _video_source(
            {
                "type": "video_url",
                "video_url": {"url": "https://example.test/video.mp4"},
            }
        )


def test_assistant_image_keeps_think_scaffold(tokenizer: FlashTokenizer):
    renderer = GLM53FlashRenderer(tokenizer, image_processor=StubImageProcessor())
    model_input, _ = renderer.build_supervised_example(
        [
            Message(role="user", content="q"),
            Message(
                role="assistant",
                content=[
                    {"type": "thinking", "thinking": "look"},
                    {"type": "text", "text": "here "},
                    {"type": "image", "image": _rgb()},
                ],
            ),
        ]
    )
    text = _decode(tokenizer, model_input)
    expanded = "<|begin_of_image|>" + "<|image|>" * 4 + "<|end_of_image|>"
    assert f"<|assistant|><think>look</think>here {expanded}" in text


def test_glm52_still_uses_reminder_for_images(tokenizer: FlashTokenizer):
    renderer = GLM52Renderer(tokenizer)
    prompt = renderer.build_generation_prompt(
        [
            Message(
                role="user",
                content=[
                    {"type": "text", "text": "inspect "},
                    {"type": "image", "image": _rgb()},
                ],
            )
        ]
    )
    assert "inspect <reminder>You are unable to process this image" in _decode(
        tokenizer, prompt
    )


def _load_official_or_skip():
    """Official files come from the Hub id, the same way the GLM tokenizer does."""
    try:
        return load_glm53_flash_image_processor()
    except Exception as exc:
        pytest.skip(f"{GLM53_FLASH_MODEL_ID} image processor is not available: {exc}")


def test_official_processor_matches_replace_image_token(tokenizer: FlashTokenizer):
    image_processor = _load_official_or_skip()
    image = _rgb((448, 448))
    renderer = GLM53FlashRenderer(tokenizer, image_processor=image_processor)
    prompt = renderer.build_generation_prompt(
        [
            Message(
                role="user",
                content=[
                    {"type": "text", "text": "see "},
                    {"type": "image", "image": image},
                ],
            )
        ]
    )
    patches = image_processor.get_number_of_image_patches(448, 448, {})
    expected_n = patches // image_processor.merge_size**2
    decoded = _decode(tokenizer, prompt)
    assert decoded.count("<|image|>") == expected_n
    assert "<|begin_of_image|>" in decoded
    assert "<|end_of_image|>" in decoded
    record = renderer.mm_inputs[0]
    assert record["num_image_tokens"] == expected_n
    features = record["features"]
    assert "pixel_values" in features
    assert "image_grid_thw" in features
    grid = features["image_grid_thw"][0]
    prod = int(grid[0]) * int(grid[1]) * int(grid[2])
    assert prod // image_processor.merge_size**2 == expected_n


def _ids(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(token) for token in value]


def test_one_case_matches_official_hf_processor():
    """One multimodal turn matches HF Glm5NextProcessor token-for-token.

    The supervised example keeps the GLM training boundary ``<|user|>`` that
    the chat template itself does not emit. Everything before that token,
    including expanded ``<|image|>`` ids and ``pixel_values``, matches.
    """
    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    _load_official_or_skip()
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(GLM53_FLASH_MODEL_ID)
        processor = transformers.AutoProcessor.from_pretrained(GLM53_FLASH_MODEL_ID)
    except Exception as exc:
        pytest.skip(f"{GLM53_FLASH_MODEL_ID} is not available: {exc}")
    image = _rgb((320, 240))
    user = {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "这张图里有什么？"},
        ],
    }
    assistant = {
        "role": "assistant",
        "reasoning_content": "先看颜色和形状。",
        "content": "一块蓝色矩形。",
    }
    renderer = GLM53FlashRenderer(tokenizer, image_processor=processor.image_processor)

    ours_gen = renderer.build_generation_prompt([Message(**user)]).to_ints()
    hf_gen = processor.apply_chat_template(
        [dict(user)],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    assert ours_gen == _ids(hf_gen["input_ids"])
    features = renderer.mm_inputs[0]["features"]
    assert torch.equal(features["pixel_values"], hf_gen["pixel_values"])
    assert torch.equal(features["image_grid_thw"], hf_gen["image_grid_thw"])

    ours_full, _weights = renderer.build_supervised_example(
        [Message(**user), Message(**assistant)]
    )
    hf_full = processor.apply_chat_template(
        [dict(user), dict(assistant)],
        add_generation_prompt=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    ours_ids = ours_full.to_ints()
    user_id = tokenizer.convert_tokens_to_ids("<|user|>")
    assert ours_ids[-1] == user_id
    assert ours_ids[:-1] == _ids(hf_full["input_ids"])


def _marked_rgb(size: tuple[int, int], color: tuple[int, int, int]) -> Image.Image:
    image = Image.new("RGB", size, color)
    image.putpixel((0, 0), (255, 0, 0))
    image.putpixel((size[0] - 1, size[1] - 1), (0, 0, 255))
    return image


def _exif_pil(size: tuple[int, int] = (40, 24)) -> Image.Image:
    image = _marked_rgb(size, (12, 24, 36))
    image.getexif()[274] = 6
    return image


def _rgba_pil() -> Image.Image:
    image = Image.new("RGBA", (36, 28), (0, 0, 255, 0))
    image.putpixel((1, 2), (255, 0, 0, 128))
    image.putpixel((10, 8), (0, 255, 0, 255))
    return image


def _cat_features(records: list[dict[str, Any]]) -> tuple[Any, Any]:
    torch = pytest.importorskip("torch")
    pixels = torch.cat([record["features"]["pixel_values"] for record in records], dim=0)
    grids = torch.cat(
        [record["features"]["image_grid_thw"].reshape(-1, 3) for record in records],
        dim=0,
    )
    return pixels, grids


def _assert_generation_matches_official(tokenizer: Any, processor: Any, messages: list[dict[str, Any]]) -> None:
    torch = pytest.importorskip("torch")
    renderer = GLM53FlashRenderer(tokenizer, image_processor=processor.image_processor)
    ours = renderer.build_generation_prompt([Message(**message) for message in messages]).to_ints()
    hf = processor.apply_chat_template(
        [dict(message) for message in messages],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    assert ours == _ids(hf["input_ids"])
    pixels, grids = _cat_features(renderer.mm_inputs)
    assert torch.equal(pixels, hf["pixel_values"])
    assert torch.equal(grids, hf["image_grid_thw"].reshape(-1, 3))


def _assert_supervised_matches_official(tokenizer: Any, processor: Any, messages: list[dict[str, Any]]) -> None:
    torch = pytest.importorskip("torch")
    renderer = GLM53FlashRenderer(tokenizer, image_processor=processor.image_processor)
    ours_full, _weights = renderer.build_supervised_example([Message(**message) for message in messages])
    hf = processor.apply_chat_template(
        [dict(message) for message in messages],
        add_generation_prompt=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    ours_ids = ours_full.to_ints()
    user_id = tokenizer.convert_tokens_to_ids("<|user|>")
    assert ours_ids[-1] == user_id
    assert ours_ids[:-1] == _ids(hf["input_ids"])
    pixels, grids = _cat_features(renderer.mm_inputs)
    assert torch.equal(pixels, hf["pixel_values"])
    assert torch.equal(grids, hf["image_grid_thw"].reshape(-1, 3))


@pytest.fixture(scope="module")
def official_flash() -> tuple[Any, Any]:
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torch")
    _load_official_or_skip()
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(GLM53_FLASH_MODEL_ID)
        processor = transformers.AutoProcessor.from_pretrained(GLM53_FLASH_MODEL_ID)
    except Exception as exc:
        pytest.skip(f"{GLM53_FLASH_MODEL_ID} is not available: {exc}")
    return tokenizer, processor


def test_mixed_pil_messages_match_official(official_flash: tuple[Any, Any]):
    tokenizer, processor = official_flash
    red = _marked_rgb((48, 32), (180, 40, 40))
    blue = _marked_rgb((28, 44), (40, 40, 180))
    cases = {
        "text image text": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "请看这张图，"},
                    {"type": "image", "image": _marked_rgb((32, 24), (20, 80, 20))},
                    {"type": "text", "text": "然后说明主体。"},
                ],
            }
        ],
        "rgba": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "透明背景，"},
                    {"type": "image", "image": _rgba_pil()},
                    {"type": "text", "text": "白底在哪里？"},
                ],
            }
        ],
        "grayscale": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": Image.new("L", (30, 18), 40)},
                    {"type": "text", "text": "这是灰度图。"},
                ],
            }
        ],
        "palette": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "调色板，"},
                    {"type": "image", "image": _rgba_pil().convert("P")},
                ],
            }
        ],
        "exif pil": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "方向标记，"},
                    {"type": "image", "image": _exif_pil()},
                    {"type": "text", "text": "不要提前转正。"},
                ],
            }
        ],
        "two images": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "左边，"},
                    {"type": "image", "image": red},
                    {"type": "text", "text": "右边，"},
                    {"type": "image", "image": blue},
                    {"type": "text", "text": "对比颜色。"},
                ],
            }
        ],
        "assistant image": [
            {
                "role": "user",
                "content": "参考图在回复里。",
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "看这张，"},
                    {"type": "image", "image": _rgba_pil()},
                ],
            },
        ],
    }
    for name, messages in cases.items():
        try:
            _assert_generation_matches_official(tokenizer, processor, messages)
        except Exception as exc:
            raise AssertionError(name) from exc

    turns = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "第一张，"},
                {"type": "image", "image": red},
            ],
        },
        {"role": "assistant", "content": "看到红色。"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "第二张，"},
                {"type": "image", "image": blue},
                {"type": "text", "text": "再比一次。"},
            ],
        },
        {"role": "assistant", "content": "蓝色更暗。"},
    ]
    _assert_generation_matches_official(tokenizer, processor, turns[:3])
    _assert_supervised_matches_official(tokenizer, processor, turns)


def test_path_data_uri_and_http_text_match_official(
    official_flash: tuple[Any, Any],
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
):
    httpx = pytest.importorskip("httpx")
    tokenizer, processor = official_flash
    rgba = _rgba_pil()
    png_path = tmp_path / "dice.png"
    rgba.save(png_path, format="PNG")
    exif_path = tmp_path / "turned.jpg"
    exif_image = _exif_pil()
    exif_image.save(exif_path, format="JPEG", quality=95, exif=exif_image.getexif().tobytes())
    payload = png_path.read_bytes()
    data_uri = "data:image/png;base64," + base64.b64encode(payload).decode("ascii")
    def fake_get(url, timeout=None, follow_redirects=True, **_kwargs):
        del url, timeout, follow_redirects, _kwargs
        return SimpleNamespace(content=payload)

    monkeypatch.setattr(httpx, "get", fake_get)
    # transformers 5.24 loads images through huggingface_hub's httpx export,
    # which is the httpx2 module, not the httpx package the renderer imports.
    from huggingface_hub.utils import httpx as hub_httpx

    if hub_httpx is not httpx:
        monkeypatch.setattr(hub_httpx, "get", fake_get)

    cases = {
        "png path": str(png_path),
        "exif path": str(exif_path),
        "data uri": data_uri,
        "http": "https://example.test/dice.png",
    }
    for name, source in cases.items():
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "来源是文件或地址，"},
                    {"type": "image", "image": source},
                    {"type": "text", "text": "描述它。"},
                ],
            }
        ]
        try:
            _assert_generation_matches_official(tokenizer, processor, messages)
        except Exception as exc:
            raise AssertionError(name) from exc


def test_bad_image_inputs_are_renderer_errors(tokenizer: FlashTokenizer):
    renderer = GLM53FlashRenderer(tokenizer, image_processor=StubImageProcessor())
    with pytest.raises(RendererError, match="data URI"):
        renderer.build_generation_prompt(
            [
                Message(
                    role="user",
                    content=[{"type": "image", "image": "data:image/png,@@@"}],
                )
            ]
        )
    assert renderer.mm_inputs == []
    with pytest.raises(RendererError, match="cannot read image path"):
        renderer.build_generation_prompt(
            [
                Message(
                    role="user",
                    content=[{"type": "image", "image": "/no/such/flash-image.png"}],
                )
            ]
        )
    assert renderer.mm_inputs == []


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_pil_image_is_passed_through_unchanged() -> None:
    clear = Image.new("RGBA", (1, 1), (255, 0, 0, 0))
    image, size = _official_image(clear)
    assert image is clear
    assert image.mode == "RGBA"
    assert size == (1, 1)
    gray = Image.new("L", (2, 3), 40)
    image, size = _official_image(gray)
    assert image.mode == "L"
    assert size == (2, 3)


def test_pil_exif_is_not_applied_before_the_processor() -> None:
    image = Image.new("RGB", (4, 2), (9, 8, 7))
    image.getexif()[274] = 6
    loaded, size = _official_image(image)
    assert loaded is image
    assert size == (4, 2)


def test_data_uri_matches_official_loader() -> None:
    pytest.importorskip("torchvision")
    load_image_as_tensor = pytest.importorskip(
        "transformers.image_utils"
    ).load_image_as_tensor
    encoded = base64.b64encode(
        _png_bytes(Image.new("RGBA", (1, 1), (0, 0, 255, 0)))
    ).decode("ascii")
    uri = f"data:image/png;base64,{encoded}"
    tensor, size = _official_image(uri)
    expected = load_image_as_tensor(uri)
    assert size == (expected.shape[2], expected.shape[1])
    assert tensor.equal(expected)


def test_http_image_uses_official_decode_and_two_minute_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torchvision")
    httpx = pytest.importorskip("httpx")
    load_image_as_tensor = pytest.importorskip(
        "transformers.image_utils"
    ).load_image_as_tensor
    payload = _png_bytes(Image.new("RGBA", (3, 2), (0, 0, 255, 0)))
    seen: dict[str, object] = {}

    def fake_get(url: str, *, timeout: float, follow_redirects: bool):
        del url
        seen["timeout"] = timeout
        seen["follow_redirects"] = follow_redirects
        return SimpleNamespace(content=payload)

    monkeypatch.setattr(httpx, "get", fake_get)
    tensor, size = _official_image("https://example.test/clear.png")
    assert seen == {
        "timeout": _IMAGE_URL_TIMEOUT_SECONDS,
        "follow_redirects": True,
    }
    expected = load_image_as_tensor(
        "data:image/png;base64," + base64.b64encode(payload).decode("ascii")
    )
    assert size == (3, 2)
    assert tensor.equal(expected)


def test_http_image_expands_official_token_count(
    tokenizer: FlashTokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torchvision")
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("transformers.image_utils")
    payload = _png_bytes(Image.new("RGB", (8, 8), (1, 2, 3)))
    monkeypatch.setattr(
        httpx,
        "get",
        lambda _url, *, timeout, follow_redirects: SimpleNamespace(content=payload),
    )
    renderer = GLM53FlashRenderer(tokenizer, image_processor=StubImageProcessor())
    prompt = renderer.build_generation_prompt(
        [
            Message(
                role="user",
                content=[
                    {
                        "type": "image",
                        "image": "https://example.test/photo.png",
                    }
                ],
            )
        ]
    )
    assert _decode(tokenizer, prompt).count("<|image|>") == 4
    assert renderer.mm_inputs[0]["num_image_tokens"] == 4
    assert renderer.mm_inputs[0]["size"] == (8, 8)


def test_unreadable_http_image_clears_mm_inputs(
    tokenizer: FlashTokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("transformers.image_utils")
    monkeypatch.setattr(
        httpx,
        "get",
        lambda _url, *, timeout, follow_redirects: SimpleNamespace(content=b"not-an-image"),
    )
    renderer = GLM53FlashRenderer(tokenizer, image_processor=StubImageProcessor())
    with pytest.raises(RendererError, match="cannot read image URL"):
        renderer.build_generation_prompt(
            [
                Message(
                    role="user",
                    content=[
                        {
                            "type": "image",
                            "image": "https://example.test/broken.png",
                        }
                    ],
                )
            ]
        )
    assert renderer.mm_inputs == []


def test_http_image_timeout_clears_mm_inputs(
    tokenizer: FlashTokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    httpx = pytest.importorskip("httpx")

    def timed_out(_url: str, *, timeout: float, follow_redirects: bool):
        del timeout, follow_redirects
        raise httpx.TimeoutException("slow")

    monkeypatch.setattr(httpx, "get", timed_out)
    renderer = GLM53FlashRenderer(tokenizer, image_processor=StubImageProcessor())
    with pytest.raises(RendererError, match="timed out"):
        renderer.build_generation_prompt(
            [
                Message(
                    role="user",
                    content=[
                        {"type": "image", "image": "https://example.test/slow.png"}
                    ],
                )
            ]
        )
    assert renderer.mm_inputs == []


class _StringPixels(StubImageProcessor):
    def __call__(self, images: Any, return_tensors: str = "pt") -> dict[str, Any]:
        del images, return_tensors
        return {"pixel_values": "stub-pixels", "image_grid_thw": [[1, 4, 4]]}


class _IndivisiblePatches(StubImageProcessor):
    def get_number_of_image_patches(
        self, height: int, width: int, images_kwargs: dict[str, Any] | None = None
    ) -> int:
        del height, width, images_kwargs
        return 17


def test_string_pixel_values_are_rejected(tokenizer: FlashTokenizer):
    renderer = GLM53FlashRenderer(tokenizer, image_processor=_StringPixels())
    with pytest.raises(RendererError, match="pixel_values"):
        renderer.build_generation_prompt(
            [Message(role="user", content=[{"type": "image", "image": _rgb()}])]
        )
    assert renderer.mm_inputs == []


def test_patch_count_must_divide_by_merge(tokenizer: FlashTokenizer):
    renderer = GLM53FlashRenderer(tokenizer, image_processor=_IndivisiblePatches())
    with pytest.raises(RendererError, match="not divisible"):
        renderer.build_generation_prompt(
            [Message(role="user", content=[{"type": "image", "image": _rgb()}])]
        )
    assert renderer.mm_inputs == []


def test_same_image_is_preprocessed_once(tokenizer: FlashTokenizer):
    processor = StubImageProcessor()
    renderer = GLM53FlashRenderer(tokenizer, image_processor=processor)
    image = _rgb()
    renderer.build_supervised_example(
        [
            Message(role="user", content=[{"type": "image", "image": image}]),
            Message(
                role="assistant",
                content=[{"type": "text", "text": "seen "}, {"type": "image", "image": image}],
            ),
        ]
    )
    assert processor.calls == 1
    assert [record["message_index"] for record in renderer.mm_inputs] == [0, 1]
    assert renderer.mm_inputs[0]["features"] is renderer.mm_inputs[1]["features"]


def test_tool_declaration_message_uses_flash_placeholder(tokenizer: FlashTokenizer):
    renderer = GLM53FlashRenderer(tokenizer, image_processor=StubImageProcessor())
    message = Message(
        role="system",
        content=[{"type": "text", "text": "see "}, {"type": "image", "image": _rgb()}],
    )
    message[_TOOL_CONTEXT_KEY] = [{"name": "lookup"}]
    decoded = _decode(tokenizer, renderer.build_generation_prompt([message]))
    assert "<|begin_of_image|>" in decoded
    assert "<reminder>" not in decoded
