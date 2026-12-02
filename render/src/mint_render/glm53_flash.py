"""GLM-5.3-Flash renderer: text, official images, and sampled video frames.

Template placeholders come from ``zai-org/GLM-5.3-Flash`` ``emit_image``.
Image token counts come from Transformers ``Glm5NextImageProcessor``
(``get_number_of_image_patches`` / ``merge_size``), matching
``Glm5NextProcessor.replace_image_token``. This module does not call
Cookbook ``image_to_chunk``. Video frames are encoded as Tinker
``ImageChunk`` values after decoding and uniform sampling.
"""

from __future__ import annotations

import base64
import io
import os
import socket
import time
from collections.abc import Mapping
from contextvars import ContextVar
from typing import Any
from urllib.error import URLError
from urllib.parse import urljoin, urlparse
from urllib.request import HTTPRedirectHandler, build_opener

import tinker
from mint_render.exceptions import RendererError
from mint_render.registry import (
    Message,
    RenderContext,
    TrainOnWhat,
    register_renderer,
)
from mint_render.tokenizer import Tokenizer

from mint_render.glm52 import (
    _MEDIA_TYPES,
    GLM53Renderer,
    _encode_body_ids,
    _encode_ids,
    _iter_visible_pieces,
)

GLM53_FLASH_RENDERER = "MindLab/glm53_flash"
# Same kind of dependency as the GLM tokenizer: a Hugging Face repo id, not a
# path checked into this package. ``from_pretrained`` reads the Hub cache.
GLM53_FLASH_MODEL_ID = "zai-org/GLM-5.3-Flash"

_BEGIN_IMAGE = "<|begin_of_image|>"
_IMAGE = "<|image|>"
_END_IMAGE = "<|end_of_image|>"
_VIDEO_PLACEHOLDER = "<|begin_of_video|><|video|><|end_of_video|>"
_AUDIO_PLACEHOLDER = "<|begin_of_audio|><|end_of_audio|>"
_VIDEO_IMAGE_CHUNKS = "\x00mint-video-image-chunks\x00"
_VIDEO_URL_TIMEOUT_SECONDS = 30.0
_MAX_VIDEO_URL_BYTES = 100 * 1024 * 1024
_MAX_VIDEO_URL_REDIRECTS = 5
_IMAGE_URL_TIMEOUT_SECONDS = 120.0
# Set by render_message so each image record names the message that held it.
_MESSAGE_INDEX: ContextVar[int | None] = ContextVar(
    "glm53_flash_message_index", default=None
)


class _ManualRedirectHandler(HTTPRedirectHandler):
    """Return redirect responses so the caller can enforce one deadline."""

    def _return_response(self, _request, response, _code, _message, _headers):
        return response

    http_error_301 = _return_response
    http_error_302 = _return_response
    http_error_303 = _return_response
    http_error_307 = _return_response
    http_error_308 = _return_response


_VIDEO_URL_OPENER = build_opener(_ManualRedirectHandler)


def _open_video_url(url: str, timeout: float) -> Any:
    return _VIDEO_URL_OPENER.open(url, timeout=timeout)


def load_glm53_flash_image_processor(model_name: str | None = None) -> Any:
    """Load ``Glm5NextImageProcessor`` the same way the GLM tokenizer is loaded.

    ``model_name`` is a Hugging Face repo id or a local snapshot directory.
    The default is :data:`GLM53_FLASH_MODEL_ID`. Set ``GLM53_FLASH_PROCESSOR``
    to override that default without passing an argument.
    """
    from transformers.models.glm5_next.image_processing_glm5_next import (
        Glm5NextImageProcessor,
    )

    source = model_name or os.environ.get("GLM53_FLASH_PROCESSOR") or GLM53_FLASH_MODEL_ID
    return Glm5NextImageProcessor.from_pretrained(source)


def _resolve_image_processor(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, str):
        return load_glm53_flash_image_processor(raw)
    image_processor = getattr(raw, "image_processor", raw)
    if not hasattr(image_processor, "get_number_of_image_patches"):
        raise RendererError(
            "GLM-5.3-Flash requires official Glm5NextImageProcessor "
            "(get_number_of_image_patches); do not pass a Qwen/Cookbook processor"
        )
    return image_processor


def _image_source(part: Mapping[str, Any]) -> Any:
    part_type = part.get("type")
    if part_type == "image":
        if "image" in part:
            return part["image"]
        raw = part.get("image_url", part.get("url"))
        if isinstance(raw, Mapping):
            raw = raw.get("url")
        if raw is not None:
            return raw
    if part_type == "image_url":
        raw = part.get("image_url", part.get("url"))
        if isinstance(raw, Mapping):
            raw = raw.get("url")
        if raw is not None:
            return raw
    raise RendererError(
        "GLM-5.3-Flash image part is missing image data "
        "(need PIL/path/data URI/http(s) URL on 'image' or image_url.url)"
    )


def _tensor_size(tensor: Any) -> tuple[int, int]:
    shape = tuple(tensor.shape)
    if len(shape) != 3:
        raise RendererError(
            "official Flash image tensor must have shape [channels, height, width]"
        )
    return int(shape[2]), int(shape[1])


def _load_image_as_tensor(source: str) -> Any:
    """Decode with the same function ``TorchvisionBackend.fetch_images`` uses."""
    try:
        from transformers.image_utils import load_image_as_tensor
    except ImportError as exc:
        raise RendererError(
            "GLM-5.3-Flash image paths and URLs require transformers "
            "load_image_as_tensor"
        ) from exc
    return load_image_as_tensor(source)


def _download_image_url(url: str) -> bytes:
    """GET an image the way ``load_image_as_tensor`` does, with a 2 minute cap.

    Official ``httpx.get`` follows redirects and does not impose a byte cap.
    A failed download raises ``RendererError``. The caller does not retry and
    does not switch to another URL.
    """
    try:
        import httpx
    except ImportError as exc:
        raise RendererError(
            "GLM-5.3-Flash HTTP images require httpx"
        ) from exc
    try:
        response = httpx.get(
            url,
            timeout=_IMAGE_URL_TIMEOUT_SECONDS,
            follow_redirects=True,
        )
    except httpx.TimeoutException as exc:
        raise RendererError(
            "GLM-5.3-Flash image URL download timed out"
        ) from exc
    except httpx.HTTPError as exc:
        raise RendererError(
            f"GLM-5.3-Flash cannot read image URL {url!r}"
        ) from exc
    return response.content


def _official_image(source: Any) -> tuple[Any, tuple[int, int]]:
    """Return the object and size the official processor would see.

    PIL images are unchanged: ``Glm5NextImageProcessor`` runs
    ``convert_to_rgb`` and does not apply EXIF. Paths, data URIs, and HTTP
    URLs are decoded by ``load_image_as_tensor`` (RGB mode, EXIF applied).
    HTTP uses a 120 second timeout around that same ``httpx`` download.
    """
    from PIL import Image

    if isinstance(source, Image.Image):
        return source, source.size
    if isinstance(source, os.PathLike):
        source = os.fspath(source)
    if not isinstance(source, str):
        raise RendererError(
            "GLM-5.3-Flash image data must be a PIL image, path, data URI, "
            "or http(s) URL"
        )
    if source.startswith(("http://", "https://")):
        payload = _download_image_url(source)
        encoded = base64.b64encode(payload).decode("ascii")
        try:
            tensor = _load_image_as_tensor(f"data:image/png;base64,{encoded}")
        except RendererError:
            raise
        except Exception as exc:
            raise RendererError(
                f"GLM-5.3-Flash cannot read image URL {source!r}"
            ) from exc
        return tensor, _tensor_size(tensor)
    try:
        tensor = _load_image_as_tensor(source)
    except RendererError:
        raise
    except Exception as exc:
        if source.startswith("data:"):
            raise RendererError(
                "GLM-5.3-Flash data URI is not a readable image"
            ) from exc
        raise RendererError(
            f"GLM-5.3-Flash cannot read image path {source!r}"
        ) from exc
    return tensor, _tensor_size(tensor)


def _expanded_image_placeholder(
    image_processor: Any, size: tuple[int, int]
) -> tuple[str, int, int]:
    """Return placeholder text, token count, and patch count.

    Official ``get_number_of_image_patches(height, width, images_kwargs)``
    takes height then width. ``None`` keeps the processor's own resize
    defaults; an empty dict would be the same fallback inside that method.
    ``size`` is ``(width, height)`` after the official loader for this input.
    """
    width, height = size
    patches = int(image_processor.get_number_of_image_patches(height, width, None))
    merge = int(image_processor.merge_size) ** 2
    if merge <= 0:
        raise RendererError("Glm5NextImageProcessor.merge_size must be positive")
    if patches % merge != 0:
        raise RendererError(
            f"official Flash patch count {patches} is not divisible by "
            f"merge_size**2={merge}"
        )
    num_tokens = patches // merge
    if num_tokens < 1:
        raise RendererError(
            f"official Flash processor produced no image tokens "
            f"(patches={patches}, merge={merge})"
        )
    return f"{_BEGIN_IMAGE}{_IMAGE * num_tokens}{_END_IMAGE}", num_tokens, patches


def _pixel_count(value: Any) -> int:
    if isinstance(value, (str, bytes)) or value is None:
        raise RendererError(
            "official Flash preprocess pixel_values must be a non-empty tensor"
        )
    if hasattr(value, "numel"):
        count = int(value.numel())
    elif hasattr(value, "shape"):
        count = 1
        shape = tuple(value.shape)
        if not shape:
            raise RendererError(
                "official Flash preprocess pixel_values must have a shape"
            )
        for dim in shape:
            count *= int(dim)
    else:
        raise RendererError(
            "official Flash preprocess pixel_values must be a non-empty tensor"
        )
    if count <= 0:
        raise RendererError(
            "official Flash preprocess pixel_values must be non-empty"
        )
    return count


def _image_grid_rows(grid: Any) -> list[tuple[int, int, int]]:
    if hasattr(grid, "tolist"):
        grid = grid.tolist()
    if isinstance(grid, (str, bytes)) or not isinstance(grid, (list, tuple)) or not grid:
        raise RendererError(
            "official Flash image_grid_thw must be rows of [temporal, height, width]"
        )
    first = grid[0]
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        grid = [grid]
    rows: list[tuple[int, int, int]] = []
    for row in grid:
        if hasattr(row, "tolist"):
            row = row.tolist()
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise RendererError(
                "official Flash image_grid_thw rows must be [temporal, height, width]"
            )
        temporal, height, width = (int(row[0]), int(row[1]), int(row[2]))
        if temporal < 1 or height < 1 or width < 1:
            raise RendererError(
                "official Flash image_grid_thw entries must be positive"
            )
        rows.append((temporal, height, width))
    return rows


def _preprocess_image(image_processor: Any, image: Any, patches: int) -> Any:
    """Run official Glm5Next preprocess and check it matches ``patches``."""
    try:
        features = image_processor(images=image, return_tensors="pt")
    except Exception as exc:
        raise RendererError(
            "official Glm5NextImageProcessor failed to produce pixel_values"
        ) from exc
    if not isinstance(features, Mapping) or "pixel_values" not in features:
        raise RendererError("official Flash preprocess must return pixel_values")
    if "image_grid_thw" not in features:
        raise RendererError("official Flash preprocess must return image_grid_thw")
    _pixel_count(features["pixel_values"])
    rows = _image_grid_rows(features["image_grid_thw"])
    if len(rows) != 1:
        raise RendererError(
            "official Flash preprocess of one image must return one image_grid_thw row"
        )
    temporal, height, width = rows[0]
    if temporal * height * width != patches:
        raise RendererError(
            "official Flash image_grid_thw does not match "
            f"get_number_of_image_patches ({patches})"
        )
    return features


def _download_http_bytes(
    url: str,
    *,
    kind: str,
    timeout_seconds: float,
    max_bytes: int,
    max_redirects: int,
) -> bytes:
    """Download an http(s) body with one deadline, a size cap, and redirect checks."""
    try:
        deadline = time.monotonic() + timeout_seconds
        current_url = url
        for _ in range(max_redirects + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RendererError(
                    f"GLM-5.3-Flash {kind} URL download timed out"
                )
            response = _open_video_url(current_url, timeout=remaining)
            status = getattr(response, "status", None)
            if status is None:
                status = response.getcode()
            if 300 <= status < 400:
                location = response.headers.get("Location")
                response.close()
                if not location:
                    raise RendererError(
                        f"GLM-5.3-Flash {kind} URL redirect has no location"
                    )
                current_url = urljoin(current_url, location)
                parsed_url = urlparse(current_url)
                if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
                    raise RendererError(
                        f"GLM-5.3-Flash {kind} URL redirect must target http(s)"
                    )
                continue
            with response:
                content_length = response.headers.get("Content-Length")
                if content_length is not None:
                    try:
                        declared_length = int(content_length)
                    except ValueError:
                        declared_length = None
                    if declared_length is not None and declared_length > max_bytes:
                        raise RendererError(
                            f"GLM-5.3-Flash {kind} URL response exceeds the "
                            f"{max_bytes} byte limit"
                        )
                chunks: list[bytes] = []
                size = 0
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise RendererError(
                            f"GLM-5.3-Flash {kind} URL download timed out"
                        )
                    raw_socket = getattr(
                        getattr(getattr(response, "fp", None), "raw", None),
                        "_sock",
                        None,
                    )
                    if raw_socket is not None and hasattr(raw_socket, "settimeout"):
                        raw_socket.settimeout(remaining)
                    chunk = response.read(min(1024 * 1024, max_bytes - size + 1))
                    if time.monotonic() >= deadline:
                        raise RendererError(
                            f"GLM-5.3-Flash {kind} URL download timed out"
                        )
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > max_bytes:
                        raise RendererError(
                            f"GLM-5.3-Flash {kind} URL response exceeds the "
                            f"{max_bytes} byte limit"
                        )
                    chunks.append(chunk)
                return b"".join(chunks)
        raise RendererError(f"GLM-5.3-Flash {kind} URL exceeded the redirect limit")
    except TimeoutError as exc:
        raise RendererError(
            f"GLM-5.3-Flash {kind} URL download timed out"
        ) from exc
    except URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise RendererError(
                f"GLM-5.3-Flash {kind} URL download timed out"
            ) from exc
        raise RendererError(
            f"GLM-5.3-Flash cannot read {kind} URL {url!r}"
        ) from exc
    except Exception as exc:
        if isinstance(exc, RendererError):
            raise
        raise RendererError(
            f"GLM-5.3-Flash cannot read {kind} URL {url!r}"
        ) from exc


def _video_source(part: Mapping[str, Any]) -> str | bytes:
    """Resolve a video content part to a path or in-memory bytes."""
    raw = part.get("video")
    if raw is None:
        raw = part.get("video_url", part.get("url"))
    if isinstance(raw, Mapping):
        raw = raw.get("url")
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return bytes(raw)
    if isinstance(raw, os.PathLike):
        return os.fspath(raw)
    if not isinstance(raw, str) or not raw:
        raise RendererError(
            "GLM-5.3-Flash video parts require video bytes, a local path, "
            "a data URI, or video_url.url"
        )
    if raw.startswith("data:"):
        prefix, separator, encoded = raw.partition(",")
        if not separator or ";base64" not in prefix:
            raise RendererError("GLM-5.3-Flash video data URI is invalid")
        try:
            return base64.b64decode(encoded, validate=True)
        except Exception as exc:
            raise RendererError("GLM-5.3-Flash video data URI is invalid") from exc
    if raw.startswith(("http://", "https://")):
        return _download_http_bytes(
            raw,
            kind="video",
            timeout_seconds=_VIDEO_URL_TIMEOUT_SECONDS,
            max_bytes=_MAX_VIDEO_URL_BYTES,
            max_redirects=_MAX_VIDEO_URL_REDIRECTS,
        )
    return raw


def _sample_indices(total: int, wanted: int) -> list[int]:
    """Return evenly spaced frame positions, including both clip ends."""
    if total <= 0 or wanted <= 0:
        return []
    count = min(total, wanted)
    if count == 1:
        return [total // 2]
    step = (total - 1) / (count - 1)
    return [round(index * step) for index in range(count)]


def _decode_video_frames(source: str | bytes, max_frames: int) -> list[Any]:
    """Decode evenly spaced RGB PIL frames without model preprocessing."""
    try:
        import av
    except ImportError as exc:
        raise RendererError(
            "video inputs require PyAV; install "
            "mindlab-toolkit[video]"
        ) from exc

    def open_container() -> Any:
        return av.open(io.BytesIO(source) if isinstance(source, bytes) else source)

    def video_stream(container: Any) -> Any:
        stream = next(
            (candidate for candidate in container.streams if candidate.type == "video"),
            None,
        )
        if stream is None:
            raise RendererError("GLM-5.3-Flash video contains no video stream")
        return stream

    def decode_pass(expected_total: int | None) -> tuple[int, dict[int, Any]]:
        indices = (
            _sample_indices(expected_total, max_frames)
            if expected_total is not None
            else []
        )
        wanted = set(indices)
        selected: dict[int, Any] = {}
        actual_total = 0
        with open_container() as container:
            stream = video_stream(container)
            for position, frame in enumerate(container.decode(stream)):
                actual_total = position + 1
                if position in wanted:
                    selected[position] = frame.to_image().convert("RGB")
        return actual_total, selected

    try:
        # Positive frame metadata is a useful fast path, but it is only
        # accepted after the decoder reaches EOF and confirms the count.
        with open_container() as container:
            metadata_total = int(
                getattr(video_stream(container), "frames", 0) or 0
            )
        actual_total, selected = decode_pass(metadata_total or None)
        if actual_total <= 0:
            raise RendererError("GLM-5.3-Flash video contains no decodable frames")
        if actual_total != metadata_total:
            expected_total = actual_total
            actual_total, selected = decode_pass(expected_total)
            if actual_total != expected_total:
                raise RendererError(
                    "GLM-5.3-Flash video changed while sampling frames"
                )
        indices = _sample_indices(actual_total, max_frames)
        if len(selected) != len(indices):
            raise RendererError(
                "GLM-5.3-Flash video changed while sampling frames"
            )
        return [selected[position] for position in indices]
    except RendererError:
        raise
    except Exception as exc:
        raise RendererError("GLM-5.3-Flash video decoding failed") from exc


class GLM53FlashRenderer(GLM53Renderer):
    """GLM-5.3 text renderer with official image and video support."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        *,
        image_processor: Any = None,
        reasoning_effort: str = "max",
        enable_thinking: bool = True,
        supervise_reasoning: bool = True,
        video_max_frames: int = 8,
        video_jpeg_quality: int = 90,
    ):
        super().__init__(
            tokenizer,
            reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
            enable_thinking=enable_thinking,
            supervise_reasoning=supervise_reasoning,
        )
        self.image_processor = _resolve_image_processor(image_processor)
        if video_max_frames < 1:
            raise ValueError("video_max_frames must be positive")
        if not 1 <= video_jpeg_quality <= 100:
            raise ValueError("video_jpeg_quality must be between 1 and 100")
        self.video_max_frames = video_max_frames
        self.video_jpeg_quality = video_jpeg_quality
        self.mm_inputs: list[dict[str, Any]] = []
        self._image_cache: dict[int, Any] = {}

    def _reset_multimodal(self) -> None:
        self.mm_inputs = []
        self._image_cache = {}

    def render_message(self, message: Message, ctx: RenderContext):
        token = _MESSAGE_INDEX.set(ctx.idx)
        try:
            return super().render_message(message, ctx)
        finally:
            _MESSAGE_INDEX.reset(token)

    def build_generation_prompt(
        self,
        messages: list[Message],
        role: str = "assistant",
        prefill: str | None = None,
    ):
        """
        Clears image features for this render first. SFT uses the
        prefix only to zero its loss weights while building the datum.
        """
        self._reset_multimodal()
        try:
            return super().build_generation_prompt(messages, role=role, prefill=prefill)
        except Exception:
            self._reset_multimodal()
            raise

    def build_supervised_example(
        self,
        messages: list[Message],
        train_on_what: TrainOnWhat = TrainOnWhat.LAST_ASSISTANT_MESSAGE,
    ):
        self._reset_multimodal()
        try:
            return super().build_supervised_example(messages, train_on_what)
        except Exception:
            self._reset_multimodal()
            raise

    def _media_placeholder(self, kind: str, part: Mapping[str, Any]) -> str:
        if kind == "video":
            return _VIDEO_PLACEHOLDER
        if kind == "audio":
            return _AUDIO_PLACEHOLDER
        if kind != "image":
            raise RendererError(f"unsupported GLM-5.3-Flash media type: {kind!r}")
        if self.image_processor is None:
            raise RendererError(
                "GLM-5.3-Flash image parts require official Glm5NextImageProcessor"
            )
        source = _image_source(part)
        cache_key = source if isinstance(source, str) else id(source)
        cached = self._image_cache.get(cache_key)
        if cached is None:
            image, size = _official_image(source)
            text, num_tokens, patches = _expanded_image_placeholder(
                self.image_processor, size
            )
            features = _preprocess_image(self.image_processor, image, patches)
            cached = (size, text, num_tokens, features)
            self._image_cache[cache_key] = cached
        size, text, num_tokens, features = cached
        # One record per occurrence, in token order. The same PIL object is
        # preprocessed once; later occurrences reuse that feature batch.
        self.mm_inputs.append(
            {
                "message_index": _MESSAGE_INDEX.get(),
                "size": size,
                "num_image_tokens": num_tokens,
                "features": features,
            }
        )
        return text

    def _video_image_chunks(self, part: Mapping[str, Any]) -> list[tinker.types.ImageChunk]:
        if self.image_processor is None:
            raise RendererError(
                "GLM-5.3-Flash video parts require official "
                "Glm5NextImageProcessor to compute image token counts"
            )
        frames = _decode_video_frames(_video_source(part), self.video_max_frames)
        chunks: list[tinker.types.ImageChunk] = []
        for frame in frames:
            _, num_tokens, _ = _expanded_image_placeholder(
                self.image_processor, frame.size
            )
            encoded = io.BytesIO()
            frame.save(encoded, format="JPEG", quality=self.video_jpeg_quality)
            chunks.append(
                tinker.types.ImageChunk(
                    data=encoded.getvalue(),
                    format="jpeg",
                    expected_tokens=num_tokens,
                )
            )
        return chunks

    def _encode_visible_chunks(
        self,
        content: Any,
        *,
        allow_thinking: bool = False,
        strip: bool = False,
    ) -> list[tinker.types.ModelInputChunk]:
        """Render video parts as ordered image chunks.

        Images retain the existing Flash renderer behavior. A video is the
        public image-only fallback: decode and sample it, then emit one raw
        ``ImageChunk`` per frame. The model-specific resize, normalization,
        and patch processing stay on the server.
        """
        pieces = _iter_visible_pieces(content, allow_thinking=allow_thinking)
        if not any(
            isinstance(piece, Mapping)
            and piece.get("type") in {"video", "video_url"}
            for piece in pieces
        ):
            return super()._encode_visible_chunks(
                content, allow_thinking=allow_thinking, strip=strip
            )

        entries: list[tuple[str, str, Mapping[str, Any] | None]] = []
        for piece in pieces:
            if isinstance(piece, str):
                entries.append((piece, "text", None))
                continue
            kind = str(piece.get("type"))
            if kind in {"video", "video_url"}:
                entries.append((_VIDEO_IMAGE_CHUNKS, "video", piece))
            else:
                entries.append(
                    (
                        self._media_placeholder(_MEDIA_TYPES[kind], piece),
                        "atomic",
                        None,
                    )
                )

        if strip:
            joined = "".join(text for text, _kind, _part in entries)
            stripped = joined.strip()
            start = len(joined) - len(joined.lstrip())
            end = start + len(stripped)
            clipped: list[tuple[str, str, Mapping[str, Any] | None]] = []
            position = 0
            for text, kind, part in entries:
                segment_end = position + len(text)
                left = max(position, start)
                right = min(segment_end, end)
                if right > left:
                    clipped.append((text[left - position : right - position], kind, part))
                position = segment_end
            entries = clipped

        output: list[tinker.types.ModelInputChunk] = []
        body: list[str] = []

        def flush_text() -> None:
            if body:
                token_ids = _encode_body_ids(self.tokenizer, "".join(body))
                if token_ids:
                    output.append(tinker.types.EncodedTextChunk(tokens=token_ids))
                body.clear()

        for text, kind, part in entries:
            if kind == "video":
                flush_text()
                assert part is not None
                output.extend(self._video_image_chunks(part))
            elif kind == "atomic":
                flush_text()
                token_ids = _encode_ids(self.tokenizer, text)
                if token_ids:
                    output.append(tinker.types.EncodedTextChunk(tokens=token_ids))
            else:
                body.append(text)
        flush_text()
        return output


def register_glm53_flash_renderer() -> None:
    register_renderer(
        GLM53_FLASH_RENDERER,
        lambda tokenizer, image_processor=None: GLM53FlashRenderer(
            tokenizer, image_processor=image_processor
        ),
    )


register_glm53_flash_renderer()


__all__ = [
    "GLM53_FLASH_MODEL_ID",
    "GLM53_FLASH_RENDERER",
    "GLM53FlashRenderer",
    "load_glm53_flash_image_processor",
    "register_glm53_flash_renderer",
]
