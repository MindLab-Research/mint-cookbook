"""预览接口接受训练数据中的内联图像，图像编码与 token 数由 Cookbook 决定。"""

from __future__ import annotations

import base64
import binascii
import io
from typing import Any

from PIL import Image


def normalize_image(part: dict[str, Any]) -> dict[str, Any]:
    value = part.get("image")
    if not isinstance(value, str) or not value.startswith("data:"):
        raise ValueError("image must be an inline base64 data URI")
    header, separator, payload = value.partition(",")
    if not separator or header not in ("data:image/png;base64", "data:image/jpeg;base64"):
        raise ValueError("image must be a PNG or JPEG base64 data URI")
    payload = payload.replace("\r", "").replace("\n", "")
    try:
        raw = base64.b64decode(payload, validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            image.verify()
            expected = "PNG" if header == "data:image/png;base64" else "JPEG"
            if image.format != expected:
                raise ValueError("image data and MIME type do not match")
    except (binascii.Error, OSError) as exc:
        raise ValueError("image data URI is invalid") from exc
    return {**part, "image": header + "," + payload}
