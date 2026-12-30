from __future__ import annotations

import base64
import io
from contextlib import contextmanager
from threading import Condition
from pathlib import Path

from PIL import Image, ImageOps


MAX_IMAGE_PIXELS = 8_000_000
MAX_IMAGE_SIDE = 4_096
MAX_ENCODED_IMAGE_BYTES = 12_582_912
# Use source dimensions before EXIF transforms or resizing, never the compressed file size.
ENCODING_PIXEL_BUDGET = 4_000_000
_capacity = Condition()
_decoding_pixels = 0


@contextmanager
def _reserve_pixels(pixels: int):
    global _decoding_pixels
    weight = min(pixels, ENCODING_PIXEL_BUDGET)
    with _capacity:
        _capacity.wait_for(lambda: _decoding_pixels + weight <= ENCODING_PIXEL_BUDGET)
        _decoding_pixels += weight
    try:
        yield
    finally:
        with _capacity:
            _decoding_pixels -= weight
            _capacity.notify_all()


class NlImageError(ValueError):
    pass


def _target_size(width: int, height: int) -> tuple[int, int]:
    if width * height <= MAX_IMAGE_PIXELS and max(width, height) <= MAX_IMAGE_SIDE:
        return width, height
    scale = min((MAX_IMAGE_PIXELS / (width * height)) ** 0.5, MAX_IMAGE_SIDE / max(width, height))
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    # Rounding both axes to the nearest pixel can exceed the declared pixel budget.
    if width * height > MAX_IMAGE_PIXELS:
        if width >= height:
            width = MAX_IMAGE_PIXELS // height
        else:
            height = MAX_IMAGE_PIXELS // width
    return width, height


def _on_white(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image
    if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
        rgba = image if image.mode == "RGBA" else image.convert("RGBA")
        background = Image.new("RGB", image.size, "white")
        background.paste(rgba, mask=rgba)
        return background
    return image.convert("RGB")


def encode_image_data_url(path: str | Path) -> str:
    try:
        with Image.open(path) as source, _reserve_pixels(source.width * source.height):
            ImageOps.exif_transpose(source, in_place=True)
            size = _target_size(*source.size)
            image = source
            if size != source.size:
                image = source.resize(size, Image.Resampling.LANCZOS)
                source.close()
            rgb = _on_white(image)
            if rgb is not image:
                image.close()
            output = io.BytesIO()
            rgb.save(output, format="JPEG", quality=95, optimize=True)
            rgb.close()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise NlImageError("image cannot be decoded and encoded") from exc
    data = output.getvalue()
    if len(data) > MAX_ENCODED_IMAGE_BYTES:
        raise NlImageError("encoded image exceeds 12 MiB")
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
