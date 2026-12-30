"""Pillow-only input preparation for the frozen quality model."""
from __future__ import annotations

from io import BytesIO
from math import ceil

from PIL import Image, ImageCms, ImageOps


JTP3_PATCH_SIZE = 16
MAX_SCORING_PIXELS = 40_000_000
_CLIP_SIDE = 224  # Pinned ViT-L-14 resize followed by a square center crop.


def check_clip_extent(size: tuple[int, int]) -> int:
    """Check the projected allocation before decoding. Return safe symmetric trim."""
    short, long = sorted(size)
    projected, remainder = divmod(_CLIP_SIDE * long, short)
    if projected * _CLIP_SIDE <= MAX_SCORING_PIXELS:
        return 0
    # A fractional target would round differently after trimming, changing
    # the sample's score. Fail that image alone before it enters a batch.
    if remainder:
        raise ValueError(f"CLIP resize for {size[0]}x{size[1]} exceeds the intermediate pixel limit")
    # Each removed short-side length removes exactly 224 output pixels.
    # Retain 6–8 short sides for the center crop and its bicubic filter halo.
    return (long // (2 * short) - 3) * short


def prepare_clip_image(source: Image.Image) -> Image.Image:
    trim = check_clip_extent(source.size)
    if trim:
        w, h = source.size
        box = (trim, 0, w - trim, h) if w > h else (0, trim, w, h - trim)
        source = source.crop(box)
    return source if source.mode == "RGB" else source.convert("RGB")


def _image_size_for_sequence(height: int, width: int, max_sequence: int = 1_024) -> tuple[int, int]:
    if height <= 0 or width <= 0:
        raise ValueError("image dimensions must be positive")
    max_rows = max(height // JTP3_PATCH_SIZE, 1)
    max_columns = max(width // JTP3_PATCH_SIZE, 1)
    if max_rows * max_columns <= max_sequence:
        return max_rows * JTP3_PATCH_SIZE, max_columns * JTP3_PATCH_SIZE

    def grid(ratio: float) -> tuple[int, int]:
        return (
            min(int(ceil((height * ratio) / JTP3_PATCH_SIZE)), max_rows),
            min(int(ceil((width * ratio) / JTP3_PATCH_SIZE)), max_columns),
        )

    lower = 1e-5
    upper = 1.0
    rows, columns = grid(lower)
    if rows * columns > max_sequence:
        raise ValueError("image aspect ratio cannot fit the JTP-3 sequence limit")
    while upper - lower >= 1e-5:
        midpoint = (lower + upper) / 2.0
        candidate_rows, candidate_columns = grid(midpoint)
        if candidate_rows * candidate_columns > max_sequence:
            upper = midpoint
        else:
            lower = midpoint
            rows, columns = candidate_rows, candidate_columns
            if rows * columns == max_sequence:
                break
    return rows * JTP3_PATCH_SIZE, columns * JTP3_PATCH_SIZE


def prepare_jtp3_image(source: Image.Image) -> Image.Image:
    """Return RGB patch input. The caller must not mutate or close a borrowed image."""
    source.load()
    orientation = source.getexif().get(274)
    image = ImageOps.exif_transpose(source) if orientation in range(2, 9) else source
    profile = image.info.get("icc_profile")
    if profile:
        if image.mode == "P":
            image = image.convert("RGBA" if image.has_transparency_data else "RGB")
        try:
            image = ImageCms.profileToProfile(
                image,
                ImageCms.ImageCmsProfile(BytesIO(profile)),
                ImageCms.createProfile("sRGB"),
                outputMode="RGBA" if image.has_transparency_data else "RGB",
                renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
            )
        except (ImageCms.PyCMSError, OSError, TypeError, ValueError):
            pass
    if image.has_transparency_data:
        rgba = image if image.mode == "RGBA" else image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "black")
        image.paste(rgba, mask=rgba)
        del rgba
    elif image.mode != "RGB":
        image = image.convert("RGB")
    target_height, target_width = _image_size_for_sequence(image.height, image.width)
    if image.size != (target_width, target_height):
        image = image.resize((target_width, target_height), Image.Resampling.LANCZOS, reducing_gap=3.0)
    return image
