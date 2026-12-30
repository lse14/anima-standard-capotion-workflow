from __future__ import annotations

import os
import stat
import warnings
from pathlib import Path
from typing import BinaryIO, Sequence


class CaptionImageDecodeError(RuntimeError):
    pass


class CaptionSourceFingerprintError(RuntimeError):
    pass


def _is_reparse(path: Path) -> bool:
    try:
        information = os.lstat(path)
    except OSError as exc:
        raise CaptionSourceFingerprintError(f"unable to inspect source path: {path}") from exc
    attributes = getattr(information, "st_file_attributes", 0)
    return stat.S_ISLNK(information.st_mode) or bool(
        attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def validate_dataset_root(path: str | Path) -> Path:
    root = Path(os.path.abspath(os.fspath(path)))
    if not root.is_absolute() or not root.is_dir():
        raise CaptionSourceFingerprintError("caption dataset root is missing or is not a directory")
    current = Path(root.anchor)
    for part in root.parts[1:] if root.anchor else root.parts:
        current = current / part
        if _is_reparse(current):
            raise CaptionSourceFingerprintError(f"caption dataset root contains a reparse point: {current}")
    return root


def resolve_image_path(dataset_root: Path, relative_image_path: str) -> Path:
    relative = Path(relative_image_path.replace("\\", os.sep))
    target = Path(os.path.abspath(dataset_root / relative))
    try:
        if os.path.normcase(os.path.commonpath((str(dataset_root), str(target)))) != os.path.normcase(str(dataset_root)):
            raise CaptionSourceFingerprintError("caption image path escapes the dataset root")
        parts = target.relative_to(dataset_root).parts
    except ValueError as exc:
        raise CaptionSourceFingerprintError("caption image path is outside the dataset volume") from exc
    current = dataset_root
    for part in parts:
        current = current / part
        if not current.exists():
            raise CaptionSourceFingerprintError(f"caption source path is missing: {relative_image_path}")
        if _is_reparse(current):
            raise CaptionSourceFingerprintError(f"caption source path contains a reparse point: {relative_image_path}")
    try:
        information = os.lstat(target)
    except OSError as exc:
        raise CaptionSourceFingerprintError(f"unable to inspect caption source: {relative_image_path}") from exc
    if not stat.S_ISREG(information.st_mode):
        raise CaptionSourceFingerprintError(f"caption source is not a regular file: {relative_image_path}")
    return target


def _verify_fingerprint(stream: BinaryIO, item: dict[str, object]) -> None:
    try:
        information = os.fstat(stream.fileno())
    except (AttributeError, OSError) as exc:
        raise CaptionSourceFingerprintError("unable to inspect the opened caption source") from exc
    if information.st_size != item["imageSize"] or information.st_mtime_ns != item["imageMtimeNs"]:
        raise CaptionSourceFingerprintError("caption source size or mtime changed after preflight")
    expected_file_id = item.get("imageFileId")
    actual_file_id = f"{getattr(information, 'st_dev', 0)}:{getattr(information, 'st_ino', 0)}"
    if expected_file_id is not None and expected_file_id != actual_file_id:
        raise CaptionSourceFingerprintError("caption source file identity changed after preflight")


def verify_current_source(dataset_root: Path, item: dict[str, object]) -> None:
    """Recheck the current pathname after the tensor has waited or been used."""
    path = resolve_image_path(dataset_root, str(item["relativeImagePath"]))
    try:
        with path.open("rb") as stream:
            _verify_fingerprint(stream, item)
    except OSError as exc:
        raise CaptionSourceFingerprintError("caption source is unavailable after inference") from exc


def load_image_rgb(dataset_root: Path, item: dict[str, object]):
    try:
        from PIL import Image, ImageFile, ImageOps
    except ImportError as exc:
        raise CaptionImageDecodeError("Pillow is unavailable in the caption runtime") from exc

    expected_formats = {
        "jpeg": {"jpeg", "jpg"},
        "png": {"png"},
        "webp": {"webp"},
        "bmp": {"bmp"},
    }
    path = resolve_image_path(dataset_root, str(item["relativeImagePath"]))
    try:
        stream = path.open("rb")
    except OSError as exc:
        raise CaptionSourceFingerprintError("unable to open the caption source after preflight") from exc
    with stream:
        _verify_fingerprint(stream, item)
        ImageFile.LOAD_TRUNCATED_IMAGES = False
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", getattr(Image, "DecompressionBombWarning", Warning))
                with Image.open(stream) as source:
                    actual_format = str(source.format or "").lower()
                    if actual_format not in expected_formats[str(item["imageFormat"])]:
                        raise CaptionImageDecodeError("image bytes do not match the manifest image format")
                    if getattr(source, "n_frames", 1) != 1:
                        raise CaptionImageDecodeError("multi-frame images are not supported")
                    try:
                        source.seek(1)
                    except EOFError:
                        source.seek(0)
                    else:
                        raise CaptionImageDecodeError("multi-frame images are not supported")
                    source.load()
                    transposed = ImageOps.exif_transpose(source)
                    transposed.load()
                    if transposed.mode == "RGB" and "transparency" not in transposed.info:
                        rgb = transposed
                    else:
                        rgba = transposed.convert("RGBA")
                        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                        rgb = Image.alpha_composite(white, rgba).convert("RGB")
                stream.seek(0)
                with Image.open(stream) as verification:
                    verification.verify()
        except CaptionImageDecodeError:
            raise
        except Exception as exc:
            raise CaptionImageDecodeError("image cannot be completely decoded under the frozen policy") from exc
    return rgb


_PADDING_TILE_PIXELS = 4_194_304
_MAX_INTERMEDIATE_PIXELS = 40_000_000


def _resize_padded(image, width: int, height: int):
    """Apply the frozen white padding and bicubic resize without a huge square."""
    from PIL import Image

    target = 448
    if (width, height) == image.size:
        return image.resize((target, target), Image.Resampling.BICUBIC)
    left, top = (width - image.width) // 2, (height - image.height) // 2
    if width * height <= _PADDING_TILE_PIXELS:
        with Image.new("RGB", (width, height), "white") as canvas:
            canvas.paste(image, (left, top))
            return canvas.resize((target, target), Image.Resampling.BICUBIC)

    # Pillow's bicubic filter is separable. Filter complete rows first, then
    # the complete columns, so boundaries between strips never change pixels.
    if target * max(width, height) > _MAX_INTERMEDIATE_PIXELS:
        raise CaptionImageDecodeError("caption padding exceeds the intermediate pixel limit")
    with Image.new("RGB", (target, height), "white") as rows:
        if width == image.width:
            rows.paste(image.resize((target, image.height), Image.Resampling.BICUBIC), (0, top))
        else:
            step = _PADDING_TILE_PIXELS // width
            for start in range(0, image.height, step):
                end = min(start + step, image.height)
                with Image.new("RGB", (width, end - start), "white") as strip:
                    strip.paste(image.crop((0, start, image.width, end)), (left, 0))
                    rows.paste(strip.resize((target, strip.height), Image.Resampling.BICUBIC), (0, top + start))
        return rows.resize((target, target), Image.Resampling.BICUBIC)


def resize_for_model(image):
    try:
        from PIL import Image
    except ImportError as exc:
        raise CaptionImageDecodeError("Pillow is unavailable in the caption runtime") from exc
    if image.mode != "RGB" or image.width < 1 or image.height < 1:
        raise CaptionImageDecodeError("decoded image must be a non-empty RGB image")
    return _resize_padded(image, max(image.width, 512), max(image.height, 512))


def image_to_tensor(image, mean: Sequence[float], std: Sequence[float]):
    try:
        import numpy as np
    except ImportError as exc:
        raise CaptionImageDecodeError("NumPy is unavailable in the caption runtime") from exc
    resized = resize_for_model(image)
    pixels = np.asarray(resized, dtype=np.float32) / np.float32(255.0)
    mean_array = np.asarray(mean, dtype=np.float32)
    std_array = np.asarray(std, dtype=np.float32)
    if mean_array.shape != (3,) or std_array.shape != (3,) or not np.all(np.isfinite(std_array)) or np.any(std_array <= 0):
        raise CaptionImageDecodeError("caption normalization metadata is invalid")
    normalized = (pixels - mean_array) / std_array
    return np.ascontiguousarray(np.transpose(normalized, (2, 0, 1))[None, ...], dtype=np.float32)


def cl_image_to_tensor(image):
    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        raise CaptionImageDecodeError("CL preprocessing dependencies are unavailable") from exc
    if image.mode != "RGB" or image.width < 1 or image.height < 1:
        raise CaptionImageDecodeError("decoded image must be a non-empty RGB image")
    resized = image.resize((384, 384), Image.Resampling.BICUBIC)
    pixels = np.asarray(resized, dtype=np.float32) / np.float32(255.0)
    normalized = (pixels - np.float32(0.5)) / np.float32(0.5)
    return np.ascontiguousarray(np.transpose(normalized, (2, 0, 1))[None, ...], dtype=np.float32)


def wd_image_to_tensor(image):
    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        raise CaptionImageDecodeError("WD preprocessing dependencies are unavailable") from exc
    if image.mode != "RGB" or image.width < 1 or image.height < 1:
        raise CaptionImageDecodeError("decoded image must be a non-empty RGB image")
    size = max(image.width, image.height)
    resized = _resize_padded(image, size, size)
    rgb = np.asarray(resized, dtype=np.float32)
    bgr = rgb[:, :, ::-1]
    return np.ascontiguousarray(bgr[None, ...], dtype=np.float32)


def pixai_image_to_tensor(image, size: int = 1008):
    """Fit the image inside a square and pad with black, matching PixAI v1.0.

    The official processor scales by the minimum side ratio, truncates the
    resized size toward zero, pads with 0, then normalizes with mean and std 0.5.
    """
    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        raise CaptionImageDecodeError("PixAI preprocessing dependencies are unavailable") from exc
    if type(size) is not int or size < 1:
        raise CaptionImageDecodeError("PixAI input size is invalid")
    if image.mode != "RGB" or image.width < 1 or image.height < 1:
        raise CaptionImageDecodeError("decoded image must be a non-empty RGB image")
    prepared = image
    if image.height != size or image.width != size:
        scale = min(size / image.height, size / image.width)
        new_height = int(image.height * scale)
        new_width = int(image.width * scale)
        if new_height < 1 or new_width < 1:
            raise CaptionImageDecodeError("PixAI resize produced an empty image")
        resized = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
        prepared = Image.new("RGB", (size, size), (0, 0, 0))
        left = (size - new_width) // 2
        top = (size - new_height) // 2
        prepared.paste(resized, (left, top))
    pixels = np.asarray(prepared, dtype=np.float32) / np.float32(255.0)
    normalized = (pixels - np.float32(0.5)) / np.float32(0.5)
    return np.ascontiguousarray(np.transpose(normalized, (2, 0, 1))[None, ...], dtype=np.float32)


def load_model_input(
    dataset_root: Path,
    item: dict[str, object],
    mean: Sequence[float],
    std: Sequence[float],
):
    return image_to_tensor(load_image_rgb(dataset_root, item), mean, std)
