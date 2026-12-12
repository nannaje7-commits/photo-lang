"""Raster interchange and file codecs. The working buffer is straight-alpha float32 RGBA."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .syntax import PhotoError

MAX_PIXELS = 32_000_000
FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP",
           ".tif": "TIFF", ".tiff": "TIFF"}
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def integer(value, label):
    if not isinstance(value, (int, float, np.number)) or not np.isfinite(value) or int(value) != value:
        raise PhotoError(f"{label} must be an integer")
    return int(value)


def dimensions(w, h):
    w, h = integer(w, "width"), integer(h, "height")
    try:
        limit = int(os.getenv("PHOTO_MAX_PIXELS", MAX_PIXELS))
    except ValueError as exc:
        raise PhotoError("PHOTO_MAX_PIXELS must be a positive integer") from exc
    if limit < 1:
        raise PhotoError("PHOTO_MAX_PIXELS must be a positive integer")
    if min(w, h) < 1 or max(w, h) > 65535 or w * h > limit:
        raise PhotoError(f"invalid raster size {w} × {h} (limit {limit:,} pixels)")
    return w, h


class Plane:
    """A finite, signed float32 channel. The evaluator transfers ownership of its buffer."""
    __slots__ = ("data",)

    def __init__(self, data):
        if data.ndim != 2 or data.dtype != np.float32:
            raise PhotoError("expected an H × W float32 plane")
        dimensions(data.shape[1], data.shape[0])
        if not np.isfinite(data).all():
            raise PhotoError("plane expression produced infinity or NaN")
        data.flags.writeable = False
        self.data = data

    @property
    def size(self):
        return self.data.shape[1], self.data.shape[0]


class Raster:
    """Read-only array. Construct another Raster to return a plugin's new pixels."""
    __slots__ = ("data",)

    def __init__(self, data, *, _owned=False):
        data = np.asarray(data, dtype=np.float32)
        if data.ndim != 3 or data.shape[2] != 4:
            raise PhotoError("expected an H × W × 4 RGBA buffer")
        dimensions(data.shape[1], data.shape[0])
        if not np.all(np.isfinite(data)):
            raise PhotoError("pixel expression produced infinity or NaN")
        self.data = np.clip(data, 0, 1, out=data if _owned else None)
        self.data.flags.writeable = False

    @property
    def size(self):
        return self.data.shape[1], self.data.shape[0]

    @classmethod
    def from_pil(cls, image: Image.Image):
        dimensions(*image.size)
        return cls(np.asarray(ImageOps.exif_transpose(image).convert("RGBA"), dtype=np.float32) / 255)

    @classmethod
    def open(cls, path):
        with Image.open(path) as image:
            return cls.from_pil(image)

    def pil(self) -> Image.Image:
        return Image.fromarray(np.rint(self.data * 255).astype(np.uint8))

    def save(self, path):
        path = Path(path)
        fmt = output_format(path)
        image = self.pil()
        if fmt == "JPEG":
            matte = Image.new("RGB", image.size, "white")
            matte.paste(image, mask=image.getchannel("A"))
            image = matte
        options = {"quality": 94, "subsampling": 0} if fmt == "JPEG" else {}
        if fmt == "WEBP":
            options = {"lossless": True, "exact": True}
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".photo-", delete=False) as tmp:
            try:
                image.save(tmp, format=fmt, **options)
                tmp.close()
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)


def output_format(path):
    try:
        return FORMATS[Path(path).suffix.lower()]
    except KeyError as exc:
        raise PhotoError("choose PNG, JPEG, WebP or TIFF for the output") from exc


def stats(image: Raster) -> dict:
    """Full-resolution measurements weighted by coverage. Invisible RGB has zero weight."""
    rgba = image.data
    rgb, alpha = rgba[:, :, :3], rgba[:, :, 3]
    y = rgb @ LUMA
    weight = float(alpha.sum(dtype=np.float64))

    def mean(values):
        return round(float(np.sum(values * alpha, dtype=np.float64)) / weight, 6) if weight else 0.0

    spread = rgb.max(axis=2) - rgb.min(axis=2)
    w, h = image.size
    return {"width": w, "height": h, "mean_luma": mean(y), "mean_chroma": mean(spread),
            "max_chroma": round(float(np.max(spread, where=alpha > 0, initial=0)), 6),
            "mean_alpha": round(float(alpha.mean(dtype=np.float64)), 6),
            "clipped_light": mean(y >= 254 / 255), "clipped_dark": mean(y <= 1 / 255)}
