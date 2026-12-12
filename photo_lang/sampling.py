"""Tile-sized scalar reads from full-image rasters and float planes."""
import numpy as np

from .raster import LUMA, Plane, Raster
from .syntax import PhotoError


def number(value):
    if isinstance(value, (int, float, np.number, np.bool_)):
        return value
    if isinstance(value, np.ndarray) and value.dtype.kind in "fbui":
        return value
    raise PhotoError("expected a number or a pixel channel")


def coordinate(value, size, edge):
    value = number(value)
    if not np.all(np.isfinite(value)):
        raise PhotoError("sampling coordinates must be finite")
    if edge == "wrap":
        return np.remainder(value, size)
    if edge == "mirror":
        return np.remainder(value, max(1, 2*(size-1)))
    if edge == "zero":
        return np.clip(value, -1, size)
    return np.clip(value, 0, size-1)


def address(index, size, edge):
    if edge == "wrap":
        return index % size
    if edge == "mirror":
        period = max(1, 2*(size-1))
        offset = index % period
        return np.minimum(offset, period-offset)
    return np.clip(index, 0, size-1)


def sample(source, x, y, channel="p", filtering="nearest", edge="clamp"):
    if isinstance(source, Plane):
        channels = ("p",)
    elif isinstance(source, Raster):
        channels = ("r", "g", "b", "a", "l")
    else:
        raise PhotoError("sampling requires an image or a plane")
    if not isinstance(channel, str) or channel not in channels:
        raise PhotoError(f"choose a channel from {', '.join(channels)}")
    if not isinstance(filtering, str) or filtering not in ("nearest", "linear"):
        raise PhotoError("sampling filter must be nearest or linear")
    if not isinstance(edge, str) or edge not in ("clamp", "wrap", "mirror", "zero"):
        raise PhotoError("sampling boundary must be clamp, wrap, mirror or zero")
    w, h = source.size
    x, y = coordinate(x, w, edge), coordinate(y, h, edge)

    def tap(ix, iy):
        cx, cy = address(ix, w, edge), address(iy, h, edge)
        if channel == "p":
            value = source.data[cy, cx]
        elif channel == "l":
            value = source.data[cy, cx, :3] @ LUMA
        else:
            value = source.data[cy, cx, "rgba".index(channel)]
        if edge == "zero":
            value = np.where((ix >= 0) & (ix < w) & (iy >= 0) & (iy < h), value, 0)
        return value

    if filtering == "nearest":
        return tap(np.floor(x+0.5).astype(np.intp), np.floor(y+0.5).astype(np.intp))
    left, top = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    fx, fy = x-left, y-top
    upper = (1-fx)*tap(left, top) + fx*tap(left+1, top)
    lower = (1-fx)*tap(left, top+1) + fx*tap(left+1, top+1)
    return (1-fy)*upper + fy*lower
