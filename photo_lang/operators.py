"""Image operators shared by the interpreter, CLI catalogue and agent."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from inspect import Parameter, signature
from typing import Callable

import numpy as np
from PIL import Image

from .raster import LUMA, Plane, Raster, dimensions, integer
from .syntax import PhotoError


@dataclass(frozen=True)
class Operation:
    signature: str
    description: str
    call: Callable

    @cached_property
    def arity(self):
        try:
            params = list(signature(self.call).parameters.values())
        except (TypeError, ValueError):
            return None
        positional = [p for p in params if p.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)]
        minimum = sum(p.default is Parameter.empty for p in positional)
        maximum = None if any(p.kind == Parameter.VAR_POSITIONAL for p in params) else len(positional)
        return minimum, maximum


OPERATIONS: dict[str, Operation] = {}


def op(signature, description):
    def register(function):
        OPERATIONS[function.__name__] = Operation(signature, description, function)
        return function
    return register


def image(value):
    if not isinstance(value, Raster):
        raise PhotoError("expected an image")
    return value


def scalar(value):
    if not isinstance(value, (float, int, np.number)) or not np.isfinite(value):
        raise PhotoError("expected a finite number")
    return float(value)


def recolor(im, rgb):
    rgba = image(im).data.copy()
    rgba[:, :, :3] = rgb
    return Raster(rgba)


@op("solid(w,h,r,g,b,a=1)", "Create an RGBA canvas, channels in 0..1.")
def solid(w, h, r, g, b, a=1):
    w, h = dimensions(w, h)
    color = np.array([scalar(v) for v in (r, g, b, a)], dtype=np.float32)
    return Raster(np.broadcast_to(color, (h, w, 4)))


@op("width(im)", "Width in pixels.")
def width(im):
    return im.size[0] if isinstance(im, Plane) else image(im).size[0]


@op("height(im)", "Height in pixels.")
def height(im):
    return im.size[1] if isinstance(im, Plane) else image(im).size[1]


@op("brightness(im,delta)", "Add delta to each RGB channel, preserving alpha.")
def brightness(im, delta):
    return recolor(im, image(im).data[:, :, :3] + scalar(delta))


@op("exposure(im,stops)", "Scale RGB by 2^stops in working RGB.")
def exposure(im, stops):
    return recolor(im, image(im).data[:, :, :3] * np.exp2(scalar(stops)))


@op("contrast(im,factor,pivot=0.5)", "Scale RGB distances from pivot.")
def contrast(im, factor, pivot=0.5):
    pivot = scalar(pivot)
    return recolor(im, (image(im).data[:, :, :3] - pivot) * scalar(factor) + pivot)


@op("saturate(im,factor)", "Adjust saturation around Rec.709 luma. Zero gives grayscale.")
def saturate(im, factor):
    rgb = image(im).data[:, :, :3]
    y = (rgb @ LUMA)[:, :, None]
    return recolor(im, y + scalar(factor) * (rgb - y))


@op("grayscale(im)", "Set RGB to Rec.709 luma.")
def grayscale(im):
    return saturate(im, 0)


@op("curve(im,points)", "Piecewise linear RGB curve. Pass [[0,0],[0.5,0.6],[1,1]].")
def curve(im, points):
    values = np.asarray(points, dtype=np.float32)
    if (values.ndim != 2 or values.shape[1] != 2 or len(values) < 2
            or not np.isfinite(values).all() or (np.diff(values[:, 0]) <= 0).any()):
        raise PhotoError("curve needs increasing [input,output] pairs")
    return recolor(im, np.interp(image(im).data[:, :, :3], values[:, 0], values[:, 1]))


@op("crop(im,x,y,w,h)", "Crop an in-bounds pixel rectangle from its upper left.")
def crop(im, x, y, w, h):
    w, h = dimensions(w, h)
    x, y = integer(x, "x"), integer(y, "y")
    iw, ih = image(im).size
    if min(x, y) < 0 or x + w > iw or y + h > ih:
        raise PhotoError("crop rectangle extends outside the image")
    return Raster(im.data[y:y+h, x:x+w])


@op("rotate90(im,turns=1)", "Rotate clockwise by an integer number of quarter turns.")
def rotate90(im, turns=1):
    return Raster(np.rot90(image(im).data, -integer(turns, "turns") % 4))


@op('flip(im,axis="x")', 'Mirror horizontally ("x") or vertically ("y").')
def flip(im, axis="x"):
    if axis not in ("x", "y"):
        raise PhotoError('flip axis must be "x" or "y"')
    return Raster(np.flip(image(im).data, axis=1 if axis == "x" else 0))


def premultiplied(im):
    data = image(im).data.copy()
    data[:, :, :3] *= data[:, :, 3:4]
    return data


def straight(data):
    alpha = data[:, :, 3:4]
    rgb = data[:, :, :3]
    np.divide(rgb, alpha, out=rgb, where=alpha > 1e-8)
    rgb[:] = np.where(alpha > 1e-8, rgb, 0)
    return Raster(data)


@op("resize(im,w,h)", "Lanczos resampling with premultiplied alpha.")
def resize(im, w, h):
    size = dimensions(w, h)
    if image(im).size == size:
        return im
    data = premultiplied(im)
    planes = [np.asarray(Image.fromarray(data[:, :, c]).resize(size, Image.Resampling.LANCZOS))
              for c in range(4)]
    return straight(np.stack(planes, axis=2))


@op("blur(im,sigma)", "Gaussian blur with clamped edges and premultiplied alpha, sigma 0..32.")
def blur(im, sigma):
    sigma = scalar(sigma)
    if not 0 <= sigma <= 32:
        raise PhotoError("blur sigma must be in 0..32")
    if sigma == 0:
        return image(im)
    radius = int(np.ceil(3 * sigma))
    positions = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (positions / sigma) ** 2)
    kernel /= kernel.sum()
    data = premultiplied(im)
    for axis in (0, 1):
        rows = np.moveaxis(data, axis, 0)
        padded = np.pad(rows, ((radius, radius), (0, 0), (0, 0)), mode="edge")
        rows[:] = 0
        for offset, weight in enumerate(kernel):
            rows += padded[offset:offset+len(rows)] * weight
    return straight(data)


@op("convolve(im,kernel,divisor=1,bias=0)", "Odd square convolution up to 15×15, clamped edges, RGB only.")
def convolve(im, kernel, divisor=1, bias=0):
    kernel = np.asarray(kernel, dtype=np.float32)
    if (kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1] or kernel.shape[0] % 2 != 1
            or kernel.shape[0] > 15 or not np.isfinite(kernel).all()):
        raise PhotoError("kernel must be an odd square matrix with size 1..15")
    divisor = scalar(divisor)
    if divisor == 0:
        raise PhotoError("divisor must be nonzero")
    radius = len(kernel) // 2
    w, h = image(im).size
    rgb = im.data[:, :, :3]
    padded = np.pad(rgb, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    result = np.full_like(rgb, scalar(bias))
    for (y, x), weight in np.ndenumerate(kernel[::-1, ::-1] / divisor):
        if weight:
            result += padded[y:y+h, x:x+w] * weight
    return recolor(im, result)


def gray_mask(values):
    h, w = values.shape
    data = np.ones((h, w, 4), dtype=np.float32)
    data[:, :, :3] = values[:, :, None]
    return Raster(data)


def mask_weight(mask, size):
    if image(mask).size != size:
        raise PhotoError("mask and image dimensions must match")
    return ((mask.data[:, :, :3] @ LUMA) * mask.data[:, :, 3])[:, :, None]


@op("rect(im,left,top,right,bottom,feather=0)", "Grayscale rectangle mask in pixel coordinates. Feather is inward in pixels.")
def rect(im, left, top, right, bottom, feather=0):
    w, h = image(im).size
    left, top, right, bottom, feather = map(scalar, (left, top, right, bottom, feather))
    if right <= left or bottom <= top or feather < 0:
        raise PhotoError("rectangle needs positive extents and nonnegative feather")
    y, x = np.ogrid[:h, :w]
    x, y = x + 0.5, y + 0.5
    distance = np.minimum(np.minimum(x-left, right-x), np.minimum(y-top, bottom-y))
    return gray_mask(np.clip(distance / feather, 0, 1) if feather else distance >= 0)


@op("ellipse(im,cx,cy,rx,ry,feather=0)", "Ellipse mask in pixels. Feather is inward in units of the smaller radius.")
def ellipse(im, cx, cy, rx, ry, feather=0):
    w, h = image(im).size
    cx, cy, rx, ry, feather = map(scalar, (cx, cy, rx, ry, feather))
    if min(rx, ry) <= 0 or feather < 0:
        raise PhotoError("ellipse needs positive radii and nonnegative feather")
    y, x = np.ogrid[:h, :w]
    distance = (1 - np.hypot((x+0.5-cx)/rx, (y+0.5-cy)/ry)) * min(rx, ry)
    return gray_mask(np.clip(distance / feather, 0, 1) if feather else distance >= 0)


@op("mask(im,matte)", "Multiply image alpha by the matte's luma and alpha.")
def mask(im, matte):
    rgba = image(im).data.copy()
    rgba[:, :, 3:4] *= mask_weight(matte, im.size)
    return Raster(rgba)


def rgb_triplet(color):
    if not isinstance(color, list) or len(color) != 3:
        raise PhotoError("expected RGB as a list [r,g,b] in 0..1")
    values = np.array([scalar(c) for c in color], dtype=np.float32)
    if np.any((values < 0) | (values > 1)):
        raise PhotoError("RGB values must be in 0..1")
    return values


@op("color_key(im,[r,g,b],tolerance,feather=0)", "Select pixels by RGB distance. White inside tolerance, fading to black over feather.")
def color_key(im, color, tolerance, feather=0):
    tolerance, feather = scalar(tolerance), scalar(feather)
    if min(tolerance, feather) < 0:
        raise PhotoError("tolerance and feather must be nonnegative")
    delta = image(im).data[:, :, :3] - rgb_triplet(color)
    distance = np.sqrt(np.sum(delta*delta, axis=2))
    weight = np.clip((tolerance+feather-distance)/feather, 0, 1) if feather else distance <= tolerance
    return gray_mask(weight)


@op("tint(im,[r,g,b],amount=1,matte=optional)", "Mix a flat RGB color into a selection, retaining the original alpha.")
def tint(im, color, amount=1, matte=None):
    amount = scalar(amount)
    if not 0 <= amount <= 1:
        raise PhotoError("tint amount must be in 0..1")
    rgb = image(im).data[:, :, :3]
    weight = amount * mask_weight(matte, im.size) if matte is not None else amount
    return recolor(im, rgb + (rgb_triplet(color)-rgb)*weight)


MODES = {
    "normal": lambda b, s: s,
    "multiply": np.multiply,
    "screen": lambda b, s: 1 - (1-b)*(1-s),
    "overlay": lambda b, s: np.where(b < 0.5, 2*b*s, 1-2*(1-b)*(1-s)),
    "difference": lambda b, s: np.abs(b-s),
    "darken": np.minimum,
    "lighten": np.maximum,
}


@op('blend(base,top,mode="normal",opacity=1,matte=optional)',
    "Composite equally sized layers. Modes: normal, multiply, screen, overlay, difference, darken, lighten.")
def blend(base, top, mode="normal", opacity=1, matte=None):
    if image(base).size != image(top).size:
        raise PhotoError("blend layers must have equal dimensions")
    if not isinstance(mode, str) or mode not in MODES:
        raise PhotoError(f"unknown blend mode, choose from {', '.join(MODES)}")
    opacity = scalar(opacity)
    if not 0 <= opacity <= 1:
        raise PhotoError("opacity must be in 0..1")
    b, s = base.data[:, :, :3], top.data[:, :, :3]
    ab, at = base.data[:, :, 3:4], top.data[:, :, 3:4] * opacity
    if matte is not None:
        at = at * mask_weight(matte, base.size)
    alpha = at + ab * (1-at)
    rgb = (1-at)*ab*b + (1-ab)*at*s + ab*at*MODES[mode](b, s)
    return straight(np.concatenate((rgb, alpha), axis=2))


@op("paste(base,top,x,y,opacity=1)", "Place a layer at an integer offset, clipping to the canvas.")
def paste(base, top, x, y, opacity=1):
    x, y = integer(x, "x"), integer(y, "y")
    bw, bh = image(base).size
    tw, th = image(top).size
    left, upper, right, lower = max(0, x), max(0, y), min(bw, x+tw), min(bh, y+th)
    if left >= right or upper >= lower:
        return base
    w, h = right-left, lower-upper
    patch = blend(crop(base, left, upper, w, h), crop(top, left-x, upper-y, w, h), "normal", opacity)
    out = base.data.copy()
    out[upper:lower, left:right] = patch.data
    return Raster(out)
