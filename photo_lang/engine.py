from __future__ import annotations

import re
from copy import copy
from dataclasses import dataclass

import numpy as np

from .operators import OPERATIONS, Operation, image
from .program import Program, prepare
from .raster import Plane, Raster, dimensions, integer
from .sampling import number, sample
from .syntax import Expr, PhotoError

BINARY = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.true_divide, "%": np.mod,
          "^": np.float_power, "<": np.less, ">": np.greater, "<=": np.less_equal,
          ">=": np.greater_equal, "==": np.equal, "!=": np.not_equal,
          "&&": np.logical_and, "||": np.logical_or}
UNARY = {"+": np.positive, "-": np.negative, "!": np.logical_not}


def smoothstep(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


MATH = {
    "abs": np.abs, "sqrt": np.sqrt, "sin": np.sin, "cos": np.cos, "exp": np.exp,
    "log": np.log, "floor": np.floor, "ceil": np.ceil, "round": np.rint, "pow": np.float_power,
    "min": np.minimum, "max": np.maximum, "clamp": np.clip, "where": np.where,
    "hypot": np.hypot, "mix": lambda a, b, t: a * (1 - t) + b * t, "smoothstep": smoothstep,
}
PRIMITIVES = {
    "pixels": ("pixels(im,red,green,blue[,alpha])", "Map expressions to RGBA, preserving alpha by default.", (4,5)),
    "plane": ("plane(source,expr) or plane(w,h,expr)", "Compute a signed float32 plane with pixel coordinates.", (2,3)),
    "reduce": ("reduce(field,mode)", "Reduce a whole plane using min, max, sum or mean.", (2,2)),
    "sample": ("sample(source,x,y[,channel,filter,edge])", "Read an absolute pixel or subpixel position.", (3,6)),
    "at": ("at(dx,dy[,channel,filter,edge])", "Read from the kernel source at a relative offset.", (2,5)),
    "asset": ("asset(name)", "Read a host-bound image.", (1,1)),
    "iterate": ("iterate(seed,count,step)", "Run a Photo function step(state,index) repeatedly.", (3,3)),
}
CONSTANTS = {"pi": np.pi, "true": True, "false": False}
LANGUAGE = """Photo syntax: let name = expression; fn name(args) = expression; export image.
Both fn and op support bodies { let t = expression; return expression }. op declares a reusable Photo
operator with explicit parameters. It can call builtins and other ops. A preceding # comment documents it.
Separate statements with newlines or semicolons. One final export. Use positional arguments,
double-quoted strings, [lists], # comments. input is the current image. asset("name") reads a bound image.
Operators + - * / % ^, comparisons, && || !. Floating RGBA channels in 0..1.
pixels(im,red,green,blue[,alpha]) evaluates each expression over the input pixels. Default alpha is a.
Inside pixels: r,g,b,a, x,y (pixel coordinates), u,v (normalized 0..1), w,h (image dimensions).
plane(im,expr) computes an unclipped signed float32 channel from RGBA. plane(field,expr) binds p to its value.
plane(w,h,expr) generates a plane from coordinates. reduce(field,mode) returns "min", "max", "sum" or "mean"
over all values. Compute reductions outside pixel kernels. Export RGBA with pixels(input,...).
at(dx,dy[,channel,filter,edge]) samples a relative offset. sample(source,x,y[,channel,filter,edge]) uses absolute
coordinates. Image channels: r,g,b,a,l (luma). Plane channel: p (default). Filters: nearest (default), linear.
Edges: clamp (default), wrap, mirror, zero. Bind full-image operations to a let outside pixels or plane.
iterate(seed,count,step) repeatedly calls a user function fn step(state,index), with zero-based index.
Math: abs sqrt sin cos exp log floor ceil round pow min max hypot clamp(x,lo,hi) where(test,yes,no)
mix(a,b,amount) smoothstep(lo,hi,x). Constants: pi, true, false.
Example: fn lift(c,t) = c+(1-c)*t; export pixels(input,lift(r,0.08),lift(g,0.08),lift(b,0.08))"""


@dataclass(frozen=True)
class Function:
    params: tuple[str, ...]
    body: Expr
    scope: dict


@dataclass(frozen=True)
class Tile:
    source: Raster | Plane | None
    x: np.ndarray
    y: np.ndarray
    rows: slice
    size: tuple[int, int]


def reduce_plane(field, mode):
    if not isinstance(field, Plane):
        raise PhotoError("reduce expects a plane")
    if mode == "min":
        return float(field.data.min())
    if mode == "max":
        return float(field.data.max())
    if mode == "sum":
        return float(field.data.sum(dtype=np.float64))
    if mode == "mean":
        return float(field.data.mean(dtype=np.float64))
    raise PhotoError("choose a reduction from min, max, sum or mean")


class Engine:
    def __init__(self):
        self.operations = dict(OPERATIONS)
        self.photo_ops = {}

    def register(self, name, call, signature, description):
        """Register a trusted host function for both scripts and model discovery."""
        if (not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name) or name in self.reserved()
                or name in self.photo_ops or not callable(call)):
            raise PhotoError(f"invalid or occupied operator name {name!r}")
        self.operations[name] = Operation(signature, description, call)

    def reserved(self):
        return set(self.operations) | MATH.keys() | PRIMITIVES.keys() | CONSTANTS.keys() | {"input", "let", "fn", "op", "return", "export"}

    def catalog(self):
        catalog = {name: {"signature": op.signature, "description": op.description}
                   for name, op in self.operations.items()}
        catalog.update({name: {"signature": signature, "description": description}
                        for name, (signature, description, _) in PRIMITIVES.items()})
        for name, declaration in self.photo_ops.items():
            catalog[name] = {"signature": f"{name}({', '.join(declaration.params)})",
                             "description": declaration.description or "User-defined Photo operator.",
                             "language": "photo"}
        return dict(sorted(catalog.items()))

    def prepare(self, source, *, mode="run") -> Program:
        callables = {name: op.arity for name, op in self.operations.items()}
        callables.update({name: (getattr(fn, "nin", 3),)*2 for name, fn in MATH.items()})
        callables.update({name: arity for name, (_, _, arity) in PRIMITIVES.items()})
        return prepare(source, self.photo_ops, self.reserved(), CONSTANTS, callables, mode=mode)

    def with_library(self, source):
        """Copy this engine with public operators imported from a library or a saved edit."""
        program = self.prepare(source, mode="import")
        engine = copy(self)
        engine.operations = self.operations.copy()
        engine.photo_ops = program.operators
        return engine

    def render(self, source: str | Program, input_image: Raster | None = None, assets=None) -> Raster:
        program = self.prepare(source) if isinstance(source, str) else source
        return Evaluation(self, assets or {}).run(program, input_image)


class Evaluation:
    def __init__(self, engine, assets):
        self.engine, self.assets = engine, assets
        self.steps = 0

    def run(self, program, input_image):
        public = dict(CONSTANTS)
        for name, s in program.operators.items():
            public[name] = Function(s.params, s.expr, public)
        scope = public.copy()
        if input_image is not None:
            scope["input"] = image(input_image)
        reserved = self.engine.reserved()
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                for statement in program.statements:
                    kind = statement.token.text
                    if kind == "op":
                        continue
                    if kind == "export":
                        value = self.evaluate(statement.expr, scope)
                        if not isinstance(value, Raster):
                            raise statement.token.error("export expects an image")
                        return value
                    if statement.name in scope or statement.name in reserved:
                        raise statement.token.error(f"name already defined: {statement.name}")
                    if kind == "let":
                        scope[statement.name] = self.evaluate(statement.expr, scope)
                    else:
                        scope[statement.name] = Function(statement.params, statement.expr, scope.copy())
        except RecursionError as exc:
            raise PhotoError("expression or call stack is too deep") from exc
        raise PhotoError("render requires a final export expression")

    def evaluate(self, node, scope, tile=None):
        self.steps += 1
        if self.steps > 2_000_000:
            raise node.token.error("evaluation step limit reached")
        try:
            return self.value(node, scope, tile)
        except PhotoError as exc:
            if getattr(exc, "located", False):
                raise
            error = node.token.error(str(exc))
            error.located = True
            raise error from exc
        except (TypeError, ValueError, ArithmeticError, IndexError) as exc:
            error = node.token.error(f"{node.token.text}: {exc}")
            error.located = True
            raise error from exc

    def value(self, node, scope, tile):
        kind, name = node.kind, node.value
        if kind == "literal":
            return name
        if kind == "name":
            if name not in scope:
                raise PhotoError(f"unknown name {name!r}")
            return scope[name]
        if kind == "block":
            local = scope.copy()
            for binding, expr in zip(name, node.args):
                local[binding] = self.evaluate(expr, local, tile)
            return self.evaluate(node.args[-1], local, tile)
        if kind == "call" and name in ("pixels", "plane"):
            if tile is not None:
                raise PhotoError(f"bind {name}(...) outside a pixel expression first")
            return self.kernel(node, scope)
        args = [self.evaluate(arg, scope, tile) for arg in node.args]
        if kind == "list":
            return args
        if kind == "unary":
            return UNARY[name](number(args[0]))
        if kind == "binary":
            return BINARY[name](*(number(arg) for arg in args))
        if name in MATH:
            return MATH[name](*(number(arg) for arg in args))
        if name == "sample":
            if tile is not None and len(args) == 3:
                field, x, y = args
                if isinstance(field, Plane) and x is tile.x and y is tile.y and field.size == tile.size:
                    return field.data[tile.rows]
            return sample(*args)
        if name == "at":
            if tile is None or tile.source is None or not 2 <= len(args) <= 5:
                raise PhotoError("at(dx,dy[,channel,filter,edge]) requires a source pixel context")
            return sample(tile.source, tile.x + number(args[0]), tile.y + number(args[1]), *args[2:])
        if name == "reduce":
            if tile is not None:
                raise PhotoError("bind reduce(...) outside a pixel expression first")
            return reduce_plane(*args)
        if name == "asset":
            if len(args) != 1 or not isinstance(args[0], str) or args[0] not in self.assets:
                raise PhotoError(f"expected a bound asset name, available: {', '.join(self.assets) or 'none'}")
            return image(self.assets[args[0]])
        if name == "iterate":
            if len(args) != 3 or not isinstance(args[2], Function) or len(args[2].params) != 2:
                raise PhotoError("use iterate(seed,count,step) with fn step(state,index)")
            state, count, step = args
            count = integer(count, "iteration count")
            if not 0 <= count <= 1024:
                raise PhotoError("iteration count must be in 0..1024")
            for index in range(count):
                local = dict(zip(step.params, (state, index)))
                state = self.evaluate(step.body, step.scope | local, tile)
            return state
        function = scope.get(name)
        if isinstance(function, Function):
            if len(args) != len(function.params):
                raise PhotoError(f"{name} expects {len(function.params)} arguments")
            return self.evaluate(function.body, function.scope | dict(zip(function.params, args)), tile)
        if name in self.engine.operations:
            if tile is not None and name in OPERATIONS and name not in ("width", "height"):
                raise PhotoError(f"bind {name}(...) to a let outside pixels() first")
            return self.engine.operations[name].call(*args)
        raise PhotoError(f"unknown function {name!r}")

    def kernel(self, node, scope):
        rgba = node.value == "pixels"
        args = node.args
        if rgba:
            if len(args) not in (4, 5):
                raise PhotoError("use pixels(im,r,g,b[,a])")
            source = image(self.evaluate(args[0], scope))
            w, h = source.size
            expressions = args[1:]
        elif len(args) == 2:
            source = self.evaluate(args[0], scope)
            if not isinstance(source, (Plane, Raster)):
                raise PhotoError("use plane(source,expr) or plane(w,h,expr)")
            w, h = source.size
            expressions = args[1:]
        elif len(args) == 3:
            source = None
            w, h = dimensions(*(self.evaluate(arg, scope) for arg in args[:2]))
            expressions = args[2:]
        else:
            raise PhotoError("use plane(source,expr) or plane(w,h,expr)")
        result = np.empty((h, w, 4) if rgba else (h, w), dtype=np.float32)
        x = np.arange(w, dtype=np.float32)[None, :]
        for top in range(0, h, 128):
            bottom = min(top + 128, h)
            y = np.arange(top, bottom, dtype=np.float32)[:, None]
            local = scope.copy()
            if isinstance(source, Raster):
                data = source.data[top:bottom]
                local.update(zip("rgba", np.moveaxis(data, 2, 0)))
                if rgba and len(expressions) == 3:
                    result[top:bottom, :, 3] = data[:, :, 3]
            elif isinstance(source, Plane):
                local["p"] = source.data[top:bottom]
            local.update(x=x, y=y, u=x/max(w-1, 1), v=y/max(h-1, 1), w=w, h=h)
            tile = Tile(source, x, y, slice(top,bottom), (w,h))
            dest = result[top:bottom]
            if rgba:
                for index, expr in enumerate(expressions):
                    dest[:, :, index] = number(self.evaluate(expr, local, tile))
            else:
                dest[:] = number(self.evaluate(expressions[0], local, tile))
        return Raster(result, _owned=True) if rgba else Plane(result)
