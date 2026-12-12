"""Prepare replayable programs and check the lexical dependencies of public Photo operators."""
from dataclasses import dataclass

from .syntax import Expr, PhotoError, Statement, parse


@dataclass
class Program:
    source: str
    statements: list[Statement]
    operators: dict[str, Statement]


def check_body(node: Expr, names, callables):
    if node.kind == "name" and node.value not in names:
        raise node.token.error(f"unknown name {node.value!r} in this scope")
    if node.kind == "block":
        local = names.copy()
        for name, value in zip(node.value, node.args):
            check_body(value, local, callables)
            local[name] = None
        check_body(node.args[-1], local, callables)
        return
    if node.kind == "call":
        name = node.value
        if name not in callables and name not in names:
            raise node.token.error(f"unknown function {name!r}")
        bounds = names.get(name, callables.get(name))
        if bounds is not None:
            lo, hi = bounds
            count = len(node.args)
            if count < lo or (hi is not None and count > hi):
                expected = str(lo)
                if hi is None:
                    expected = f"at least {lo}"
                elif lo != hi:
                    expected = f"{lo}..{hi}"
                raise node.token.error(f"{name} expects {expected} positional arguments, got {count}")
    if node.kind == "call" and node.value in ("plane", "pixels"):
        first_pixel_arg = 2 if node.value == "plane" and len(node.args) == 3 else 1
        pixel_names = names | dict.fromkeys("rgbapxyuvwh")
        for index, arg in enumerate(node.args):
            check_body(arg, names if index < first_pixel_arg else pixel_names, callables)
        return
    for arg in node.args:
        check_body(arg, names, callables)


def prepare(source, inherited, reserved, constants, callables, *, mode):
    if mode not in ("run", "check", "import"):
        raise PhotoError(f"unknown preparation mode {mode!r}")
    statements = parse(source, library=mode != "run")
    local_names = {s.name for s in statements if s.token.text == "op"}
    if mode == "import" and not local_names:
        raise PhotoError("this file declares no public Photo operators (op)")
    prefix = [s.declaration for name, s in inherited.items() if name not in local_names]
    if prefix:
        source = "\n".join([*prefix, source])
        statements = parse(source, library=mode != "run")
    operators = {}
    for s in statements:
        if s.token.text == "op":
            if s.name in reserved or s.name in operators:
                raise s.token.error(f"operator name already defined: {s.name}")
            operators[s.name] = s
    try:
        accessible = dict.fromkeys(constants)
        accessible.update({name: (len(op.params),len(op.params)) for name, op in operators.items()})
        for s in operators.values():
            check_body(s.expr, accessible | dict.fromkeys(s.params), callables)
        if mode == "import":
            return Program(source, list(operators.values()), operators)
        script = accessible | {"input": None}
        for s in statements:
            kind = s.token.text
            if kind == "op":
                continue
            if kind != "export" and (s.name in script or s.name in reserved):
                raise s.token.error(f"name already defined: {s.name}")
            check_body(s.expr, script | dict.fromkeys(s.params), callables)
            if kind != "export":
                script[s.name] = (len(s.params),len(s.params)) if kind == "fn" else None
    except RecursionError as exc:
        raise PhotoError("operator expression is nested too deeply") from exc
    return Program(source, statements, operators)
