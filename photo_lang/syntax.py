"""Lexer and Pratt parser for Photo source. Nodes retain their source positions."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass


class PhotoError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Token:
    text: str
    line: int
    column: int
    kind: str
    offset: int

    def error(self, message: str) -> PhotoError:
        return PhotoError(f"{self.line}:{self.column}: {message}")


@dataclass(frozen=True, slots=True)
class Expr:
    token: Token
    kind: str
    value: object
    args: tuple[Expr, ...] = ()


@dataclass(frozen=True, slots=True)
class Statement:
    token: Token
    name: str
    params: tuple[str, ...]
    expr: Expr
    declaration: str = ""
    description: str = ""


LEXER = re.compile(
    r'(?P<space>[ \t\r]+)|(?P<comment>\#[^\n]*)|(?P<newline>\n)|'
    r'(?P<number>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)|'
    r'(?P<string>"(?:[^"\\\n]|\\[^\n])*")|(?P<name>[A-Za-z_][A-Za-z_0-9]*)|'
    r'(?P<op><=|>=|==|!=|&&|\|\||[-+*/%^<>=!(),;{}\[\]])|(?P<other>.)'
)
POWER = {"||": 1, "&&": 2, "==": 3, "!=": 3, "<": 4, "<=": 4, ">": 4, ">=": 4,
         "+": 5, "-": 5, "*": 6, "/": 6, "%": 6, "^": 8}


def tokenize(source: str):
    if len(source) > 100_000:
        raise PhotoError("program exceeds 100,000 characters")
    line, start, depth = 1, 0, 0
    for match in LEXER.finditer(source):
        value, kind = match.group(), match.lastgroup
        token = Token(value, line, match.start() - start + 1, kind, match.start())
        if kind == "newline":
            if depth == 0:
                yield token
            start, line = match.end(), line + 1
        elif kind not in ("space", "comment"):
            if kind == "other":
                raise token.error(f"unexpected character {value!r}")
            if value in ("(", "["):
                depth += 1
            if value in (")", "]"):
                depth = max(0, depth - 1)
            yield token
    yield Token("", line, len(source) - start + 1, "end", len(source))


class Parser:
    def __init__(self, source: str):
        self.source = source
        self.last_end = 0
        self.tokens = iter(tokenize(source))
        self.current = next(self.tokens)

    def take(self, expected: str | None = None) -> Token:
        token = self.current
        if expected is not None and token.text != expected:
            raise token.error(f"expected {expected!r}, got {token.text!r}")
        if token.kind == "end":
            raise token.error("unexpected end of program")
        self.last_end = token.offset + len(token.text)
        self.current = next(self.tokens)
        return token

    def name(self):
        if self.current.kind != "name" or self.current.text in ("let", "fn", "op", "return", "export"):
            raise self.current.error("expected an identifier")
        return self.take().text

    def separated(self, end, read):
        values = []
        if self.current.text != end:
            values.append(read())
            while self.current.text == ",":
                self.take()
                values.append(read())
        self.take(end)
        return tuple(values)

    def expression(self, minimum=0) -> Expr:
        token = self.take()
        value = token.text
        if token.kind == "number":
            node = Expr(token, "literal", float(value))
        elif token.kind == "string":
            try:
                node = Expr(token, "literal", json.loads(value))
            except ValueError as exc:
                raise token.error("invalid escape in string") from exc
        elif token.kind == "name":
            if self.current.text == "(":
                self.take()
                node = Expr(token, "call", value, self.separated(")", self.expression))
            else:
                node = Expr(token, "name", value)
        elif value == "(":
            node = self.expression()
            self.take(")")
        elif value == "[":
            node = Expr(token, "list", None, self.separated("]", self.expression))
        elif value in ("-", "+", "!"):
            node = Expr(token, "unary", value, (self.expression(7),))
        else:
            raise token.error("expected an expression")
        while POWER.get(self.current.text, -1) >= minimum:
            operator = self.take()
            power = POWER[operator.text]
            right = self.expression(power if operator.text == "^" else power + 1)
            node = Expr(operator, "binary", operator.text, (node, right))
        return node

    def separators(self):
        while self.current.text in ("\n", ";"):
            self.take()

    def block(self):
        start = self.take("{")
        names, expressions = [], []
        self.separators()
        while self.current.text == "let":
            binding = self.take()
            name = self.name()
            if name in names:
                raise binding.error(f"duplicate local name {name!r}")
            self.take("=")
            names.append(name)
            expressions.append(self.expression())
            if self.current.text not in ("\n", ";"):
                raise self.current.error("separate local statements with a newline or ';'")
            self.separators()
        self.take("return")
        expressions.append(self.expression())
        self.separators()
        self.take("}")
        return Expr(start, "block", tuple(names), tuple(expressions))

    def op_text(self, token):
        start = token.offset
        line = self.source.rfind("\n", 0, start)
        previous = self.source.rfind("\n", 0, line) + 1 if line >= 0 else 0
        comment = self.source[previous:line].strip() if line >= 0 else ""
        if not self.source[line+1:start].strip() and comment.startswith("#"):
            return self.source[previous:self.last_end], comment[1:].strip()
        return self.source[start:self.last_end], ""

    def program(self, library=False) -> list[Statement]:
        statements = []
        while self.current.kind != "end":
            if self.current.text in ("\n", ";"):
                self.take()
                continue
            if statements and statements[-1].token.text == "export":
                raise self.current.error("export must be the last statement")
            keyword = self.take()
            name, params = "", ()
            if keyword.text in ("let", "fn", "op"):
                name = self.name()
                if keyword.text in ("fn", "op"):
                    self.take("(")
                    params = self.separated(")", self.name)
                    if len(set(params)) != len(params):
                        raise keyword.error("duplicate function parameter")
                if keyword.text != "let" and self.current.text == "{":
                    expr = self.block()
                else:
                    self.take("=")
                    expr = self.expression()
            elif keyword.text == "export":
                expr = self.expression()
            else:
                raise keyword.error("expected let, fn, op or export")
            extra = self.op_text(keyword) if keyword.text == "op" else ()
            statements.append(Statement(keyword, name, params, expr, *extra))
            if self.current.kind != "end" and self.current.text not in ("\n", ";"):
                raise self.current.error("expected a newline or ';'")
        declarations_only = library and statements and all(s.token.text == "op" for s in statements)
        if not declarations_only and (not statements or statements[-1].token.text != "export"):
            raise self.current.error("program needs a final export expression")
        return statements


def parse(source: str, *, library=False) -> list[Statement]:
    try:
        return Parser(source).program(library)
    except RecursionError as exc:
        raise PhotoError("expression is nested too deeply") from exc
