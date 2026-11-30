"""Tiny, safe arithmetic for spec values: numbers, + - * / ( ), @grid and $var references.

    "@A-300"        grid A minus 300 mm
    "@B+$joint"     grid B plus the variable `joint`
    "(@B+@C)/2"     midway between two grids
"""
from __future__ import annotations

import ast
import math
import operator
import re
from typing import Callable

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_FUNCS = {
    "sin": lambda d: math.sin(math.radians(d)),
    "cos": lambda d: math.cos(math.radians(d)),
    "tan": lambda d: math.tan(math.radians(d)),
    "sqrt": math.sqrt,
    "abs": abs,
}
_REF = re.compile(r"@([A-Za-z0-9_']+(?:\.[0-9]+)?)|\$([A-Za-z_][A-Za-z0-9_]*)")


class SpecError(ValueError):
    """Something in the spec can't be read. The message says what and where."""


def evaluate(expr, grid: Callable[[str], float], var: Callable[[str], float]) -> float:
    if isinstance(expr, bool):
        raise SpecError(f"expected a number, got {expr!r}")
    if isinstance(expr, (int, float)):
        return float(expr)
    if not isinstance(expr, str):
        raise SpecError(f"expected a number or expression, got {expr!r}")
    names: dict[str, float] = {}

    def sub(m: re.Match) -> str:
        key = f"_r{len(names)}"
        names[key] = grid(m.group(1)) if m.group(1) is not None else var(m.group(2))
        return key

    src = _REF.sub(sub, expr.replace(",", ""))
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as e:
        raise SpecError(f"can't read expression {expr!r}") from e

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Name) and n.id in names:
            return names[n.id]
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and len(n.args) == 1:
            return float(_FUNCS[n.func.id](ev(n.args[0])))
        raise SpecError(f"can't read expression {expr!r} (only numbers, + - * / ( ), sin/cos/tan/sqrt/abs, @grid, $var)")

    return ev(tree)
