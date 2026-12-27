"""Authoritative tree interpreter. None means Missing. The compiled VM must match this exactly."""

from __future__ import annotations

from collections.abc import Callable

from .grammar import DIV_EPSILON, VALUE_LIMIT, Tree

Value = float | bool | None


def _bounded(x: float) -> float:
    return max(-VALUE_LIMIT, min(VALUE_LIMIT, x))


def evaluate(tree: Tree, lookup: Callable[[str], float | None]) -> Value:
    op = tree[0]
    if op == "feat":
        return lookup(tree[1])
    if op == "const":
        return float(tree[2])
    args = [evaluate(c, lookup) for c in tree[1:]]
    # Logic with a Missing operand is decided only if the other operand settles it.
    if op == "and":
        return False if False in args else None if None in args else True
    if op == "or":
        return True if True in args else None if None in args else False
    if op == "if":
        return None if args[0] is None else args[1] if args[0] else args[2]
    if any(a is None for a in args):
        return None
    a = args[0]
    assert a is not None
    if op == "not":
        return not a
    if op == "abs":
        return abs(a)
    if op == "neg":
        return -a
    if op == "center":
        return a - 0.5
    if op == "clip01":
        return min(1.0, max(0.0, a))
    b = args[1]
    assert b is not None
    if op == "add":
        return _bounded(a + b)
    if op == "sub":
        return _bounded(a - b)
    if op == "mul":
        return _bounded(a * b)
    if op == "div":
        return None if abs(b) < DIV_EPSILON else _bounded(a / b)
    if op == "min":
        return min(a, b)
    if op == "max":
        return max(a, b)
    if op == "gt":
        return a > b
    if op == "lt":
        return a < b
    raise AssertionError(op)
