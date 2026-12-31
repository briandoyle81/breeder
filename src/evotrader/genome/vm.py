"""Compile trees to postfix code and run it over many instruments at once with Numba.

Missing is NaN; booleans are 0.0 / 1.0 / NaN.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from numba import njit
from numpy.typing import NDArray

from .grammar import (
    DIV_EPSILON,
    FEATURE_INDEX,
    MAX_DEPTH,
    MAX_NODES,
    OPTION_RULES,
    ROLES,
    SIGNATURES,
    SNAPSHOT_FEATURES,
    VALUE_LIMIT,
    Genome,
    Tree,
)

N_MARKET = len(SNAPSHOT_FEATURES)
STACK = 2 * MAX_DEPTH
FEAT, CONST = 0, 1
OPCODES = {op: i + 2 for i, op in enumerate(SIGNATURES)}
ADD, SUB, MIN, MAX, MUL, DIV, ABS, NEG, CENTER, CLIP, GT, LT, AND, OR, NOT, IF = range(2, 18)
assert [OPCODES[o] for o in ("add", "clip01", "gt", "if")] == [ADD, CLIP, GT, IF]


class Program(NamedTuple):
    op: NDArray[np.int64]  # [role, step]
    arg: NDArray[np.int64]
    val: NDArray[np.float64]
    length: NDArray[np.int64]


def compile_genome(genome: Genome) -> Program:
    rows = len(ROLES) + len(OPTION_RULES)
    op = np.zeros((rows, MAX_NODES), np.int64)
    arg = np.zeros((rows, MAX_NODES), np.int64)
    val = np.zeros((rows, MAX_NODES), np.float64)
    length = np.zeros(rows, np.int64)

    def emit(r: int, tree: Tree) -> None:
        if tree[0] == "feat":
            code, a, v = FEAT, FEATURE_INDEX[tree[1]], 0.0
        elif tree[0] == "const":
            code, a, v = CONST, 0, tree[2]
        else:
            for child in tree[1:]:
                emit(r, child)
            code, a, v = OPCODES[tree[0]], 0, 0.0
        n = length[r]
        op[r, n], arg[r, n], val[r, n] = code, a, v
        length[r] += 1

    for r, role in enumerate(ROLES):
        emit(r, genome.tree(role))
    if genome.options:
        for k, name in enumerate(OPTION_RULES):
            emit(len(ROLES) + k, getattr(genome.options, name))
    return Program(op, arg, val, length)


@njit(cache=True)
def run(
    op: Any,
    arg: Any,
    val: Any,
    length: int,
    feats: Any,
    slot: Any,
    state: Any,
    idx: Any,
    n: int,
    st: Any,
) -> None:
    """Evaluate one tree for instruments idx[:n]; the result is left in st[0, :n]."""
    sp = 0
    for k in range(length):
        c = op[k]
        if c == FEAT:
            f = arg[k]
            if f < N_MARKET:
                for j in range(n):
                    st[sp, j] = feats[f, slot[idx[j]]]
            else:
                for j in range(n):
                    st[sp, j] = state[f - N_MARKET, idx[j]]
            sp += 1
            continue
        if c == CONST:
            st[sp, :n] = val[k]
            sp += 1
            continue
        if c == IF:
            sp -= 2
            a, b, d = st[sp - 1], st[sp], st[sp + 1]
            for j in range(n):
                a[j] = np.nan if a[j] != a[j] else (b[j] if a[j] != 0.0 else d[j])
            continue
        if c in (ABS, NEG, CENTER, CLIP, NOT):
            a = st[sp - 1]
            for j in range(n):
                x = a[j]
                if c == ABS:
                    a[j] = abs(x)
                elif c == NEG:
                    a[j] = -x
                elif c == CENTER:
                    a[j] = x - 0.5
                elif c == NOT:
                    a[j] = 1.0 - x
                elif x < 0.0:
                    a[j] = 0.0
                elif x > 1.0:
                    a[j] = 1.0
            continue
        sp -= 1
        a, b = st[sp - 1], st[sp]
        if c == AND:
            for j in range(n):
                x, y = a[j], b[j]
                a[j] = 0.0 if (x == 0.0 or y == 0.0) else x * y
        elif c == OR:
            for j in range(n):
                x, y = a[j], b[j]
                a[j] = 1.0 if (x == 1.0 or y == 1.0) else x + y
        elif c == GT:
            for j in range(n):
                x, y = a[j], b[j]
                a[j] = np.nan if (x != x or y != y) else (1.0 if x > y else 0.0)
        elif c == LT:
            for j in range(n):
                x, y = a[j], b[j]
                a[j] = np.nan if (x != x or y != y) else (1.0 if x < y else 0.0)
        elif c == MIN:
            for j in range(n):
                x, y = a[j], b[j]
                a[j] = np.nan if (x != x or y != y) else (y if y < x else x)
        elif c == MAX:
            for j in range(n):
                x, y = a[j], b[j]
                a[j] = np.nan if (x != x or y != y) else (y if y > x else x)
        else:
            for j in range(n):
                x, y = a[j], b[j]
                if c == ADD:
                    z = x + y
                elif c == SUB:
                    z = x - y
                elif c == MUL:
                    z = x * y
                elif abs(y) < DIV_EPSILON:
                    z = np.nan
                else:
                    z = x / y
                if z > VALUE_LIMIT:
                    z = VALUE_LIMIT
                elif z < -VALUE_LIMIT:
                    z = -VALUE_LIMIT
                a[j] = z
