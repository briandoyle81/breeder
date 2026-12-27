"""Random generation, crossover and mutation. All output is valid by construction or by check."""

from __future__ import annotations

import random
from collections.abc import Iterator

from .grammar import (
    FEATURE_BY_NAME,
    FEATURES,
    HOLDINGS,
    REBALANCE_PERIODS,
    ROLE_TYPES,
    ROLES,
    SIGNATURES,
    Genome,
    GenomeError,
    Tree,
    children,
    const,
    tree_type,
)

Path = tuple[int, ...]

_PRODUCERS: dict[str, list[tuple[str, tuple[str, ...]]]] = {"B": [], "R": [], "U": []}
for _op, _sigs in SIGNATURES.items():
    for _args, _out in _sigs.items():
        _PRODUCERS[_out].append((_op, _args))
_FEATURES_OF = {t: [f for f in FEATURES if f.type == t] for t in ("R", "U")}


def _terminal(kind: str, rng: random.Random) -> Tree:
    if rng.random() < 0.75:
        return ("feat", rng.choice(_FEATURES_OF[kind]).name)
    low, high = (-0.5, 0.5) if kind == "R" else (0.0, 1.0)
    return const(kind, rng.uniform(low, high))


def _comparison(rng: random.Random) -> Tree:
    feature = rng.choice(_FEATURES_OF[rng.choice("RU")])
    threshold = const(feature.type, rng.uniform(feature.low, feature.high))
    return (rng.choice(("gt", "lt")), ("feat", feature.name), threshold)


def random_tree(kind: str, max_depth: int, rng: random.Random) -> Tree:
    if kind == "B":
        if max_depth <= 2 or rng.random() < 0.5:
            return _comparison(rng)
    elif max_depth <= 1 or rng.random() < 0.35:
        return _terminal(kind, rng)
    # A boolean argument needs two levels, so skip such operators when there is no room.
    options = [p for p in _PRODUCERS[kind] if max_depth > 2 or "B" not in p[1]]
    op, args = rng.choice(options)
    return (op, *(random_tree(a, max_depth - 1, rng) for a in args))


def random_genome(rng: random.Random) -> Genome:
    while True:
        trees = {r: random_tree(ROLE_TYPES[r], rng.randint(2, 5), rng) for r in ROLES}
        period, holdings = rng.choice(REBALANCE_PERIODS), rng.choice(HOLDINGS)
        try:
            return Genome(**trees, rebalance_period=period, max_holdings=holdings)
        except GenomeError:  # only possible for an oversized tree
            continue


def walk(tree: Tree, path: Path = ()) -> Iterator[tuple[Path, Tree]]:
    yield path, tree
    for i, child in enumerate(children(tree)):
        yield from walk(child, (*path, i + 1))


def replace_at(tree: Tree, path: Path, new: Tree) -> Tree:
    if not path:
        return new
    i = path[0]
    return (*tree[:i], replace_at(tree[i], path[1:], new), *tree[i + 1 :])


def _swap_subtrees(a: Tree, b: Tree, rng: random.Random) -> tuple[Tree, Tree]:
    path_a, sub_a = rng.choice(list(walk(a)))
    kind = tree_type(sub_a)
    matches = [(p, s) for p, s in walk(b) if tree_type(s) == kind]
    if not matches:
        return a, b
    path_b, sub_b = rng.choice(matches)
    return replace_at(a, path_a, sub_b), replace_at(b, path_b, sub_a)


def _with(genome: Genome, **changes: object) -> Genome:
    fields: dict[str, object] = {r: genome.tree(r) for r in ROLES}
    fields |= {"rebalance_period": genome.rebalance_period, "max_holdings": genome.max_holdings}
    return Genome(**(fields | changes))  # type: ignore[arg-type]


def crossover(
    a: Genome, b: Genome, rng: random.Random, attempts: int = 20
) -> tuple[Genome, Genome]:
    """Reciprocal exchange. Each role is kept, swapped whole, or has one subtree exchanged.

    Retries when a child is oversized or merely copies a parent. If every attempt fails, the last
    valid pair (possibly the parents) is returned and the caller records the duplicate.
    """
    best = (a, b)
    for _ in range(attempts):
        left: dict[str, object] = {}
        right: dict[str, object] = {}
        for role in ROLES:
            x, y = a.tree(role), b.tree(role)
            action = rng.randrange(3)
            if action == 1:
                x, y = y, x
            elif action == 2:
                x, y = _swap_subtrees(x, y, rng)
            left[role], right[role] = x, y
        for name in ("rebalance_period", "max_holdings"):
            x, y = getattr(a, name), getattr(b, name)
            left[name], right[name] = (y, x) if rng.random() < 0.5 else (x, y)
        try:
            pair = (Genome(**left), Genome(**right))  # type: ignore[arg-type]
        except GenomeError:
            continue
        best = pair
        if not {pair[0].id, pair[1].id} & {a.id, b.id}:
            return pair
    return best


def _mutate_once(genome: Genome, rng: random.Random) -> tuple[Genome, str]:
    kind = rng.choice(("subtree", "operator", "feature", "lookback", "threshold", "hoist", "param"))
    if kind == "param":
        if rng.random() < 0.5:
            return _with(genome, rebalance_period=rng.choice(REBALANCE_PERIODS)), kind
        return _with(genome, max_holdings=rng.choice(HOLDINGS)), kind
    role = rng.choice(ROLES)
    tree = genome.tree(role)
    nodes = list(walk(tree))
    if kind == "threshold":
        nodes = [(p, s) for p, s in nodes if s[0] == "const"]
    elif kind in ("feature", "lookback"):
        nodes = [(p, s) for p, s in nodes if s[0] == "feat"]
    elif kind in ("operator", "hoist"):
        nodes = [(p, s) for p, s in nodes if children(s)]
    if not nodes:
        return genome, kind
    path, node = rng.choice(nodes)
    out = tree_type(node)
    new = node
    if kind == "subtree":
        new = random_tree(out, rng.randint(2, 4), rng)
    elif kind == "threshold":
        new = const(out, node[2] + rng.gauss(0.0, max(0.02, abs(node[2]) * 0.25)))
    elif kind == "feature":
        new = ("feat", rng.choice(_FEATURES_OF[out]).name)
    elif kind == "lookback":
        family = FEATURE_BY_NAME[node[1]].family
        new = ("feat", rng.choice([f for f in FEATURES if f.family == family]).name)
    elif kind == "operator":
        args = tuple(tree_type(c) for c in children(node))
        new = (rng.choice([o for o, a in _PRODUCERS[out] if a == args]), *children(node))
    elif kind == "hoist":
        same = [c for c in children(node) if tree_type(c) == out]
        new = rng.choice(same) if same else node
    return _with(genome, **{role: replace_at(tree, path, new)}), kind


def mutate(genome: Genome, rng: random.Random, attempts: int = 20) -> tuple[Genome, str]:
    """Return a changed genome and the operator used, or the original and "failed"."""
    for _ in range(attempts):
        try:
            changed, kind = _mutate_once(genome, rng)
        except GenomeError:
            continue
        if changed.id != genome.id:
            return changed, kind
    return genome, "failed"
