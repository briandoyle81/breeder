"""Typed strategy language: types, features, operators, validation, canonical identity.

A tree is a nested tuple:
    ("feat", name) | ("const", type, value) | (op, child, ...)

Types: "B" boolean, "R" return-like scalar (0.05 means 5%), "U" unit-scaled scalar (about 0..1).
Every value may also be Missing. Missing is never silently turned into False inside a tree;
only the policy layer converts a Missing root (see ADR E5).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import cached_property
from typing import Any

SCHEMA_VERSION = 1
GRAMMAR_VERSION = "daily-equity-v4"
MAX_NODES = 64
MAX_DEPTH = 8
MAX_JSON_BYTES = 64_000
CONST_DECIMALS = 4
CONST_LIMIT = 10.0
VALUE_LIMIT = 1e6  # arithmetic results are clamped to +/- this
DIV_EPSILON = 1e-9

Tree = tuple[Any, ...]


class GenomeError(ValueError):
    """The genome is malformed or outside the grammar."""


@dataclass(frozen=True)
class Feature:
    name: str
    type: str
    family: str  # features in one family differ only by lookback
    low: float  # range from which random thresholds for this feature are drawn
    high: float
    source: str = "technical"  # or "fundamental"


def _family(prefix: str, lookbacks: tuple[int, ...], t: str, lo: float, hi: float) -> list[Feature]:
    return [Feature(f"{prefix}_{n}", t, prefix, lo, hi) for n in lookbacks]


# Market features, stored in the market tensor in exactly this order.
MARKET_FEATURES: tuple[Feature, ...] = (
    *_family("ret", (1, 5), "R", -0.1, 0.1),
    *_family("mom", (20, 60, 120, 250), "R", -0.4, 0.6),
    *_family("ma_ratio", (10, 50, 200), "R", -0.2, 0.2),
    *_family("vol", (20, 60), "R", 0.1, 0.8),
    *_family("volume_ratio", (5, 20), "R", -0.5, 1.0),
    *_family("rsi", (5, 14), "U", 0.0, 1.0),
    *_family("drawdown", (60, 250), "U", 0.0, 0.6),
    *_family("rank_mom", (20, 60, 120, 250), "U", 0.0, 1.0),
    *_family("rank_vol", (60,), "U", 0.0, 1.0),
    *_family("rank_liquidity", (20,), "U", 0.0, 1.0),
    *_family("market_ret", (20, 120), "R", -0.2, 0.2),
    *_family("market_vol", (20,), "R", 0.05, 0.5),
    *_family("market_breadth", (200,), "U", 0.0, 1.0),
)
# Portfolio-state features, computed by the simulator for each genome.
STATE_FEATURES: tuple[Feature, ...] = (
    Feature("position_weight", "U", "position_weight", 0.0, 0.3),
    Feature("position_age", "U", "position_age", 0.0, 1.0),  # sessions held / 252, capped at 1
    Feature("position_return", "R", "position_return", -0.3, 0.5),
    Feature("cash_fraction", "U", "cash_fraction", 0.0, 1.0),
)


def _company(family: str, names: str) -> list[Feature]:
    """Ranks among the day's universe, 0 for the smallest value and 1 for the largest."""
    return [Feature(f"rank_{n}", "U", family, 0.0, 1.0, "fundamental") for n in names.split()]


def _plain(name: str, family: str, lo: float, hi: float, t: str = "R") -> Feature:
    return Feature(name, t, family, lo, hi, "fundamental")


# Company fundamentals, computed by data/fundamentals.py and stored after the market features.
FUNDAMENTAL_FEATURES: tuple[Feature, ...] = (
    *_company(
        "value",
        "earnings_yield book_yield sales_yield fcf_yield ebit_yield dividend_yield payout_yield",
    ),
    *_company(
        "quality",
        "roe roa gross_profitability gross_margin operating_margin asset_turnover accruals rnd",
    ),
    *_company("safety", "debt_assets current_ratio interest_cover cash"),
    *_company("size", "size"),
    *_company(
        "change",
        "sales_growth earnings_change fcf_change gross_margin_change operating_margin_change "
        "asset_growth share_growth debt_change quarter_sales_growth quarter_earnings_change "
        "sales_acceleration",
    ),
    _plain("quality_score", "quality", 0.0, 1.0, "U"),
    _plain("filing_age", "filing_age", 0.0, 1.0, "U"),  # days since the last filing / 100
    _plain("earnings_yield", "value_level", -0.1, 0.15),
    _plain("fcf_yield", "value_level", -0.1, 0.15),
    _plain("roa", "quality_level", -0.1, 0.2),
    _plain("operating_margin", "quality_level", -0.1, 0.4),
    _plain("debt_assets", "quality_level", 0.0, 0.7),
    _plain("sales_growth", "change_level", -0.2, 0.5),
    _plain("earnings_change", "change_level", -0.1, 0.1),
    _plain("share_growth", "change_level", -0.05, 0.2),
)
SNAPSHOT_FEATURES = MARKET_FEATURES + FUNDAMENTAL_FEATURES  # the market tensor's columns
FEATURES = SNAPSHOT_FEATURES + STATE_FEATURES
FEATURE_INDEX = {f.name: i for i, f in enumerate(FEATURES)}
FEATURE_BY_NAME = {f.name: f for f in FEATURES}

SIGNATURES: dict[str, dict[tuple[str, ...], str]] = {
    "add": {("R", "R"): "R", ("U", "U"): "U"},
    "sub": {("R", "R"): "R", ("U", "U"): "U"},
    "min": {("R", "R"): "R", ("U", "U"): "U"},
    "max": {("R", "R"): "R", ("U", "U"): "U"},
    "mul": {("R", "U"): "R", ("U", "U"): "U"},
    "div": {("R", "R"): "R", ("U", "U"): "R"},
    "abs": {("R",): "R"},
    "neg": {("R",): "R"},
    "center": {("U",): "R"},  # x - 0.5
    "clip01": {("R",): "U", ("U",): "U"},
    "gt": {("R", "R"): "B", ("U", "U"): "B"},
    "lt": {("R", "R"): "B", ("U", "U"): "B"},
    "and": {("B", "B"): "B"},
    "or": {("B", "B"): "B"},
    "not": {("B",): "B"},
    "if": {("B", "R", "R"): "R", ("B", "U", "U"): "U"},
}

# Ranking and sizing each have a technical and a fundamental formula, blended by a weight gene.
ROLE_TYPES = {
    "entry": "B",
    "exit": "B",
    "rank_technical": "R",
    "rank_fundamental": "R",
    "size_technical": "U",
    "size_fundamental": "U",
}
ROLES = tuple(ROLE_TYPES)
ROLE_SOURCES: dict[str, tuple[str, ...]] = {
    "entry": ("technical", "fundamental"),
    "exit": ("technical", "fundamental"),
    "rank_technical": ("technical",),
    "rank_fundamental": ("fundamental",),
    "size_technical": ("technical",),
    "size_fundamental": ("fundamental",),
}
WEIGHTS = tuple(range(0, 101, 10))  # percent of the say that fundamentals have
# Sessions between full re-picks, which also sell what is no longer picked; 0 is never. On every
# other session the sell rule still runs, and empty places are filled.
REBALANCE_PERIODS = (0, 1, 2, 5, 10, 21, 63)
MAX_HOLDINGS = 1000  # the whole universe
# Values that breeding draws from. Below 50, one year's profit is mostly luck (handicap-test.md).
HOLDINGS: tuple[int, ...] = (50, 75, 100, 150, 200, 300, 400, 500, 750, 1000)

# Options: calls sold on shares that are held, puts sold against cash that is set aside.
OPTION_GENES: dict[str, tuple[int, ...]] = {
    "call_cover": (0, 25, 50, 75, 100),  # percent of each holding, in lots of 100 shares
    "put_cash": (0, 10, 20, 30, 50),  # percent of the portfolio kept in cash to back puts
    "call_distance": (2, 5, 10, 15, 20, 30),  # percent above the price
    "put_distance": (0, 2, 5, 10, 15, 20, 30),  # percent below the level chosen by put_level
    "put_level": (0, 60, 250),  # today's price, or the lowest close of this many sessions
    "months": (1, 2, 3, 6),  # to expiration; the same for calls and puts
    "tiers": (1, 2, 3),  # each tier is a month later than the one before ...
    "tier_step": (0, 5, 10),  # ... and this many percent further from the price
    "max_price": (0, 10, 20, 30, 50, 100),  # buy no stock dearer than this, in dollars; 0: any
    "take_profit": (0, 50, 75, 90),  # buy back once this percent of the premium is earned
}
MAX_TIERS = max(OPTION_GENES["tiers"])
MAX_MONTHS = max(OPTION_GENES["months"]) + MAX_TIERS - 1
OPTION_RULES = ("call_when", "put_when")  # checked daily for each holding, like the sell rule


def children(tree: Tree) -> tuple[Tree, ...]:
    return () if tree[0] in ("feat", "const") else tree[1:]


def node_count(tree: Tree) -> int:
    return 1 + sum(node_count(c) for c in children(tree))


def depth(tree: Tree) -> int:
    return 1 + max((depth(c) for c in children(tree)), default=0)


def sources(tree: Tree) -> set[str]:
    """Which kinds of signal a tree uses."""
    if tree[0] == "feat":
        return {FEATURE_BY_NAME[tree[1]].source}
    return set().union(*(sources(c) for c in children(tree)))


def const(kind: str, value: float) -> Tree:
    return ("const", kind, round(float(value), CONST_DECIMALS) + 0.0)  # + 0.0 removes -0.0


def tree_type(tree: Tree) -> str:
    """Return the type of a tree, raising GenomeError if any node is ill-typed."""
    op = tree[0]
    if op == "feat":
        if len(tree) != 2 or tree[1] not in FEATURE_BY_NAME:
            raise GenomeError(f"unknown feature {tree[1:]!r}")
        return FEATURE_BY_NAME[tree[1]].type
    if op == "const":
        if len(tree) != 3 or tree[1] not in ("R", "U") or type(tree[2]) is not float:
            raise GenomeError("malformed constant")
        value = tree[2]
        if not abs(value) <= CONST_LIMIT or value != round(value, CONST_DECIMALS):
            raise GenomeError(f"constant out of range or not canonical: {value!r}")
        return str(tree[1])
    if op not in SIGNATURES:
        raise GenomeError(f"operator not allowed: {op!r}")
    kinds = tuple(tree_type(c) for c in tree[1:])
    if kinds not in SIGNATURES[op]:
        raise GenomeError(f"{op} does not accept {kinds}")
    return SIGNATURES[op][kinds]


def _to_json(tree: Tree) -> dict[str, Any]:
    if tree[0] == "feat":
        return {"feature": tree[1]}
    if tree[0] == "const":
        return {"const": tree[2], "type": tree[1]}
    return {"op": tree[0], "args": [_to_json(c) for c in tree[1:]]}


def _from_json(node: Any, level: int = 1) -> Tree:
    if level > MAX_DEPTH:
        raise GenomeError("tree too deep")
    if not isinstance(node, dict):
        raise GenomeError("tree node must be an object")
    keys = set(node)
    if keys == {"feature"} and isinstance(node["feature"], str):
        return ("feat", node["feature"])
    if keys == {"const", "type"} and type(node["const"]) in (int, float):
        if not abs(node["const"]) <= CONST_LIMIT:
            raise GenomeError("constant out of range")
        return ("const", node["type"], float(node["const"]) + 0.0)
    if keys == {"op", "args"} and isinstance(node["op"], str) and isinstance(node["args"], list):
        if not 1 <= len(node["args"]) <= 3:
            raise GenomeError("wrong number of arguments")
        return (node["op"], *(_from_json(a, level + 1) for a in node["args"]))
    raise GenomeError(f"unexpected tree node keys {sorted(map(str, keys))}")


@dataclass(frozen=True)
class OptionGenes:
    call_when: Tree
    put_when: Tree
    call_cover: int
    put_cash: int
    call_distance: int
    put_distance: int
    put_level: int
    months: int
    tiers: int
    tier_step: int
    max_price: int
    take_profit: int

    def __post_init__(self) -> None:
        for name in OPTION_RULES:
            tree = getattr(self, name)
            if depth(tree) > MAX_DEPTH or node_count(tree) > MAX_NODES:
                raise GenomeError(f"{name} tree exceeds size limits")
            if tree_type(tree) != "B":
                raise GenomeError(f"{name} tree must have type B")
        for name, allowed in OPTION_GENES.items():
            value = getattr(self, name)
            if type(value) is not int or value not in allowed:
                raise GenomeError(f"{name} not allowed")

    def to_json(self) -> dict[str, Any]:
        rules = {name: _to_json(getattr(self, name)) for name in OPTION_RULES}
        return rules | {name: getattr(self, name) for name in OPTION_GENES}

    @staticmethod
    def from_json(body: Any) -> OptionGenes:
        if not isinstance(body, dict) or set(body) != {*OPTION_RULES, *OPTION_GENES}:
            raise GenomeError("options have missing or unexpected fields")
        rules: dict[str, Any] = {name: _from_json(body[name]) for name in OPTION_RULES}
        return OptionGenes(**rules, **{name: body[name] for name in OPTION_GENES})


@dataclass(frozen=True)
class Genome:
    entry: Tree
    exit: Tree
    rank_technical: Tree
    rank_fundamental: Tree
    size_technical: Tree
    size_fundamental: Tree
    rebalance_period: int
    max_holdings: int
    rank_weight: int  # percent of the pick decided by the fundamental formula
    size_weight: int
    options: OptionGenes | None = None  # None: trades stocks only

    def __post_init__(self) -> None:
        for role in ROLES:
            tree = self.tree(role)
            if depth(tree) > MAX_DEPTH or node_count(tree) > MAX_NODES:
                raise GenomeError(f"{role} tree exceeds size limits")
            if tree_type(tree) != ROLE_TYPES[role]:
                raise GenomeError(f"{role} tree must have type {ROLE_TYPES[role]}")
            if not sources(tree) <= set(ROLE_SOURCES[role]):
                raise GenomeError(f"{role} tree uses the wrong kind of signal")
        for weight in (self.rank_weight, self.size_weight):
            if type(weight) is not int or weight not in WEIGHTS:
                raise GenomeError("weight not allowed")
        if type(self.rebalance_period) is not int or self.rebalance_period not in REBALANCE_PERIODS:
            raise GenomeError("rebalance_period not allowed")
        if type(self.max_holdings) is not int or not 1 <= self.max_holdings <= MAX_HOLDINGS:
            raise GenomeError("max_holdings not allowed")
        if self.options is not None and not isinstance(self.options, OptionGenes):
            raise GenomeError("options not allowed")

    def tree(self, role: str) -> Tree:
        tree: Tree = getattr(self, role)
        return tree

    @property
    def nodes(self) -> int:
        rules = [getattr(self.options, name) for name in OPTION_RULES] if self.options else []
        return sum(node_count(t) for t in [*(self.tree(r) for r in ROLES), *rules])

    @cached_property
    def canonical(self) -> str:
        body: dict[str, Any] = {role: _to_json(self.tree(role)) for role in ROLES}
        body |= {
            "schema_version": SCHEMA_VERSION,
            "grammar_version": GRAMMAR_VERSION,
            "rebalance_period_sessions": self.rebalance_period,
            "max_holdings_gene": self.max_holdings,
            "rank_fundamental_weight": self.rank_weight,
            "size_fundamental_weight": self.size_weight,
            "options": self.options.to_json() if self.options else None,
        }
        return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)

    @cached_property
    def id(self) -> str:
        return hashlib.sha256(self.canonical.encode()).hexdigest()

    @staticmethod
    def from_json(text: str) -> Genome:
        if len(text) > MAX_JSON_BYTES:
            raise GenomeError("genome document too large")
        try:
            body = json.loads(text)
        except (ValueError, RecursionError) as exc:
            raise GenomeError("genome is not valid JSON") from exc
        expected = {
            *ROLES,
            "schema_version",
            "grammar_version",
            "rebalance_period_sessions",
            "max_holdings_gene",
            "rank_fundamental_weight",
            "size_fundamental_weight",
            "options",
        }
        if not isinstance(body, dict) or set(body) != expected:
            raise GenomeError("genome has missing or unexpected fields")
        if body["schema_version"] != SCHEMA_VERSION or body["grammar_version"] != GRAMMAR_VERSION:
            raise GenomeError("unsupported schema or grammar version")
        trees = {role: _from_json(body[role]) for role in ROLES}
        return Genome(
            **trees,
            rebalance_period=body["rebalance_period_sessions"],
            max_holdings=body["max_holdings_gene"],
            rank_weight=body["rank_fundamental_weight"],
            size_weight=body["size_fundamental_weight"],
            options=None if body["options"] is None else OptionGenes.from_json(body["options"]),
        )


def show(tree: Tree) -> str:
    """Readable infix form, for reports."""
    op, kids = tree[0], [show(c) for c in children(tree)]
    if op == "feat":
        return str(tree[1])
    if op == "const":
        return f"{tree[2]:g}"
    infix = {"add": "+", "sub": "-", "mul": "*", "div": "/", "gt": ">", "lt": "<"}
    infix |= {"and": "and", "or": "or"}
    if op in infix:
        return f"({kids[0]} {infix[op]} {kids[1]})"
    return f"{op}({', '.join(kids)})"
