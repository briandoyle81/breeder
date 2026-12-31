"""Add company fundamentals to an existing price snapshot.

Only Sharadar's as-reported rows are used (ARQ: one quarter, ART: trailing twelve months). The MR
rows hold later restatements and would leak the future. A filing is first used at the close of the
session after its filing date.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from numpy.typing import NDArray

from ..genome.grammar import FUNDAMENTAL_FEATURES, MARKET_FEATURES, SNAPSHOT_FEATURES, VALUE_LIMIT
from ..sim.market import MICRO, Market, load_market, save_market

F64 = NDArray[np.float64]
Row = dict[str, float]
ITEMS = (
    "revenue", "netinccmn", "equity", "assets", "debt", "ncfo", "fcf", "gp", "ebit", "ev",
    "marketcap", "sharesbas", "cashneq", "intexp", "currentratio", "rnd", "ncfdiv", "ncfcommon",
)  # fmt: skip
RECENT = 260  # sessions; signals are stored for stocks that were in the universe this recently
STALE_DAYS = 200  # a company that stops filing has no usable fundamentals after this
MIN_DELAY = 15  # days from period end; the few faster filings are probably wrong dates
NAN = float("nan")
# Divided by today's market value (or by enterprise value), so they move with the price.
PER_VALUE = ("earnings_yield", "book_yield", "sales_yield", "fcf_yield", "dividend_yield",
             "payout_yield")  # fmt: skip


def _over(a: float, b: float) -> float:
    return a / b if b > 0 else NAN  # also Missing when b is NaN


def _before(filed: dict[int, Row], period: int, days: int) -> Row:
    """The report for the period that ended `days` earlier, as known so far."""
    near = [p for p in filed if abs(period - days - p) <= 20]
    return filed[min(near, key=lambda p: abs(period - days - p))] if near else {}


def describe(year: dict[int, Row], quarter: dict[int, Row]) -> dict[str, float]:
    """Everything about a company that does not depend on today's price.

    `year` and `quarter` map a period's end (in days) to the latest report filed for it so far.
    """
    period = max(year)

    def get(row: Row, item: str) -> float:
        return row.get(item, NAN)

    def ratios(row: Row) -> dict[str, float]:
        assets, revenue = get(row, "assets"), get(row, "revenue")
        return {
            "roa": _over(get(row, "netinccmn"), assets),
            "gross_margin": _over(get(row, "gp"), revenue),
            "operating_margin": _over(get(row, "ebit"), revenue),
            "asset_turnover": _over(revenue, assets),
            "debt_assets": _over(get(row, "debt"), assets),
        }

    def growth(new: Row, old: Row, item: str) -> float:
        return _over(get(new, item), get(old, item)) - 1.0

    now, ago = year[period], _before(year, period, 365)
    a, b = ratios(now), ratios(ago)
    last = _before(year, period, 91)
    q_period = max(quarter, default=0)
    q = quarter.get(q_period, {})
    q_ago = _before(quarter, q_period, 365)
    assets, interest = get(now, "assets"), get(now, "intexp")
    sales_growth = growth(now, ago, "revenue")
    out = {
        **a,
        "roe": _over(get(now, "netinccmn"), get(now, "equity")),
        "gross_profitability": _over(get(now, "gp"), assets),
        "accruals": _over(get(now, "netinccmn") - get(now, "ncfo"), assets),
        "rnd": _over(get(now, "rnd"), get(now, "revenue")),
        "current_ratio": get(now, "currentratio"),
        "interest_cover": float(np.clip(get(now, "ebit") / interest, -100, 100))
        if interest > 0
        else 100.0 + 0.0 * interest,  # no interest to pay; Missing stays Missing
        "cash": _over(get(now, "cashneq"), assets),
        "sales_growth": sales_growth,
        "earnings_change": _over(get(now, "netinccmn") - get(ago, "netinccmn"), assets),
        "fcf_change": _over(get(now, "fcf") - get(ago, "fcf"), assets),
        "gross_margin_change": a["gross_margin"] - b["gross_margin"],
        "operating_margin_change": a["operating_margin"] - b["operating_margin"],
        "asset_growth": growth(now, ago, "assets"),
        "share_growth": growth(now, ago, "sharesbas"),
        "debt_change": a["debt_assets"] - b["debt_assets"],
        "quarter_sales_growth": growth(q, q_ago, "revenue"),
        "quarter_earnings_change": _over(
            get(q, "netinccmn") - get(q_ago, "netinccmn"), get(q, "assets")
        ),
        "sales_acceleration": sales_growth
        - growth(last, _before(year, period - 91, 365), "revenue"),
    }
    # Piotroski's nine yes/no checks, as the share passed of those that can be computed.
    checks = [
        (a["roa"], 0.0),
        (get(now, "ncfo"), 0.0),
        (a["roa"], b["roa"]),
        (get(now, "ncfo"), get(now, "netinccmn")),
        (-out["debt_change"], -1e-9),
        (get(now, "currentratio"), get(ago, "currentratio")),
        (-out["share_growth"], -1e-3),
        (a["gross_margin"], b["gross_margin"]),
        (a["asset_turnover"], b["asset_turnover"]),
    ]
    known = [x > y for x, y in checks if x == x and y == y]
    out["quality_score"] = sum(known) / len(known) if len(known) >= 7 else NAN
    # Amounts to be divided by today's value of the company.
    out |= {
        "earnings_yield": get(now, "netinccmn"),
        "book_yield": get(now, "equity"),
        "sales_yield": get(now, "revenue"),
        "fcf_yield": get(now, "fcf"),
        "dividend_yield": -get(now, "ncfdiv"),
        "payout_yield": -get(now, "ncfdiv") - get(now, "ncfcommon"),
        "ebit_yield": get(now, "ebit"),
    }
    return out


def average_rank(x: F64, mask: NDArray[np.bool_]) -> F64:
    """Rank in 0..1 along the last axis among members with a value. Equal values share a rank."""
    out = np.full_like(x, np.nan)
    for t in range(len(x)):
        idx = np.flatnonzero(mask[t] & ~np.isnan(x[t]))
        if len(idx) > 1:
            _, group, count = np.unique(x[t, idx], return_inverse=True, return_counts=True)
            below = np.cumsum(count) - count
            out[t, idx] = (below + (count - 1) / 2)[group] / (len(idx) - 1)
    return out


def recent_members(eligible: NDArray[np.bool_]) -> tuple[NDArray[np.int64], NDArray[np.int16]]:
    """Which stocks to store on each session, and each stock's slot there.

    Runs last at most 252 sessions, so whatever a strategy holds was in the universe within that
    time. The last slot is always Missing, and serves everyone who is not stored.
    """
    total = np.cumsum(eligible, axis=0, dtype=np.int32)
    before = np.zeros_like(total)
    before[RECENT:] = total[:-RECENT]
    recent = total > before
    width = int(recent.sum(axis=1).max()) + 1
    members = np.full((len(eligible), width), -1, np.int64)
    slot = np.full(eligible.shape, width - 1, np.int16)
    for t in range(len(eligible)):
        idx = np.flatnonzero(recent[t])
        members[t, : len(idx)] = idx
        slot[t, idx] = np.arange(len(idx))
    return members, slot


def _pack(x: NDArray[Any], members: NDArray[np.int64]) -> NDArray[Any]:
    """[t, i] to [t, slot]."""
    picked = np.take_along_axis(x, np.maximum(members, 0), axis=1)
    return np.where(members >= 0, picked, np.nan)


def _day(yyyymmdd: int) -> int:
    return dt.date(yyyymmdd // 10_000, yyyymmdd // 100 % 100, yyyymmdd % 100).toordinal()


def read_reports(source: Path, tickers: list[str], last_date: int) -> dict[str, NDArray[Any]]:
    """As-reported rows filed up to `last_date`, ordered by stock and filing date, in dollars."""
    db = duckdb.connect()
    db.read_csv(str(source), header=True, all_varchar=True).create_view("raw")
    db.execute("CREATE TABLE stock (i INTEGER, ticker VARCHAR)")
    db.executemany("INSERT INTO stock VALUES (?, ?)", list(enumerate(tickers)))
    free = ("currentratio", "ev", "marketcap", "sharesbas")  # a ratio, a count, or already dollars
    items = ", ".join(
        f"TRY_CAST({c} AS DOUBLE)" + ("" if c in free else " / TRY_CAST(fxusd AS DOUBLE)") + f" {c}"
        for c in ITEMS
    )
    return db.execute(
        f"""
        SELECT i, dimension = 'ART' AS annual, CAST(date AS DATE) - DATE '0001-01-01' + 1 AS filed,
               CAST(reportperiod AS DATE) - DATE '0001-01-01' + 1 AS period, {items}
        FROM raw JOIN stock USING (ticker)
        WHERE dimension IN ('ARQ', 'ART')
          AND CAST(strftime(CAST(date AS DATE), '%Y%m%d') AS BIGINT) <= ?
        ORDER BY i, filed, period, annual
        """,
        [last_date],
    ).fetchnumpy()


def compute_fundamentals(
    market: Market,
    reports: dict[str, NDArray[Any]],
    members: NDArray[np.int64],
    out: NDArray[np.float32],
) -> dict[str, Any]:
    """Fill `out` [session, fundamental feature, slot]. NaN means Missing."""
    days = np.array([_day(int(d)) for d in market.dates])
    n, sessions = market.instruments, market.sessions
    stock, annual, filed, period = (
        np.asarray(reports[k]) for k in ("i", "annual", "filed", "period")
    )
    values = {c: np.ma.filled(np.ma.asarray(reports[c], np.float64), np.nan) for c in ITEMS}
    price = np.where(market.valid, market.close / MICRO, np.nan)
    price *= np.cumprod(market.split_num / market.split_den, axis=0)  # comparable across splits
    facts: list[dict[str, float]] = []
    current = np.full((sessions, n), -1, np.int32)  # which of `facts` applies
    audit = {"filings": 0, "stocks_with_fundamentals": 0, "filings_dated_too_early": 0}
    for k in range(n):
        rows = range(*np.searchsorted(stock, [k, k + 1]))
        if not rows:
            continue
        mine = price[:, k]
        seen = np.maximum.accumulate(np.where(np.isnan(mine), -1, np.arange(sessions)))
        year: dict[int, Row] = {}
        quarter: dict[int, Row] = {}
        found = 0
        for j, r in enumerate(rows):
            known = int(filed[r])
            if known < period[r] + MIN_DELAY:
                audit["filings_dated_too_early"] += 1
                known = int(period[r]) + MIN_DELAY
            (year if annual[r] else quarter)[int(period[r])] = {c: values[c][r] for c in ITEMS}
            if j + 1 < len(rows) and filed[rows[j + 1]] == filed[r]:
                continue  # wait for everything filed that day
            if not year:
                continue
            fact = describe(year, quarter)
            now = year[max(year)]
            # Market value moves with the price from the filing date, when the vendor computed it.
            at = int(np.searchsorted(days, filed[r], side="right")) - 1
            base = float(mine[seen[at]]) if at >= 0 and seen[at] >= 0 else NAN
            fact["value_per_price"] = now["marketcap"] / base if base > 0 else NAN
            fact["net_debt"] = now["ev"] - now["marketcap"]
            fact["known"] = known
            start, stop = np.searchsorted(days, [known, known + STALE_DAYS], side="right")
            current[start:, k] = -1  # replaces the previous filing, even once this one is stale
            current[start:stop, k] = len(facts)
            facts.append(fact)
            found += 1
        audit["stocks_with_fundamentals"] += found > 0
        audit["filings"] += found

    def spread(name: str) -> F64:
        table = np.array([f[name] for f in facts] + [NAN])  # -1 picks the last entry
        spread_out: F64 = table[current]
        return spread_out

    worth = spread("value_per_price") * price
    worth[~(worth > 0)] = np.nan
    whole = worth + spread("net_debt")
    whole[~(whole > 0)] = np.nan
    member = market.eligible & market.valid
    coverage = {}
    for column, f in enumerate(FUNDAMENTAL_FEATURES):
        name = f.name.removeprefix("rank_")
        if name == "size":
            x = worth.copy()
        elif name == "filing_age":
            x = np.minimum((days[:, None] - spread("known")) / 100.0, 1.0)
        else:
            x = spread(name)
            if name in PER_VALUE:
                x /= worth
            elif name == "ebit_yield":
                x /= whole
        x[~np.isfinite(x)] = np.nan
        if f.name.startswith("rank_"):
            x = average_rank(x, member)
        x = np.where(market.valid, np.clip(x, -VALUE_LIMIT, VALUE_LIMIT), np.nan)
        out[:, column] = _pack(x, members)
        coverage[f.name] = round(float(np.mean(~np.isnan(x[member]))), 3)
    return audit | {"share_of_universe_covered": coverage}


def add_fundamentals(source: Path, base: Path, target: Path) -> tuple[str, dict[str, Any]]:
    """Write a new snapshot: `base` plus the fundamental signals."""
    if target.exists():
        raise FileExistsError(f"{target} already exists; snapshots are immutable")
    market = load_market(base)
    split = len(MARKET_FEATURES)
    if market.features.shape[1] != split:
        raise ValueError("the base snapshot must hold price signals only")
    reports = read_reports(
        source, [str(x).rsplit("#", 1)[0] for x in market.ids], int(market.dates[-1])
    )
    scratch = target.with_name(target.name + ".features.npy")
    members, slot = recent_members(np.asarray(market.eligible))
    shape = (market.sessions, len(SNAPSHOT_FEATURES), members.shape[1])
    features = np.lib.format.open_memmap(scratch, "w+", np.float32, shape)
    try:
        audit = compute_fundamentals(market, reports, members, features[:, split:])
        for t in range(market.sessions):
            stored = members[t][members[t] >= 0]
            features[t, :split] = np.nan
            features[t, :split, : len(stored)] = market.features[t][:, stored]
        about = {"source": "sharadar fundamentals", "base": market.snapshot_id, "audit": audit}
        return save_market(replace(market, features=features, slot=slot), target, about), audit
    finally:
        del features
        scratch.unlink()
