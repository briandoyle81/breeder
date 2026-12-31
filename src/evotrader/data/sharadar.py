"""Build a market snapshot from Sharadar's `stocks`, `actions` and `tickers` CSV files.

Sharadar's open/high/low/close/volume and dividend amounts are adjusted for *later* splits, which
would leak the future. closeunadj / close recovers the raw values. closeadj is used only to audit
the result, never as an input.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from numpy.typing import NDArray

from ..sim.calendar import settlement_lag, us_sessions
from ..sim.features import average_dollar_volume, compute_features
from ..sim.market import MICRO, Market, MarketError, one_slot_each

COMMON = (
    "Domestic Common Stock",
    "Domestic Common Stock Primary Class",
    "Domestic Common Stock Secondary Class",
)
# Holders of an acquired company receive roughly its last price. Every other ending is treated as
# a failure and paid the last price less a haircut (ADR E9).
ACQUIRED = {"acquisitionby", "mergerto", "acquisitioncash", "acquisitionstock"}
ENDINGS = ACQUIRED | {
    "bankruptcyliquidation",
    "regulatorydelisting",
    "voluntarydelisting",
    "delisted",
}


@dataclass(frozen=True)
class IngestRules:
    last_date: int  # yyyymmdd; nothing later is read
    top: int  # universe: this many stocks by trailing dollar volume, chosen daily
    min_price: float  # raw closing price needed to be in the universe
    failure_haircut: float  # share of the last price lost when a company fails

    def __post_init__(self) -> None:
        if self.top < 1 or self.min_price < 0 or not 0 <= self.failure_haircut <= 1:
            raise ValueError("invalid ingest rules")


def _universe(
    close: NDArray[np.int64], adv: NDArray[np.int64], valid: NDArray[np.bool_], rules: IngestRules
) -> NDArray[np.bool_]:
    out = np.zeros_like(valid)
    for t in range(len(close)):
        ok = np.flatnonzero(valid[t] & (adv[t] > 0) & (close[t] >= rules.min_price * MICRO))
        best = ok[np.argsort(-adv[t, ok], kind="stable")[: rules.top]]
        out[t, best] = True
    return out


def ingest(source: Path, rules: IngestRules) -> tuple[Market, dict[str, Any]]:
    db = duckdb.connect()
    for table in ("stocks", "actions", "tickers"):
        path = source / f"{table}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        db.read_csv(str(path), header=True, all_varchar=True).create_view(f"raw_{table}")
    last = f"{rules.last_date:08d}"
    last = f"{last[:4]}-{last[4:6]}-{last[6:]}"
    db.execute(
        """
        CREATE TABLE security AS
        SELECT row_number() OVER (ORDER BY CAST(permaticker AS BIGINT)) - 1 AS i, permaticker,
               ticker, isdelisted = 'Y' AS ended, CAST(lastpricedate AS DATE) AS last_price
        FROM raw_tickers WHERE "table" = 'stocks' AND category IN (SELECT unnest(?))
        """,
        [list(COMMON)],
    )
    db.execute(
        """
        CREATE TABLE bar AS
        SELECT s.i, CAST(strftime(CAST(b.date AS DATE), '%Y%m%d') AS BIGINT) AS day,
               CAST(b.open AS DOUBLE) AS o, CAST(b.high AS DOUBLE) AS h, CAST(b.low AS DOUBLE) AS l,
               CAST(b.close AS DOUBLE) AS c, CAST(b.volume AS DOUBLE) AS v,
               CAST(b.closeadj AS DOUBLE) AS adj, CAST(b.closeunadj AS DOUBLE) AS raw
        FROM raw_stocks b JOIN security s USING (ticker)
        WHERE CAST(b.date AS DATE) <= CAST(? AS DATE)
        """,
        [last],
    )
    doubled = db.execute("SELECT COUNT(*) - COUNT(DISTINCT (i, day)) FROM bar").fetchone()
    if doubled is None or doubled[0]:
        raise MarketError("duplicate price rows")
    span = db.execute("SELECT MIN(day), MAX(day), COUNT(*) FROM bar").fetchone()
    if span is None or not span[2]:
        raise MarketError("no price rows for US common stocks in this period")
    first_day, last_day, rows = str(span[0]), str(span[1]), int(span[2])
    dates = us_sessions(
        f"{first_day[:4]}-{first_day[4:6]}-{first_day[6:]}",
        f"{last_day[:4]}-{last_day[4:6]}-{last_day[6:]}",
    )
    b = db.execute("SELECT * FROM bar").fetchnumpy()
    day, i = np.asarray(b["day"]), np.asarray(b["i"])
    t = np.minimum(np.searchsorted(dates, day), len(dates) - 1)
    on_session = dates[t] == day
    o, h, low, c, v, adj, raw = (
        np.ma.filled(np.ma.asarray(b[k], dtype=np.float64), np.nan)
        for k in ("o", "h", "l", "c", "v", "adj", "raw")
    )
    del b  # these arrays run to tens of millions of rows; free each as soon as possible
    db.execute("DROP TABLE bar")
    priced = (o > 0) & (c > 0) & (raw > 0) & (v > 0)
    slack = 1e-6 * h + 0.002  # published prices are rounded
    ordered = (low <= np.minimum(o, c) + slack) & (h >= np.maximum(o, c) - slack)
    good = on_session & priced & ordered
    audit: dict[str, Any] = {
        "rules": asdict(rules),
        "first_date": int(dates[0]),
        "last_date": int(dates[-1]),
        "price_rows": rows,
        "rows_not_on_a_session": int((~on_session).sum()),
        "rows_without_price_or_volume": int((on_session & ~priced).sum()),
        "rows_with_impossible_prices": int((on_session & priced & ~ordered).sum()),
    }

    # First pass: every common stock, only what is needed to choose the universe.
    total = int(db.execute("SELECT COUNT(*) FROM security").fetchall()[0][0])
    used = np.zeros(total, np.bool_)
    del day, h, low, on_session, priced, ordered, slack
    t, i, o, c, v, adj, raw = (x[good] for x in (t, i, o, c, v, adj, raw))
    factor = raw / c  # splits after this date, which c, o, v and dividends are adjusted for
    shape = (len(dates), total)
    all_close = np.zeros(shape, np.int64)
    all_close[t, i] = np.rint(raw * MICRO).astype(np.int64)
    all_volume = np.zeros(shape, np.int64)
    all_volume[t, i] = np.rint(v / factor).astype(np.int64)
    del c, v, raw, good
    all_adv = np.empty(shape, np.int64)
    for a in range(0, total, 1000):  # in pieces, to bound memory
        part = slice(a, a + 1000)
        all_adv[:, part] = average_dollar_volume(all_close[:, part], all_volume[:, part])
    member = _universe(all_close, all_adv, all_close > 0, rules)
    used = member.any(axis=0)
    if not used.any():
        raise MarketError("no stock ever qualifies for the universe")

    # Second pass: only stocks that were in the universe at some point.
    keep = np.flatnonzero(used)
    column = np.full(total, -1)
    column[keep] = np.arange(len(keep))
    close, volume, adv = all_close[:, keep], all_volume[:, keep], all_adv[:, keep]
    eligible = member[:, keep]
    del all_close, all_volume, all_adv, member
    mine = used[i]
    t, i, o, adj, factor = t[mine], column[i[mine]], o[mine], adj[mine], factor[mine]
    shape = close.shape
    valid = close > 0
    open_ = np.zeros(shape, np.int64)
    open_[t, i] = np.maximum(1, np.rint(o * factor * MICRO)).astype(np.int64)
    later_splits = np.full(shape, np.nan)
    later_splits[t, i] = factor
    published = np.full(shape, np.nan)
    published[t, i] = adj

    num, den = np.ones(shape, np.int64), np.ones(shape, np.int64)
    dividend = np.zeros(shape, np.int64)
    endings: dict[int, set[str]] = {}
    skipped: Counter[str] = Counter()
    actions = db.execute(
        """
        SELECT s.i, CAST(strftime(CAST(a.date AS DATE), '%Y%m%d') AS BIGINT), a.action,
               TRY_CAST(a.value AS DOUBLE)
        FROM raw_actions a JOIN security s USING (ticker)
        WHERE CAST(a.date AS DATE) <= CAST(? AS DATE)
        ORDER BY ALL
        """,
        [last],
    ).fetchall()
    for security, when, action, value in actions:
        k = int(column[security])
        if k < 0:
            continue
        if action in ENDINGS:
            endings.setdefault(k, set()).add(action)
        if action not in ("split", "dividend", "spinoffdividend"):
            continue
        s = int(np.searchsorted(dates, when))
        bars = np.flatnonzero(valid[s:, k])
        if value is None or value <= 0 or not len(bars) or when < dates[0]:
            skipped[action] += 1
            continue
        if action == "split":
            ratio = Fraction(value).limit_denominator(10_000)
            if ratio <= 0:
                raise MarketError(f"impossible split ratio {value}")
            both = Fraction(int(num[s, k]), int(den[s, k])) * ratio
            num[s, k], den[s, k] = both.numerator, both.denominator
        else:  # a spun-off company is treated as its cash value
            dividend[s, k] += round(value * later_splits[s + bars[0], k] * MICRO)

    names = db.execute(
        "SELECT permaticker, ticker, ended, CAST(strftime(last_price, '%Y%m%d') AS BIGINT) "
        "FROM security ORDER BY i"
    ).fetchall()
    n = len(keep)
    delist_session = np.full(n, -1, np.int64)
    delist_value = np.zeros(n, np.int64)
    fates: Counter[str] = Counter()
    for k in range(n):
        _, _, ended, final = names[keep[k]]
        if not ended or final > rules.last_date:  # later endings are unknown at the cutoff
            continue
        bar = int(np.flatnonzero(valid[:, k])[-1])
        if bar + 1 >= len(dates):
            continue
        acquired = bool(endings.get(k, set()) & ACQUIRED)
        fates["acquired" if acquired else "failed or other"] += 1
        delist_session[k] = bar + 1
        paid = 1.0 if acquired else 1.0 - rules.failure_haircut
        delist_value[k] = int(close[bar, k] * paid)

    features = compute_features(close, valid, eligible, volume, num, den, dividend)
    market = Market(
        dates=dates,
        ids=np.array([f"{names[j][1]}#{names[j][0]}" for j in keep]),
        open=open_,
        close=close,
        valid=valid,
        eligible=eligible,
        adv_usd=adv,
        split_num=num,
        split_den=den,
        dividend=dividend,
        delist_session=delist_session,
        delist_value=delist_value,
        settle_lag=settlement_lag(dates),
        features=features,
        slot=one_slot_each(len(dates), n),
    )
    market.check()
    audit |= {
        "common_stocks_seen": total,
        "stocks_ever_in_universe": n,
        "splits": int((num != den).sum()),
        "dividends": int((dividend > 0).sum()),
        "actions_skipped": dict(skipped),
        "endings": dict(fates),
        "universe_by_year": {
            str(y): round(float(eligible[dates // 10_000 == y].sum(axis=1).mean()), 1)
            for y in np.unique(dates // 10_000)
        },
        **_reconcile(market, published),
    }
    return market, audit


def _reconcile(m: Market, published: NDArray[np.float64]) -> dict[str, Any]:
    """Compare our daily total returns with the vendor's fully adjusted series."""
    checked, suspicious = 0, 0
    worst: list[tuple[float, str, int, float, float]] = []
    for k in range(m.instruments):
        bars = np.flatnonzero(m.valid[:, k])
        a, b = bars[:-1], bars[1:]
        near = b == a + 1  # skip gaps, where actions between bars would be missed
        a, b = a[near], b[near]
        ours = (m.close[b, k] + m.dividend[b, k]) * (m.split_num[b, k] / m.split_den[b, k])
        ours = ours / m.close[a, k] - 1.0
        theirs = published[b, k] / published[a, k] - 1.0
        # Adjusted prices are rounded to $0.001, which matters for very low adjusted prices.
        noise = 0.002 / np.minimum(published[a, k], published[b, k])
        gap = np.abs(ours - theirs)
        bad = np.flatnonzero(gap > 0.005 + noise)
        checked += len(b)
        suspicious += int((np.abs(ours) > 1.0).sum())
        worst += [
            (float(gap[j]), str(m.ids[k]), int(m.dates[b[j]]), float(ours[j]), float(theirs[j]))
            for j in bad
        ]
    worst.sort(reverse=True)
    return {
        "returns_checked": checked,
        "returns_that_disagree_with_vendor": len(worst),
        "largest_disagreements": [
            {"id": w[1], "date": w[2], "ours": round(w[3], 4), "vendor": round(w[4], 4)}
            for w in worst[:10]
        ],
        "daily_gains_over_100_percent": suspicious,
    }
