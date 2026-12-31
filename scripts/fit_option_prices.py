"""Fit the volatility forecast and smile in sim/options.py, or check them.

uv run python scripts/fit_option_prices.py <market snapshot> fit|check

An option's fair price is what it pays on average once the average rise of stocks is taken out.
Only that one average may be removed: removing each date's average would also remove crashes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from evotrader.genome.grammar import FEATURE_INDEX as F
from evotrader.sim.market import load_market
from evotrader.sim.options import fair_price, forecast_volatility

F64 = NDArray[np.float64]
HORIZONS = {21: 30, 63: 91, 126: 182}  # sessions: calendar days
NAMES = ("vol_20", "vol_60", "market_vol_20", "ret_1")


def sample(path: str, step: int) -> dict[int, F64]:
    """Rows of price, the four signals, volatility that followed, and end price / price."""
    m = load_market(Path(path), verify=False)
    adj = np.cumprod(m.split_num / m.split_den, axis=0)
    price = np.where(m.valid, m.close, np.nan) * adj
    first = int(np.searchsorted(m.dates, 19990104))
    rows: dict[int, list[F64]] = {h: [] for h in HORIZONS}
    for t in range(first, m.sessions - max(HORIZONS), step):
        e = np.flatnonzero(m.eligible[t] & m.valid[t])
        f = np.asarray(m.features[t])[[F[k] for k in NAMES]][:, e]
        path_ = price[t : t + max(HORIZONS) + 1][:, e]
        moves = np.diff(np.log(path_), axis=0) ** 2
        for h in HORIZONS:
            end = path_[h].copy()
            gone = m.delist_session[e]
            dead = (gone > t) & (gone <= t + h)
            end[dead] = m.delist_value[e[dead]] * adj[gone[dead], e[dead]]
            seen = np.isfinite(moves[:h])
            later = np.sqrt(
                252 * np.where(seen, moves[:h], 0).sum(axis=0) / np.maximum(1, seen.sum(axis=0))
            )
            rows[h].append(np.column_stack([m.close[t, e] / 1e6, *f, later, end / path_[0]]))
    out = {}
    for h, parts in rows.items():
        x = np.vstack(parts).astype(float)
        x = x[np.isfinite(x).all(axis=1) & (x[:, 1:4] > 0.03).all(axis=1) & (x[:, 5] > 0)]
        x[:, 6] /= x[:, 6].mean()
        out[h] = x
    return out


def premium(x: F64, strikes: F64, call: bool, days: int, vol: F64, scale: int = 10_000) -> F64:
    """In shares of the stock's price."""
    spot = 100_000_000
    return np.array(
        [
            fair_price(call, spot, int(spot * k), days, v, scale) / spot
            for k, v in zip(strikes, vol, strict=True)
        ]
    )


def paid(x: F64, strikes: F64, call: bool) -> F64:
    result: F64 = np.maximum(0, x[:, 6] - strikes if call else strikes - x[:, 6])
    return result


def fit(data: dict[int, F64]) -> None:
    from math import erfc, sqrt

    normal = np.vectorize(lambda v: 0.5 * erfc(-v / sqrt(2)))
    x = np.vstack([data[21], data[63]])
    down, up = np.maximum(0, -x[:, 4]), np.maximum(0, x[:, 4])
    terms = np.column_stack([np.ones(len(x)), np.log(x[:, 1:4]), down, up])
    c, *_ = np.linalg.lstsq(terms, np.log(x[:, 5]), rcond=None)
    print("constant, vol_20, vol_60, market_vol_20, fall today, rise today:", c.round(3))
    for h, days in HORIZONS.items():
        y = data[h][:: max(1, len(data[h]) // 60_000)]
        terms = np.column_stack(
            [np.ones(len(y)), np.log(y[:, 1:4]), np.maximum(0, -y[:, 4]), np.maximum(0, y[:, 4])]
        )
        vol = np.exp(terms @ c)
        line = []
        for z in np.arange(-3, 3.01, 0.5):
            k = np.exp(z * vol * np.sqrt(days / 365))
            call = z >= 0
            # Weighed by 1 / volatility, so calm stocks count as much as wild ones.
            want = float((paid(y, k, call) / vol).mean())
            low, high = 0.3, 4.0
            for _ in range(20):
                mid = (low + high) / 2
                w = mid * vol * np.sqrt(days / 365)
                d1 = -np.log(k) / w + w / 2
                d2 = d1 - w
                p = normal(d1) - k * normal(d2) if call else k * normal(-d2) - normal(-d1)
                low, high = (mid, high) if (p / vol).mean() < want else (low, mid)
            line.append(round(low, 3))
        print(h, "smile from -3 to 3:", line, flush=True)


def check(data: dict[int, F64]) -> None:
    print("paid out / premium at the formula's price; 1.00 is fair")
    for h, days in HORIZONS.items():
        x = data[h][:: max(1, len(data[h]) // 60_000)]
        vol = np.array([forecast_volatility(*row) for row in x[:, [1, 2, 4]]])
        groups = {
            "all": x[:, 0] > 0,
            "to $10": x[:, 0] <= 10,
            "$10-25": (x[:, 0] > 10) & (x[:, 0] <= 25),
            "over $25": x[:, 0] > 25,
            "calm": vol < np.quantile(vol, 0.33),
            "wild": vol > np.quantile(vol, 0.67),
            "down day": x[:, 4] < -0.01,
            "up day": x[:, 4] > 0.01,
        }
        for k in (0.8, 0.9, 0.95, 1.05, 1.1, 1.2):
            call = k > 1
            strikes = np.full(len(x), k)
            p, q = premium(x, strikes, call, days, vol), paid(x, strikes, call)
            cells = [f"{n} {q[g].mean() / p[g].mean():.2f}" for n, g in groups.items()]
            print(f"{days:4} days {'call' if call else 'put '} {k:.2f}: " + "  ".join(cells))


if __name__ == "__main__":
    (fit if sys.argv[2] == "fit" else check)(sample(sys.argv[1], 21))
