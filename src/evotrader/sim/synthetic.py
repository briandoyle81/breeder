"""Synthetic markets with known truth. `signal=0` contains no predictable stock selection.

With signal > 0 every stock has a hidden drift that persists for months, so past relative
strength really does predict future returns.
"""

from __future__ import annotations

import numpy as np

from ..genome.grammar import FUNDAMENTAL_FEATURES
from .calendar import settlement_lag, us_sessions
from .features import average_dollar_volume, compute_features
from .market import MICRO, Market, one_slot_each


def make_market(
    seed: int,
    sessions: int = 1500,
    instruments: int = 60,
    signal: float = 0.0,
    market_drift: float = 0.05,
    messy: bool = True,
    fundamental_signal: float = 0.0,
) -> Market:
    """`signal` is the annualized standard deviation of the hidden drift (0.5 is strong).

    `fundamental_signal` adds a second hidden drift that only `rank_roa` and `roa` reveal.
    """
    rng = np.random.default_rng(seed)
    dates = us_sessions("1997-01-02", "2026-12-24")[:sessions]
    if len(dates) < sessions:
        raise ValueError("too many sessions requested")
    n = instruments
    persistence = np.exp(-1 / 120)
    drift = rng.normal(0, 1, n)
    side = np.random.default_rng([seed, 1])  # its own stream, so prices do not depend on it
    quality = side.normal(0, 1, n)
    reports = np.empty((sessions, len(FUNDAMENTAL_FEATURES), n), np.float32)
    names = [f.name for f in FUNDAMENTAL_FEATURES]
    vol = rng.uniform(0.2, 0.5, n) / np.sqrt(252)
    beta = rng.uniform(0.6, 1.4, n)
    level = np.exp(rng.normal(3.5, 0.7, n))
    base_volume = np.exp(rng.normal(14.0, 1.0, n))

    first = np.zeros(n, np.int64)
    last = np.full(n, sessions, np.int64)  # exclusive
    if messy:
        late = rng.random(n) < 0.3
        first[late] = rng.integers(1, max(2, sessions // 2), int(late.sum()))
        dead = rng.random(n) < 0.3
        last[dead] = first[dead] + (
            rng.uniform(0.3, 1.0, int(dead.sum())) * (sessions - first[dead])
        ).astype(np.int64)

    shape = (sessions, n)
    open_, close, volume = (np.zeros(shape, np.int64) for _ in range(3))
    valid = np.zeros(shape, np.bool_)
    num, den = np.ones(shape, np.int64), np.ones(shape, np.int64)
    dividend = np.zeros(shape, np.int64)
    for t in range(sessions):
        drift = persistence * drift + np.sqrt(1 - persistence**2) * rng.normal(0, 1, n)
        common = rng.normal(market_drift / 252, 0.15 / np.sqrt(252))
        if t % 63 == 0:
            quality = 0.8 * quality + 0.6 * side.normal(0, 1, n)
            report = side.random((len(names), n))
            report[side.random(report.shape) < 0.05] = np.nan
            report[names.index("roa")] = quality / 10
            report[names.index("rank_roa")] = quality.argsort().argsort() / max(1, n - 1)
        reports[t] = report
        edge = (signal * drift + fundamental_signal * quality) / 252
        move = beta * common + edge + rng.normal(0, 1, n) * vol - vol**2 / 2
        gap = rng.uniform(0.0, 0.6, n)
        start = level * np.exp(move * gap)
        level = level * np.exp(move)
        alive = (t >= first) & (t < last)
        if messy:
            for i in np.flatnonzero(alive & (t > first)):
                if level[i] > 150 or (level[i] < 4 and rng.random() < 0.05):
                    a, b = (3, 1) if level[i] > 150 else (1, 7)
                    num[t, i], den[t, i] = a, b
                    level[i] *= b / a
                    start[i] *= b / a
                elif rng.random() < 1 / 63 and i % 3 == 0:
                    dividend[t, i] = int(level[i] * 0.005 * MICRO)
                    level[i] -= dividend[t, i] / MICRO
                    start[i] -= dividend[t, i] / MICRO
        ok = alive & (rng.random(n) > (0.003 if messy else 0.0))
        valid[t] = ok
        open_[t, ok] = np.maximum(1, np.rint(start[ok] * 100)).astype(np.int64) * 10_000
        close[t, ok] = np.maximum(1, np.rint(level[ok] * 100)).astype(np.int64) * 10_000
        noise = np.exp(rng.normal(0, 0.4, n))
        volume[t, ok] = (base_volume[ok] * noise[ok]).astype(np.int64)

    delist_session = np.where(last < sessions, last, -1).astype(np.int64)
    delist_value = np.zeros(n, np.int64)
    for i in np.flatnonzero(delist_session >= 0):
        bars = np.flatnonzero(valid[:, i])
        if len(bars):  # some companies are bought out, some fail
            factor = 1.0 if rng.random() < 0.5 else 0.3
            delist_value[i] = int(close[bars[-1], i] * factor)
    adv = average_dollar_volume(close, volume)
    eligible = valid & (adv > 0)
    technical = compute_features(close, valid, eligible, volume, num, den, dividend)
    market = Market(
        dates=dates,
        ids=np.array([f"S{i:04d}" for i in range(n)]),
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
        features=np.concatenate([technical, np.where(valid[:, None], reports, np.nan)], axis=1),
        slot=one_slot_each(sessions, n),
        snapshot_id=f"synthetic-{seed}-{sessions}-{n}-{signal}-{market_drift}-{messy}-"
        f"{fundamental_signal}",
    )
    market.check()
    return market
