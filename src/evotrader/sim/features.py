"""Causal features. Row t uses only data at or before the close of t; NaN means Missing.

Everything is a ratio of a total-return index built forward in time, so a later split or dividend
cannot change an earlier value.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..genome.grammar import MARKET_FEATURES, VALUE_LIMIT
from .market import MICRO

F64 = NDArray[np.float64]
ANNUAL = np.sqrt(252.0)


def _lag(x: F64, n: int) -> F64:
    out = np.full_like(x, np.nan)
    out[n:] = x[:-n] if n else x
    return out


def _rolling_mean(x: F64, n: int) -> F64:
    """Trailing mean over n sessions; NaN if any of them is NaN. Each row reads only its window."""
    out = np.full_like(x, np.nan)
    for t in range(n - 1, len(x)):
        out[t] = x[t - n + 1 : t + 1].mean(axis=0)
    return out


def _rolling_std(x: F64, n: int) -> F64:
    out = np.full_like(x, np.nan)
    for t in range(n - 1, len(x)):
        out[t] = x[t - n + 1 : t + 1].std(axis=0)
    return out


def _rolling_max(x: F64, n: int) -> F64:
    out = np.full_like(x, np.nan)
    for t in range(n - 1, len(x)):
        out[t] = x[t - n + 1 : t + 1].max(axis=0)
    return out


def _rank(x: F64, mask: NDArray[np.bool_]) -> F64:
    """Cross-sectional rank in 0..1 among instruments in `mask` with a value; ties by column."""
    out = np.full_like(x, np.nan)
    for t in range(len(x)):
        idx = np.flatnonzero(mask[t] & ~np.isnan(x[t]))
        if len(idx) > 1:
            order = np.argsort(x[t, idx], kind="stable")
            out[t, idx[order]] = np.arange(len(idx)) / (len(idx) - 1)
    return out


def average_dollar_volume(close: NDArray[np.int64], volume: NDArray[np.int64]) -> NDArray[np.int64]:
    """20-session trailing mean of close * volume in micro-dollars; 0 until 20 sessions exist."""
    dollars = close.astype(np.float64) * volume.astype(np.float64)
    mean = _rolling_mean(dollars, 20)
    out: NDArray[np.int64] = np.nan_to_num(mean).astype(np.int64)
    return out


def compute_features(
    close: NDArray[np.int64],
    valid: NDArray[np.bool_],
    eligible: NDArray[np.bool_],
    volume: NDArray[np.int64],
    split_num: NDArray[np.int64],
    split_den: NDArray[np.int64],
    dividend: NDArray[np.int64],
) -> NDArray[np.float32]:
    sessions, n = close.shape
    # Total-return index. A session without a bar carries the last value forward internally, but
    # every feature is masked to Missing on such sessions.
    index = np.full((sessions, n), np.nan)
    ret = np.full((sessions, n), np.nan)
    last_close = np.full(n, np.nan)
    pending = np.zeros(n)  # dividends since the last bar, per current share
    level = np.full(n, np.nan)
    for t in range(sessions):
        ratio = split_num[t] / split_den[t]
        last_close = last_close / ratio
        pending = pending / ratio + dividend[t] / MICRO
        v = valid[t]
        price = close[t] / MICRO
        started = v & np.isnan(level)
        level[started] = 1.0
        going = v & ~started
        r = (price[going] + pending[going]) / last_close[going] - 1.0
        level[going] *= 1.0 + r
        ret[t, going] = r
        last_close[v] = price[v]
        pending[v] = 0.0
        pending[np.isnan(level)] = 0.0
        index[t] = level
        ret[t, ~v & ~np.isnan(level)] = 0.0

    dollars = close.astype(np.float64) * volume.astype(np.float64)
    dollars[np.isnan(index)] = np.nan  # before the first bar
    base_volume = _rolling_mean(dollars, 60)
    gains, losses = np.maximum(ret, 0.0), np.maximum(-ret, 0.0)

    # Equal-weight return of yesterday's eligible instruments: today's membership is not used.
    prior = np.zeros_like(eligible)
    prior[1:] = eligible[:-1]
    usable = prior & valid & ~np.isnan(ret)
    count = usable.sum(axis=1)
    market_ret = np.where(usable, np.nan_to_num(ret), 0.0).sum(axis=1) / np.maximum(count, 1)
    market_index = np.cumprod(1.0 + market_ret)[:, None]

    out = np.empty((sessions, len(MARKET_FEATURES), n), np.float32)
    done: dict[str, F64] = {}  # only what later features build on, to bound memory
    with np.errstate(divide="ignore", invalid="ignore"):
        for column, f in enumerate(MARKET_FEATURES):
            k = int(f.name.rsplit("_", 1)[1])
            if f.family in ("ret", "mom"):
                x = index / _lag(index, k) - 1.0
            elif f.family == "ma_ratio":
                x = index / _rolling_mean(index, k) - 1.0
            elif f.family == "vol":
                x = _rolling_std(ret, k) * ANNUAL
            elif f.family == "volume_ratio":
                x = _rolling_mean(dollars, k) / base_volume - 1.0
            elif f.family == "rsi":
                up, down = _rolling_mean(gains, k), _rolling_mean(losses, k)
                x = np.where(up + down > 0, up / (up + down), np.where(np.isnan(up), np.nan, 0.5))
            elif f.family == "drawdown":
                x = 1.0 - index / _rolling_max(index, k)
            elif f.family == "rank_mom":
                x = _rank(done[f"mom_{k}"], eligible & valid)
            elif f.family == "rank_vol":
                x = _rank(done["vol_60"], eligible & valid)
            elif f.family == "rank_liquidity":
                x = _rank(_rolling_mean(dollars, k), eligible & valid)
            elif f.family == "market_ret":
                x = np.broadcast_to(market_index / _lag(market_index, k) - 1.0, index.shape)
            elif f.family == "market_vol":
                x = np.broadcast_to(_rolling_std(market_ret[:, None], k) * ANNUAL, index.shape)
            elif f.family == "market_breadth":
                above = done["ma_ratio_200"]
                member = eligible & valid & ~np.isnan(above)
                size = member.sum(axis=1)
                share = np.where(size > 0, (member & (above > 0)).sum(axis=1) / size, np.nan)
                x = np.broadcast_to(share[:, None], index.shape)
            else:
                raise AssertionError(f.family)
            x = np.where(valid & np.isfinite(x), np.clip(x, -VALUE_LIMIT, VALUE_LIMIT), np.nan)
            out[:, column] = x
            if f.family == "mom" or f.name in ("ma_ratio_200", "vol_60"):
                done[f.name] = x
    return out
