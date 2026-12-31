"""Option prices and dates, used by both simulators.

We own no option quotes, so prices come from a formula. Its volatility is what stocks of the same
recent volatility went on to show, by distance to the strike, over 1999-2023: selling options is
therefore worth nothing on average before costs, unless `option_richness_bp` says otherwise.
Real quotes would replace `fair_price`. Interest is ignored, as it is on cash.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..genome.grammar import MAX_MONTHS

LOT = 100  # shares per contract
MIN_BID = 50_000  # micro-dollars; nobody pays for an option worth less than five cents
MIN_HALF_SPREAD = 20_000
MIN_DAYS = 14  # the first monthly expiration is at least this far away
# From scripts/fit_option_prices.py: volatility that priced options fairly, as a multiple of the
# forecast, for strikes from three standard deviations below the price to three above.
SMILE = np.array(
    [1.637, 1.518, 1.405, 1.301, 1.206, 1.125, 1.039, 1.009, 1.006, 1.033, 1.081, 1.144, 1.211]
)


@njit(cache=True)
def forecast_volatility(vol_20: Any, vol_60: Any, today: Any) -> Any:
    """Annual volatility expected from here, given today's return; 0 if unknown."""
    if not (vol_20 > 0 and vol_60 > 0):
        return 0.0
    today = max(-0.25, min(today, 0.25)) if today == today else 0.0
    jump = math.exp(-2.77 * today if today < 0 else 0.78 * today)
    return max(0.08, min(0.702 * vol_20**0.252 * vol_60**0.48 * jump, 3.0))


@njit(cache=True)
def _normal(x: Any) -> Any:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


@njit(cache=True)
def fair_price(call: Any, spot: Any, strike: Any, days: Any, vol: Any, richness_bp: Any) -> Any:
    """Middle price per share in micro-dollars, `days` calendar days before expiration."""
    value = max(0, spot - strike) if call else max(0, strike - spot)
    if days <= 0 or vol <= 0 or spot <= 0 or strike <= 0:
        return value
    root = math.sqrt(days / 365.0)
    away = math.log(strike / spot)
    z = max(0.0, min((away / (vol * root) + 3.0) * 2.0, 11.999999))
    k = int(z)
    width = vol * root * (SMILE[k] + (z - k) * (SMILE[k + 1] - SMILE[k])) * richness_bp / 10_000
    d1 = width / 2.0 - away / width
    d2 = d1 - width
    if call:
        price = spot * _normal(d1) - strike * _normal(d2)
    else:
        price = strike * _normal(-d2) - spot * _normal(-d1)
    return max(value, int(price))


@njit(cache=True)
def half_spread(price: Any, half_bp: Any) -> Any:
    return max(MIN_HALF_SPREAD, price * half_bp // 10_000)


@njit(cache=True)
def round_strike(price: Any, up: Any) -> Any:
    """Listed strikes, roughly: every $0.50 below $20, every $1 below $100, then every $5."""
    step = 500_000 if price < 20_000_000 else 1_000_000 if price < 100_000_000 else 5_000_000
    return -(-price // step) * step if up else price // step * step


@njit(cache=True)
def lowest_close(close: Any, valid: Any, num: Any, den: Any, t: Any, i: Any, sessions: Any) -> Any:
    """Lowest close of the last `sessions`, in today's shares."""
    low, scale = close[t, i], 1.0
    for s in range(t, max(-1, t - sessions), -1):
        if valid[s, i]:
            low = min(low, int(close[s, i] * scale))
        scale = scale * den[s, i] / num[s, i]
    return low


def expirations(days: NDArray[np.int64]) -> NDArray[np.int64]:
    """[session, k]: day number of the k-th monthly expiration (third Friday), from k = 1."""
    out = np.zeros((len(days), MAX_MONTHS + 1), np.int64)
    for s, day in enumerate(days.tolist()):
        today = dt.date.fromordinal(day)
        year, month, k = today.year, today.month, 1
        while k <= MAX_MONTHS:
            first = dt.date(year, month, 1)
            friday = first.toordinal() + (4 - first.weekday()) % 7 + 14
            if friday - day >= MIN_DAYS:
                out[s, k] = friday
                k += 1
            year, month = (year, month + 1) if month < 12 else (year + 1, 1)
    return out
