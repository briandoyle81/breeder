"""US equity sessions and settlement rules, shared by every mode."""

from __future__ import annotations

import exchange_calendars as xcals
import numpy as np
from numpy.typing import NDArray


def us_sessions(first: str, last: str) -> NDArray[np.int64]:
    """NYSE sessions from first to last inclusive, as yyyymmdd integers."""
    calendar = xcals.get_calendar("XNYS", start=first, end=last)
    return np.array([int(s.strftime("%Y%m%d")) for s in calendar.sessions], dtype=np.int64)


def settlement_lag(dates: NDArray[np.int64]) -> NDArray[np.int64]:
    """T+3 until 2017-09-05, then T+2 until 2024-05-28, then T+1."""
    return np.where(dates < 20170905, 3, np.where(dates < 20240528, 2, 1)).astype(np.int64)
