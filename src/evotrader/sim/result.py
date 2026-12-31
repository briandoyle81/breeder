"""What a simulation returns, and the statistics derived from it."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SimResult:
    equity: NDArray[np.int64]  # at each close, micro-dollars
    fills: NDArray[np.int64]  # rows of (session, instrument, signed shares, price)
    fees: int
    missing_exits: int  # times a held position's exit rule could not be evaluated
    tax: int = 0  # already taken from the last equity value
    # Rows of (session, instrument, 0 call or 1 put, shares: negative when sold, strike, price).
    # An option that expires is closed at what it was then worth, often zero.
    option_fills: NDArray[np.int64] = field(default_factory=lambda: np.empty((0, 6), np.int64))

    @property
    def fingerprint(self) -> str:
        """Identifies trading behavior: what was bought or sold and when, ignoring size."""
        what = np.column_stack([self.fills[:, 0], self.fills[:, 1], np.sign(self.fills[:, 2])])
        body = what.astype("<i8").tobytes()
        if len(self.option_fills):  # quantities differ only in size; the strike is a decision
            o = self.option_fills
            body += np.column_stack([o[:, :3], np.sign(o[:, 3]), o[:, 4]]).astype("<i8").tobytes()
        return hashlib.sha256(body).hexdigest()


@dataclass(frozen=True)
class Metrics:
    log_growth: float  # annualized log growth of equity: the fitness quantity
    total_return: float
    max_drawdown: float  # positive fraction
    sharpe: float | None  # zero cash rate; None when returns do not vary
    volatility: float
    turnover: float  # one-sided traded value per year / average equity
    fills: int


def max_drawdown(equity: NDArray[np.float64]) -> float:
    return float(np.max(1.0 - equity / np.maximum.accumulate(equity)))


def measure(result: SimResult) -> Metrics:
    eq = result.equity.astype(np.float64)
    if len(eq) < 2:
        raise ValueError("need at least two sessions")
    years = (len(eq) - 1) / 252.0
    daily = eq[1:] / eq[:-1] - 1.0
    sd = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    traded = float(np.abs(result.fills[:, 2].astype(np.float64) * result.fills[:, 3]).sum())
    return Metrics(
        log_growth=float(np.log(eq[-1] / eq[0]) / years),
        total_return=float(eq[-1] / eq[0] - 1.0),
        max_drawdown=max_drawdown(eq),
        sharpe=float(daily.mean() / sd * np.sqrt(252.0)) if sd > 1e-12 else None,
        volatility=sd * float(np.sqrt(252.0)),
        turnover=traded / 2.0 / years / float(eq.mean()),
        fills=len(result.fills),
    )
