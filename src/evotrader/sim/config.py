"""External trading rules. Genomes cannot see or change any of these."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields

import numpy as np
from numpy.typing import NDArray

ENGINE_VERSION = "sim-5"


@dataclass(frozen=True)
class SimConfig:
    initial_cash: int = 100_000_000_000  # micro-dollars ($100,000)
    slippage_bp: int = 10  # paid on every fill, on top of the open price
    commission_per_order: int = 0  # micro-dollars
    commission_per_share: int = 5_000  # micro-dollars ($0.005)
    participation_bp: int = 100  # largest order, as a share of trailing average dollar volume
    max_weight_bp: int = 2_000
    max_gross_bp: int = 10_000
    max_positions: int = 20
    cash_reserve_bp: int = 100
    buy_ttl_sessions: int = 5  # an unfunded or unfilled buy is retried this many sessions
    drift_band_pct: int = 20  # leave a holding alone if its target moved less than this
    dividend_lag_sessions: int = 15
    price_gap_bp: int = 200  # buys are sized as if the open could be this much higher

    # Paid on the run's last session. Losses earn the same rate back, as they do for a small account
    # that can deduct them, unless the stock is bought within 30 days either way: such a wash sale
    # moves the loss into the cost of the new shares.
    tax_short_bp: int = 0  # on gains from stocks held up to a year
    tax_long_bp: int = 0  # on longer gains, dividends, and gains not yet taken when a run ends

    # Options, which only some genomes sell. Prices come from sim/options.py.
    option_half_spread_bp: int = 500  # lost on each trade, as a share of the option's price
    option_fee_per_contract: int = 650_000  # micro-dollars
    option_richness_bp: int = 10_000  # implied volatility against its fair value; 10,000 is equal

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{f.name} must be a non-negative integer")
        if self.max_gross_bp > 10_000 or self.max_weight_bp > 10_000:
            raise ValueError("leverage is not supported")
        if not 0 < self.option_richness_bp <= 30_000 or self.option_half_spread_bp > 10_000:
            raise ValueError("option prices are out of range")
        if max(self.tax_short_bp, self.tax_long_bp) >= 10_000:
            raise ValueError("a tax rate must be below 100%")
        if self.initial_cash <= 0 or self.dividend_lag_sessions < 1:
            raise ValueError("initial_cash and dividend_lag_sessions must be positive")

    def vector(self) -> NDArray[np.int64]:
        return np.array([getattr(self, f.name) for f in fields(self)], dtype=np.int64)

    @property
    def id(self) -> str:
        body = {"engine": ENGINE_VERSION, **asdict(self)}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
