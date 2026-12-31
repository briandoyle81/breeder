"""Covered calls and puts with a small account on low-priced stocks (docs/options.md).

uv run python scripts/small_account_options.py <market snapshot> <dollars>
"""

from __future__ import annotations

import multiprocessing as mp
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from friend_options import DOWN, FLAT, FRIEND, FULL, LARGE, NO, YES

from evotrader.evolution.config import Experiment
from evotrader.genome.grammar import Genome
from evotrader.sim.fast import simulate
from evotrader.sim.market import MICRO, load_market
from evotrader.sim.result import measure

# (highest share price, stocks): each stock gets at least 100 shares, and as much cash for a put
GROUPS = {10_000: ((5, 10), (10, 5), (20, 2)), 100_000: ((10, 50), (16, 30), (25, 20))}
BOTH = replace(FRIEND, put_when=DOWN, put_cash=50, put_level=0, put_distance=10, tiers=1)
VARIANTS = {
    "stocks only": None,
    "half stocks, half idle cash": replace(BOTH, call_when=NO, put_when=NO),
    "calls only": replace(BOTH, put_cash=0),
    "calls and puts": BOTH,
}


def job(args: tuple[str, int, int, int]) -> list[str]:
    path, cash, price, holdings = args
    market = load_market(Path(path), verify=False)
    x = Experiment.from_toml(Path(__file__).parents[1] / "configs/options.toml")
    cheap = np.asarray(market.eligible) & (np.asarray(market.close) <= price * MICRO)
    market = replace(market, eligible=cheap)
    first = int(np.searchsorted(market.dates, 20000101))
    starts = range(first, market.sessions - 252, 63)
    count = np.median([cheap[t].sum() for t in starts])
    out = [f"\nUp to ${price}, {holdings} stocks ({count:.0f} to choose from, {len(starts)} runs)"]
    for name, options in VARIANTS.items():
        for richness in (10_000, 12_000) if "calls" in name else (10_000,):
            sim = replace(
                x.simulator,
                initial_cash=cash * MICRO,
                max_weight_bp=10_000 // holdings,
                option_richness_bp=richness,
            )
            g = Genome(YES, NO, FLAT, LARGE, FULL, FULL, 0, holdings, 100, 0, options)
            rows = []
            for t in starts:
                r = simulate(g, market, t, t + 252, sim)
                o = r.option_fills
                sold = o[o[:, 3] < 0]
                contracts = -sold[:, 3].sum() / 100
                premium = -float((sold[:, 3] * sold[:, 5]).sum()) / (cash * MICRO) / 4
                m = measure(r)
                rows.append([m.log_growth, premium, contracts, m.total_return])
            v = np.array(rows)
            grown = np.expm1(v[:, 0].mean())
            out.append(
                f"  {name:28} vol x{richness / 1e4:.1f}  yearly after tax {grown:+.1%}  "
                f"premium/quarter {v[:, 1].mean():.2%}  contracts/year {v[:, 2].mean():.0f}  "
                f"runs from {v[:, 3].min():+.0%} to {v[:, 3].max():+.0%}"
            )
    return out


def main() -> None:
    cash = int(sys.argv[2])
    with mp.get_context("spawn").Pool(2) as pool:
        for lines in pool.imap(job, [(sys.argv[1], cash, *g) for g in GROUPS[cash]]):
            print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
