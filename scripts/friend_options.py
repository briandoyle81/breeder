"""The friend's covered-strangle rules against the same stocks without options (docs/options.md).

uv run python scripts/friend_options.py <market snapshot>
"""

from __future__ import annotations

import multiprocessing as mp
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from evotrader.evolution.config import Experiment
from evotrader.evolution.fitness import equal_weight_growth
from evotrader.genome.grammar import Genome, OptionGenes, Tree
from evotrader.sim.fast import simulate
from evotrader.sim.market import load_market
from evotrader.sim.result import measure

YES: Tree = ("gt", ("const", "U", 1.0), ("const", "U", 0.0))
NO: Tree = ("lt", ("const", "U", 1.0), ("const", "U", 0.0))
DOWN: Tree = ("lt", ("feat", "ret_1"), ("const", "R", -0.01))
FLAT: Tree = ("const", "R", 0.0)
FULL: Tree = ("const", "U", 1.0)
LARGE: Tree = ("center", ("feat", "rank_size"))
# "Fives" and "330 calls": calls 10% up. Puts 5% below the 52-week low, sold on down days, three
# months of expirations stacked. 30 stocks, kept. Weights are capped, so 30 need up to 3.3% each.
FRIEND = OptionGenes(YES, DOWN, 100, 30, 10, 5, 250, 1, 3, 5, 0, 0)
VARIANTS: dict[str, OptionGenes | None] = {
    "stocks only": None,
    "70% stocks, 30% idle cash": replace(FRIEND, call_when=NO, put_when=NO),
    "calls only": replace(FRIEND, put_cash=0),
    "puts at 52-week low + calls": FRIEND,
    "puts 10% below price + calls": replace(FRIEND, put_level=0, put_distance=10),
    "same, bought back at 75%": replace(FRIEND, put_level=0, put_distance=10, take_profit=75),
}
RICHNESS = (10_000, 11_000, 12_000)


def job(args: tuple[str, str, int]) -> tuple[str, int, list[float]]:
    path, name, richness = args
    market = load_market(Path(path), verify=False)
    x = Experiment.from_toml(Path(__file__).parents[1] / "configs/options.toml")
    sim = replace(
        x.simulator,
        initial_cash=1_000_000_000_000,  # $1,000,000, for lots of 100 dear shares
        max_weight_bp=334,
        option_richness_bp=richness,
    )
    stocks = Genome(YES, NO, FLAT, LARGE, FULL, FULL, 0, 30, 100, 0, VARIANTS[name])
    rows = []
    for year in range(2000, 2024):
        a, b = np.searchsorted(market.dates, [year * 10_000, (year + 1) * 10_000])
        r = simulate(stocks, market, int(a), int(b), sim)
        o = r.option_fills
        sold = o[o[:, 3] < 0]
        premium = -float((sold[:, 3] * sold[:, 5]).sum()) / float(r.equity.mean())
        before = measure(replace(r, equity=np.append(r.equity[:-1], r.equity[-1] + r.tax)))
        base = equal_weight_growth(market, ((int(a), int(b)),), x.simulator.tax_long_bp)
        rows.append([measure(r).log_growth, before.log_growth, premium / 4, before.max_drawdown,
                     before.volatility, base])  # fmt: skip
    table = np.array(rows)
    worst = table[:, 1].min()
    return name, richness, [*table.mean(axis=0).tolist(), float(worst)]


def main() -> None:
    jobs = [
        (sys.argv[1], n, r)
        for n in VARIANTS
        for r in RICHNESS
        if "+" in n or "calls" in n or "75%" in n or r == 10_000
    ]
    with mp.get_context("spawn").Pool(2) as pool:
        for name, richness, v in pool.imap(job, jobs):
            print(
                f"{name:30} vol x{richness / 10_000:.1f}  after tax {v[0]:+.4f}  "
                f"before {v[1]:+.4f}  premium/quarter {v[2]:.2%}  drawdown {v[3]:.1%}  "
                f"swings {v[4]:.1%}  worst year {v[6]:+.3f}  all stocks after tax {v[5]:+.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
