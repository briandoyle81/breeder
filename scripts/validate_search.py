"""Does the search work? Each arm evolves on synthetic markets with known truth, then its champion
trades later sessions the search never saw.

    uv run python scripts/validate_search.py [seeds] [generations] [renew] [fundamental]
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from evotrader.evolution.config import ARMS, Experiment
from evotrader.evolution.engine import create, local_evaluator, run
from evotrader.evolution.fitness import equal_weight_growth, evaluate
from evotrader.evolution.store import Store
from evotrader.genome import operators
from evotrader.genome.grammar import Genome
from evotrader.sim.synthetic import make_market

CONFIG = Path(__file__).parents[1] / "configs/research.example.toml"
SESSIONS = 3000
RENEW = "renew" in sys.argv[3:]
COMPANY = "fundamental" in sys.argv[3:]  # plant the pattern in a company signal instead
UNSEEN = tuple((a, a + 280) for a in range(1850, 2700, 280))  # after the development period
KIND = "fundamental_signal" if COMPANY else "signal"
ALWAYS = ("gt", ("const", "U", 1.0), ("const", "U", 0.0))
NEVER = ("lt", ("const", "U", 1.0), ("const", "U", 0.0))
# A hand-written strategy that uses the planted pattern directly, as a yardstick.
SHARE = ("const", "U", 0.1)
RULES = Genome(
    ALWAYS, NEVER, ("feat", "mom_120"), ("feat", "roa"), SHARE, SHARE, 21, 10,
    100 if COMPANY else 0, 0,
)  # fmt: skip
operators.HOLDINGS = (3, 5, 10, 15, 20)  # type: ignore[attr-defined]  # these markets are small

Row = tuple[float, str, int, float, float, float, float, float]


def job(args: tuple[float, str, int, int]) -> Row:
    signal, arm, seed, generations = args
    began = time.perf_counter()
    market = make_market(1000 + seed, SESSIONS, 80, **{KIND: signal})  # type: ignore[arg-type]
    x = Experiment.from_toml(CONFIG, arm=arm, seed=seed, generations=generations)
    x = replace(x, migration_every=8, panel=replace(x.panel, last_date=int(market.dates[1800])))
    if (
        RENEW
    ):  # the setup in configs/us-stocks.toml: parents die, new one-year runs every generation
        panel = replace(x.panel, windows=10, min_sessions=252, max_sessions=252)
        x = replace(x, islands=1, migration_every=0, panel=panel)
        # Random search has no generations to renew, so it keeps the best over one fixed set.
        x = replace(x, parents_survive=False, redraw_panel=arm != "random")
    store = Store(":memory:")
    run_id = create(store, x, market)
    row = store.experiment(run_id)
    run(store, run_id, local_evaluator(market, row), market)
    found = store.champion(run_id)
    saved = store.checkpoint(run_id)
    assert found is not None and saved is not None
    panel_used = tuple((a, b) for a, b in saved[1]["panel"])
    unseen = evaluate(store.genome(found[0]), market, UNSEEN, x.simulator, x.eligibility)
    yard = evaluate(RULES, market, UNSEEN, x.simulator, x.eligibility)
    return (
        signal,
        arm,
        seed,
        found[1].score - equal_weight_growth(market, panel_used),
        unseen.score - equal_weight_growth(market, UNSEEN),
        yard.score - equal_weight_growth(market, UNSEEN),
        found[1].score,
        time.perf_counter() - began,
    )


def main() -> None:
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    generations = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    jobs = [(s, a, k, generations) for s in (0.5, 0.0) for k in range(seeds) for a in ARMS]
    began = time.perf_counter()
    with mp.get_context("spawn").Pool(6) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    print(f"{seeds} markets each, {generations} generations, {time.perf_counter() - began:.0f} s")
    print("Yearly log growth above the equal-weight market: mean +/- standard error\n")
    for signal in (0.5, 0.0):
        print("PLANTED PATTERN" if signal else "NO PATTERN")
        for arm in ARMS:
            data = np.array([r[3:7] for r in rows if r[0] == signal and r[1] == arm])
            mean, se = data.mean(axis=0), data.std(axis=0, ddof=1) / np.sqrt(len(data))
            print(
                f"  {arm:19} development {mean[0]:+.3f} +/- {se[0]:.3f}   "
                f"unseen {mean[1]:+.3f} +/- {se[1]:.3f}   wins {np.sum(data[:, 1] > 0)}/{seeds}"
            )
        yard = [r[5] for r in rows if r[0] == signal and r[1] == ARMS[0]]
        print(f"  {'hand-written rule':19} {'':28} unseen {np.mean(yard):+.3f}")
        for arm in ARMS[1:]:
            for col, name in ((3, "development"), (4, "unseen")):
                a = {r[2]: r[col] for r in rows if r[0] == signal and r[1] == ARMS[0]}
                b = {r[2]: r[col] for r in rows if r[0] == signal and r[1] == arm}
                d = np.array([float(a[k]) - float(b[k]) for k in a])
                print(
                    f"  profit minus {arm:19} {name:11} {d.mean():+.3f} "
                    f"+/- {d.std(ddof=1) / np.sqrt(len(d)):.3f}, ahead in {np.sum(d > 0)}/{seeds}"
                )


if __name__ == "__main__":
    main()
