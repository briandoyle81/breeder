"""Breed to four different end dates and test each on the four years after (docs/trial-5.md).

uv run python scripts/trial_periods.py <new output folder> [seeds] [generations]
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from evotrader.evolution.config import Experiment
from evotrader.evolution.engine import Panel, create, local_evaluator, run
from evotrader.evolution.fitness import draw_panel, equal_weight_growth, evaluate
from evotrader.evolution.store import Store
from evotrader.sim.fast import simulate
from evotrader.sim.market import Market, load_market

CONFIG = Path(__file__).parents[1] / "configs/trial-5.toml"
PERIODS = ((2007, 2005), (2011, 2008), (2015, 2010), (2019, 2013))  # last year, recent from
ARMS = ("profit", "random")
TOP = 4
SMALL_CASH = 10_000_000_000  # $10,000, in whole shares only
YARDSTICK = 987654321  # seed of a fixed set of breeding-period runs, to compare generations


def years_after(market: Market, last: int) -> Panel:
    at = [int(np.searchsorted(market.dates, y * 10_000)) for y in range(last + 1, last + 6)]
    return tuple(zip(at[:-1], at[1:], strict=True))


def job(args: tuple[str, str, int, int, int, int]) -> dict[str, Any]:
    folder, arm, last, recent, seed, generations = args
    began = time.perf_counter()
    x = Experiment.from_toml(CONFIG, arm=arm, seed=seed, generations=generations)
    panel = replace(x.panel, last_date=last * 10_000 + 1231, recent_from=recent * 10_000 + 101)
    # Every search breeds on its own random years. Random search needs one fixed set.
    x = replace(x, panel=panel, panel_seed=seed, redraw_panel=arm != "random")
    market = load_market(Path(x.market), verify=False)
    store = Store(Path(folder) / f"{arm}-{last}-{seed}.sqlite")
    run_id = create(store, x, market)
    run(store, run_id, local_evaluator(market, store.experiment(run_id)), market)
    saved = store.checkpoint(run_id)
    assert saved is not None

    test = years_after(market, last)
    yard = draw_panel(replace(panel, windows=20, recent_windows=10), market, YARDSTICK)
    base = {
        "test": equal_weight_growth(market, test, x.simulator.tax_long_bp),
        "breeding": equal_weight_growth(market, yard, x.simulator.tax_long_bp),
    }

    def judge(ids: list[str]) -> dict[str, Any]:
        found: dict[str, Any] = {}
        for name, runs in (("breeding", yard), ("test", test)):
            each = [
                evaluate(store.genome(g), market, runs, x.simulator, x.eligibility) for g in ids
            ]
            found[name] = [e.score - base[name] for e in each]
            if name == "test":
                found["by_year"] = [[r["log_growth"] for r in e.runs] for e in each]
                found["drawdown"] = [
                    max(float(r["max_drawdown"] or 0) for r in e.runs) for e in each
                ]
                found["turnover"] = [
                    float(np.mean([float(r["turnover"] or 0) for r in e.runs])) for e in each
                ]
        return found

    stats = {
        gen: json.loads(s)
        for gen, s in store.db.execute("SELECT generation, stats FROM generation")
    }
    marks = [g for g in (0, 9, 49, 99, 199, 399, 599, 799, 999) if g < generations]
    history = (
        {g + 1: judge(stats[g]["elites"]) for g in marks if stats[g]["elites"]}
        if arm != "random"
        else {}
    )
    if arm == "random":
        final = [b[1] for b in saved[1]["best"][0][:TOP]]
    else:
        final = stats[generations - 1]["elites"]
    small = replace(x.simulator, initial_cash=SMALL_CASH)
    whole_shares = [
        evaluate(store.genome(g), market, test, small, x.eligibility).score - base["test"]
        for g in final
    ]
    genes = [
        {k: getattr(store.genome(g), k)
         for k in ("rebalance_period", "max_holdings", "rank_weight", "size_weight")}
        for g in final
    ]  # fmt: skip
    # Daily returns over the breeding yardstick, to see how alike the strategies are.
    daily = []
    for g in final:
        parts = [
            np.diff(
                np.log(simulate(store.genome(g), market, a, b, x.simulator).equity.astype(float))
            )
            for a, b in yard
        ]
        daily.append(np.concatenate(parts))
    np.save(Path(folder) / f"{arm}-{last}-{seed}.npy", np.array(daily))
    out = {
        "arm": arm, "last": last, "seed": seed, "genomes": final, "base": base,
        "base_by_year": [equal_weight_growth(market, (w,), x.simulator.tax_long_bp) for w in test],
        "genes": genes, "whole_shares": whole_shares, "final": judge(final), "history": history,
        "distance": {g + 1: stats[g]["genetic_distance"] for g in marks},
        "seconds": time.perf_counter() - began,
    }  # fmt: skip
    (Path(folder) / f"{arm}-{last}-{seed}.json").write_text(json.dumps(out, indent=1))
    print(f"{arm} {last} {seed} done in {out['seconds']:.0f} s", flush=True)
    return out


def alike(sets: list[np.ndarray]) -> tuple[float, float]:
    """Mean correlation of daily returns within each four, and between fours."""
    c = np.corrcoef(np.concatenate(sets))
    owner = np.repeat(np.arange(len(sets)), [len(s) for s in sets])
    same = owner[:, None] == owner[None, :]
    off = ~np.eye(len(owner), dtype=bool)
    return float(np.nanmean(c[same & off])), float(np.nanmean(c[~same]))


def main() -> None:
    folder = Path(sys.argv[1])
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    generations = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    folder.mkdir(parents=True)  # refuses to overwrite an earlier trial
    jobs = [
        (str(folder), arm, last, recent, seed, generations)
        for seed in range(1, seeds + 1)
        for last, recent in PERIODS
        for arm in ARMS
    ]
    with mp.get_context("spawn").Pool(6) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    print("\nFinal four, yearly log growth minus the benchmark (mean, then each search)")
    for arm in ARMS:
        for last, _ in PERIODS:
            mine = [r for r in rows if r["arm"] == arm and r["last"] == last]
            sets = [np.load(folder / f"{arm}-{last}-{r['seed']}.npy") for r in mine]
            line = f"  {arm:7} bred to {last}: "
            for name in ("breeding", "test"):
                v = np.array([np.mean(r["final"][name]) for r in mine])
                line += f"{name} {v.mean():+.3f} {v.round(3).tolist()}  "
            print(line + "alike within/between {:.2f}/{:.2f}".format(*alike(sets)))
    for arm in ARMS:
        mine = [r for r in rows if r["arm"] == arm]
        print(f"\n{arm}: genes of each search's best, and test result with $10,000 in whole shares")
        for r in mine:
            print(f"  {r['last']} {r['seed']} {r['genes'][0]} {np.mean(r['whole_shares']):+.3f}")
    print("\nBred strategies by generation, all periods: breeding, test, genetic distance")
    bred = [r for r in rows if r["arm"] == "profit"]
    for g in bred[0]["distance"]:
        have = [r for r in bred if g in r["history"]]
        both = [np.mean([np.mean(r["history"][g][k]) for r in have]) for k in ("breeding", "test")]
        print(f"  {g:5} {both[0]:+.3f} {both[1]:+.3f} "
              f"{np.mean([r['distance'][g] for r in bred]):.2f}")  # fmt: skip


if __name__ == "__main__":
    main()
