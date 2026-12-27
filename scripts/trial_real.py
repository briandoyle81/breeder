"""Breed on real data to 2019, then check each search's top four on 2020-2023 (docs/trial-1.md).

uv run python scripts/trial_real.py <new output folder> [seeds] [generations]
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from evotrader.evolution.config import ARMS, Experiment
from evotrader.evolution.engine import create, local_evaluator, run
from evotrader.evolution.fitness import equal_weight_growth, evaluate
from evotrader.evolution.store import Store
from evotrader.sim.market import load_market

CONFIG = Path(__file__).parents[1] / "configs/trial-2019.toml"
YEARS = (2020, 2021, 2022, 2023)
TOP = 4


def job(args: tuple[str, str, int, int]) -> dict[str, Any]:
    folder, arm, seed, generations = args
    began = time.perf_counter()
    x = Experiment.from_toml(CONFIG, arm=arm, seed=seed, generations=generations)
    market = load_market(Path(x.market), verify=False)
    check = tuple(
        (
            int(np.searchsorted(market.dates, y * 10_000)),
            int(np.searchsorted(market.dates, (y + 1) * 10_000)),
        )
        for y in YEARS
    )
    store = Store(Path(folder) / f"{arm}-{seed}.sqlite")
    run_id = create(store, x, market)
    row = store.experiment(run_id)
    run(store, run_id, local_evaluator(market, row))
    saved = store.checkpoint(run_id)
    assert saved is not None
    distinct = {b[2]: b for island in saved[1]["best"] for b in island}
    top = sorted(distinct.values(), key=lambda b: (-b[0], b[1]))[:TOP]
    base = equal_weight_growth(market, row["panel"])
    yearly = [equal_weight_growth(market, (w,)) for w in check]
    found = []
    for score, genome_id, _ in top:
        e = evaluate(store.genome(genome_id), market, check, x.simulator, x.eligibility)
        found.append(
            {
                "genome": genome_id,
                "breeding": score - base,
                "check": e.score - float(np.mean(yearly)),
                "check_by_year": [r["log_growth"] for r in e.runs],
                "drawdown": max(float(r["max_drawdown"] or 0) for r in e.runs),
                "turnover": float(np.mean([float(r["turnover"] or 0) for r in e.runs])),
            }
        )
    out = {"arm": arm, "seed": seed, "top": found, "benchmark_by_year": yearly,
           "benchmark_breeding": base, "seconds": time.perf_counter() - began}  # fmt: skip
    (Path(folder) / f"{arm}-{seed}.json").write_text(json.dumps(out, indent=1))
    print(f"{arm} {seed} done in {out['seconds']:.0f} s", flush=True)
    return out


def main() -> None:
    folder = Path(sys.argv[1])
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    generations = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    folder.mkdir(parents=True)  # refuses to overwrite an earlier trial
    jobs = [(str(folder), a, s, generations) for s in range(1, seeds + 1) for a in ARMS]
    with mp.get_context("spawn").Pool(6) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    print("\nYearly log growth minus the benchmark, average of each search's top four")
    for arm in ARMS:
        mine = [r for r in rows if r["arm"] == arm]
        for name in ("breeding", "check"):
            v = np.array([np.mean([g[name] for g in r["top"]]) for r in mine])
            print(f"  {arm:19} {name:9} {v.mean():+.3f}  range {v.min():+.3f} to {v.max():+.3f}  "
                  f"above benchmark {np.sum(v > 0)}/{len(v)}")  # fmt: skip
        years = np.mean([g["check_by_year"] for r in mine for g in r["top"]], axis=0)
        print(f"  {'':19} by year   {dict(zip(YEARS, years.round(3).tolist(), strict=True))}")
        worst = max(g["drawdown"] for r in mine for g in r["top"])
        turn = np.mean([g["turnover"] for r in mine for g in r["top"]])
        print(f"  {'':19} worst drawdown {worst:.0%}, turnover {turn:.1f} times a year")
    print("  benchmark by year  ", np.round(rows[0]["benchmark_by_year"], 3).tolist(),
          f"breeding {rows[0]['benchmark_breeding']:+.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
