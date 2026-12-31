"""Breed with held-back years, choose on them, and only then open the test years (docs/trial-6.md).

uv run python scripts/trial_checked.py breed <new folder> [generations]
uv run python scripts/trial_checked.py test <folder>

`breed` never simulates a test year. It writes chosen.json, which `test` reads and does not change.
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
from evotrader.evolution.fitness import check_years, equal_weight_growth, evaluate
from evotrader.evolution.store import Store
from evotrader.sim.market import load_market

CONFIG = Path(__file__).parents[1] / "configs/trial-6.toml"
PERIODS = ((2007, 2005), (2011, 2008), (2015, 2010), (2019, 2013))  # last year, recent from
ARMS = ("profit", "random")
FOLDS = 3  # one search per third of the years held back
TOP = 4
STOPS = (25, 50, 100, 200, 300)  # generations at which breeding could have stopped
WORKERS = 6


def growth(ids: list[str], store: Store, x: Experiment, market: Any, runs: Panel) -> list[Any]:
    """Yearly log growth of each strategy in each run."""
    return [
        [r["log_growth"] for r in evaluate(store.genome(g), market, runs, x.simulator,
                                          x.eligibility).runs]
        for g in ids
    ]  # fmt: skip


def mix(each: Any) -> Any:
    """Log growth of equal money in every strategy at the start of each year."""
    return np.log(np.mean(np.exp(np.array(each)), axis=0))


def breed(args: tuple[str, str, int, int, int, int]) -> dict[str, Any]:
    folder, arm, last, recent, fold, generations = args
    began = time.perf_counter()
    x = Experiment.from_toml(CONFIG, arm=arm, seed=fold + 1, generations=generations)
    panel = replace(x.panel, last_date=last * 10_000 + 1231, recent_from=recent * 10_000 + 101,
                    check_offset=fold)  # fmt: skip
    # Random search keeps its best over all generations, so it needs one fixed set of runs.
    x = replace(x, panel=panel, panel_seed=fold + 1, redraw_panel=arm != "random")
    market = load_market(Path(x.market), verify=False)
    store = Store(Path(folder) / f"{arm}-{last}-{fold}.sqlite")
    run_id = create(store, x, market)
    run(store, run_id, local_evaluator(market, store.experiment(run_id)), market)
    if arm == "random":
        saved = store.checkpoint(run_id)
        assert saved is not None
        fours = {generations: [b[1] for b in saved[1]["best"][0][:TOP]]}
    else:
        rows = dict(store.db.execute("SELECT generation, stats FROM generation"))
        fours = {g: json.loads(rows[g - 1])["elites"] for g in STOPS if g <= generations}
        fours = fours or {generations: json.loads(rows[generations - 1])["elites"]}
    held = check_years(panel, market)
    out = {
        "arm": arm, "last": last, "fold": fold, "fours": fours,
        "years": [int(market.dates[a]) // 10_000 for a, _ in held],
        "base": [equal_weight_growth(market, (w,), x.simulator.tax_long_bp) for w in held],
        "check": {g: growth(ids, store, x, market, held) for g, ids in fours.items()},
    }  # fmt: skip
    print(f"{arm} {last} {fold} done in {time.perf_counter() - began:.0f} s", flush=True)
    return out


def summary(edge: Any) -> str:
    e = np.asarray(edge)
    se = e.std(ddof=1) / np.sqrt(len(e))
    return (
        f"{e.mean():+.4f} a year, standard error {se:.4f}, won {(e > 0).sum()} of {len(e)}, "
        f"without the best year {np.sort(e)[:-1].mean():+.4f}"
    )


def choose(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """One stopping generation for all three searches, by profit over all held-back years."""
    by_stop = {}
    for g in rows[0]["fours"]:
        by_stop[g] = np.concatenate([mix(r["check"][g]) - np.array(r["base"]) for r in rows])
    stop = max(by_stop, key=lambda g: (by_stop[g].mean(), -g))
    return {
        "arm": rows[0]["arm"], "last": rows[0]["last"], "stop": stop,
        "years": [y for r in rows for y in r["years"]], "check": by_stop[stop].tolist(),
        "all_stops": {g: float(v.mean()) for g, v in by_stop.items()},
        "genomes": [[r["fold"], g] for r in rows for g in r["fours"][stop]],
    }  # fmt: skip


def test(args: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    folder, c = args
    x = Experiment.from_toml(CONFIG)
    market = load_market(Path(x.market), verify=False)
    at = np.searchsorted(market.dates, [y * 10_000 for y in range(c["last"] + 1, c["last"] + 6)])
    runs = tuple((int(a), int(b)) for a, b in zip(at[:-1], at[1:], strict=True))
    each = []
    for fold in range(FOLDS):
        store = Store(Path(folder) / f"{c['arm']}-{c['last']}-{fold}.sqlite")
        each += growth([g for f, g in c["genomes"] if f == fold], store, x, market, runs)
    base = [equal_weight_growth(market, (w,), x.simulator.tax_long_bp) for w in runs]
    return c | {"test": (mix(each) - np.array(base)).tolist(), "each": each, "base": base}


def main() -> None:
    step, folder = sys.argv[1], Path(sys.argv[2])
    if step == "breed":
        generations = int(sys.argv[3]) if len(sys.argv) > 3 else 300
        folder.mkdir(parents=True)  # refuses to overwrite an earlier trial
        jobs = [
            (str(folder), arm, last, recent, fold, generations)
            for fold in range(FOLDS)
            for last, recent in PERIODS
            for arm in ARMS
        ]
        with mp.get_context("spawn").Pool(WORKERS) as pool:
            rows = pool.map(breed, jobs, chunksize=1)
        chosen = [
            choose([r for r in rows if r["arm"] == arm and r["last"] == last])
            for arm in ARMS
            for last, _ in PERIODS
        ]
        (folder / "chosen.json").write_text(json.dumps(chosen, indent=1))
        print("\nHeld-back years: equal money in the chosen strategies, minus the benchmark")
        for c in chosen:
            stops = {g: round(v, 4) for g, v in c["all_stops"].items()}
            print(
                f"  {c['arm']:7} to {c['last']}: stop {c['stop']}, {summary(c['check'])}; {stops}"
            )
    elif step == "test":
        chosen = json.loads((folder / "chosen.json").read_text())
        with (folder / "test.json").open("x") as f, mp.get_context("spawn").Pool(WORKERS) as pool:
            done = pool.map(test, [(str(folder), c) for c in chosen], chunksize=1)
            json.dump(done, f, indent=1)
        print("Test years: equal money in the chosen strategies, minus the benchmark")
        for arm in ARMS:
            mine = [c for c in done if c["arm"] == arm]
            for c in mine:
                print(f"  {arm:7} to {c['last']}: {summary(c['test'])}")
            print(f"  {arm:7} all years: {summary(np.concatenate([c['test'] for c in mine]))}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
