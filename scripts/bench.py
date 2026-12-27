"""Seconds per candidate for a panel of runs, and scaling over spawned workers.

uv run python scripts/bench.py [instruments]
"""

from __future__ import annotations

import multiprocessing as mp
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from evotrader.genome.operators import random_genome
from evotrader.sim.config import SimConfig
from evotrader.sim.fast import simulate
from evotrader.sim.market import Market, load_market, save_market
from evotrader.sim.synthetic import make_market

WINDOWS = [(300 + 400 * k, 300 + 400 * k + 500) for k in range(12)]  # 12 runs of about 2 years
_market: Market


def _open(path: str) -> None:
    global _market
    _market = load_market(Path(path), verify=False)
    _score(0)  # compile, or load compiled code, before timing


def _score(seed: int) -> float:
    began = time.perf_counter()
    genome = random_genome(random.Random(seed))
    for a, b in WINDOWS:
        simulate(genome, _market, a, b, SimConfig())
    return time.perf_counter() - began


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m"
        began = time.perf_counter()
        save_market(make_market(0, 5300, n, signal=0.3), path, {"source": "bench"})
        size = sum(f.stat().st_size for f in path.iterdir()) / 1e9
        print(f"market 5300 x {n}: built in {time.perf_counter() - began:.0f} s, {size:.2f} GB")
        for workers in (1, 2, 4, 6, 8):
            with mp.get_context("spawn").Pool(workers, _open, (str(path),)) as pool:
                pool.map(_score, range(workers * 4), chunksize=1)  # warm up
                began = time.perf_counter()
                times = pool.map(_score, range(1000, 1240), chunksize=4)
                wall = time.perf_counter() - began
            print(
                f"{workers} workers: {len(times) / wall:6.1f} candidates/s; per candidate "
                f"mean {np.mean(times):.3f} s, median {np.median(times):.3f} s, "
                f"max {np.max(times):.3f} s"
            )


if __name__ == "__main__":
    main()
