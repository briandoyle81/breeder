"""Score a genome by its profit over a fixed panel of simulated runs."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from ..genome.grammar import Genome
from ..sim.config import SimConfig
from ..sim.fast import simulate
from ..sim.market import Market
from ..sim.result import measure

FITNESS_VERSION = "mean-log-growth-1"
Window = tuple[int, int]  # sessions [start, stop)


@dataclass(frozen=True)
class PanelRules:
    windows: int
    min_sessions: int
    max_sessions: int
    first_date: int  # yyyymmdd; earlier sessions are warm-up only
    last_date: int  # nothing after this date is ever simulated
    recent_windows: int  # how many of the runs start on or after recent_from; 0 for no split
    recent_from: int  # yyyymmdd; with a split, the other runs end before this date
    check_every: int  # hold back every n-th calendar year from breeding; 0 for none
    check_offset: int  # which one: 0 holds back the year of first_date and every n-th after it


def check_years(rules: PanelRules, market: Market) -> tuple[Window, ...]:
    """The held-back calendar years, as one run each. No breeding run touches them."""
    if not rules.check_every:
        return ()
    first, last = rules.first_date // 10_000, rules.last_date // 10_000
    years = range(first + rules.check_offset, last + 1, rules.check_every)
    edges = [np.searchsorted(market.dates, (y * 10_000, (y + 1) * 10_000)) for y in years]
    return tuple((int(a), int(b)) for a, b in edges)


@dataclass(frozen=True)
class Eligibility:
    max_drawdown: float  # worst allowed in any run
    min_fills_per_year: float  # average over the panel
    min_active_share: float  # share of runs with at least one trade


@dataclass(frozen=True)
class Evaluation:
    score: float  # annualized log growth after costs, averaged over runs
    eligible: bool
    reason: str
    fingerprint: str
    runs: tuple[dict[str, float | int | None], ...]


def draw_panel(rules: PanelRules, market: Market, seed: int) -> tuple[Window, ...]:
    """Pick runs with varied start dates and lengths, spread evenly within each era.

    Weighting recent years is done by giving them more of the runs, so every run still counts
    equally in the score.
    """
    first = int(np.searchsorted(market.dates, rules.first_date))
    stop = int(np.searchsorted(market.dates, rules.last_date, side="right"))
    if not 2 <= rules.min_sessions <= rules.max_sessions or rules.windows < 1:
        raise ValueError("invalid panel rules")
    if not 0 <= rules.recent_windows <= rules.windows:
        raise ValueError("recent_windows must be between 0 and windows")
    eras = [(first, stop, rules.windows)]
    if rules.recent_windows:
        if not rules.first_date <= rules.recent_from <= rules.last_date:
            raise ValueError("recent_from must be inside the panel's date range")
        split = int(np.searchsorted(market.dates, rules.recent_from))
        older = rules.windows - rules.recent_windows
        eras = [(first, split, older), (split, stop, rules.recent_windows)]
    if rules.check_every and not 0 <= rules.check_offset < rules.check_every >= 2:
        raise ValueError("check_offset must be below check_every, which must be 0 or at least 2")
    held_back = check_years(rules, market)
    if any(count and end - begin < rules.max_sessions for begin, end, count in eras):
        raise ValueError("the panel's date range is shorter than its longest run")
    rng = random.Random(seed)
    panel = []
    for begin, end, count in eras:
        for k in range(count):
            length = rng.randint(rules.min_sessions, rules.max_sessions)
            starts = np.arange(begin, end - length)
            for a, b in held_back:
                starts = starts[(starts + length <= a) | (starts >= b)]
            if not len(starts):
                raise ValueError("no run of this length fits between the held-back years")
            # One start per equal slice of the era, so no stretch is missed by chance.
            start = int(starts[int(len(starts) * (k + rng.random()) / count)])
            panel.append((start, start + length))
    return tuple(panel)


def panel_seed(seed: int, generation: int) -> int:
    """Seed for one generation's runs. Searches that share `seed` face the same runs."""
    return random.Random(f"panel {seed} {generation}").getrandbits(64)


def evaluate(
    genome: Genome,
    market: Market,
    panel: tuple[Window, ...],
    sim: SimConfig,
    limits: Eligibility,
) -> Evaluation:
    results = [simulate(genome, market, a, b, sim) for a, b in panel]
    metrics = [measure(r) for r in results]
    years = sum(b - a - 1 for a, b in panel) / 252.0
    reason = ""
    if max(m.max_drawdown for m in metrics) > limits.max_drawdown:
        reason = "drawdown"
    elif sum(m.fills > 0 for m in metrics) < limits.min_active_share * len(panel):
        reason = "inactive"
    elif sum(m.fills for m in metrics) < limits.min_fills_per_year * years:
        reason = "too few trades"
    return Evaluation(
        score=sum(m.log_growth for m in metrics) / len(metrics),
        eligible=not reason,
        reason=reason,
        fingerprint="".join(r.fingerprint[:8] for r in results),
        runs=tuple(
            {
                "start": int(market.dates[a]),
                "stop": int(market.dates[b - 1]),
                "log_growth": m.log_growth,
                "max_drawdown": m.max_drawdown,
                "sharpe": m.sharpe,
                "turnover": m.turnover,
                "fills": m.fills,
            }
            for (a, b), m in zip(panel, metrics, strict=True)
        ),
    )


def equal_weight_growth(market: Market, panel: tuple[Window, ...], tax_bp: int = 0) -> float:
    """Benchmark: annualized log growth of holding every eligible stock equally, with no costs.

    Like an index fund it takes no gains, so its whole profit is taxed at the long-term rate.
    """
    total = 0.0
    for a, b in panel:
        growth = 0.0
        for t in range(a + 1, b):
            held = market.eligible[t - 1]
            before = market.close[t - 1, held].astype(np.float64)
            ratio = market.split_num[t, held] / market.split_den[t, held]
            after = np.where(market.valid[t, held], market.close[t, held], before / ratio)
            gone = market.delist_session[held] == t
            after = np.where(gone, market.delist_value[held], after)
            if len(before):
                growth += np.log(np.mean((after + market.dividend[t, held]) * ratio / before))
        growth = np.log1p(np.expm1(growth) * (1 - tax_bp / 10_000))
        total += growth / ((b - a - 1) / 252.0)
    return total / len(panel)
