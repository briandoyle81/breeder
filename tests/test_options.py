import dataclasses
import json
import random
from datetime import date

import numpy as np
import pytest
from test_sim import FREE, NO, USD, YES, both, flat, hold_all

from evotrader.genome.grammar import (
    FEATURE_INDEX,
    OPTION_GENES,
    Genome,
    GenomeError,
    OptionGenes,
)
from evotrader.genome.operators import crossover, mutate, random_genome
from evotrader.sim.config import SimConfig
from evotrader.sim.fast import simulate
from evotrader.sim.market import day_numbers
from evotrader.sim.options import (
    expirations,
    fair_price,
    forecast_volatility,
    half_spread,
    lowest_close,
)
from evotrader.sim.synthetic import make_market

BASE = OptionGenes(
    call_when=YES, put_when=NO, call_cover=100, put_cash=0, call_distance=10, put_distance=10,
    put_level=0, months=1, tiers=1, tier_step=0, max_price=0, take_profit=0,
)  # fmt: skip


def market(price_after=10, change_on=8, sessions=40, n=1, vol=0.4):
    """Flat at $10 with a known volatility, then one jump at the open of `change_on`."""
    m = flat(sessions=sessions, n=n)
    feats = np.full_like(m.features, np.nan)
    feats[:, FEATURE_INDEX["vol_20"]] = feats[:, FEATURE_INDEX["vol_60"]] = vol
    m.open[change_on:] = m.close[change_on:] = int(price_after * USD)
    return dataclasses.replace(m, features=feats)


def owner(options, weight=0.5, holdings=1):
    return dataclasses.replace(
        hold_all(period=0, holdings=holdings, weight=weight), options=options
    )


CFG = dataclasses.replace(FREE, max_weight_bp=5_000, tax_short_bp=3_000, tax_long_bp=1_000)


def expiry_session(m, sold):
    """Last session on or before the first monthly expiration, seen from the evening before."""
    days = day_numbers(m.dates)
    return int(np.searchsorted(days, expirations(days)[sold - 1, 1], side="right")) - 1


def test_call_that_expires_worthless_earns_the_premium():
    m = market()
    r = both(owner(BASE), m, 0, 40, CFG)
    t, i, kind, shares, strike, bid = r.option_fills[0].tolist()
    assert (t, i, kind, shares, strike) == (3, 0, 0, -5_000, 11 * USD)
    # Bought at open 1. On session 2 the January call would fetch under five cents, so it waits.
    mid = fair_price(
        True, 10 * USD, 11 * USD, expirations(day_numbers(m.dates))[2, 1] - day_numbers(m.dates)[3],
        forecast_volatility(np.float32(0.4), np.float32(0.4), 0.0), 10_000,
    )  # fmt: skip
    assert bid == mid - half_spread(mid, 500)
    end = expiry_session(m, t)
    assert r.option_fills[1].tolist() == [end, 0, 0, 5_000, 11 * USD, 0]
    assert r.equity[end] == 100_000 * USD + 5_000 * (bid - 6_500)
    assert len(r.fills) == 1  # the stock was kept


def test_call_that_ends_above_the_strike_takes_the_shares():
    m = market(price_after=15)
    r = both(owner(BASE), m, 0, 40, CFG)
    end = expiry_session(m, 3)
    assert r.fills[1].tolist() == [end, 0, -5_000, 11 * USD]  # $11, though the stock is at $15
    premium = r.option_fills[0, 5] - 6_500
    assert r.equity[end] == 100_000 * USD + 5_000 * (USD + premium)
    stop = end + 2  # before anything else is sold: the whole gain is short-term
    r = both(owner(BASE), m, 0, stop, CFG)
    assert r.tax == 5_000 * (USD + premium) * 3_000 // 10_000


def test_put_below_the_strike_buys_more_at_the_strike():
    puts = dataclasses.replace(BASE, call_when=NO, put_when=YES, put_cash=50)
    m = market(price_after=5)
    r = both(owner(puts, weight=0.4), m, 0, 40, CFG)
    t, _, kind, shares, strike, bid = r.option_fills[0].tolist()
    assert (t, kind, strike) == (3, 1, 9 * USD)
    assert -shares == 50_000 // 900 * 100  # half the portfolio in cash behind $9 strikes
    end = expiry_session(m, 3)
    assert r.fills[1].tolist() == [end, 0, -shares, 9 * USD]
    lost = 4_000 * 5 * USD + -shares * (4 * USD - (bid - 6_500))
    assert r.equity[end] == 100_000 * USD - lost  # far more than "loss of profit"


def test_puts_can_wait_for_a_down_day_and_a_support_level():
    down = ("lt", ("feat", "ret_1"), ("const", "R", -0.01))
    g = dataclasses.replace(
        BASE, call_when=NO, put_when=down, put_cash=50, put_level=250, put_distance=5
    )
    m = market(vol=0.9)
    m.close[1, 0] = 8 * USD  # the low
    m.features[:, FEATURE_INDEX["ret_1"]] = 0.0
    m.features[6, FEATURE_INDEX["ret_1"]] = -0.03
    r = both(owner(g), m, 0, 12, CFG)
    assert r.option_fills[:, [0, 2, 4]].tolist() == [[7, 1, 7_500_000]]  # $7.60, rounded down


def test_selling_the_stock_buys_back_its_calls():
    m = market(price_after=20)
    out = ("gt", ("feat", "ret_1"), ("const", "R", 0.0))
    m.features[:, FEATURE_INDEX["ret_1"]] = np.where(np.arange(40) >= 9, 1.0, -1.0)[:, None]
    g = dataclasses.replace(owner(BASE), exit=out, entry=("not", out))
    r = both(g, m, 0, 14, CFG)
    assert r.fills[1].tolist() == [10, 0, -5_000, 20 * USD]
    assert r.option_fills[1, [0, 3]].tolist() == [10, 5_000] and r.option_fills[1, 5] >= 9 * USD


def test_profits_are_taken_early_and_tiers_spread_out():
    g = dataclasses.replace(BASE, take_profit=50, tiers=3, tier_step=10)
    m = market(price_after=7, sessions=120)
    r = both(owner(g), m, 0, 12, CFG)
    sold = r.option_fills[:3]
    assert sold[:, 4].tolist() == [11 * USD, 12 * USD, 13 * USD]
    assert sold[:, 3].tolist() == [-1_700, -1_700, -1_600]
    closed = r.option_fills[r.option_fills[:, 3] > 0]
    assert len(closed) == 3 and (closed[:, 0] == 9).all()  # seen at close 8, bought at open 9


def test_simulators_agree_when_options_are_sold():
    rng = random.Random(5)
    kinds = np.zeros(2, int)
    assigned = 0
    for seed in range(6):
        m = make_market(seed + 50, 420, 20, signal=0.5)
        for _ in range(45):
            g = random_genome(rng, options=True)
            other = random_genome(rng, options=True)
            g = mutate(crossover(g, other, rng)[0], rng, options=True)[0]
            if g.options is None:
                continue
            g = dataclasses.replace(g, max_holdings=rng.choice([1, 3, 5, 10, 20]))
            if rng.random() < 0.5:
                o = dataclasses.replace(g.options, call_when=YES, put_when=YES)
                g = dataclasses.replace(g, options=o, entry=YES)
            cfg = SimConfig(
                initial_cash=rng.choice([100_000, 1_000_000, 50_000_000]) * USD,
                commission_per_share=rng.choice([0, 5_000]),
                commission_per_order=rng.choice([0, USD]),
                participation_bp=rng.choice([1, 100]),
                max_weight_bp=rng.choice([500, 2_000]),
                option_richness_bp=rng.choice([9_000, 10_000, 13_000]),
                tax_short_bp=3_000,
                tax_long_bp=2_000,
            )
            start = rng.randrange(260)
            r = both(g, m, start, rng.randrange(start + 2, 421), cfg)
            o = r.option_fills
            kinds += [int((o[:, 2] == k).sum()) for k in (0, 1)]
            assigned += int(((o[:, 3] > 0) & (o[:, 5] > 0)).sum())
    assert kinds.min() > 1_000 and assigned > 500


def test_dear_stocks_are_not_bought():
    m = market(n=2)
    m.open[:, 1] = m.close[:, 1] = 21 * USD
    g = dataclasses.replace(BASE, max_price=20)
    bought = both(owner(g, holdings=2), m, 0, 8, CFG).fills
    assert bought[:, 1].tolist() == [0]


def test_price_formula():
    # With the smile's factor at the money, 1.039, this is a plain Black-Scholes price.
    call = fair_price(True, 100 * USD, 100 * USD, 365, 0.2 / 1.039, 10_000) / USD
    assert call == pytest.approx(7.9656, abs=0.001)  # textbook value at 20%, no interest
    for strike in (80, 95, 100, 110, 130):
        c, p = (fair_price(k, 100 * USD, strike * USD, 60, 0.4, 10_000) for k in (True, False))
        assert c - p == pytest.approx((100 - strike) * USD, abs=3)  # put-call parity
    assert fair_price(False, 90 * USD, 100 * USD, 0, 0.4, 10_000) == 10 * USD


def test_expirations_and_support():
    day = date(2023, 6, 1).toordinal()
    found = [date.fromordinal(d) for d in expirations(np.array([day, day + 2]))[:, 1].tolist()]
    assert found == [date(2023, 6, 16), date(2023, 7, 21)]  # 13 days is too close
    m = flat(sessions=10, n=1)
    m.close[2] = 8 * USD
    m.split_num[5] = 2  # $8 then is $4 in today's shares
    args = (m.close, m.valid, m.split_num, m.split_den, 9, 0)
    assert lowest_close(*args, 250) == 4 * USD and lowest_close(*args, 3) == 10 * USD


def test_option_genes_breed_and_are_checked():
    rng = random.Random(9)
    pool = [random_genome(rng, options=True) for _ in range(300)]
    share = np.mean([g.options is not None for g in pool])
    assert 0.4 < share < 0.6
    assert all(random_genome(rng).options is None for _ in range(50))
    assert all(mutate(g, rng)[0].options is None for g in pool if g.options is None)
    for _ in range(2_000):
        a, b = rng.sample(pool, 2)
        for g in (*crossover(a, b, rng), mutate(a, rng, options=True)[0]):
            assert Genome.from_json(g.canonical) == g
            pool[rng.randrange(300)] = g
    used = [g.options for g in pool if g.options]
    assert all(len({getattr(o, k) for o in used}) > 1 for k in OPTION_GENES)
    text = json.loads(next(g for g in pool if g.options).canonical)
    for change in (
        {"months": 4},
        {"call_cover": 200},
        {"extra": 1},
        {"put_when": {"feature": "roa"}},
    ):
        bad = text | {"options": text["options"] | change}
        with pytest.raises(GenomeError):
            Genome.from_json(json.dumps(bad))


def test_puts_never_use_borrowed_money():
    puts = dataclasses.replace(BASE, put_when=YES, put_cash=50, put_distance=0, tiers=3)
    m = market(price_after=1, n=3)  # a 90% crash
    r = simulate(owner(puts, holdings=3), m, 0, 40, CFG)  # raises on negative cash
    assert r.equity.min() > 0
