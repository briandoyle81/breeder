import dataclasses
import random

import numpy as np
import pytest

from evotrader.genome.grammar import FEATURE_INDEX, MARKET_FEATURES, Genome
from evotrader.genome.operators import crossover, random_genome
from evotrader.sim.calendar import settlement_lag, us_sessions
from evotrader.sim.config import SimConfig
from evotrader.sim.fast import simulate
from evotrader.sim.features import compute_features
from evotrader.sim.ledger import Ledger, LedgerError
from evotrader.sim.market import MICRO, Market, MarketError, load_market, save_market
from evotrader.sim.reference import simulate_reference
from evotrader.sim.result import SimResult, measure
from evotrader.sim.synthetic import make_market

USD = MICRO
YES = ("gt", ("const", "U", 1.0), ("const", "U", 0.0))
NO = ("lt", ("const", "U", 1.0), ("const", "U", 0.0))


def hold_all(period=1, holdings=3, weight=0.2, entry=YES, exit=NO):
    flat_rank, size = ("const", "R", 0.0), ("const", "U", weight)
    return Genome(entry, exit, flat_rank, flat_rank, size, size, period, holdings, 0, 0)


def test_tdd_accounting_example():
    book = Ledger(1000 * USD)
    book.buy(0, 10, 10 * USD, 1 * USD)
    assert (book.cash, book.equity) == (899 * USD, 999 * USD)
    book.split(0, 2, 1, 5 * USD)
    assert book.positions[0].shares == 20 and book.equity == 999 * USD
    book.dividend(0, USD // 10, paid_on=5)
    assert book.cash == 899 * USD and book.equity == 1001 * USD
    book.settle(5)
    assert book.cash == 901 * USD
    book.sell(0, 20, 5 * USD + USD // 2, 1 * USD, settles_on=8)
    assert book.cash == 901 * USD  # proceeds are not spendable yet
    book.settle(8)
    assert book.cash == book.equity == 1010 * USD and not book.positions


def test_ledger_refuses_impossible_trades():
    book = Ledger(100 * USD)
    with pytest.raises(LedgerError):
        book.buy(0, 11, 10 * USD, 0)
    with pytest.raises(LedgerError):
        book.sell(0, 1, 10 * USD, 0, 1)
    book.buy(0, 3, 10 * USD, 0)
    with pytest.raises(LedgerError):
        book.sell(0, 4, 10 * USD, 0, 1)
    book.split(0, 1, 2, 20 * USD)  # 1.5 shares: one share plus $10 cash
    assert book.positions[0].shares == 1 and book.cash == 80 * USD


def flat(sessions=12, n=2, price=10, **changes):
    """A market with constant prices, so every change in equity has a known cause."""
    shape = (sessions, n)
    px = np.full(shape, price * USD, np.int64)
    base = make_market(0, sessions, n, messy=False)
    ones = np.ones(shape, np.int64)
    m = dataclasses.replace(
        base, open=px, close=px.copy(), valid=np.ones(shape, bool), eligible=np.ones(shape, bool),
        adv_usd=np.full(shape, 10**15), split_num=ones, split_den=ones.copy(),
        dividend=np.zeros(shape, np.int64), delist_session=np.full(n, -1),
        delist_value=np.zeros(n, np.int64), settle_lag=np.full(sessions, 3),
    )  # fmt: skip
    return dataclasses.replace(m, **changes)


FREE = SimConfig(slippage_bp=0, commission_per_share=0, cash_reserve_bp=0, price_gap_bp=0)


def both(genome, m, start, stop, cfg):
    a, b = simulate(genome, m, start, stop, cfg), simulate_reference(genome, m, start, stop, cfg)
    assert np.array_equal(a.equity, b.equity)
    assert np.array_equal(a.fills, b.fills)
    assert np.array_equal(a.option_fills, b.option_fills)
    assert (a.fees, a.missing_exits, a.tax) == (b.fees, b.missing_exits, b.tax)
    return a


def test_first_trade_is_next_open_and_costs_are_charged():
    cfg = SimConfig(slippage_bp=10, commission_per_share=5000, cash_reserve_bp=0)
    r = both(hold_all(), flat(), 0, 12, cfg)
    assert r.fills[:, 0].min() == 1  # decided at close 0, filled at open 1
    assert (r.fills[:, 3] == 10_010_000).all()
    shares = r.fills[:, 2].sum()
    assert r.equity[-1] == 100_000 * USD - shares * 10_000 - r.fees and r.fees == shares * 5000


def test_sale_proceeds_wait_for_settlement():
    # Hold A fully; it exits at session 4 and B becomes the only candidate.
    m = flat(sessions=14)
    feats = np.full_like(m.features, np.nan)
    feats[:, 0, 0] = np.where(np.arange(14) < 4, 1.0, -1.0)
    feats[:, 0, 1] = -feats[:, 0, 0]
    m = dataclasses.replace(m, features=feats)
    up = ("gt", ("feat", "ret_1"), ("const", "R", 0.0))
    cfg = dataclasses.replace(FREE, max_weight_bp=10_000)
    r = both(hold_all(entry=up, weight=1.0), m, 0, 14, cfg)
    assert r.fills[:, :3].tolist() == [[1, 0, 10_000], [5, 0, -10_000], [9, 1, 10_000]]
    # Sold at open 5, settles on 8 (T+3), so the buy is decided at close 8 and fills at open 9.


def test_weight_genes_blend_the_two_kinds_of_signal():
    m = flat(n=4)
    feats = np.full_like(m.features, np.nan)
    feats[:, FEATURE_INDEX["ret_1"]] = [4.0, 3.0, 2.0, 1.0]  # places 3 2 1 0
    feats[:, FEATURE_INDEX["roa"]] = [0.1, 0.4, 0.2, 0.3]  # places 0 3 1 2
    m = dataclasses.replace(m, features=feats)

    def picks(weight, m=m):
        g = dataclasses.replace(
            hold_all(period=63, holdings=1),
            rank_technical=("feat", "ret_1"),
            rank_fundamental=("feat", "roa"),
            rank_weight=weight,
        )
        return both(g, m, 0, 12, FREE).fills[:, 1].tolist()

    assert (picks(0), picks(30), picks(100)) == ([0], [1], [1])
    assert picks(20) == [0]  # 0.8*3 + 0 = 2.4 beats 0.8*2 + 0.2*3 = 2.2
    feats[:, FEATURE_INDEX["roa"], :2] = np.nan
    assert picks(0) == [0]  # a formula with no say cannot exclude a stock
    assert picks(60) == [3]  # without roa a stock cannot be judged, so only 2 and 3 are left


def test_empty_places_are_filled_daily_without_selling_the_rest():
    # Two places. A leaves at session 4; C, not B, is replaced, though all re-picks are "never".
    m = flat(sessions=20, n=4)
    feats = np.full_like(m.features, np.nan)
    feats[:, FEATURE_INDEX["ret_1"]] = [0.4, 0.3, 0.2, 0.1]
    feats[4:, FEATURE_INDEX["ret_1"], 0] = -0.1
    feats[2:, FEATURE_INDEX["ret_1"], 3] = 0.5  # now ranks first, but every place is taken
    m = dataclasses.replace(m, features=feats)
    up = ("gt", ("feat", "ret_1"), ("const", "R", 0.0))
    down = ("lt", ("feat", "ret_1"), ("const", "R", 0.0))
    g = dataclasses.replace(
        hold_all(period=0, holdings=2, weight=1.0, entry=up, exit=down),
        rank_technical=("feat", "ret_1"),
    )
    cfg = dataclasses.replace(FREE, max_weight_bp=5_000)
    fills = both(g, m, 1, 20, cfg).fills[:, :3].tolist()
    # The sale at open 5 settles on session 8, so D is bought at open 9. B is never touched.
    assert fills == [[2, 0, 5_000], [2, 1, 5_000], [5, 0, -5_000], [9, 3, 5_000]]


def test_taxes_by_hand():
    m = flat(sessions=20)
    m.open[5:, 0] = m.close[5:, 0] = 15 * USD  # A gains $5 a share and is sold
    m.open[5:, 1] = m.close[5:, 1] = 12 * USD  # B gains $2 and is kept
    m.dividend[3, 1] = USD
    feats = np.full_like(m.features, 0.0)
    feats[:, FEATURE_INDEX["ret_1"], 0] = np.where(np.arange(20) < 6, 1.0, -1.0)
    feats[:, FEATURE_INDEX["ret_1"], 1] = 1.0
    m = dataclasses.replace(m, features=feats)
    up = ("gt", ("feat", "ret_1"), ("const", "R", 0.0))
    g = hold_all(period=0, holdings=2, weight=1.0, entry=up, exit=("not", up))
    cfg = dataclasses.replace(FREE, max_weight_bp=1_000, tax_short_bp=2_400, tax_long_bp=1_500)
    r = both(g, m, 0, 20, cfg)
    # 1,000 shares each: $5,000 taken early, $2,000 still open and $1,000 of dividends.
    assert r.tax == (5_000 * 0.24 + 3_000 * 0.15) * USD
    assert r.equity[-1] == 108_000 * USD - r.tax and r.equity[-2] == 108_000 * USD


def test_wash_sales_move_the_loss_into_the_new_shares():
    book = Ledger(100_000 * USD, today=100)
    book.buy(0, 100, 10 * USD, 0)
    book.today = 200
    book.sell(0, 100, 7 * USD, 0, 1)  # $300 lost
    assert book.short_gain == -300 * USD
    book.today = 230
    book.buy(0, 40, 8 * USD, 0)  # day 30: 40 of the 100 shares are replaced
    assert (book.short_gain, book.positions[0].deferred) == (-180 * USD, 120 * USD)
    book.today = 231
    book.buy(0, 60, 8 * USD, 0)  # day 31: too late to matter
    assert book.short_gain == -180 * USD
    book.today = 300
    book.sell(0, 100, 9 * USD, 0, 1)  # $100 gained, less the $120 moved here
    assert book.short_gain == (-180 + 100 - 120) * USD and not book.positions

    book = Ledger(100_000 * USD, today=100)
    book.buy(0, 100, 10 * USD, 0)
    book.today = 190
    book.buy(0, 50, 10 * USD, 0)  # bought before the sale, and still held after it
    book.today = 200
    book.sell(0, 100, 7 * USD, 0, 1)
    assert (book.short_gain, book.positions[0].deferred) == (-150 * USD, 150 * USD)
    assert book.tax(10_000, 10_000) == -450 * USD  # nothing is lost, only moved


def test_relative_sizes_survive_the_cap():
    m = flat(n=2)
    feats = m.features.copy()
    feats[:, FEATURE_INDEX["rank_roa"]] = [0.9, 0.3]
    m = dataclasses.replace(m, features=feats)
    cfg = dataclasses.replace(FREE, max_weight_bp=8_000)
    g = dataclasses.replace(
        hold_all(period=63, weight=0.9), size_fundamental=("feat", "rank_roa"), size_weight=100
    )
    bought = both(g, m, 0, 12, cfg).fills[:, 2]
    assert bought[0] / bought[1] == pytest.approx(3, abs=0.01)


def test_dividend_split_and_delisting_conserve_value():
    m = flat(sessions=30)
    m.dividend[3, 0] = USD
    m.split_num[5, 0] = 2
    m.open[5:, 0] = m.close[5:, 0] = 5 * USD
    m.valid[8:, 1] = False
    m.eligible[8:, 1] = False
    m = dataclasses.replace(
        m, delist_session=np.array([-1, 10]), delist_value=np.array([0, 4 * USD])
    )
    r = both(hold_all(period=63, weight=0.1), m, 0, 30, FREE)
    # $10,000 in each stock: +$1,000 dividend, split neutral, -$6,000 on the $4 payout.
    steps = np.diff(r.equity) // USD
    assert {int(i) + 1: int(steps[i]) for i in np.flatnonzero(steps)} == {3: 1000, 10: -6000}


def test_fast_matches_reference_on_messy_markets():
    rng = random.Random(11)
    fills = 0
    for seed in range(6):
        m = make_market(seed, 420, 25, signal=0.5)
        pool = [random_genome(rng) for _ in range(20)]
        for _ in range(15):
            pool += crossover(*rng.sample(pool, 2), rng)
        cfg = SimConfig(
            initial_cash=rng.choice([5_000, 100_000, 50_000_000]) * USD,
            slippage_bp=rng.randrange(50),
            commission_per_order=rng.choice([0, USD]),
            participation_bp=rng.choice([1, 100]),
            max_gross_bp=rng.choice([5_000, 10_000]),
            drift_band_pct=rng.choice([0, 20]),
            max_weight_bp=rng.choice([200, 2_000]),
            tax_short_bp=2_400,
            tax_long_bp=1_500,
        )
        for g in pool:
            g = dataclasses.replace(
                g, max_holdings=rng.choice([1, 3, 5, 10, 20, 1000])
            )  # often binds
            start = rng.randrange(260)
            fills += len(both(g, m, start, rng.randrange(start + 2, 421), cfg).fills)
    assert fills > 20_000


def test_future_data_cannot_change_past_decisions():
    m = make_market(3, 400, 20)
    cut = 330
    rng = np.random.default_rng(0)

    def scramble(x, low, high):
        y = x.copy()
        y[cut:] = rng.integers(low, high, y[cut:].shape)
        return y

    close = scramble(m.close, USD, 90 * USD)
    open_ = np.concatenate([m.open[:cut], close[cut:]])
    volume = np.where(m.valid, 1_000_000, 0)
    valid = m.valid.copy()
    valid[cut:] = True
    eligible = m.eligible.copy()
    eligible[cut:] = rng.random(eligible[cut:].shape) < 0.5
    num, dividend = m.split_num.copy(), scramble(m.dividend, 0, USD)
    num[cut:][rng.random(num[cut:].shape) < 0.02] = 2
    company = m.features[:, len(MARKET_FEATURES) :]
    changed = company.copy()
    changed[cut:] = rng.random(changed[cut:].shape)
    before = compute_features(
        m.close, m.valid, m.eligible, volume, m.split_num, m.split_den, m.dividend
    )
    after = compute_features(close, valid, eligible, volume, num, m.split_den, dividend)
    before = np.concatenate([before, company], axis=1)
    after = np.concatenate([after, changed], axis=1)
    assert np.array_equal(before[:cut], after[:cut], equal_nan=True)
    assert not np.array_equal(before[cut:], after[cut:], equal_nan=True)

    a = dataclasses.replace(m, features=before)
    b = dataclasses.replace(
        m, features=after, close=close, open=open_, valid=valid, eligible=eligible,
        split_num=num, dividend=dividend, delist_session=np.full(20, -1),
    )  # fmt: skip
    a = dataclasses.replace(
        a, delist_session=np.where(m.delist_session < cut, m.delist_session, -1)
    )
    b = dataclasses.replace(b, delist_session=a.delist_session)
    traded = 0
    for s in range(40):
        g = random_genome(random.Random(s), options=True)
        x, y = (simulate(g, k, 260, 400, SimConfig()) for k in (a, b))
        assert np.array_equal(x.equity[: cut - 260], y.equity[: cut - 260])
        assert np.array_equal(x.fills[x.fills[:, 0] < cut], y.fills[y.fills[:, 0] < cut])
        x_opt, y_opt = (r.option_fills[r.option_fills[:, 0] < cut] for r in (x, y))
        # On the last session before the cut, what an expired option was worth is still past data.
        assert np.array_equal(x_opt, y_opt)
        traded += len(x.fills)
    assert traded > 100


def test_full_repicks_do_not_depend_on_window_start():
    m = flat(sessions=60)
    for start in (0, 7, 13):
        feats = np.zeros_like(m.features)
        feats[:, FEATURE_INDEX["ret_1"], 0] = 0.5
        feats[start + 1 :, FEATURE_INDEX["ret_1"], 1] = 1.0  # B overtakes A after A is bought
        g = dataclasses.replace(hold_all(period=10, holdings=1), rank_technical=("feat", "ret_1"))
        fills = both(g, dataclasses.replace(m, features=feats), start, 60, FREE).fills
        sold = fills[fills[:, 2] < 0]
        assert fills[0, 0] == start + 1 and len(sold) == 1  # buying does not wait
        assert (sold[0, 0] - 1) % 10 == 0


def test_metrics_by_hand():
    eq = np.array([100, 110, 99, 120], dtype=np.int64) * USD
    r = measure(SimResult(eq, np.array([[1, 0, 5, 10 * USD]]), 0, 0))
    assert r.max_drawdown == pytest.approx(0.1) and r.total_return == pytest.approx(0.2)
    assert r.log_growth == pytest.approx(np.log(1.2) * 252 / 3)
    assert r.turnover == pytest.approx(50 / 2 / (3 / 252) / 107.25)
    idle = measure(SimResult(np.full(5, USD), np.empty((0, 4), np.int64), 0, 0))
    assert idle.sharpe is None and idle.log_growth == 0


def test_snapshot_is_immutable_and_tamper_evident(tmp_path):
    m = make_market(1, 300, 5)
    sid = save_market(m, tmp_path / "m", {"source": "synthetic"})
    again = load_market(tmp_path / "m")
    assert again.snapshot_id == sid and np.array_equal(again.close, m.close)
    assert not again.close.flags.writeable
    with pytest.raises(FileExistsError):
        save_market(m, tmp_path / "m", {})
    np.save(tmp_path / "m" / "close.npy", m.close + 1)
    with pytest.raises(MarketError):
        load_market(tmp_path / "m")


def test_calendar():
    days = us_sessions("2001-09-01", "2001-09-30").tolist()
    assert 20010910 in days and 20010911 not in days and 20010917 in days
    lags = settlement_lag(np.array([20170901, 20170905, 20240524, 20240528]))
    assert lags.tolist() == [3, 2, 2, 1]


def test_market_type():
    assert isinstance(make_market(1, 100, 4), Market)
