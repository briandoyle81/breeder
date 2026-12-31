import csv
import dataclasses
import datetime as dt

import numpy as np
import pytest

from evotrader.data.fundamentals import ITEMS, add_fundamentals, average_rank, recent_members
from evotrader.genome.grammar import FEATURE_INDEX, MARKET_FEATURES
from evotrader.sim.calendar import us_sessions
from evotrader.sim.market import MICRO, load_market, save_market
from evotrader.sim.synthetic import make_market

BASE = dict.fromkeys(ITEMS, 0.0) | {
    "revenue": 1000.0, "netinccmn": 100.0, "equity": 500.0, "assets": 1000.0, "debt": 200.0,
    "ncfo": 150.0, "fcf": 120.0, "gp": 400.0, "ebit": 160.0, "ev": 2100.0, "marketcap": 2000.0,
    "sharesbas": 100.0, "cashneq": 100.0, "intexp": 10.0, "currentratio": 2.0,
    "ncfdiv": -20.0, "ncfcommon": -30.0,
}  # fmt: skip


def market():
    m = make_market(0, 400, 3, messy=False)
    price = np.full((400, 3), 20 * MICRO)
    return dataclasses.replace(
        m, open=price, close=price.copy(), features=m.features[:, : len(MARKET_FEATURES)]
    )


def build(folder, m, rows, name="full"):
    """`rows` are (ticker, dimension, period end, filing date, changed items)."""
    header = ["ticker", "dimension", "date", "reportperiod", "fxusd", *ITEMS]
    with (folder / f"{name}.csv").open("w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(header)
        for ticker, dimension, period, filed, items in rows:
            item = BASE | items
            out.writerow([ticker, dimension, filed, period, 1, *(item[c] for c in ITEMS)])
    if not (folder / "base").exists():
        save_market(m, folder / "base", {})
    _, audit = add_fundamentals(folder / f"{name}.csv", folder / "base", folder / name)
    return load_market(folder / name), audit


def look(m, name, day, stock=0):
    t = np.searchsorted(m.dates, day)
    return m.features[t, FEATURE_INDEX[name], m.slot[t, stock]]


FIRST = ("S0000", "ART", "1996-12-31", "1997-02-14", {})
NEXT = ("S0000", "ART", "1997-12-31", "1998-02-17", {"revenue": 1200.0, "netinccmn": 160.0})


def test_a_filing_is_unknown_until_the_day_after(tmp_path):
    m, _ = build(tmp_path, market(), [FIRST, NEXT])
    assert np.isnan(look(m, "earnings_yield", 19970214))
    assert look(m, "earnings_yield", 19970218) == pytest.approx(0.05)  # the 17th is a holiday
    assert look(m, "roa", 19980217) != pytest.approx(0.16)
    assert look(m, "roa", 19980218) == pytest.approx(0.16)
    assert look(m, "sales_growth", 19980218) == pytest.approx(0.2)
    assert look(m, "earnings_change", 19980218) == pytest.approx(0.06)
    assert np.isnan(look(m, "sales_growth", 19970218))  # no report from a year earlier
    assert np.isnan(look(m, "roa", 19971001))  # nothing filed for 200 days
    assert np.isnan(look(m, "roa", 19970218, stock=1))


def test_restated_rows_are_ignored_and_late_corrections_wait(tmp_path):
    restated = ("S0000", "MRT", "1996-12-31", "1996-12-31", {"netinccmn": 900.0})
    fixed = ("S0000", "ART", "1996-12-31", "1997-04-01", {"netinccmn": 50.0})
    m, _ = build(tmp_path, market(), [FIRST, restated, fixed])
    assert look(m, "roa", 19970401) == pytest.approx(0.10)
    assert look(m, "roa", 19970402) == pytest.approx(0.05)


def test_value_follows_the_price_but_not_splits(tmp_path):
    m = market()
    m.close[50:, 0] = 40 * MICRO  # doubles
    m.close[60:, 0] = 10 * MICRO  # then splits 4 for 1
    m.split_num[60, 0] = 4
    m, _ = build(tmp_path, m, [FIRST])
    y = m.features[:, FEATURE_INDEX["earnings_yield"], 0]
    assert y[[49, 50, 59, 60, 70]] == pytest.approx([0.05, 0.025, 0.025, 0.025, 0.025])


def test_future_filings_change_nothing_before_them(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for k in range(3):
        for q in range(7):
            end = dt.date(1996, 9, 30) + dt.timedelta(days=91 * q)
            filed = end + dt.timedelta(days=int(rng.integers(20, 90)))
            items = {c: BASE[c] * float(rng.uniform(0.5, 1.5)) for c in ITEMS}
            rows += [(f"S000{k}", d, str(end), str(filed), items) for d in ("ARQ", "ART")]
    cut = dt.date(1997, 9, 1)
    a, _ = build(tmp_path, market(), rows)
    b, _ = build(tmp_path, market(), [r for r in rows if r[3] < str(cut)], "early")
    at = np.searchsorted(a.dates, int(cut.strftime("%Y%m%d")))
    assert np.array_equal(a.features[: at + 1], b.features[: at + 1], equal_nan=True)
    assert not np.array_equal(a.features[at + 1 :], b.features[at + 1 :], equal_nan=True)


def test_only_recent_members_are_stored():
    member = np.zeros((500, 4), bool)
    member[:, 0] = member[5, 1] = member[400:, 2] = True
    order, slot = recent_members(member)
    assert order.shape == (500, 3)  # two at once, plus the slot that is always Missing
    assert order[100].tolist() == [0, 1, -1] and slot[100].tolist() == [0, 1, 2, 2]
    assert order[5 + 260].tolist() == [0, -1, -1]
    assert order[499].tolist() == [0, 2, -1] and slot[499].tolist() == [0, 2, 1, 2]


def test_equal_values_share_a_rank():
    x = np.array([[5.0, 1.0, 1.0, np.nan, 9.0]])
    got = average_rank(x, np.array([[True, True, True, True, True]]))
    assert np.allclose(got, [[2 / 3, 1 / 6, 1 / 6, np.nan, 1.0]], equal_nan=True)
    assert us_sessions("1997-02-14", "1997-02-18").tolist() == [19970214, 19970218]
