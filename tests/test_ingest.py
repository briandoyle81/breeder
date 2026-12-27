import csv

import numpy as np
import pytest

from evotrader.data.sharadar import IngestRules, ingest
from evotrader.sim.calendar import us_sessions
from evotrader.sim.market import MICRO, MarketError

DAYS = [f"{d // 10000}-{d // 100 % 100:02d}-{d % 100:02d}" for d in us_sessions(
    "2018-10-01", "2019-03-29").tolist()]  # fmt: skip
CUTOFF = 20181231
RULES = IngestRules(CUTOFF, 10, 3.0, 0.5)


def write(folder, extra_bars=()):
    """Four stocks at a raw price of $30, in the vendor's split-adjusted format.

    SPLT: 3-for-1 on day 30 and 2-for-1 in 2019 (after the cutoff). DEAD fails, SOLD is acquired,
    LATE fails after the cutoff. PREF is not common stock.
    """
    bars, actions, tickers = [], [], []

    def ticker(name, number, last, category="Domestic Common Stock"):
        ended = "Y" if last != DAYS[-1] else "N"
        tickers.append(["stocks", number, name, category, ended, DAYS[0], last])

    def bar(name, day, raw, factor):
        price = raw / factor
        adj = [f"{x:.6f}" for x in (price, price * 1.01, price * 0.99, price)]
        bars.append([name, day, *adj, 1e6 * factor, f"{price:.6f}", raw, day])

    for k, day in enumerate(DAYS):
        raw = 30.0 if k < 30 else 10.0
        bar("SPLT", day, raw, (6 if k < 30 else 2) if day < "2019-02-01" else 1)
        bar("PREF", day, 30.0, 1)
        if k < 40:
            bar("DEAD", day, 30.0, 1)
            bar("SOLD", day, 30.0, 1)
        if day < "2019-02-15":
            bar("LATE", day, 30.0, 1)
    ticker("SPLT", 5, DAYS[-1])
    ticker("PREF", 1, DAYS[-1], "Domestic Preferred Stock")
    ticker("DEAD", 4, DAYS[39])
    ticker("SOLD", 3, DAYS[39])
    ticker("LATE", 2, "2019-02-14")
    actions += [
        [DAYS[30], "split", "SPLT", 3], ["2019-02-01", "split", "SPLT", 2],
        [DAYS[10], "dividend", "SPLT", 0.1],  # $0.60 raw, adjusted for 6x later splits
        [DAYS[39], "bankruptcyliquidation", "DEAD", 1], [DAYS[39], "delisted", "DEAD", 1],
        [DAYS[39], "acquisitionby", "SOLD", 1], [DAYS[39], "delisted", "SOLD", 1],
        ["2019-02-14", "bankruptcyliquidation", "LATE", 1],
    ]  # fmt: skip
    tables = {
        "stocks": ("ticker,date,open,high,low,close,volume,closeadj,closeunadj,lastupdated",
                   [*bars, *extra_bars]),
        "actions": ("date,action,ticker,value", actions),
        "tickers": ("table,permaticker,ticker,category,isdelisted,firstpricedate,lastpricedate",
                    tickers),
    }  # fmt: skip
    for name, (header, rows) in tables.items():
        with (folder / f"{name}.csv").open("w", newline="") as fh:
            csv.writer(fh).writerows([header.split(","), *rows])
    return folder


def test_raw_values_are_recovered(tmp_path):
    m, audit = ingest(write(tmp_path), RULES)
    assert m.ids.tolist() == ["LATE#2", "SOLD#3", "DEAD#4", "SPLT#5"]  # no preferred stock
    splt = 3
    assert m.close[0, splt] == 30 * MICRO and m.close[30, splt] == 10 * MICRO
    assert m.open[29, splt] == 30 * MICRO
    assert (m.split_num[30, splt], m.split_den[30, splt]) == (3, 1)
    assert m.dividend[10, splt] == 600_000
    assert m.adv_usd[25, splt] == 30 * MICRO * 1_000_000
    assert audit["price_rows"] and audit["splits"] == 1


def test_nothing_after_the_cutoff_is_visible(tmp_path):
    m, _ = ingest(write(tmp_path), RULES)
    assert m.dates[-1] <= CUTOFF
    assert m.delist_session[0] == -1  # LATE looks alive; its failure is in the sealed period
    assert (m.split_num[:, 3] == 2).sum() == 0


def test_endings(tmp_path):
    m, audit = ingest(write(tmp_path), RULES)
    assert m.delist_session[1:3].tolist() == [40, 40]
    assert m.delist_value[1:3].tolist() == [30 * MICRO, 15 * MICRO]
    assert audit["endings"] == {"acquired": 1, "failed or other": 1}


def test_bad_rows_are_dropped_and_counted(tmp_path):
    odd = [
        ["SOLD", "2018-12-25", 30, 30, 30, 30, 1e6, 30, 30, ""],  # a holiday
        ["SOLD", DAYS[41], 30, 20, 25, 30, 1e6, 30, 30, ""],  # high below the close
        ["SOLD", DAYS[42], 30, 30, 30, 30, 0, 30, 30, ""],  # no volume
    ]
    m, audit = ingest(write(tmp_path, odd), RULES)
    assert not m.valid[40:, 1].any()
    assert audit["rows_not_on_a_session"] == audit["rows_with_impossible_prices"] == 1
    assert audit["rows_without_price_or_volume"] == 1


def test_duplicates_are_refused(tmp_path):
    row = ["SOLD", DAYS[3], 30, 30, 30, 30, 1e6, 30, 30, ""]
    with pytest.raises(MarketError):
        ingest(write(tmp_path, [row]), RULES)


def test_universe_is_limited_daily(tmp_path):
    m, audit = ingest(write(tmp_path), IngestRules(CUTOFF, 2, 3.0, 0.5))
    assert np.all(m.eligible.sum(axis=1) <= 2)
    assert audit["stocks_ever_in_universe"] >= 2
