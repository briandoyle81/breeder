"""Reference simulator: slow, plain and authoritative. `fast.py` must match it exactly.

One session t:
  1. Corporate actions effective before the open, then delisting payouts.
  2. Orders decided at the close of t-1 fill at the open of t: sells first, then buys.
     Buys use settled cash only, so today's sales never fund today's buys.
  3. Cash due today settles. It can fund orders decided at tonight's close.
  4. Mark at the close, settle options that expire, then decide orders for t+1.
Options are sold and bought back at the open too, after stock trades. Their premium settles the
next session. Shares behind a call and cash behind a put are never used for anything else.
"""

from __future__ import annotations

import numpy as np

from ..genome.grammar import FEATURE_INDEX, OPTION_RULES, SNAPSHOT_FEATURES, Genome
from ..genome.interpret import Value, evaluate
from .config import SimConfig
from .ledger import Ledger, OptionBook, Sold
from .market import Market, day_numbers
from .options import (
    LOT,
    MIN_BID,
    expirations,
    fair_price,
    forecast_volatility,
    half_spread,
    lowest_close,
    round_strike,
)
from .result import SimResult

N_MARKET = len(SNAPSHOT_FEATURES)


def simulate_reference(
    genome: Genome, m: Market, start: int, stop: int, cfg: SimConfig
) -> SimResult:
    if not 0 <= start < stop <= m.sessions:
        raise ValueError("window is outside the market")
    book = Ledger(cfg.initial_cash)
    target: dict[int, int] = {}  # desired shares; absent means zero
    ttl: dict[int, int] = {}
    wanted: list[int] = []  # instruments being bought, best first
    sells: dict[int, int] = {}
    buys: dict[int, int] = {}
    reserve = 0
    equity: list[int] = []
    fills: list[tuple[int, int, int, int]] = []
    missing_exits = tax = 0

    days = day_numbers(m.dates[start:stop])
    genes = genome.options
    options = OptionBook()
    orders_to_sell: list[Sold] = []  # premium still zero
    orders_to_close: list[Sold] = []
    calendar = expirations(days) if genes else None

    def quote(o: Sold, spot: int) -> int:
        left = o.expires - book.today
        vol = options.vol.get(o.i, 0.0)
        return int(fair_price(not o.put, spot, o.strike, left, vol, cfg.option_richness_bp))

    def asked(o: Sold, spot: int) -> int:
        price = quote(o, spot)
        most = o.strike if o.put else spot
        price += int(half_spread(price, cfg.option_half_spread_bp))
        return int(min(price + cfg.option_fee_per_contract // LOT, most))

    for t in range(start, stop):
        book.today = int(days[t - start])
        if t > start:
            for i in sorted(set(book.positions) | set(target) | options.stocks()):
                num, den = int(m.split_num[t, i]), int(m.split_den[t, i])
                if num != den:
                    if i in book.positions:
                        price = int(m.open[t, i])
                        if not m.valid[t, i]:
                            price = book.positions[i].mark * den // num
                        book.split(i, num, den, price)
                    for orders in (target, sells, buys):
                        if i in orders:
                            orders[i] = orders[i] * num // den
                    for o in [*options.open, *orders_to_sell]:
                        if o.i == i:
                            o.shares = o.shares * num // den
                            o.strike = o.strike * den // num
                            o.premium = o.premium * den // num
                    options.drop_empty()
                    if i in options.spot:
                        options.spot[i] = options.spot[i] * den // num
                if i in book.positions and m.dividend[t, i] > 0:
                    book.dividend(i, int(m.dividend[t, i]), t + cfg.dividend_lag_sessions)
                if m.delist_session[i] == t:
                    final = int(m.delist_value[i])
                    for o in [o for o in options.open if o.i == i]:
                        worth_now = max(0, o.strike - final if o.put else final - o.strike)
                        if o.put:
                            book.cash -= worth_now * o.shares
                        else:
                            book.sales_due[t + int(m.settle_lag[t])] -= worth_now * o.shares
                        options.close(book, o, o.shares, worth_now, t)
                    orders_to_sell = [o for o in orders_to_sell if o.i != i]
                    if i in book.positions:
                        shares = book.positions[i].shares
                        settles = t + int(m.settle_lag[t])
                        book.sell(i, shares, int(m.delist_value[i]), 0, settles)
                    for orders in (target, sells, buys):
                        orders.pop(i, None)

            for i in sorted(sells):
                if m.valid[t, i] and i in book.positions:
                    shares = min(sells[i], book.positions[i].shares)
                    price = int(m.open[t, i]) * (10_000 - cfg.slippage_bp) // 10_000
                    if shares > 0:
                        fee = cfg.commission_per_order + shares * cfg.commission_per_share
                        fee = min(fee, shares * price)
                        book.sell(i, shares, price, fee, t + int(m.settle_lag[t]))
                        fills.append((t, i, -shares, price))
                        # Calls that the remaining shares no longer cover are bought back.
                        kept = book.positions[i].shares if i in book.positions else 0
                        calls = [o for o in options.open if o.i == i and not o.put]
                        for o in sorted(calls, key=lambda o: -o.tier):
                            excess = min(o.shares, sum(c.shares for c in calls) - kept)
                            if excess > 0:
                                cost = min(asked(o, int(m.open[t, i])), price - fee // shares - 1)
                                cost = max(0, cost)
                                book.sales_due[t + int(m.settle_lag[t])] -= cost * excess
                                options.close(book, o, excess, cost, t)
            for o in orders_to_close:
                if m.valid[t, o.i] and o in options.open:
                    cost = asked(o, int(m.open[t, o.i]))
                    if o.put or book.cash - options.collateral() >= cost * o.shares:
                        book.cash -= cost * o.shares
                        options.close(book, o, o.shares, cost, t)
            for i in wanted:
                if buys.get(i, 0) > 0 and m.valid[t, i]:
                    price = -(-int(m.open[t, i]) * (10_000 + cfg.slippage_bp) // 10_000)
                    spare = book.cash - reserve - cfg.commission_per_order
                    shares = min(buys[i], spare // (price + cfg.commission_per_share))
                    if shares > 0:
                        fee = cfg.commission_per_order + shares * cfg.commission_per_share
                        book.buy(i, shares, price, fee)
                        fills.append((t, i, shares, price))
            for o in orders_to_sell:
                if not m.valid[t, o.i] or o.shares <= 0:
                    continue
                if o.put:
                    if book.cash - options.collateral() < o.strike * o.shares:
                        continue
                else:
                    held = book.positions[o.i].shares if o.i in book.positions else 0
                    if held < o.shares + options.count(o.i, put=False):
                        continue
                price = quote(o, int(m.open[t, o.i]))
                bid = price - int(half_spread(price, cfg.option_half_spread_bp))
                if bid >= MIN_BID:
                    o.premium = bid - cfg.option_fee_per_contract // LOT
                    book.sales_due[t + 1] += o.premium * o.shares
                    options.add(o)
                    options.fills.append((t, o.i, int(o.put), -o.shares, o.strike, bid))
            for i in ttl:
                ttl[i] -= 1
            book.settle(t)

        for i, p in book.positions.items():
            p.age += 1
            if m.valid[t, i]:
                p.mark = int(m.close[t, i])
        for i in sorted(set(book.positions) | options.stocks()):
            if genes and m.valid[t, i]:
                options.spot[i] = int(m.close[t, i])
                near, far, move = (
                    float(m.features[t, FEATURE_INDEX[k], m.slot[t, i]])
                    for k in ("vol_20", "vol_60", "ret_1")
                )
                options.vol[i] = float(forecast_volatility(near, far, move)) or options.vol.get(
                    i, 0.0
                )
        for o in list(options.open):
            if t + 1 == stop or days[t + 1 - start] <= o.expires:
                continue
            i, spot = o.i, options.spot[o.i]
            if not o.put and spot > o.strike:  # the shares are called away
                paid = o.premium * o.shares
                book.sell(i, o.shares, o.strike, 0, t + int(m.settle_lag[t]), paid)
                fills.append((t, i, -o.shares, o.strike))
                if i in book.positions:
                    book.mark(i, spot)
                target[i] = max(0, target.get(i, 0) - o.shares)
                options.finish(o, spot - o.strike, t)
            elif o.put and spot < o.strike:  # we must buy
                if i not in book.positions or target.get(i, 0) > 0:
                    target[i] = target.get(i, 0) + o.shares
                book.buy(i, o.shares, o.strike, 0, o.premium * o.shares)
                book.mark(i, spot)
                fills.append((t, i, o.shares, o.strike))
                options.finish(o, o.strike - spot, t)
            else:
                options.close(book, o, o.shares, 0, t)
        owed = sum(quote(o, options.spot[o.i]) * o.shares for o in options.open)
        worth = book.equity - owed
        equity.append(worth)
        sells, buys = {}, {}
        orders_to_sell, orders_to_close = [], []
        if t == stop - 1:
            for o in options.open:  # options still open are taxed as if closed now
                book.short_gain += (o.premium - quote(o, options.spot[o.i])) * o.shares
            tax = book.tax(cfg.tax_short_bp, cfg.tax_long_bp)
            equity[-1] -= tax
            break

        def look(i: int, name: str, t: int = t, worth: int = worth) -> float | None:
            k = FEATURE_INDEX[name]
            if k < N_MARKET:
                x = float(m.features[t, k, m.slot[t, i]])
                return None if x != x else x
            p = book.positions.get(i)
            if name == "cash_fraction":
                return book.cash / worth
            if p is None:
                return 0.0
            if name == "position_weight":
                return p.shares * p.mark / worth
            if name == "position_age":
                return min(p.age / 252.0, 1.0)
            return p.shares * p.mark / p.basis - 1.0

        def ask(role: str, i: int) -> Value:
            tree = getattr(genes, role) if role in OPTION_RULES else genome.tree(role)
            return evaluate(tree, lambda name: look(i, name))

        exited = set()
        for i in sorted(book.positions):
            verdict = ask("exit", i)
            if verdict is None:
                missing_exits += 1
            elif verdict:
                exited.add(i)
                target.pop(i, None)

        limit = min(genome.max_holdings, cfg.max_positions)
        max_gross = max(0, cfg.max_gross_bp - (genes.put_cash * 100 if genes else 0))
        full = genome.rebalance_period > 0 and t % genome.rebalance_period == 0
        if full:  # pick the whole portfolio again
            frozen = [i for i in sorted(book.positions) if not m.valid[t, i]]
            stuck = sum(
                book.positions[i].shares * book.positions[i].mark * 10_000 // worth for i in frozen
            )
            # A frozen holding keeps its target: it cannot be traded, and is not treated as sold.
            target = {i: target[i] for i in frozen if i in target}
            wanted, ttl = [], {}
            slots, room = limit - len(frozen), max(0, max_gross - stuck) * 100
        else:  # keep what is held, finish purchases under way, and fill empty places
            for i in wanted:
                held = book.positions[i].shares if i in book.positions else 0
                if ttl[i] <= 0 or target.get(i, 0) <= held:
                    del ttl[i]
                    if not held:
                        target.pop(i, None)
            wanted = [i for i in wanted if i in ttl]
            committed = taken = 0
            for i, aim in target.items():
                if aim > 0:
                    own = book.positions.get(i)
                    held = own.shares if own else 0
                    taken += 1
                    committed += (max(held, aim) if i in ttl else held) * (
                        own.mark if own else int(m.close[t, i])
                    )
            room = max(0, max_gross - committed * 10_000 // worth) * 100
            # Each newcomer needs about an equal share, so scraps of cash open no positions.
            fair = room * limit // (max_gross * 100) if max_gross else 0
            slots = min(limit - taken, fair)
        if full or slots > 0:
            usable: list[tuple[int, float, float, int]] = []
            for i in range(m.instruments):
                if not (m.eligible[t, i] and m.valid[t, i]) or i in exited:
                    continue
                if genes and 0 < genes.max_price * 1_000_000 < m.close[t, i]:
                    continue
                if not full and (i in book.positions or target.get(i, 0) > 0):
                    continue
                if ask("entry", i) is not True:
                    continue
                rw, sw = genome.rank_weight, genome.size_weight
                parts = [
                    ask(role, i) if share else 0.0
                    for role, share in (
                        ("rank_technical", 100 - rw),
                        ("rank_fundamental", rw),
                        ("size_technical", 100 - sw),
                        ("size_fundamental", sw),
                    )
                ]
                if None in parts:
                    continue
                rt, rf, st, sf = (float(x) for x in parts if x is not None)
                st, sf = (int(max(0.0, min(x, 1.0)) * 1_000_000) for x in (st, sf))
                weight = ((100 - sw) * st + sw * sf) // 100
                if weight > 0:
                    usable.append((i, rt, rf, weight))

            def place(x: float, values: list[float]) -> int:  # twice the average rank
                return 2 * sum(v < x for v in values) + values.count(x) - 1

            all_t, all_f = [u[1] for u in usable], [u[2] for u in usable]
            scored = [
                (
                    -(100 - genome.rank_weight) * place(rt, all_t)
                    - genome.rank_weight * place(rf, all_f),
                    i,
                    weight,
                )
                for i, rt, rf, weight in usable
            ]
            chosen = sorted(scored)[: max(0, slots)]
            total = sum(w for _, _, w in chosen)
            for _, i, weight in chosen:
                if total > room:
                    weight = weight * room // total
                weight = min(weight, cfg.max_weight_bp * 100)
                shares = worth // 1_000_000 * weight // int(m.close[t, i])
                held = book.positions[i].shares if i in book.positions else 0
                if held and abs(shares - held) * 100 <= cfg.drift_band_pct * held:
                    shares = held
                target[i] = shares
                wanted.append(i)
                ttl[i] = cfg.buy_ttl_sessions

        reserve = worth // 10_000 * cfg.cash_reserve_bp
        for i in sorted(book.positions):
            excess = book.positions[i].shares - target.get(i, 0)
            if excess > 0 and m.valid[t, i]:
                cap = int(m.adv_usd[t, i]) // 10_000 * cfg.participation_bp // int(m.close[t, i])
                sells[i] = min(excess, cap)
        if genes:
            assert calendar is not None
            for o in options.open:
                now = quote(o, options.spot[o.i])
                done = now * 100 <= o.premium * (100 - genes.take_profit)
                dropped = o.put and (o.i in exited or (full and target.get(o.i, 0) == 0))
                if dropped or (genes.take_profit and done):
                    orders_to_close.append(o)
            tied = options.collateral()
            pool = min(worth // 100 * genes.put_cash - tied, book.cash - reserve - tied)
            held_now = [
                (-p.shares * p.mark, i)
                for i, p in book.positions.items()
                if m.valid[t, i] and p.shares <= target.get(i, 0) and options.vol.get(i, 0.0) > 0
            ]
            for _, i in sorted(held_now):
                spot, shares = options.spot[i], book.positions[i].shares
                lots = shares * genes.call_cover // 100 // LOT
                covered = options.count(i, put=False)
                sell_calls = lots > 0 and ask("call_when", i) is True
                sell_puts = genes.put_cash > 0 and ask("put_when", i) is True
                for r in range(genes.tiers):
                    expires = int(calendar[t - start, genes.months + r])
                    away = genes.tier_step * r
                    mine = lots // genes.tiers + (r < lots % genes.tiers)
                    mine = min(mine, (shares - covered) // LOT)
                    if sell_calls and mine > 0 and not options.at(i, False, r):
                        strike = int(
                            round_strike(spot * (100 + genes.call_distance + away) // 100, True)
                        )
                        orders_to_sell.append(Sold(i, False, r, mine * LOT, strike, expires))
                        covered += mine * LOT
                    if sell_puts and pool > 0 and not options.at(i, True, r):
                        level = spot
                        if genes.put_level:
                            level = int(
                                lowest_close(
                                    m.close, m.valid, m.split_num, m.split_den, t, i,
                                    genes.put_level,
                                )
                            )  # fmt: skip
                        strike = int(
                            round_strike(level * (100 - genes.put_distance - away) // 100, False)
                        )
                        most = min(worth // 10_000 * cfg.max_weight_bp // genes.tiers, pool)
                        mine = most // (strike * LOT) if strike > 0 else 0
                        if mine > 0:
                            orders_to_sell.append(Sold(i, True, r, mine * LOT, strike, expires))
                            pool -= mine * LOT * strike
            orders_to_sell.sort(key=Sold.key)
            reserve += tied + sum(o.strike * o.shares for o in orders_to_sell if o.put)
        spare = book.cash - reserve
        for i in wanted:
            held = book.positions[i].shares if i in book.positions else 0
            short = target.get(i, 0) - held
            if short > 0 and ttl[i] > 0 and m.valid[t, i]:
                price = int(m.close[t, i])
                cap = int(m.adv_usd[t, i]) // 10_000 * cfg.participation_bp // price
                price = price * (10_000 + cfg.price_gap_bp) // 10_000
                afford = (spare - cfg.commission_per_order) // (price + cfg.commission_per_share)
                shares = min(short, cap, afford)
                if shares > 0:
                    buys[i] = shares
                    spare -= shares * (price + cfg.commission_per_share) + cfg.commission_per_order

    return SimResult(
        np.array(equity, dtype=np.int64),
        np.array(fills, dtype=np.int64).reshape(-1, 4),
        book.fees,
        missing_exits,
        tax,
        np.array(options.fills, dtype=np.int64).reshape(-1, 6),
    )
