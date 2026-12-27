"""Reference simulator: slow, plain and authoritative. `fast.py` must match it exactly.

One session t:
  1. Corporate actions effective before the open, then delisting payouts.
  2. Orders decided at the close of t-1 fill at the open of t: sells first, then buys.
     Buys use settled cash only, so today's sales never fund today's buys.
  3. Cash due today settles. It can fund orders decided at tonight's close.
  4. Mark at the close, then decide orders for t+1.
"""

from __future__ import annotations

import numpy as np

from ..genome.grammar import FEATURE_INDEX, MARKET_FEATURES, Genome
from ..genome.interpret import Value, evaluate
from .config import SimConfig
from .ledger import Ledger
from .market import Market
from .result import SimResult

N_MARKET = len(MARKET_FEATURES)


def simulate_reference(
    genome: Genome, m: Market, start: int, stop: int, cfg: SimConfig
) -> SimResult:
    if not 0 <= start < stop <= m.sessions:
        raise ValueError("window is outside the market")
    book = Ledger(cfg.initial_cash)
    target: dict[int, int] = {}  # desired shares; absent means zero
    ttl: dict[int, int] = {}
    wanted: list[int] = []  # instruments chosen at the last rebalance, best first
    sells: dict[int, int] = {}
    buys: dict[int, int] = {}
    reserve = 0
    equity: list[int] = []
    fills: list[tuple[int, int, int, int]] = []
    missing_exits = 0

    for t in range(start, stop):
        if t > start:
            for i in sorted(set(book.positions) | set(target)):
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
                if i in book.positions and m.dividend[t, i] > 0:
                    book.dividend(i, int(m.dividend[t, i]), t + cfg.dividend_lag_sessions)
                if m.delist_session[i] == t:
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
            for i in wanted:
                if buys.get(i, 0) > 0 and m.valid[t, i]:
                    price = -(-int(m.open[t, i]) * (10_000 + cfg.slippage_bp) // 10_000)
                    spare = book.cash - reserve - cfg.commission_per_order
                    shares = min(buys[i], spare // (price + cfg.commission_per_share))
                    if shares > 0:
                        fee = cfg.commission_per_order + shares * cfg.commission_per_share
                        book.buy(i, shares, price, fee)
                        fills.append((t, i, shares, price))
            for i in ttl:
                ttl[i] -= 1
            book.settle(t)

        for i, p in book.positions.items():
            p.age += 1
            if m.valid[t, i]:
                p.mark = int(m.close[t, i])
        worth = book.equity
        equity.append(worth)
        sells, buys = {}, {}
        if t == stop - 1:
            break

        def look(i: int, name: str, t: int = t, worth: int = worth) -> float | None:
            k = FEATURE_INDEX[name]
            if k < N_MARKET:
                x = float(m.features[t, k, i])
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
            return evaluate(genome.tree(role), lambda name: look(i, name))

        exited = set()
        for i in sorted(book.positions):
            verdict = ask("exit", i)
            if verdict is None:
                missing_exits += 1
            elif verdict:
                exited.add(i)
                target.pop(i, None)

        if t % genome.rebalance_period == 0:
            frozen = [i for i in sorted(book.positions) if not m.valid[t, i]]
            scored = []
            for i in range(m.instruments):
                if not (m.eligible[t, i] and m.valid[t, i]) or i in exited:
                    continue
                if ask("entry", i) is not True:
                    continue
                score, size = ask("rank", i), ask("allocation", i)
                if score is None or size is None:
                    continue
                weight = min(int(max(0.0, min(float(size), 1.0)) * 10_000), cfg.max_weight_bp)
                if weight > 0:
                    scored.append((-float(score), i, weight))
            slots = min(genome.max_holdings, cfg.max_positions) - len(frozen)
            chosen = sorted(scored)[: max(0, slots)]
            stuck = sum(
                book.positions[i].shares * book.positions[i].mark * 10_000 // worth for i in frozen
            )
            budget = max(0, cfg.max_gross_bp - stuck)
            total = sum(w for _, _, w in chosen)
            # A frozen holding keeps its target: it cannot be traded, and is not treated as sold.
            target = {i: target[i] for i in frozen if i in target}
            wanted, ttl = [], {}
            for _, i, weight in chosen:
                if total > budget:
                    weight = weight * budget // total
                shares = worth // 10_000 * weight // int(m.close[t, i])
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
    )
