"""Compiled simulator used by evolution. Semantics are defined by `reference.py`."""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

from ..genome.grammar import FEATURE_INDEX, MAX_TIERS, OPTION_GENES, Genome
from ..genome.vm import N_MARKET, STACK, compile_genome
from ..genome.vm import run as run_tree
from .config import SimConfig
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

MAX_POSITIONS = 1000  # sizes the buffers below
MAX_EQUITY = 10**17  # $100 billion; int64 products stay safe below this
PPM = 1_000_000
YEAR = 252  # sessions; a stock held longer is taxed at the long-term rate
ENTRY, EXIT, RANK_T, RANK_F, SIZE_T, SIZE_F, CALL_WHEN, PUT_WHEN = range(8)
VOL_20, VOL_60, RET_1 = (FEATURE_INDEX[k] for k in ("vol_20", "vol_60", "ret_1"))


class SimulationError(RuntimeError):
    """The compiled simulator reported an impossible state."""


@njit(cache=True)
def _ppm(x: Any) -> Any:
    return int(max(0.0, min(x, 1.0)) * PPM)


@njit(cache=True)
def _part(x: Any, k: Any, n: Any) -> Any:
    """x * k // n, without overflowing."""
    return x // n * k + x % n * k // n


@njit(cache=True)
def _twice_rank(x: Any, out: Any) -> None:
    """Twice the rank of each value, counted from 0. Equal values share their average rank."""
    order = np.argsort(x, kind="mergesort")
    i, n = 0, len(x)
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = i + j
        i = j + 1


@njit(cache=True)
def _sold(
    t: Any,
    i: Any,
    q: Any,
    price: Any,
    fee: Any,
    premium: Any,
    book: Any,
    fills: Any,
    recent: Any,
    k: Any,
) -> None:
    """Take q shares out, as fill k, and work out the gain. The caller moves the cash."""
    shares, basis, deferred, age, gains, left, loss, was_long = book
    # basis * q can overflow int64, so split the multiplication.
    cost, washed = _part(basis[i], q, shares[i]), _part(deferred[i], q, shares[i])
    basis[i] -= cost
    deferred[i] -= washed
    gain = q * price - fee - cost - washed + premium
    kind = 1 if age[i] > YEAR else 0
    gains[kind] += gain
    shares[i] -= q
    if shares[i] == 0:
        age[i] = 0
    fills[k, 0], fills[k, 1], fills[k, 2], fills[k, 3] = t, i, -q, price
    left[k] = loss[k] = 0
    if gain < 0:
        left[k], loss[k], was_long[k] = q, -gain, kind == 1
        kept = shares[i]  # bought in the 30 days before and still held
        for j in range(recent, k):
            if fills[j, 1] == i and fills[j, 2] > 0 and kept > 0:
                m = min(left[k], left[j], kept)
                if m > 0:
                    moved = _part(loss[k], m, left[k])
                    loss[k] -= moved
                    left[k] -= m
                    left[j] -= m
                    kept -= m
                    deferred[i] += moved
                    gains[kind] += moved


@njit(cache=True)
def _bought(
    t: Any, i: Any, q: Any, price: Any, cost: Any, book: Any, fills: Any, recent: Any, k: Any
) -> None:
    shares, basis, deferred, _, gains, left, loss, was_long = book
    basis[i] += cost
    shares[i] += q
    fills[k, 0], fills[k, 1], fills[k, 2], fills[k, 3] = t, i, q, price
    left[k] = q
    for j in range(recent, k):  # sold at a loss in the 30 days before
        if fills[j, 1] == i and fills[j, 2] < 0:
            m = min(left[k], left[j])
            if m > 0:
                moved = _part(loss[j], m, left[j])
                loss[j] -= moved
                left[j] -= m
                left[k] -= m
                deferred[i] += moved
                gains[1 if was_long[j] else 0] += moved


@njit(cache=True)
def _ask(
    spot: Any, strike: Any, days: Any, vol: Any, j: Any, rich: Any, half: Any, fee: Any
) -> Any:
    """What it costs per share to buy back an option of type and tier j."""
    price = fair_price(j < MAX_TIERS, spot, strike, days, vol, rich)
    price += half_spread(price, half) + fee // LOT
    return min(price, spot if j < MAX_TIERS else strike)


@njit(cache=True)
def _tied(opt_q: Any, opt_k: Any, has: Any) -> Any:
    """Cash that backs the puts."""
    total = 0
    for i in range(len(has)):
        if has[i]:
            for j in range(MAX_TIERS, 2 * MAX_TIERS):
                total += opt_q[i, j] * opt_k[i, j]
    return total


@njit(cache=True)
def _note(ofills: Any, k: Any, t: Any, i: Any, j: Any, q: Any, strike: Any, price: Any) -> Any:
    if k < len(ofills):  # the caller checks for a full buffer once a session
        ofills[k, 0], ofills[k, 1], ofills[k, 2] = t, i, 1 if j >= MAX_TIERS else 0
        ofills[k, 3], ofills[k, 4], ofills[k, 5] = q, strike, price
    return k + 1


@njit(cache=True)
def _simulate(
    op: Any,
    arg: Any,
    val: Any,
    length: Any,
    period: int,
    max_hold: int,
    rank_w: int,
    size_w: int,
    open_: Any,
    close: Any,
    valid: Any,
    eligible: Any,
    adv: Any,
    snum: Any,
    sden: Any,
    div: Any,
    delist_s: Any,
    delist_v: Any,
    lag: Any,
    feats: Any,
    slot: Any,
    start: int,
    stop: int,
    days: Any,
    cfg: Any,
    equity: Any,
    fills: Any,
    genes: Any,
    calendar: Any,
    ofills: Any,
) -> Any:
    (cash0, slip, fee_order, fee_share, part, max_w, max_gross, max_pos) = cfg[:8]
    (res_bp, buy_ttl, band, div_lag, gap, tax_short, tax_long) = cfg[8:15]
    half, opt_fee, rich = cfg[15:18]
    terms = (rich, half, opt_fee)
    # Options. Column j is the tier for calls, and MAX_TIERS + tier for puts.
    on = len(genes) > 0
    (cover, put_cash, call_away, put_away, level_of, months, tiers, step, dearest, profit) = (
        genes if on else np.zeros(10, np.int64)
    )
    n = close.shape[1]
    wide = (n if on else 0, 2 * MAX_TIERS)
    opt_q, opt_k = np.zeros(wide, np.int64), np.zeros(wide, np.int64)  # shares, strike
    opt_x, opt_p = np.zeros(wide, np.int64), np.zeros(wide, np.int64)  # expiry, premium
    ord_q, ord_k, ord_x = (np.zeros(wide, np.int64), np.zeros(wide, np.int64),
                           np.zeros(wide, np.int64))  # fmt: skip
    shut = np.zeros(wide, np.bool_)
    has = np.zeros(wide[0], np.bool_)  # any option open
    queued = np.zeros(wide[0], np.bool_)
    ask_call, ask_put = np.zeros(wide[0], np.bool_), np.zeros(wide[0], np.bool_)
    vol = np.zeros(wide[0])
    max_gross = max(0, max_gross - put_cash * 100)
    n_opt = 0
    shares = np.zeros(n, np.int64)
    basis = np.zeros(n, np.int64)
    mark = np.zeros(n, np.int64)
    age = np.zeros(n, np.int64)
    target = np.zeros(n, np.int64)
    ttl = np.zeros(n, np.int64)
    sellq = np.zeros(n, np.int64)
    buyq = np.zeros(n, np.int64)
    weight = np.zeros(n, np.int64)
    exited = np.zeros(n, np.bool_)
    place_t = np.empty(n, np.int64)
    place_f = np.empty(n, np.int64)
    part_of = np.empty((4, n))
    state = np.zeros((4, n))
    stack = np.empty((STACK, n))
    idx = np.empty(n, np.int64)
    wanted = np.empty(MAX_POSITIONS, np.int64)
    n_wanted = 0
    gains, income = np.zeros(2, np.int64), 0  # short-term, long-term
    # The wash-sale rule. For each fill: shares not yet matched with the other side, and for a
    # sale at a loss, how much of the loss still counts.
    deferred = np.zeros(n, np.int64)  # washed losses, added to the cost for tax only
    left = np.zeros(fills.shape[0], np.int64)
    loss = np.zeros(fills.shape[0], np.int64)
    was_long = np.zeros(fills.shape[0], np.bool_)
    tax_book = (shares, basis, deferred, age, gains, left, loss, was_long)
    recent = 0  # first fill of the last 30 days
    due = np.zeros(stop - start + div_lag + 16, np.int64)
    pending = 0
    tax = 0
    cash, fees, reserve, n_fills, missing = cash0, 0, 0, 0, 0

    for t in range(start, stop):
        today = days[t - start]
        if on and n_opt > len(ofills):
            return -1, 0, 0, 0, 0
        while recent < n_fills and days[t - start] - days[fills[recent, 0] - start] > 30:
            recent += 1
        if t > start:
            for i in range(n):
                if shares[i] == 0 and target[i] == 0 and not (on and has[i]):
                    continue
                num, den = snum[t, i], sden[t, i]
                if num != den:
                    whole_done = shares[i] > 0
                    if shares[i] > 0:
                        price = open_[t, i] if valid[t, i] else mark[i] * den // num
                        whole = shares[i] * num // den
                        cash += (shares[i] * num - whole * den) * price // den
                        shares[i] = whole
                        mark[i] = mark[i] * den // num
                        if whole == 0:
                            basis[i] = deferred[i] = 0
                            age[i] = 0
                    target[i] = target[i] * num // den
                    sellq[i] = sellq[i] * num // den
                    buyq[i] = buyq[i] * num // den
                    if on:
                        if shares[i] == 0:
                            mark[i] = mark[i] if whole_done else mark[i] * den // num
                        for j in range(2 * MAX_TIERS):
                            opt_q[i, j] = opt_q[i, j] * num // den
                            ord_q[i, j] = ord_q[i, j] * num // den
                            opt_k[i, j] = opt_k[i, j] * den // num
                            ord_k[i, j] = ord_k[i, j] * den // num
                            opt_p[i, j] = opt_p[i, j] * den // num
                if shares[i] > 0 and div[t, i] > 0:
                    due[t - start + div_lag] += shares[i] * div[t, i]
                    pending += shares[i] * div[t, i]
                    income += shares[i] * div[t, i]
                if delist_s[i] == t:
                    if on:
                        for j in range(2 * MAX_TIERS):
                            x = opt_q[i, j]
                            if x > 0:
                                if j < MAX_TIERS:
                                    pay = max(0, delist_v[i] - opt_k[i, j])
                                    due[t - start + lag[t]] -= pay * x
                                    pending -= pay * x
                                else:
                                    pay = max(0, opt_k[i, j] - delist_v[i])
                                    cash -= pay * x
                                gains[0] += (opt_p[i, j] - pay) * x
                                opt_q[i, j] = 0
                                n_opt = _note(ofills, n_opt, t, i, j, x, opt_k[i, j], pay)
                            ord_q[i, j] = 0
                    due[t - start + lag[t]] += shares[i] * delist_v[i]
                    pending += shares[i] * delist_v[i]
                    if age[i] > YEAR:
                        gains[1] += shares[i] * delist_v[i] - basis[i] - deferred[i]
                    else:
                        gains[0] += shares[i] * delist_v[i] - basis[i] - deferred[i]
                    deferred[i] = 0
                    shares[i] = basis[i] = age[i] = target[i] = sellq[i] = buyq[i] = 0

            for i in range(n):
                q = min(sellq[i], shares[i])
                if q > 0 and valid[t, i]:
                    price = open_[t, i] * (10_000 - slip) // 10_000
                    fee = min(fee_order + q * fee_share, q * price)
                    due[t - start + lag[t]] += q * price - fee
                    pending += q * price - fee
                    fees += fee
                    if n_fills == fills.shape[0]:
                        return -1, 0, 0, 0, 0
                    _sold(t, i, q, price, fee, 0, tax_book, fills, recent, n_fills)
                    n_fills += 1
                    if on:  # calls that the remaining shares no longer cover are bought back
                        over = opt_q[i, 0] + opt_q[i, 1] + opt_q[i, 2] - shares[i]
                        for j in range(MAX_TIERS - 1, -1, -1):
                            x = min(over, opt_q[i, j])
                            if x > 0:
                                ask = _ask(
                                    open_[t, i], opt_k[i, j], opt_x[i, j] - today, vol[i], j, *terms
                                )
                                ask = max(0, min(ask, price - fee // q - 1))
                                due[t - start + lag[t]] -= ask * x
                                pending -= ask * x
                                gains[0] += (opt_p[i, j] - ask) * x
                                opt_q[i, j] -= x
                                over -= x
                                n_opt = _note(ofills, n_opt, t, i, j, x, opt_k[i, j], ask)
            if on:
                for i in range(n):
                    if not has[i] or not valid[t, i]:
                        continue
                    for j in range(2 * MAX_TIERS):
                        if shut[i, j] and opt_q[i, j] > 0:
                            x = opt_q[i, j]
                            ask = _ask(
                                open_[t, i], opt_k[i, j], opt_x[i, j] - today, vol[i], j, *terms
                            )
                            if j >= MAX_TIERS or cash - _tied(opt_q, opt_k, has) >= ask * x:
                                cash -= ask * x
                                gains[0] += (opt_p[i, j] - ask) * x
                                opt_q[i, j] = 0
                                n_opt = _note(ofills, n_opt, t, i, j, x, opt_k[i, j], ask)
            for k in range(n_wanted):
                i = wanted[k]
                if buyq[i] > 0 and valid[t, i]:
                    price = -(-open_[t, i] * (10_000 + slip) // 10_000)
                    q = min(buyq[i], (cash - reserve - fee_order) // (price + fee_share))
                    if q > 0:
                        fee = fee_order + q * fee_share
                        cash -= q * price + fee
                        fees += fee
                        if n_fills == fills.shape[0]:
                            return -1, 0, 0, 0, 0
                        _bought(t, i, q, price, q * price + fee, tax_book, fills, recent, n_fills)
                        mark[i] = price
                        n_fills += 1
            if on:
                for i in range(n):
                    if not queued[i]:
                        continue
                    for j in range(2 * MAX_TIERS):
                        x = ord_q[i, j]
                        if x <= 0 or not valid[t, i]:
                            continue
                        if j >= MAX_TIERS:
                            if cash - _tied(opt_q, opt_k, has) < ord_k[i, j] * x:
                                continue
                        elif shares[i] < x + opt_q[i, 0] + opt_q[i, 1] + opt_q[i, 2]:
                            continue
                        price = fair_price(
                            j < MAX_TIERS,
                            open_[t, i],
                            ord_k[i, j],
                            ord_x[i, j] - today,
                            vol[i],
                            rich,
                        )
                        bid = price - half_spread(price, half)
                        if bid >= MIN_BID:
                            opt_q[i, j], opt_k[i, j], opt_x[i, j] = x, ord_k[i, j], ord_x[i, j]
                            opt_p[i, j] = bid - opt_fee // LOT
                            has[i] = True
                            due[t - start + 1] += opt_p[i, j] * x
                            pending += opt_p[i, j] * x
                            n_opt = _note(ofills, n_opt, t, i, j, -x, ord_k[i, j], bid)
            for k in range(n_wanted):
                ttl[wanted[k]] -= 1
            cash += due[t - start]
            pending -= due[t - start]
        if cash < 0:
            return -2, 0, 0, 0, 0

        if on:
            for i in range(n):
                queued[i] = False
                has[i] = False
                for j in range(2 * MAX_TIERS):
                    ord_q[i, j] = 0
                    shut[i, j] = False
                    has[i] = has[i] or opt_q[i, j] > 0
        worth = cash + pending
        for i in range(n):
            sellq[i] = buyq[i] = 0
            exited[i] = False
            if shares[i] > 0:
                age[i] += 1
                if valid[t, i]:
                    mark[i] = close[t, i]
                worth += shares[i] * mark[i]
            elif on and has[i] and valid[t, i]:
                mark[i] = close[t, i]
            if on and valid[t, i] and (shares[i] > 0 or has[i]):
                seen = forecast_volatility(
                    float(feats[t, VOL_20, slot[t, i]]),
                    float(feats[t, VOL_60, slot[t, i]]),
                    float(feats[t, RET_1, slot[t, i]]),
                )
                vol[i] = seen if seen > 0 else vol[i]
            if on and has[i]:
                for j in range(2 * MAX_TIERS):
                    x, strike = opt_q[i, j], opt_k[i, j]
                    if x == 0:
                        continue
                    if t + 1 == stop or days[t + 1 - start] <= opt_x[i, j]:
                        worth -= x * fair_price(
                            j < MAX_TIERS, mark[i], strike, opt_x[i, j] - today, vol[i], rich
                        )
                        continue
                    opt_q[i, j] = 0
                    now = max(0, mark[i] - strike if j < MAX_TIERS else strike - mark[i])
                    n_opt = _note(ofills, n_opt, t, i, j, x, strike, now)
                    if now == 0:
                        gains[0] += opt_p[i, j] * x
                        continue
                    if n_fills == fills.shape[0]:
                        return -1, 0, 0, 0, 0
                    if j < MAX_TIERS:  # the shares are called away
                        _sold(t, i, x, strike, 0, opt_p[i, j] * x, tax_book, fills, recent, n_fills)
                        due[t - start + lag[t]] += x * strike
                        pending += x * strike
                        target[i] = max(0, target[i] - x)
                    else:  # we must buy
                        if shares[i] == 0 or target[i] > 0:
                            target[i] += x
                        cash -= x * strike
                        cost = x * (strike - opt_p[i, j])
                        _bought(t, i, x, strike, cost, tax_book, fills, recent, n_fills)
                    n_fills += 1
                    worth -= x * now
        if not 0 < worth < MAX_EQUITY:
            return -3, 0, 0, 0, 0
        equity[t - start] = worth
        if t == stop - 1:
            for i in range(n):  # gains not yet taken are taxed at the long-term rate
                if shares[i] > 0:
                    gains[1] += shares[i] * mark[i] - basis[i] - deferred[i]
                if on and has[i]:  # options still open are taxed as if closed now
                    for j in range(2 * MAX_TIERS):
                        gains[0] += opt_q[i, j] * (
                            opt_p[i, j]
                            - fair_price(
                                j < MAX_TIERS,
                                mark[i],
                                opt_k[i, j],
                                opt_x[i, j] - today,
                                vol[i],
                                rich,
                            )
                        )
            tax = (gains[0] * tax_short + (gains[1] + income) * tax_long) // 10_000
            equity[t - start] = worth - tax
            break

        n_held = 0
        state[3, :] = cash / worth
        for i in range(n):
            if shares[i] > 0:
                state[0, i] = shares[i] * mark[i] / worth
                state[1, i] = min(age[i] / 252.0, 1.0)
                state[2, i] = shares[i] * mark[i] / basis[i] - 1.0
                idx[n_held] = i
                n_held += 1
            else:
                state[0, i] = state[1, i] = state[2, i] = 0.0
        row = feats[t]
        if n_held:
            run_tree(
                op[EXIT],
                arg[EXIT],
                val[EXIT],
                length[EXIT],
                row,
                slot[t],
                state,
                idx,
                n_held,
                stack,
            )
            for j in range(n_held):
                if stack[0, j] != stack[0, j]:
                    missing += 1
                elif stack[0, j] == 1.0:
                    exited[idx[j]] = True
                    target[idx[j]] = 0

        limit = min(max_hold, max_pos)
        full = period > 0 and t % period == 0
        slots, room = 0, 0  # places to fill, and how much of the portfolio they may take
        if full:
            n_frozen, stuck = 0, 0
            for j in range(n_held):
                i = idx[j]
                if not valid[t, i]:
                    n_frozen += 1
                    stuck += shares[i] * mark[i] * 10_000 // worth
            for i in range(n):
                if not (shares[i] > 0 and not valid[t, i]):
                    target[i] = 0
                ttl[i] = 0
            n_wanted = 0
            slots, room = limit - n_frozen, max(0, max_gross - stuck) * 100
        else:
            kept = 0
            for k in range(n_wanted):  # unfinished purchases carry on
                i = wanted[k]
                if ttl[i] > 0 and target[i] > shares[i]:
                    wanted[kept] = i
                    kept += 1
                else:
                    ttl[i] = 0
                    if shares[i] == 0:
                        target[i] = 0
            n_wanted = kept
            taken, committed = 0, 0
            for i in range(n):
                if target[i] > 0:
                    taken += 1
                    aim = max(shares[i], target[i]) if ttl[i] > 0 else shares[i]
                    committed += aim * (mark[i] if shares[i] > 0 else close[t, i])
            room = max(0, max_gross - committed * 10_000 // worth) * 100
            # Each newcomer needs about an equal share, so scraps of cash open no positions.
            slots = min(limit - taken, room * limit // (max_gross * 100)) if max_gross else 0
        if full or slots > 0:
            c = 0
            for i in range(n):
                if dearest > 0 and close[t, i] > dearest * PPM:
                    continue
                if eligible[t, i] and valid[t, i] and not exited[i]:
                    if full or (shares[i] == 0 and target[i] == 0):
                        idx[c] = i
                        c += 1
            if c and slots > 0:
                run_tree(
                    op[ENTRY],
                    arg[ENTRY],
                    val[ENTRY],
                    length[ENTRY],
                    row,
                    slot[t],
                    state,
                    idx,
                    c,
                    stack,
                )
                kept = 0
                for j in range(c):
                    if stack[0, j] == 1.0:
                        idx[kept] = idx[j]
                        kept += 1
                c = kept
            else:
                c = 0
            for role in (RANK_T, RANK_F, SIZE_T, SIZE_F):
                share = rank_w if role in (RANK_T, RANK_F) else size_w
                if role in (RANK_T, SIZE_T):
                    share = 100 - share
                # A formula with no say is not consulted, so its missing values do no harm.
                if c and share:
                    run_tree(
                        op[role],
                        arg[role],
                        val[role],
                        length[role],
                        row,
                        slot[t],
                        state,
                        idx,
                        c,
                        stack,
                    )
                    part_of[role - RANK_T, :c] = stack[0, :c]
                else:
                    part_of[role - RANK_T, :c] = 0.0
            kept = 0
            for j in range(c):
                rt, rf, st, sf = part_of[:, j]
                if rt != rt or rf != rf or st != st or sf != sf:
                    continue
                w = (100 - size_w) * _ppm(st) + size_w * _ppm(sf)
                w //= 100
                if w > 0:
                    idx[kept] = idx[j]
                    part_of[0, kept], part_of[1, kept] = rt, rf
                    weight[kept] = w
                    kept += 1
            if kept:
                _twice_rank(part_of[0, :kept], place_t)
                _twice_rank(part_of[1, :kept], place_f)
                score = (100 - rank_w) * place_t[:kept] + rank_w * place_f[:kept]
                n_new = max(0, min(slots, kept))
                chosen = np.argsort(-score, kind="mergesort")[:n_new]  # stable: ties by index
                total = 0
                for j in chosen:
                    total += weight[j]
                for k in range(n_new):
                    j = chosen[k]
                    i = idx[j]
                    w = weight[j]
                    if total > room:
                        w = w * room // total
                    q = worth // PPM * min(w, max_w * 100) // close[t, i]
                    if shares[i] > 0 and abs(q - shares[i]) * 100 <= band * shares[i]:
                        q = shares[i]
                    target[i] = q
                    wanted[n_wanted] = i
                    n_wanted += 1
                    ttl[i] = buy_ttl

        reserve = worth // 10_000 * res_bp
        for i in range(n):
            if shares[i] > target[i] and valid[t, i]:
                sellq[i] = min(shares[i] - target[i], adv[t, i] // 10_000 * part // close[t, i])
        if on:
            c = 0
            for i in range(n):
                ask_call[i] = ask_put[i] = False
                if has[i]:
                    for j in range(2 * MAX_TIERS):
                        if opt_q[i, j] == 0:
                            continue
                        now = fair_price(
                            j < MAX_TIERS, mark[i], opt_k[i, j], opt_x[i, j] - today, vol[i], rich
                        )
                        if profit > 0 and now * 100 <= opt_p[i, j] * (100 - profit):
                            shut[i, j] = True
                        if j >= MAX_TIERS and (exited[i] or (full and target[i] == 0)):
                            shut[i, j] = True
                if shares[i] > 0 and valid[t, i] and shares[i] <= target[i] and vol[i] > 0:
                    idx[c] = i
                    c += 1
            for role, answer in ((CALL_WHEN, ask_call), (PUT_WHEN, ask_put)):
                if c:
                    run_tree(
                        op[role], arg[role], val[role], length[role],
                        row, slot[t], state, idx, c, stack,
                    )  # fmt: skip
                    for j in range(c):
                        answer[idx[j]] = stack[0, j] == 1.0
            tied = _tied(opt_q, opt_k, has)
            pool = min(worth // 100 * put_cash - tied, cash - reserve - tied)
            reserve += tied
            order = np.argsort(-(shares[idx[:c]] * mark[idx[:c]]), kind="mergesort")
            for k in range(c):
                i = idx[order[k]]
                lots = shares[i] * cover // 100 // LOT if ask_call[i] else 0
                free = shares[i] - opt_q[i, 0] - opt_q[i, 1] - opt_q[i, 2]
                for r in range(tiers):
                    x = min(lots // tiers + (1 if r < lots % tiers else 0), free // LOT)
                    if x > 0 and opt_q[i, r] == 0:
                        ord_q[i, r] = x * LOT
                        ord_k[i, r] = round_strike(
                            mark[i] * (100 + call_away + step * r) // 100, True
                        )
                        ord_x[i, r] = calendar[t - start, months + r]
                        free -= x * LOT
                        queued[i] = True
                    j = MAX_TIERS + r
                    if pool > 0 and ask_put[i] and opt_q[i, j] == 0:
                        level = mark[i]
                        if level_of > 0:
                            level = lowest_close(close, valid, snum, sden, t, i, level_of)
                        strike = round_strike(level * (100 - put_away - step * r) // 100, False)
                        if strike > 0:
                            x = min(worth // 10_000 * max_w // tiers, pool) // (strike * LOT)
                            if x > 0:
                                ord_q[i, j], ord_k[i, j] = x * LOT, strike
                                ord_x[i, j] = calendar[t - start, months + r]
                                pool -= x * LOT * strike
                                reserve += x * LOT * strike
                                queued[i] = True
        spare = cash - reserve
        for k in range(n_wanted):
            i = wanted[k]
            if target[i] > shares[i] and ttl[i] > 0 and valid[t, i]:
                cap = adv[t, i] // 10_000 * part // close[t, i]
                price = close[t, i] * (10_000 + gap) // 10_000
                q = min(target[i] - shares[i], cap, (spare - fee_order) // (price + fee_share))
                if q > 0:
                    buyq[i] = q
                    spare -= q * (price + fee_share) + fee_order
    return n_fills, fees, missing, tax, n_opt


def simulate(genome: Genome, m: Market, start: int, stop: int, cfg: SimConfig) -> SimResult:
    if not 0 <= start < stop <= m.sessions:
        raise ValueError("window is outside the market")
    if cfg.max_positions > MAX_POSITIONS:
        raise ValueError(f"max_positions above {MAX_POSITIONS} is not supported")
    if m.features.shape[1] != N_MARKET:
        raise ValueError("the market lacks some signals; rebuild it with add-fundamentals")
    p = compile_genome(genome)
    equity = np.empty(stop - start, np.int64)
    fills = np.empty(((stop - start + 1) * 2 * MAX_POSITIONS, 4), np.int64)  # sells and buys
    days = day_numbers(m.dates[start:stop])
    g = genome.options
    genes = np.array([getattr(g, name) for name in OPTION_GENES] if g else [], np.int64)
    calendar = expirations(days) if g else np.empty((0, 0), np.int64)
    ofills = np.empty((400_000 if g else 0, 6), np.int64)
    n, fees, missing, tax, n_opt = _simulate(
        *p,
        genome.rebalance_period,
        genome.max_holdings,
        genome.rank_weight,
        genome.size_weight,
        m.open,
        m.close,
        m.valid,
        m.eligible,
        m.adv_usd,
        m.split_num,
        m.split_den,
        m.dividend,
        m.delist_session,
        m.delist_value,
        m.settle_lag,
        m.features,
        m.slot,
        start,
        stop,
        days,
        cfg.vector(),
        equity,
        fills,
        genes,
        calendar,
        ofills,
    )
    if n < 0:
        reasons = {-1: "fill buffer full", -2: "negative cash", -3: "equity out of range"}
        raise SimulationError(reasons[int(n)])
    return SimResult(
        equity, fills[:n].copy(), int(fees), int(missing), int(tax), ofills[:n_opt].copy()
    )
