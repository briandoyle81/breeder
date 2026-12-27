"""Compiled simulator used by evolution. Semantics are defined by `reference.py`."""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

from ..genome.grammar import Genome
from ..genome.vm import STACK, compile_genome
from ..genome.vm import run as run_tree
from .config import SimConfig
from .market import Market
from .result import SimResult

MAX_EQUITY = 10**17  # $100 billion; int64 products stay safe below this
ENTRY, EXIT, RANK, ALLOC = 0, 1, 2, 3


class SimulationError(RuntimeError):
    """The compiled simulator reported an impossible state."""


@njit(cache=True)
def _simulate(
    op: Any,
    arg: Any,
    val: Any,
    length: Any,
    period: int,
    max_hold: int,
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
    start: int,
    stop: int,
    cfg: Any,
    equity: Any,
    fills: Any,
) -> Any:
    (cash0, slip, fee_order, fee_share, part, max_w, max_gross, max_pos) = cfg[:8]
    (res_bp, buy_ttl, band, div_lag, gap) = cfg[8:13]
    n = close.shape[1]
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
    picked = np.zeros(n, np.bool_)
    state = np.zeros((4, n))
    stack = np.empty((STACK, n))
    alloc = np.empty(n)
    idx = np.empty(n, np.int64)
    wanted = np.empty(64, np.int64)
    n_wanted = 0
    due = np.zeros(stop - start + div_lag + 16, np.int64)
    pending = 0
    cash, fees, reserve, n_fills, missing = cash0, 0, 0, 0, 0

    for t in range(start, stop):
        if t > start:
            for i in range(n):
                if shares[i] == 0 and target[i] == 0:
                    continue
                num, den = snum[t, i], sden[t, i]
                if num != den:
                    if shares[i] > 0:
                        price = open_[t, i] if valid[t, i] else mark[i] * den // num
                        whole = shares[i] * num // den
                        cash += (shares[i] * num - whole * den) * price // den
                        shares[i] = whole
                        mark[i] = mark[i] * den // num
                        if whole == 0:
                            basis[i] = 0
                            age[i] = 0
                    target[i] = target[i] * num // den
                    sellq[i] = sellq[i] * num // den
                    buyq[i] = buyq[i] * num // den
                if shares[i] > 0 and div[t, i] > 0:
                    due[t - start + div_lag] += shares[i] * div[t, i]
                    pending += shares[i] * div[t, i]
                if delist_s[i] == t:
                    due[t - start + lag[t]] += shares[i] * delist_v[i]
                    pending += shares[i] * delist_v[i]
                    shares[i] = basis[i] = age[i] = target[i] = sellq[i] = buyq[i] = 0

            for i in range(n):
                q = min(sellq[i], shares[i])
                if q > 0 and valid[t, i]:
                    price = open_[t, i] * (10_000 - slip) // 10_000
                    fee = min(fee_order + q * fee_share, q * price)
                    due[t - start + lag[t]] += q * price - fee
                    pending += q * price - fee
                    fees += fee
                    # basis * q can overflow int64, so split the multiplication.
                    basis[i] -= basis[i] // shares[i] * q + basis[i] % shares[i] * q // shares[i]
                    shares[i] -= q
                    if shares[i] == 0:
                        age[i] = 0
                    if n_fills == fills.shape[0]:
                        return -1, 0, 0
                    fills[n_fills, 0], fills[n_fills, 1] = t, i
                    fills[n_fills, 2], fills[n_fills, 3] = -q, price
                    n_fills += 1
            for k in range(n_wanted):
                i = wanted[k]
                if buyq[i] > 0 and valid[t, i]:
                    price = -(-open_[t, i] * (10_000 + slip) // 10_000)
                    q = min(buyq[i], (cash - reserve - fee_order) // (price + fee_share))
                    if q > 0:
                        fee = fee_order + q * fee_share
                        cash -= q * price + fee
                        fees += fee
                        basis[i] += q * price + fee
                        shares[i] += q
                        mark[i] = price
                        if n_fills == fills.shape[0]:
                            return -1, 0, 0
                        fills[n_fills, 0], fills[n_fills, 1] = t, i
                        fills[n_fills, 2], fills[n_fills, 3] = q, price
                        n_fills += 1
            for k in range(n_wanted):
                ttl[wanted[k]] -= 1
            cash += due[t - start]
            pending -= due[t - start]
        if cash < 0:
            return -2, 0, 0

        worth = cash + pending
        for i in range(n):
            sellq[i] = buyq[i] = 0
            exited[i] = False
            if shares[i] > 0:
                age[i] += 1
                if valid[t, i]:
                    mark[i] = close[t, i]
                worth += shares[i] * mark[i]
        if not 0 < worth < MAX_EQUITY:
            return -3, 0, 0
        equity[t - start] = worth
        if t == stop - 1:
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
            run_tree(op[EXIT], arg[EXIT], val[EXIT], length[EXIT], row, state, idx, n_held, stack)
            for j in range(n_held):
                if stack[0, j] != stack[0, j]:
                    missing += 1
                elif stack[0, j] == 1.0:
                    exited[idx[j]] = True
                    target[idx[j]] = 0

        if t % period == 0:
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
            c = 0
            for i in range(n):
                if eligible[t, i] and valid[t, i] and not exited[i]:
                    idx[c] = i
                    c += 1
            n_wanted = 0
            slots = min(max_hold, max_pos) - n_frozen
            if c and slots > 0:
                run_tree(
                    op[ENTRY], arg[ENTRY], val[ENTRY], length[ENTRY], row, state, idx, c, stack
                )
                kept = 0
                for j in range(c):
                    if stack[0, j] == 1.0:
                        idx[kept] = idx[j]
                        kept += 1
                c = kept
            else:
                c = 0
            if c:
                run_tree(
                    op[ALLOC], arg[ALLOC], val[ALLOC], length[ALLOC], row, state, idx, c, stack
                )
                alloc[:c] = stack[0, :c]
                run_tree(op[RANK], arg[RANK], val[RANK], length[RANK], row, state, idx, c, stack)
                score = stack[0]
                for j in range(c):
                    picked[j] = True  # picked = no longer available
                    a = alloc[j]
                    if a == a and score[j] == score[j]:
                        w = min(int(max(0.0, min(a, 1.0)) * 10_000), max_w)
                        if w > 0:
                            weight[j] = w
                            picked[j] = False
                total = 0
                budget = max(0, max_gross - stuck)
                chosen = np.empty(slots, np.int64)
                for _ in range(slots):
                    best = -1
                    for j in range(c):
                        if not picked[j] and (best < 0 or score[j] > score[best]):
                            best = j
                    if best < 0:
                        break
                    picked[best] = True
                    total += weight[best]
                    chosen[n_wanted] = best
                    n_wanted += 1
                for k in range(n_wanted):
                    j = chosen[k]
                    i = idx[j]
                    w = weight[j]
                    if total > budget:
                        w = w * budget // total
                    q = worth // 10_000 * w // close[t, i]
                    if shares[i] > 0 and abs(q - shares[i]) * 100 <= band * shares[i]:
                        q = shares[i]
                    target[i] = q
                    wanted[k] = i
                    ttl[i] = buy_ttl

        reserve = worth // 10_000 * res_bp
        for i in range(n):
            if shares[i] > target[i] and valid[t, i]:
                sellq[i] = min(shares[i] - target[i], adv[t, i] // 10_000 * part // close[t, i])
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
    return n_fills, fees, missing


def simulate(genome: Genome, m: Market, start: int, stop: int, cfg: SimConfig) -> SimResult:
    if not 0 <= start < stop <= m.sessions:
        raise ValueError("window is outside the market")
    if cfg.max_positions > 64:
        raise ValueError("max_positions above 64 is not supported")
    p = compile_genome(genome)
    equity = np.empty(stop - start, np.int64)
    fills = np.empty(((stop - start) * 64 + 64, 4), np.int64)
    n, fees, missing = _simulate(
        *p,
        genome.rebalance_period,
        genome.max_holdings,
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
        start,
        stop,
        cfg.vector(),
        equity,
        fills,
    )
    if n < 0:
        reasons = {-1: "fill buffer full", -2: "negative cash", -3: "equity out of range"}
        raise SimulationError(reasons[int(n)])
    return SimResult(equity, fills[:n].copy(), int(fees), int(missing))
