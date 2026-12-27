"""Authoritative cash and share ledger in plain Python integers (micro-dollars, whole shares)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


class LedgerError(RuntimeError):
    """An operation would have broken an accounting rule."""


@dataclass
class Position:
    shares: int
    basis: int  # total cost, micro-dollars
    mark: int  # last known price per share
    age: int = 0  # sessions held


@dataclass
class Ledger:
    cash: int  # settled and spendable
    positions: dict[int, Position] = field(default_factory=dict)
    sales_due: defaultdict[int, int] = field(default_factory=lambda: defaultdict(int))
    dividends_due: defaultdict[int, int] = field(default_factory=lambda: defaultdict(int))
    fees: int = 0

    @property
    def equity(self) -> int:
        held = sum(p.shares * p.mark for p in self.positions.values())
        return self.cash + sum(self.sales_due.values()) + sum(self.dividends_due.values()) + held

    def buy(self, i: int, shares: int, price: int, fee: int) -> None:
        cost = shares * price + fee
        if shares <= 0 or price <= 0 or fee < 0:
            raise LedgerError("invalid buy")
        if cost > self.cash:
            raise LedgerError("buy exceeds settled cash")
        self.cash -= cost
        self.fees += fee
        p = self.positions.setdefault(i, Position(0, 0, price))
        p.shares += shares
        p.basis += cost
        p.mark = price

    def sell(self, i: int, shares: int, price: int, fee: int, settles_on: int) -> None:
        p = self.positions.get(i)
        if p is None or not 0 < shares <= p.shares:
            raise LedgerError("cannot sell more than is held")
        if price < 0 or not 0 <= fee <= shares * price:
            raise LedgerError("invalid sell")
        self.sales_due[settles_on] += shares * price - fee
        self.fees += fee
        p.basis -= p.basis * shares // p.shares
        p.shares -= shares
        p.mark = price
        if p.shares == 0:
            del self.positions[i]

    def split(self, i: int, num: int, den: int, price: int) -> None:
        """Convert shares; pay any fractional share in cash at the post-split price."""
        p = self.positions[i]
        whole, rest = divmod(p.shares * num, den)
        self.cash += rest * price // den
        p.shares = whole
        p.mark = p.mark * den // num
        if whole == 0:
            del self.positions[i]

    def dividend(self, i: int, per_share: int, paid_on: int) -> None:
        self.dividends_due[paid_on] += self.positions[i].shares * per_share

    def settle(self, session: int) -> None:
        self.cash += self.sales_due.pop(session, 0) + self.dividends_due.pop(session, 0)

    def mark(self, i: int, price: int) -> None:
        self.positions[i].mark = price
