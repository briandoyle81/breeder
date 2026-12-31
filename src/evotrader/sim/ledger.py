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
    deferred: int = 0  # wash-sale losses, added to the cost for tax only


@dataclass
class Trade:
    """One purchase, or one sale at a loss, as the wash-sale rule sees it."""

    day: int
    i: int
    left: int  # shares not yet matched with a sale or purchase on the other side
    loss: int = 0  # still counted; zero for a purchase
    long: bool = False


@dataclass(eq=False)
class Sold:
    """Options sold on one stock and still open."""

    i: int
    put: bool
    tier: int
    shares: int
    strike: int
    expires: int  # day number
    premium: int = 0  # per share, after the fee

    def key(self) -> tuple[int, bool, int]:
        return self.i, self.put, self.tier


@dataclass
class Ledger:
    cash: int  # settled and spendable
    positions: dict[int, Position] = field(default_factory=dict)
    sales_due: defaultdict[int, int] = field(default_factory=lambda: defaultdict(int))
    dividends_due: defaultdict[int, int] = field(default_factory=lambda: defaultdict(int))
    fees: int = 0
    short_gain: int = 0  # taken within a year
    long_gain: int = 0
    income: int = 0  # dividends
    today: int = 0  # calendar day, for the 30-day wash-sale window
    bought: list[Trade] = field(default_factory=list)
    lost: list[Trade] = field(default_factory=list)

    @property
    def equity(self) -> int:
        held = sum(p.shares * p.mark for p in self.positions.values())
        return self.cash + sum(self.sales_due.values()) + sum(self.dividends_due.values()) + held

    def buy(self, i: int, shares: int, price: int, fee: int, premium: int = 0) -> None:
        """`premium` was received earlier for the put that led to this; it lowers the tax cost."""
        cost = shares * price + fee
        if shares <= 0 or price <= 0 or fee < 0:
            raise LedgerError("invalid buy")
        if cost > self.cash:
            raise LedgerError("buy exceeds settled cash")
        self.cash -= cost
        self.fees += fee
        p = self.positions.setdefault(i, Position(0, 0, price))
        p.shares += shares
        p.basis += cost - premium
        p.mark = price
        trade = Trade(self.today, i, shares)
        self.bought.append(trade)
        for sale in self.lost:  # buying back within 30 days cancels the loss
            if sale.i == i and self.today - sale.day <= 30:
                self._wash(p, sale, trade)

    def sell(
        self, i: int, shares: int, price: int, fee: int, settles_on: int, premium: int = 0
    ) -> None:
        """`premium` was received earlier for the call that led to this; it adds to the gain."""
        p = self.positions.get(i)
        if p is None or not 0 < shares <= p.shares:
            raise LedgerError("cannot sell more than is held")
        if price < 0 or not 0 <= fee <= shares * price:
            raise LedgerError("invalid sell")
        self.sales_due[settles_on] += shares * price - fee
        self.fees += fee
        cost = p.basis * shares // p.shares
        deferred = p.deferred * shares // p.shares
        p.basis -= cost
        p.deferred -= deferred
        gain = shares * price - fee - cost - deferred + premium
        if p.age > 252:
            self.long_gain += gain
        else:
            self.short_gain += gain
        p.shares -= shares
        p.mark = price
        if gain < 0:
            sale = Trade(self.today, i, shares, -gain, p.age > 252)
            kept = p.shares
            for trade in self.bought:  # so does having bought more in the 30 days before
                if trade.i == i and self.today - trade.day <= 30 and kept > 0:
                    kept -= self._wash(p, sale, trade, kept)
            self.lost.append(sale)
        if p.shares == 0:
            del self.positions[i]

    def _wash(self, p: Position, sale: Trade, purchase: Trade, limit: int | None = None) -> int:
        """Move the loss on matched shares into the cost of the replacement shares."""
        n = min(sale.left, purchase.left)
        n = n if limit is None else min(n, limit)
        if n <= 0:
            return 0
        moved = sale.loss * n // sale.left
        sale.loss -= moved
        sale.left -= n
        purchase.left -= n
        p.deferred += moved
        if sale.long:
            self.long_gain += moved
        else:
            self.short_gain += moved
        return n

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
        amount = self.positions[i].shares * per_share
        self.dividends_due[paid_on] += amount
        self.income += amount

    def settle(self, session: int) -> None:
        self.cash += self.sales_due.pop(session, 0) + self.dividends_due.pop(session, 0)

    def tax(self, short_bp: int, long_bp: int) -> int:
        """Owed if the year ended now, with open gains taxed at the long-term rate."""
        open_gain = sum(p.shares * p.mark - p.basis - p.deferred for p in self.positions.values())
        later = self.long_gain + open_gain + self.income
        return (self.short_gain * short_bp + later * long_bp) // 10_000

    def mark(self, i: int, price: int) -> None:
        self.positions[i].mark = price


@dataclass
class OptionBook:
    open: list[Sold] = field(default_factory=list)
    fills: list[tuple[int, int, int, int, int, int]] = field(default_factory=list)
    spot: dict[int, int] = field(default_factory=dict)  # last known price of the stock
    vol: dict[int, float] = field(default_factory=dict)

    def add(self, o: Sold) -> None:
        self.open = sorted([*self.open, o], key=Sold.key)

    def stocks(self) -> set[int]:
        return {o.i for o in self.open}

    def count(self, i: int, put: bool) -> int:
        return sum(o.shares for o in self.open if o.i == i and o.put == put)

    def at(self, i: int, put: bool, tier: int) -> bool:
        return any((o.i, o.put, o.tier) == (i, put, tier) for o in self.open)

    def collateral(self) -> int:
        return sum(o.strike * o.shares for o in self.open if o.put)

    def drop_empty(self) -> None:
        self.open = [o for o in self.open if o.shares > 0]

    def close(self, book: Ledger, o: Sold, shares: int, price: int, t: int) -> None:
        """Buy back, or let expire at zero. The caller moves the cash."""
        book.short_gain += (o.premium - price) * shares
        self.fills.append((t, o.i, int(o.put), shares, o.strike, price))
        o.shares -= shares
        self.drop_empty()

    def finish(self, o: Sold, worth: int, t: int) -> None:
        """Ended by a stock trade, which carries the premium into its own gain."""
        self.fills.append((t, o.i, int(o.put), o.shares, o.strike, worth))
        o.shares = 0
        self.drop_empty()
