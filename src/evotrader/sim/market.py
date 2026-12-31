"""The market tape: dense [session, instrument] arrays, stored as memory-mappable files.

Money is int64 micro-dollars. Prices are raw (unadjusted). Column order is the stable instrument
order used for tie-breaking. `features[t]` may use only information known at the close of t.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, fields
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

MICRO = 1_000_000
FORMAT_VERSION = 1


class MarketError(ValueError):
    """The market data is inconsistent or has been altered."""


@dataclass(frozen=True)
class Market:
    dates: NDArray[np.int64]  # [t] yyyymmdd
    ids: NDArray[np.str_]  # [i]
    open: NDArray[np.int64]  # [t, i]; 0 where there is no valid bar
    close: NDArray[np.int64]
    valid: NDArray[np.bool_]  # a real, tradable bar exists
    eligible: NDArray[np.bool_]  # in the universe, as known at the close of t
    adv_usd: NDArray[np.int64]  # trailing average dollar volume, micro-dollars
    split_num: NDArray[np.int64]  # new shares per split_den old shares, effective before open t
    split_den: NDArray[np.int64]
    dividend: NDArray[np.int64]  # micro-dollars per post-split share, ex-date t
    delist_session: NDArray[np.int64]  # [i] session on which holders are cashed out, or -1
    delist_value: NDArray[np.int64]  # [i] micro-dollars per share
    settle_lag: NDArray[np.int64]  # [t] settlement lag in sessions for trades on t
    features: NDArray[np.float32]  # [t, feature, slot]; NaN means Missing
    slot: NDArray[np.int16]  # [t, i] where to find an instrument in features[t]
    snapshot_id: str = ""

    @property
    def sessions(self) -> int:
        return len(self.dates)

    @property
    def instruments(self) -> int:
        return len(self.ids)

    def check(self) -> None:
        t, n = self.sessions, self.instruments
        for name in ("open", "close", "valid", "eligible", "adv_usd", "split_num", "dividend",
                     "slot"):  # fmt: skip
            if getattr(self, name).shape != (t, n):
                raise MarketError(f"{name} has the wrong shape")
        if not (np.diff(self.dates) > 0).all():
            raise MarketError("dates must be strictly increasing")
        if len(set(self.ids.tolist())) != n:
            raise MarketError("duplicate instrument ids")
        if (self.open[self.valid] <= 0).any() or (self.close[self.valid] <= 0).any():
            raise MarketError("valid bars must have positive prices")
        if (self.split_num <= 0).any() or (self.split_den <= 0).any() or (self.dividend < 0).any():
            raise MarketError("bad corporate action")
        if (self.settle_lag < 1).any():
            raise MarketError("settlement lag must be at least one session")
        for i in np.flatnonzero(self.delist_session >= 0):
            if self.valid[self.delist_session[i] :, i].any():
                raise MarketError(f"{self.ids[i]} trades after it was delisted")


def day_numbers(dates: NDArray[np.int64]) -> NDArray[np.int64]:
    """Calendar days as consecutive numbers, from yyyymmdd."""
    days = [date(d // 10_000, d // 100 % 100, d % 100).toordinal() for d in dates.tolist()]
    return np.array(days, dtype=np.int64)


def one_slot_each(sessions: int, instruments: int) -> NDArray[np.int16]:
    """Features stored for every instrument on every session."""
    return np.tile(np.arange(instruments, dtype=np.int16), (sessions, 1))


_ARRAYS = [f.name for f in fields(Market) if f.name != "snapshot_id"]


def _digest(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def save_market(market: Market, path: Path, provenance: dict[str, Any]) -> str:
    """Write an immutable snapshot and return its content id. Refuses to overwrite."""
    market.check()
    if path.exists():
        raise FileExistsError(f"{path} already exists; snapshots are immutable")
    tmp = path.with_name(path.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for name in _ARRAYS:
        np.save(tmp / f"{name}.npy", getattr(market, name), allow_pickle=False)
    files = {name: _digest(tmp / f"{name}.npy") for name in _ARRAYS}
    body = {"format": FORMAT_VERSION, "files": files, "provenance": provenance}
    snapshot_id = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    manifest = body | {
        "snapshot_id": snapshot_id,
        "sessions": market.sessions,
        "instruments": market.instruments,
        "first_date": int(market.dates[0]),
        "last_date": int(market.dates[-1]),
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    tmp.rename(path)
    return snapshot_id


def load_market(path: Path, verify: bool = True) -> Market:
    """Open a snapshot memory-mapped and read-only. `verify` re-hashes every file."""
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["format"] != FORMAT_VERSION:
        raise MarketError("unsupported snapshot format")
    body = {k: manifest[k] for k in ("format", "files", "provenance")}
    if (
        hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        != (manifest["snapshot_id"])
    ):
        raise MarketError("manifest does not match its id")
    if verify:
        for name in manifest["files"]:
            if _digest(path / f"{name}.npy") != manifest["files"][name]:
                raise MarketError(f"{name}.npy does not match the manifest")
    arrays = {
        name: np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in manifest["files"]
    }
    if "slot" not in arrays:  # snapshots made before slots existed
        arrays["slot"] = one_slot_each(*arrays["close"].shape)
    return Market(**arrays, snapshot_id=manifest["snapshot_id"])
