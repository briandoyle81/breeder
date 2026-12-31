"""SQLite trial ledger. Each generation commits in one transaction together with its checkpoint."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..genome.grammar import Genome
from .fitness import Evaluation

_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiment (
  run_id TEXT PRIMARY KEY, config TEXT NOT NULL, context TEXT NOT NULL, panel TEXT NOT NULL,
  provenance TEXT NOT NULL, status TEXT NOT NULL, created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS genome (genome_id TEXT PRIMARY KEY, canonical TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS evaluation (
  genome_id TEXT NOT NULL, context TEXT NOT NULL, score REAL NOT NULL, eligible INTEGER NOT NULL,
  reason TEXT NOT NULL, fingerprint TEXT NOT NULL, runs TEXT NOT NULL,
  PRIMARY KEY (genome_id, context)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS slot (
  run_id TEXT NOT NULL, generation INTEGER NOT NULL, island INTEGER NOT NULL,
  slot INTEGER NOT NULL, genome_id TEXT NOT NULL, origin TEXT NOT NULL, parents TEXT NOT NULL,
  mutation TEXT NOT NULL, attempts INTEGER NOT NULL, cached INTEGER NOT NULL,
  PRIMARY KEY (run_id, generation, island, slot)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS generation (
  run_id TEXT NOT NULL, generation INTEGER NOT NULL, island INTEGER NOT NULL,
  stats TEXT NOT NULL, PRIMARY KEY (run_id, generation, island)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS checkpoint (
  run_id TEXT PRIMARY KEY, next_generation INTEGER NOT NULL, state TEXT NOT NULL);
"""


class Store:
    def __init__(self, path: Path | str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, isolation_level=None, timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(_SCHEMA)

    def __enter__(self) -> Store:
        self.db.execute("BEGIN IMMEDIATE")
        return self

    def __exit__(self, kind: object, *_: object) -> None:
        self.db.execute("COMMIT" if kind is None else "ROLLBACK")

    def close(self) -> None:
        self.db.close()

    # experiments
    def add_experiment(
        self, run_id: str, config: str, context: str, panel: object, provenance: object
    ) -> None:
        self.db.execute(
            "INSERT INTO experiment VALUES (?,?,?,?,?,?,?)",
            (
                run_id,
                config,
                context,
                json.dumps(panel),
                json.dumps(provenance),
                "ready",
                datetime.now(UTC).isoformat(timespec="seconds"),
            ),
        )

    def experiment(self, run_id: str) -> dict[str, Any]:
        """Look up a run by id or unique id prefix."""
        cursor = self.db.execute(
            "SELECT * FROM experiment WHERE substr(run_id, 1, ?) = ?", (len(run_id), run_id)
        )
        names = [c[0] for c in cursor.description]
        rows = cursor.fetchall()
        if len(rows) != 1:
            raise LookupError(f"{len(rows)} runs match {run_id!r}")
        row = dict(zip(names, rows[0], strict=True))
        for name in ("config", "panel", "provenance"):
            row[name] = json.loads(row[name])
        return row

    def run_ids(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT run_id FROM experiment ORDER BY created")]

    def set_status(self, run_id: str, status: str) -> None:
        self.db.execute("UPDATE experiment SET status=? WHERE run_id=?", (status, run_id))

    def status(self, run_id: str) -> str:
        row = self.db.execute("SELECT status FROM experiment WHERE run_id=?", (run_id,)).fetchone()
        return str(row[0])

    # genomes and evaluations
    def add_genomes(self, genomes: Iterable[Genome]) -> None:
        self.db.executemany(
            "INSERT OR IGNORE INTO genome VALUES (?,?)", [(g.id, g.canonical) for g in genomes]
        )

    def genome(self, genome_id: str) -> Genome:
        rows = self.db.execute(
            "SELECT canonical FROM genome WHERE substr(genome_id, 1, ?) = ?",
            (len(genome_id), genome_id),
        ).fetchall()
        if len(rows) != 1:
            raise LookupError(f"{len(rows)} genomes match {genome_id!r}")
        return Genome.from_json(rows[0][0])

    def evaluation(self, genome_id: str, context: str) -> Evaluation | None:
        row = self.db.execute(
            "SELECT score, eligible, reason, fingerprint, runs FROM evaluation "
            "WHERE genome_id=? AND context=?",
            (genome_id, context),
        ).fetchone()
        if row is None:
            return None
        return Evaluation(row[0], bool(row[1]), row[2], row[3], tuple(json.loads(row[4])))

    def add_evaluation(self, genome_id: str, context: str, e: Evaluation) -> None:
        body = asdict(e)
        self.db.execute(
            "INSERT INTO evaluation VALUES (?,?,?,?,?,?,?)",
            (
                genome_id,
                context,
                e.score,
                int(e.eligible),
                e.reason,
                e.fingerprint,
                json.dumps(body["runs"]),
            ),
        )

    # generations
    def add_slots(self, rows: list[tuple[Any, ...]]) -> None:
        self.db.executemany("INSERT INTO slot VALUES (?,?,?,?,?,?,?,?,?,?)", rows)

    def add_generation(self, run_id: str, generation: int, island: int, stats: object) -> None:
        self.db.execute(
            "INSERT INTO generation VALUES (?,?,?,?)",
            (run_id, generation, island, json.dumps(stats, sort_keys=True)),
        )

    def save_checkpoint(self, run_id: str, next_generation: int, state: object) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO checkpoint VALUES (?,?,?)",
            (run_id, next_generation, json.dumps(state)),
        )

    def checkpoint(self, run_id: str) -> tuple[int, Any] | None:
        row = self.db.execute(
            "SELECT next_generation, state FROM checkpoint WHERE run_id=?", (run_id,)
        ).fetchone()
        return None if row is None else (int(row[0]), json.loads(row[1]))

    def champion(self, run_id: str) -> tuple[str, Evaluation] | None:
        """The best eligible genome: of the whole run, or of the last generation if each generation
        had its own runs, because scores are only comparable on the same runs."""
        saved = self.checkpoint(run_id)
        if saved is not None and self.experiment(run_id)["config"].get("redraw_panel"):
            top = min(
                (b for island in saved[1]["best"] for b in island),
                key=lambda b: (-b[0], b[1]),
                default=None,
            )
            last = top and self.evaluation(top[1], saved[1]["context"])
            return (str(top[1]), last) if top and last else None
        row = self.db.execute(
            "SELECT e.genome_id, x.context FROM experiment x JOIN slot s ON s.run_id = x.run_id "
            "JOIN evaluation e ON e.genome_id = s.genome_id AND e.context = x.context "
            "WHERE x.run_id=? AND e.eligible=1 ORDER BY e.score DESC, e.genome_id LIMIT 1",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        found = self.evaluation(row[0], row[1])
        assert found is not None
        return row[0], found
