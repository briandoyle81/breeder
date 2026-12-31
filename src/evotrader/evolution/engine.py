"""Run an experiment: evaluate, select, breed, migrate, checkpoint."""

from __future__ import annotations

import json
import multiprocessing as mp
import signal
import sqlite3
import statistics
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from ..genome.grammar import GRAMMAR_VERSION, Genome
from ..sim.config import ENGINE_VERSION
from ..sim.market import Market, load_market
from .breeding import (
    ELITES,
    MIGRANT_SLOT,
    Slot,
    breed,
    genetic_distance,
    random_population,
    select_elites,
)
from .config import POPULATION, Experiment, digest
from .fitness import (
    FITNESS_VERSION,
    Eligibility,
    Evaluation,
    Window,
    draw_panel,
    evaluate,
    panel_seed,
)
from .store import Store

BEST_KEPT = 10
Panel = tuple[Window, ...]
Evaluator = Callable[[list[Genome], Panel], Iterable[Evaluation]]


def _context(experiment: Experiment, market: Market, panel: Panel) -> str:
    """Everything a score depends on besides the genome."""
    return digest(
        market.snapshot_id,
        panel,
        experiment.simulator.id,
        json.loads(experiment.to_json())["eligibility"],
        [ENGINE_VERSION, FITNESS_VERSION, GRAMMAR_VERSION],
    )


def create(store: Store, experiment: Experiment, market: Market, provenance: Any = None) -> str:
    """Register an experiment and return its run id."""
    panel = draw_panel(experiment.panel, market, experiment.panel_seed)
    context = _context(experiment, market, panel)
    run_id = digest(experiment.to_json(), context)
    try:
        store.add_experiment(run_id, experiment.to_json(), context, panel, provenance)
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"this exact experiment already exists as {run_id[:12]}") from exc
    return run_id


def _pack(slot: Slot) -> list[Any]:
    return [slot.genome.canonical, slot.origin, slot.parents, slot.mutation, slot.attempts]


def _unpack(row: list[Any]) -> Slot:
    return Slot(Genome.from_json(row[0]), row[1], tuple(row[2]), row[3], row[4])


def _migrate(populations: list[list[Slot]], best: list[list[list[Any]]], store: Store) -> list[str]:
    """Ring migration: each island offers its best strategy the next island has not seen."""
    notes = ["none"] * len(populations)
    arrivals = []
    for source in range(len(populations)):
        to = (source + 1) % len(populations)
        known = {b[2] for b in best[to]}
        present = {s.genome.id for s in populations[to]}
        for _, genome_id, behavior in best[source]:
            if behavior not in known and genome_id not in present:
                arrivals.append((to, genome_id))
                break
    for to, genome_id in arrivals:
        # Counted from the end, because parents that died leave no slots at the front.
        populations[to][MIGRANT_SLOT - POPULATION] = Slot(store.genome(genome_id), "migrant")
        notes[to] = genome_id
    return notes


def run(
    store: Store,
    run_id: str,
    evaluator: Evaluator,
    market: Market,
    should_stop: Callable[[], bool] = lambda: False,
    report: Callable[[str], None] = lambda _: None,
) -> str:
    """Continue a run from its last checkpoint. Returns the final status."""
    row = store.experiment(run_id)
    run_id = row["run_id"]
    x = Experiment.from_dict(row["config"])
    context = row["context"]
    panel: Panel = tuple((a, b) for a, b in row["panel"])
    if row["status"] == "complete":
        return "complete"
    saved = store.checkpoint(run_id)
    if saved is None:
        first = 0
        populations = [
            random_population(x.seed, i, 0, size=x.population, options=x.options)
            for i in range(x.islands)
        ]
        best: list[list[list[Any]]] = [[] for _ in range(x.islands)]
    else:
        first = saved[0]
        populations = [[_unpack(s) for s in p] for p in saved[1]["populations"]]
        best = saved[1]["best"]
    store.set_status(run_id, "running")

    for gen in range(first, x.generations):
        if should_stop() or store.status(run_id) == "pausing":
            store.set_status(run_id, "paused")
            return "paused"
        if x.redraw_panel:
            panel = draw_panel(x.panel, market, panel_seed(x.panel_seed, gen))
            context = _context(x, market, panel)
        results: dict[str, Evaluation] = {}
        fresh: dict[str, Genome] = {}
        for slot in (s for p in populations for s in p):
            known = store.evaluation(slot.genome.id, context)
            if known is None:
                fresh[slot.genome.id] = slot.genome
            else:
                results[slot.genome.id] = known
        results |= zip(fresh, evaluator(list(fresh.values()), panel), strict=True)

        with store:
            store.add_genomes(fresh.values())
            for genome_id in fresh:
                store.add_evaluation(genome_id, context, results[genome_id])
            charged: set[str] = set()
            all_stats: list[dict[str, Any]] = []
            following = []
            for i, population in enumerate(populations):
                rows = []
                for k, s in enumerate(population):
                    cached = s.genome.id not in fresh or s.genome.id in charged
                    charged.add(s.genome.id)
                    parents = json.dumps(s.parents)
                    rows.append(
                        (run_id, gen, i, k, s.genome.id, s.origin, parents, s.mutation, s.attempts)
                        + (int(cached),)
                    )
                store.add_slots(rows)
                scored = [(s.genome, results[s.genome.id]) for s in population]
                elites, clones = select_elites(scored, fill=not x.parents_survive)
                scores = [e.score for _, e in scored if e.eligible]
                all_stats.append(
                    {
                        "best": max(scores, default=None),
                        "median": statistics.median(scores) if scores else None,
                        "eligible": len(scores),
                        "elites": [g.id for g in elites],
                        "degraded": len(elites) < ELITES,
                        "clones_skipped": clones,
                        "unique_genomes": len({g.id for g, _ in scored}),
                        "unique_behaviors": len({e.fingerprint for _, e in scored}),
                        "genetic_distance": round(genetic_distance([g for g, _ in scored]), 4),
                        "fresh": sum(1 for r in rows if not r[-1]),
                    }
                )
                # Scores from different runs cannot be compared, so new runs restart the list.
                merged = {} if x.redraw_panel else {b[2]: b for b in best[i]}
                for g, e in sorted(scored, key=lambda p: (p[1].score, p[0].id)):
                    old = merged.get(e.fingerprint)
                    if e.eligible and (old is None or e.score > old[0]):
                        merged[e.fingerprint] = [e.score, g.id, e.fingerprint]
                best[i] = sorted(merged.values(), key=lambda b: (-b[0], b[1]))[:BEST_KEPT]
                if x.arm == "random":
                    following.append(
                        random_population(x.seed, i, gen + 1, size=x.population, options=x.options)
                    )
                else:
                    offspring, five = breed(
                        elites,
                        x.mutation,
                        x.seed,
                        i,
                        gen + 1,
                        parents_survive=x.parents_survive,
                        options=x.options,
                    )
                    following.append(offspring)
                    if gen < x.generations - 1:  # newcomers that die are never scored
                        store.add_genomes(five)

            last = gen == x.generations - 1
            due = x.migration_every and (gen + 1) % x.migration_every == 0
            if due and not last and x.arm != "random" and x.islands > 1:
                for stats, note in zip(all_stats, _migrate(following, best, store), strict=True):
                    stats["migrant"] = note
            for i, stats in enumerate(all_stats):
                store.add_generation(run_id, gen, i, stats)
            populations = [] if last else following
            state = {
                "populations": [[_pack(s) for s in p] for p in populations],
                "best": best,
                "panel": panel,
                "context": context,
            }
            store.save_checkpoint(run_id, gen + 1, state)
        top = max((b[0][0] for b in best if b), default=float("nan"))
        report(f"generation {gen + 1}/{x.generations}: best {top:+.4f}, {len(fresh)} new")
    store.set_status(run_id, "complete")
    return "complete"


# Worker processes: each opens the same memory-mapped market.
_job: tuple[Market, Any, Eligibility]


def _start_worker(path: str, sim: Any, limits: Eligibility) -> None:
    global _job
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent finishes the generation first
    _job = (load_market(Path(path), verify=False), sim, limits)


def _work(task: tuple[str, Panel]) -> Evaluation:
    market, sim, limits = _job
    return evaluate(Genome.from_json(task[0]), market, task[1], sim, limits)


def local_evaluator(market: Market, row: dict[str, Any]) -> Evaluator:
    """Evaluate in this process."""
    x = Experiment.from_dict(row["config"])
    return lambda genomes, panel: [
        evaluate(g, market, panel, x.simulator, x.eligibility) for g in genomes
    ]


class PoolEvaluator(AbstractContextManager["PoolEvaluator"]):
    """Evaluate in spawned workers. Results come back in input order."""

    def __init__(self, row: dict[str, Any], workers: int) -> None:
        x = Experiment.from_dict(row["config"])
        args = (x.market, x.simulator, x.eligibility)
        self._pool = mp.get_context("spawn").Pool(workers, _start_worker, args)

    def __call__(self, genomes: list[Genome], panel: Panel) -> list[Evaluation]:
        return self._pool.map(_work, [(g.canonical, panel) for g in genomes], chunksize=2)

    def __exit__(self, *_: object) -> None:
        self._pool.terminate()
        self._pool.join()
