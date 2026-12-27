"""The 4+1 method: four elites plus one random immigrant, every pair crossed, two children each."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from itertools import combinations

from ..genome.grammar import Genome, Tree, children
from ..genome.operators import crossover, mutate, random_genome
from .config import digest
from .fitness import Evaluation

POPULATION = 25
ELITES = 4
MIGRANT_SLOT = 16  # last elite-by-elite child: slots are 4 elites, R, then children by pair
MAX_ATTEMPTS = 20


@dataclass(frozen=True)
class Slot:
    genome: Genome
    origin: str  # random | elite | fallback | immigrant | child | migrant
    parents: tuple[str, ...] = ()
    mutation: str = ""
    attempts: int = 1


def rng_for(*parts: object) -> random.Random:
    """An independent stream for each named purpose, so work order can never matter."""
    return random.Random(int(digest(*parts)[:16], 16))


def random_population(*key: object) -> list[Slot]:
    slots: list[Slot] = []
    seen: set[str] = set()
    k = 0
    while len(slots) < POPULATION:
        genome = random_genome(rng_for(*key, "random", k))
        k += 1
        if genome.id not in seen:
            seen.add(genome.id)
            slots.append(Slot(genome, "random"))
    return slots


def select_elites(scored: list[tuple[Genome, Evaluation]]) -> tuple[list[Genome], int]:
    """The four most profitable eligible genomes that trade differently, and clones skipped."""
    ranked = sorted(
        {g.id: (g, e) for g, e in scored if e.eligible}.values(),
        key=lambda pair: (-pair[1].score, pair[0].id),
    )
    chosen: list[Genome] = []
    behaviors: set[str] = set()
    clones = 0
    for genome, result in ranked:
        if len(chosen) == ELITES:
            break
        if result.fingerprint in behaviors:
            clones += 1
            continue
        behaviors.add(result.fingerprint)
        chosen.append(genome)
    return chosen, clones


def breed(elites: list[Genome], mutation: float, *key: object) -> list[Slot]:
    """Next population: 4 parents, 1 immigrant and 20 children, in a fixed slot order."""
    slots = [Slot(g, "elite") for g in elites]
    seen = {g.id for g in elites}
    k = 0
    while len(slots) < ELITES + 1:
        genome = random_genome(rng_for(*key, "immigrant", k))
        k += 1
        if genome.id not in seen:
            seen.add(genome.id)
            slots.append(Slot(genome, "fallback" if len(slots) < ELITES else "immigrant"))
    parents = [s.genome for s in slots]
    for i, j in combinations(range(ELITES + 1), 2):
        pair: list[tuple[Genome, str]] = []
        attempt = 0
        for attempt in range(MAX_ATTEMPTS):
            rng = rng_for(*key, "pair", i, j, attempt)
            pair = []
            for child in crossover(parents[i], parents[j], rng):
                how = ""
                if rng.random() < mutation:
                    child, how = mutate(child, rng)
                pair.append((child, how))
            ids = {c.id for c, _ in pair}
            if len(ids) == 2 and not ids & seen:
                break
        for child, how in pair:  # after the last attempt duplicates are kept, and are visible
            seen.add(child.id)
            slots.append(Slot(child, "child", (parents[i].id, parents[j].id), how, attempt + 1))
    assert len(slots) == POPULATION
    return slots


def _material(genome: Genome) -> Counter[str]:
    bag: Counter[str] = Counter()

    def visit(tree: Tree) -> None:
        bag[str(tree[1]) if tree[0] == "feat" else str(tree[0])] += 1
        for child in children(tree):
            visit(child)

    for tree in (genome.entry, genome.exit, genome.rank, genome.allocation):
        visit(tree)
    return bag


def genetic_distance(genomes: list[Genome]) -> float:
    """Mean pairwise distance (0 same, 1 disjoint) between the features and operators used."""
    bags = [_material(g) for g in genomes]
    pairs = list(combinations(bags, 2))
    if not pairs:
        return 0.0
    return sum(1 - (a & b).total() / (a | b).total() for a, b in pairs) / len(pairs)
