import dataclasses
import json
import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from evotrader.evolution.breeding import breed, random_population, select_elites
from evotrader.evolution.config import Experiment
from evotrader.evolution.engine import PoolEvaluator, create, local_evaluator, run
from evotrader.evolution.fitness import Evaluation, check_years, draw_panel, equal_weight_growth
from evotrader.evolution.store import Store
from evotrader.genome.operators import random_genome
from evotrader.sim.calendar import us_sessions
from evotrader.sim.market import save_market
from evotrader.sim.synthetic import make_market

CONFIG = Path(__file__).parents[1] / "configs/research.example.toml"


@pytest.fixture(scope="module")
def market():
    return make_market(5, 900, 20, signal=0.5)


def small(**changes):
    x = Experiment.from_toml(CONFIG)
    panel = dataclasses.replace(
        x.panel, windows=3, min_sessions=100, max_sessions=200, last_date=20000601
    )
    base = {"generations": 7, "islands": 3, "migration_every": 3, "panel": panel}
    return dataclasses.replace(x, **(base | changes))


def ledger(store):
    tables = ("slot", "generation", "evaluation", "genome", "checkpoint")
    return {t: sorted(map(repr, store.db.execute(f"SELECT * FROM {t}"))) for t in tables}


def finish(market, x):
    store = Store(":memory:")
    run_id = create(store, x, market)
    assert (
        run(store, run_id, local_evaluator(market, store.experiment(run_id)), market) == "complete"
    )
    return store, run_id


def test_breeding_structure():
    rng = random.Random(1)
    elites = [random_genome(rng) for _ in range(4)]
    slots, parents = breed(elites, 0.3, "test")
    assert parents == [s.genome for s in slots[:5]]
    alone, same = breed(elites, 0.3, "test", parents_survive=False)
    assert alone == slots[5:] and same == parents
    assert [s.genome for s in slots[:4]] == elites
    assert Counter(s.origin for s in slots) == {"elite": 4, "immigrant": 1, "child": 20}
    pairs = Counter(frozenset(s.parents) for s in slots[5:])
    assert len(pairs) == 10 and set(pairs.values()) == {2}
    immigrant = slots[4].genome.id
    assert sum(immigrant in p for p in pairs) == 4
    assert len({s.genome.id for s in slots}) == 25
    assert 0 < sum(bool(s.mutation) for s in slots) < 20
    assert not any(s.mutation for s in breed(elites, 0.0, "test")[0])
    assert slots == breed(elites, 0.3, "test")[0] != breed(elites, 0.3, "other")[0]


def test_fallback_parents_are_labeled():
    slots, _ = breed([random_genome(random.Random(1))], 0.3, "x")
    assert [s.origin for s in slots[:5]] == ["elite", *["fallback"] * 3, "immigrant"]
    assert len(slots) == 25


def test_elites_are_eligible_most_profitable_and_not_clones():
    pop = [s.genome for s in random_population("p")]
    scores = [(0.9, False, "a"), (0.5, True, "b"), (0.4, True, "b"), (0.3, True, "c")]
    scores += [(0.2, True, "d"), (0.1, True, "e"), (0.05, True, "f")]
    scored = [(g, Evaluation(s, ok, "", f, ())) for g, (s, ok, f) in zip(pop, scores, strict=False)]
    elites, clones = select_elites(scored)
    assert elites == [pop[1], pop[3], pop[4], pop[5]] and clones == 1
    alike = [
        (g, Evaluation(s, True, "same", f, ()))
        for g, s, f in zip(pop, (3, 2, 1), "aab", strict=False)
    ]
    assert select_elites(alike)[0] == [pop[0], pop[2]]
    assert select_elites(alike, fill=True)[0] == [pop[0], pop[2], pop[1]]


def renewing(**changes):
    return small(islands=2, parents_survive=False, redraw_panel=True, **changes)


def test_parents_die_and_every_generation_gets_new_runs(market):
    store, run_id = finish(market, renewing())
    slots = store.db.execute("SELECT generation, island, genome_id, origin, parents FROM slot")
    families = {}
    for gen, island, genome_id, origin, parents in slots:
        families.setdefault((gen, island), []).append((genome_id, origin, json.loads(parents)))
    assert all(len(f) == 20 for f in families.values())
    for (gen, island), family in families.items():
        if gen == 0:
            continue
        assert {origin for _, origin, _ in family} <= {"child", "migrant"}
        parents = {p for _, origin, pair in family if origin == "child" for p in pair}
        before = {genome_id for genome_id, _, _ in families[gen - 1, island]}
        assert len(parents) == 5 and len(parents & before) == 4
        assert not parents & {genome_id for genome_id, _, _ in family}
        for p in parents:
            store.genome(p)  # the newcomer is on record although it was never scored
    contexts = store.db.execute("SELECT context, runs FROM evaluation").fetchall()
    spans = {}
    for context, runs in contexts:
        spans.setdefault(context, set()).add(tuple(r["start"] for r in json.loads(runs)))
    assert len(spans) == 7 and all(len(s) == 1 for s in spans.values())
    assert len(set.union(*spans.values())) == 7
    last = {g for (gen, _), f in families.items() if gen == 6 for g, _, _ in f}
    assert store.champion(run_id)[0] in last


def test_slot_accounting_and_migration(market):
    store, run_id = finish(market, small())
    rows = store.db.execute("SELECT generation, island, origin, cached FROM slot").fetchall()
    assert len(rows) == 7 * 3 * 25
    fresh = sum(not r[3] for r in rows)
    assert fresh == store.db.execute("SELECT COUNT(*) FROM evaluation").fetchone()[0]
    migrants = [r for r in rows if r[2] == "migrant"]
    assert migrants and {r[0] for r in migrants} <= {3, 6}
    best = {}
    for gen, island, stats in store.db.execute("SELECT generation, island, stats FROM generation"):
        best.setdefault(island, []).append(json.loads(stats)["best"])
        assert gen < 7
    for series in best.values():  # elites survive, so the best score never falls
        known = [b for b in series if b is not None]
        assert known == sorted(known)


@pytest.mark.parametrize("arm", ["profit", "profit_no_mutation", "random", "renewing"])
def test_pause_and_resume_is_identical(market, arm, tmp_path):
    x = renewing() if arm == "renewing" else small(arm=arm)
    whole, _ = finish(market, x)
    path = tmp_path / "db.sqlite"
    store = Store(path)
    run_id = create(store, x, market)
    row = store.experiment(run_id)
    polls = iter([False, False, True])
    good = local_evaluator(market, row)
    assert run(store, run_id, good, market, lambda: next(polls)) == "paused"
    calls = 0

    def dies_midway(genomes, panel):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise KeyboardInterrupt
        return good(genomes, panel)

    with pytest.raises(KeyboardInterrupt):
        run(store, run_id, dies_midway, market)
    store.close()
    store = Store(path)
    assert run(store, run_id, good, market) == "complete"
    assert ledger(store) == ledger(whole)


def test_worker_count_does_not_matter(market, tmp_path):
    save_market(market, tmp_path / "m", {})
    x = small(market=str(tmp_path / "m"), generations=3, islands=2)
    results = []
    for workers in (1, 3):
        store = Store(":memory:")
        run_id = create(store, x, market)
        with PoolEvaluator(store.experiment(run_id), workers) as evaluator:
            run(store, run_id, evaluator, market)
        results.append(ledger(store))
    serial, _ = finish(market, x)
    assert results[0] == results[1] == ledger(serial)


def test_config_is_strict(tmp_path):
    text = CONFIG.read_text()
    for bad in (text.replace("islands = 4\n", ""), text + "typo = 1\n", "x = 1\n" + text):
        path = tmp_path / "c.toml"
        path.write_text(bad)
        with pytest.raises(ValueError):
            Experiment.from_toml(path)


def test_panel_stays_inside_the_development_period(market):
    rules = small().panel
    for seed in range(50):
        for a, b in draw_panel(rules, market, seed):
            assert market.dates[a] >= rules.first_date and market.dates[b - 1] <= rules.last_date
            assert rules.min_sessions <= b - a <= rules.max_sessions


def test_recent_years_get_their_share_of_runs():
    rules = Experiment.from_toml(CONFIG.with_name("us-stocks.toml")).panel
    assert (rules.windows, rules.recent_windows) == (10, 5)
    days = us_sessions("1997-12-31", "2026-12-24")
    calendar = SimpleNamespace(dates=days)
    for seed in range(50):
        panel = draw_panel(rules, calendar, seed)
        recent = [(a, b) for a, b in panel if days[a] >= rules.recent_from]
        older = [(a, b) for a, b in panel if days[b - 1] < rules.recent_from]
        assert (len(older), len(recent)) == (5, 5)
        assert all(days[b - 1] <= rules.last_date for _, b in recent)
        assert all(rules.min_sessions <= b - a <= rules.max_sessions for a, b in panel)
    for bad in ({"recent_windows": 13}, {"recent_from": 20230101}, {"recent_from": 20250101}):
        with pytest.raises(ValueError):
            draw_panel(dataclasses.replace(rules, **bad), calendar, 1)


def test_duplicate_experiment_is_refused(market):
    store = Store(":memory:")
    create(store, small(), market)
    with pytest.raises(ValueError):
        create(store, small(), market)


def test_benchmark_on_a_market_without_noise(market):
    assert -0.5 < equal_weight_growth(market, ((260, 800),)) < 0.5


@pytest.mark.parametrize("offset", [0, 1, 2])
def test_breeding_never_sees_held_back_years(offset):
    dates = us_sessions("1998-01-01", "2023-12-31")
    fake = SimpleNamespace(dates=dates)
    rules = Experiment.from_toml(CONFIG.with_name("trial-6.toml")).panel
    for last, recent in ((2007, 2005), (2011, 2008), (2015, 2010), (2019, 2013)):
        r = dataclasses.replace(
            rules, last_date=last * 10_000 + 1231, recent_from=recent * 10_000 + 101,
            check_offset=offset,
        )  # fmt: skip
        held = {y for y in range(1999, last + 1) if (y - 1999) % 3 == offset}
        assert {
            int(dates[t]) // 10_000 for a, b in check_years(r, fake) for t in range(a, b)
        } == held
        for seed in range(20):
            panel = draw_panel(r, fake, seed)
            assert len(panel) == 20
            for a, b in panel:
                assert b - a == 240
                assert not held & {int(d) // 10_000 for d in dates[a:b]}
                assert int(dates[b - 1]) <= r.last_date
