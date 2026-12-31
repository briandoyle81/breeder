import json
import random

import numpy as np
import pytest

from evotrader.genome.grammar import (
    FEATURE_INDEX,
    FEATURES,
    ROLES,
    SIGNATURES,
    Genome,
    GenomeError,
)
from evotrader.genome.interpret import evaluate
from evotrader.genome.operators import crossover, mutate, random_genome
from evotrader.genome.vm import N_MARKET, STACK, compile_genome, run


def test_ten_thousand_operations_stay_valid_and_round_trip():
    rng = random.Random(1)
    pool = [random_genome(rng) for _ in range(50)]
    made = 0
    while made < 10_000:
        a, b = rng.sample(pool, 2)
        kids = [*crossover(a, b, rng), mutate(a, rng)[0], random_genome(rng)]
        for g in kids:  # Genome.__post_init__ has already enforced types and size limits
            again = Genome.from_json(g.canonical)
            assert again == g and again.id == g.id
            pool[rng.randrange(len(pool))] = g
            made += 1


def test_generation_is_deterministic():
    def stream(seed):
        rng = random.Random(seed)
        a, b = random_genome(rng), random_genome(rng)
        return [g.canonical for g in (a, b, *crossover(a, b, rng), mutate(a, rng)[0])]

    assert stream(5) == stream(5) != stream(6)


def test_crossover_and_mutation_change_material():
    rng = random.Random(2)
    changed = mutated = 0
    for _ in range(200):
        a, b = random_genome(rng), random_genome(rng)
        x, y = crossover(a, b, rng)
        changed += not {x.id, y.id} & {a.id, b.id}
        mutated += mutate(a, rng)[0].id != a.id
    assert changed >= 198 and mutated == 200


def test_every_operator_and_feature_is_reachable():
    rng = random.Random(3)
    text = "".join(random_genome(rng).canonical for _ in range(2000))
    assert all(f'"op":"{op}"' in text for op in SIGNATURES)
    assert all(f'"{f.name}"' in text for f in FEATURES)


@pytest.mark.parametrize(
    "change",
    [
        {"entry": {"op": "eval", "args": [{"const": 1.0, "type": "R"}]}},
        {"entry": {"feature": "__class__"}},
        {"rank_technical": {"const": 0.1, "type": "U"}},  # wrong type for the role
        {"rank_technical": {"const": 1e300, "type": "R"}},
        {"rank_technical": {"const": True, "type": "R"}},
        {"rank_technical": {"feature": "roa"}},  # the wrong kind of signal
        {"rank_fundamental": {"feature": "mom_20"}},
        {"rank_fundamental_weight": 55},
        {"rebalance_period_sessions": 7},
        {"rebalance_period_sessions": True},
        {"schema_version": 2},
        {"extra": 1},
    ],
)
def test_malicious_or_unknown_json_is_rejected(change):
    body = json.loads(random_genome(random.Random(4)).canonical) | change
    with pytest.raises(GenomeError):
        Genome.from_json(json.dumps(body))


def test_deep_and_nan_json_is_rejected():
    body = json.loads(random_genome(random.Random(4)).canonical)
    node = {"feature": "mom_20"}
    for _ in range(9):
        node = {"op": "neg", "args": [node]}
    for bad in (node, {"const": float("nan"), "type": "R"}):
        with pytest.raises(GenomeError):
            Genome.from_json(json.dumps(body | {"rank_technical": bad}))
    with pytest.raises(GenomeError):
        Genome.from_json("[" * 30_000)


def test_missing_never_becomes_true_through_not():
    missing = ("gt", ("feat", "mom_20"), ("const", "R", 0.0))
    true = ("gt", ("const", "R", 1.0), ("const", "R", 0.0))
    look = {"mom_20": None}.get
    assert evaluate(("not", missing), look) is None
    assert evaluate(("or", missing, true), look) is True
    assert evaluate(("and", missing, ("not", true)), look) is False
    assert evaluate(("and", missing, true), look) is None


def test_vm_matches_interpreter_exactly():
    rng = random.Random(7)
    gen = np.random.default_rng(7)
    n = 40
    stack = np.empty((STACK, n))
    idx = np.arange(n)
    for _ in range(1500):
        g = random_genome(rng)
        if rng.random() < 0.5:
            g = mutate(crossover(g, random_genome(rng), rng)[0], rng)[0]
        values = gen.normal(0, 0.5, (len(FEATURES), n)).astype(np.float32)
        values[gen.random(values.shape) < 0.1] = np.nan
        values[gen.random(values.shape) < 0.05] = 0.0
        p = compile_genome(g)
        state = values[N_MARKET:].astype(np.float64)
        for r, role in enumerate(ROLES):
            run(
                p.op[r],
                p.arg[r],
                p.val[r],
                p.length[r],
                values[:N_MARKET],
                idx,
                state,
                idx,
                n,
                stack,
            )
            for j in range(n):

                def look(name, j=j, values=values):
                    v = float(values[FEATURE_INDEX[name], j])
                    return None if v != v else v

                want = evaluate(g.tree(role), look)
                got = stack[0, j]
                assert (want is None and got != got) or want == got
