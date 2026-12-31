"""Command line. Research only: nothing here can reach a broker."""

from __future__ import annotations

import argparse
import json
import math
import platform
import signal
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Any

from .evolution.config import ARMS, Experiment
from .evolution.engine import PoolEvaluator, create, run
from .evolution.fitness import equal_weight_growth
from .evolution.store import Store
from .genome.grammar import ROLES, show
from .sim.market import load_market, save_market

DEFAULT_DB = Path("runs/evo.sqlite")


def _provenance() -> dict[str, Any]:
    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        return done.stdout.strip() if done.returncode == 0 else "unavailable"

    return {
        "commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain")),
        "python": platform.python_version(),
        "machine": platform.platform(),
        "packages": {p: version(p) for p in ("numpy", "numba", "evotrader")},
    }


def _percent(log_growth: float) -> str:
    return f"{math.expm1(log_growth):+.1%}"


def cmd_synth(args: argparse.Namespace) -> None:
    from .sim.synthetic import make_market

    market = make_market(args.seed, args.sessions, args.instruments, args.signal)
    about = {"source": "synthetic", "seed": args.seed, "signal": args.signal}
    print(save_market(market, args.out, about))


def cmd_ingest(args: argparse.Namespace) -> None:
    from .data.sharadar import IngestRules, ingest

    rules = IngestRules(args.last_date, args.top, args.min_price, args.failure_haircut)
    market, audit = ingest(args.source, rules)
    snapshot = save_market(market, args.out, {"source": "sharadar", "audit": audit})
    print(json.dumps(audit, indent=2))
    print(snapshot)


def cmd_fundamentals(args: argparse.Namespace) -> None:
    from .data.fundamentals import add_fundamentals

    snapshot, audit = add_fundamentals(args.source, args.base, args.out)
    print(json.dumps(audit, indent=2))
    print(snapshot)


def cmd_init(args: argparse.Namespace) -> None:
    changes = {k: v for k in ("arm", "seed") if (v := getattr(args, k)) is not None}
    experiment = Experiment.from_toml(args.config, **changes)
    market = load_market(Path(experiment.market))
    print(create(Store(args.db), experiment, market, _provenance()))


def cmd_run(args: argparse.Namespace) -> None:
    store = Store(args.db)
    row = store.experiment(args.id)
    market = load_market(
        Path(row["config"]["market"])
    )  # verifies file hashes once, before workers start
    stop = False

    def request_stop(*_: object) -> None:
        nonlocal stop
        stop = True
        print("stopping after this generation")

    signal.signal(signal.SIGINT, request_stop)
    with PoolEvaluator(row, args.workers) as evaluator:
        status = run(
            store, row["run_id"], evaluator, market, lambda: stop, lambda s: print(s, flush=True)
        )
        print(status)


def cmd_pause(args: argparse.Namespace) -> None:
    store = Store(args.db)
    run_id = store.experiment(args.id)["run_id"]
    if store.status(run_id) != "running":
        raise SystemExit("that run is not running")
    store.set_status(run_id, "pausing")


def cmd_compare(args: argparse.Namespace) -> None:
    store = Store(args.db)
    print("Development scores only. A high score here is not evidence of a real edge.\n")
    print(f"{'run':12}  {'arm':18} {'seed':>6} {'status':9} {'slots':>6} {'unique':>6} "
          f"{'best/yr':>8} {'market/yr':>9}  champion")  # fmt: skip
    for run_id in args.ids or store.run_ids():
        row = store.experiment(run_id)
        slots, unique = store.db.execute(
            "SELECT COUNT(*), COUNT(DISTINCT genome_id) FROM slot WHERE run_id=?", (row["run_id"],)
        ).fetchone()
        champion = store.champion(row["run_id"])
        market = load_market(Path(row["config"]["market"]), verify=False)
        saved = store.checkpoint(row["run_id"])
        panel = saved[1].get("panel", row["panel"]) if saved else row["panel"]
        base = equal_weight_growth(market, panel, row["config"]["simulator"]["tax_long_bp"])
        best = _percent(champion[1].score) if champion else "none"
        print(f"{row['run_id'][:12]}  {row['config']['arm']:18} {row['config']['seed']:>6} "
              f"{row['status']:9} {slots:>6} {unique:>6} {best:>8} {_percent(base):>9}  "
              f"{champion[0][:12] if champion else '-'}")  # fmt: skip


def cmd_inspect(args: argparse.Namespace) -> None:
    store = Store(args.db)
    genome = store.genome(args.id)
    if args.json:
        print(json.dumps(json.loads(genome.canonical), indent=2))
        return
    print(genome.id)
    for role in ROLES:
        print(f"  {role:18}{show(genome.tree(role))}")
    print(f"  full re-pick every {genome.rebalance_period} sessions (0: never), hold at most "
          f"{genome.max_holdings}")  # fmt: skip
    print(f"  fundamentals decide {genome.rank_weight}% of the pick, {genome.size_weight}% of the "
          "size")  # fmt: skip
    born = store.db.execute(
        "SELECT run_id, generation, island, slot, origin, parents, mutation FROM slot "
        "WHERE genome_id=? ORDER BY run_id, generation, island LIMIT 1",
        (genome.id,),
    ).fetchone()
    if born:
        print(f"  first seen: run {born[0][:12]}, generation {born[1]}, island {born[2]}, "
              f"slot {born[3]}, {born[4]}{', mutated: ' + born[6] if born[6] else ''}")  # fmt: skip
        for parent in json.loads(born[5]):
            print(f"  parent {parent}")
    for context, score, eligible, reason, runs in store.db.execute(
        "SELECT context, score, eligible, reason, runs FROM evaluation WHERE genome_id=?",
        (genome.id,),
    ):
        verdict = "eligible" if eligible else f"rejected: {reason}"
        print(f"  context {context[:12]}: {_percent(score)}/yr after costs, {verdict}")
        for r in json.loads(runs):
            print(f"    {r['start']}-{r['stop']}: {_percent(r['log_growth']):>7}/yr, "
                  f"worst drop {r['max_drawdown']:.0%}, {r['fills']} trades")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(prog="evo", description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    groups = parser.add_subparsers(required=True)

    market = groups.add_parser("market").add_subparsers(required=True)
    p = market.add_parser("synth", help="create a synthetic market")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--sessions", type=int, default=3000)
    p.add_argument("--instruments", type=int, default=150)
    p.add_argument("--signal", type=float, default=0.0)
    p.set_defaults(func=cmd_synth)

    data = groups.add_parser("data").add_subparsers(required=True)
    p = data.add_parser("ingest", help="build a snapshot from Sharadar CSV files")
    p.add_argument("--source", type=Path, required=True, help="folder with the three CSV files")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--last-date", type=int, required=True, help="yyyymmdd; later rows are not read")
    p.add_argument("--top", type=int, default=1000, help="universe size by dollar volume")
    p.add_argument("--min-price", type=float, default=3.0)
    p.add_argument("--failure-haircut", type=float, default=0.5)
    p.set_defaults(func=cmd_ingest)

    p = data.add_parser("add-fundamentals", help="add company signals to a price snapshot")
    p.add_argument("--source", type=Path, required=True, help="Sharadar's fundamentals.csv")
    p.add_argument("--base", type=Path, required=True, help="snapshot made by ingest")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_fundamentals)

    experiment = groups.add_parser("experiment").add_subparsers(required=True)
    p = experiment.add_parser("init")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--seed", type=int)
    p.set_defaults(func=cmd_init)
    for name in ("run", "resume"):
        p = experiment.add_parser(name)
        p.add_argument("id")
        p.add_argument("--workers", type=int, default=6)
        p.set_defaults(func=cmd_run)
    p = experiment.add_parser("pause", help="stop after the current generation")
    p.add_argument("id")
    p.set_defaults(func=cmd_pause)
    p = experiment.add_parser("compare")
    p.add_argument("ids", nargs="*")
    p.set_defaults(func=cmd_compare)

    genome = groups.add_parser("genome").add_subparsers(required=True)
    p = genome.add_parser("inspect")
    p.add_argument("id")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_inspect)

    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, LookupError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    main()
