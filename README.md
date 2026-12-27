# Breeder

Evolves stock-trading strategies and tests them on simulated accounts. Research only: there is no
broker code here. Design: `docs/evolutionary-trading-platform-TDD.md`. Plan and status:
`docs/implementation-plan.md`.

A high score during evolution is not evidence of a real edge. On a synthetic market with nothing
to find, the winners still look excellent until they trade unseen data.

## Use

```sh
uv sync
uv run evo market synth --out data/synthetic-signal --signal 0.5
uv run evo experiment init --config configs/research.example.toml   # prints a run id
uv run evo experiment run <id>          # Ctrl-C stops cleanly; `resume` continues
uv run evo experiment compare
uv run evo genome inspect <genome id>
```

Real data, from a folder holding Sharadar's `stocks.csv`, `actions.csv` and `tickers.csv`:

```sh
uv run evo data ingest --source <folder> --out data/dev-2023 --last-date 20231231
uv run evo experiment init --config configs/us-stocks.toml
```

Strategies are bred on 1998-2023. 2024-2026 is the unseen test, so never import past 2023 for
breeding.

## Checks

```sh
uv run pytest -q && uv run ruff check . && uv run mypy
uv run python scripts/bench.py             # speed
uv run python scripts/validate_search.py   # does the search find a planted pattern?
```
