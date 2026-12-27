# Technical Design Document: Evolutionary Trading Platform

**Status:** Proposed / implementation specification  
**Revision:** 1.0 — 2026-12-27  
**Owner:** Brian Doyle  
**Audience:** Software engineers and coding agents implementing, testing and operating the platform  
**Scope:** Evolutionary research, historical replay, broker paper trading and explicitly authorized, gated live trading of an owner's own account.

> This document is a software engineering plan, not a claim that genetic programming produces excess returns or a recommendation to trade any particular security. A working system, a profitable historical simulation and a safe live trading system are three different milestones. The owner may stop indefinitely at paper trading. No real-money trading is authorized by this document.

## 1. Executive summary

Build a local-first platform that breeds executable trading policies, each managing its own virtual portfolio. A genome determines how to identify opportunities, enter and exit positions, allocate cash and respond to market conditions. The environment provides historical market observations and execution constraints. A separate, non-evolvable risk layer limits every policy.

The primary genetic algorithm is the owner's previously successful method:

- Select four high-performing, distinct parents from approximately 20 candidates.
- Generate a fifth, entirely random viable genome from the current grammar.
- Cross every unordered pair, producing two children per pair.
- Keep the four elite parents and the random immigrant as candidates in the next generation.
- Evaluate all candidates subject to identical costs, initial capital, dates and accounting rules.

This yields 25 candidates per island, including 20 new children. Repeat on multiple isolated islands with infrequent migration. Maintain an immutable lineage archive and diversity metrics; compare alternative search methods under equal evaluation budgets rather than assuming one is best.

The system has two simulation tiers: a fast, deterministic multi-asset evaluator for evolution, and an independent, higher-fidelity evaluator for finalists. A locked research protocol limits data leakage and repeated holdout testing. Approved genome artifacts can be run unchanged against live market observations, first in shadow and paper modes, then in a tightly bounded owner-authorized live pilot.

### 1.1 Key decisions and assumptions

| Decision | Default | Rationale |
|---|---|---|
| Market | US-listed liquid equities; USD | Broad historical universe; explicit corporate actions; straightforward initial scope |
| Frequency | Daily bars; end-of-session decisions, next-session execution | Avoid pretending retail infrastructure can compete at HFT speeds; keep simulation inexpensive |
| Instruments | Long-only cash equities; no options, leverage, margin borrowing, shorting or crypto in v1 | Reduce execution/accounting complexity; risk controls remain external to genomes |
| Initial history | Target 2000 onward, subject to verified point-in-time coverage | Multiple market regimes; not satisfied by downloading today's ticker list |
| Population | Four islands, 25 genomes each | Preserve the owner's approach with independent lineages |
| Strategy language | Typed, bounded, serializable expression trees and structured policy parameters | Safe crossover, inspection, reproducibility; no arbitrary generated Python |
| Starting deployment | Dedicated Apple Silicon Mac or other local machine | Local research and easy overnight runs; live runner separated from compute |
| Market data and broker | Pluggable provider interfaces; provision and verify one paper/live broker before promotion | No assumption of subscriptions, credentials or broker eligibility |
| Funding | Research and paper first; live capital, risk limits and approval supplied by owner later | The TDD does not authorize use of existing holdings or specific funding amounts |

The above defaults are proposed design choices, not optimized trading parameters. The system should support configurable instruments and frequencies later, without changing the v1 test contract. A coding agent must not fetch brokerage credentials, open accounts, place orders or change live configurations as part of implementing this specification.

## 2. Goals, non-goals and acceptance criteria

### Goals

1. Discover portfolios of candidate strategies through genuine genetic programming, not just threshold optimization.
2. Evaluate enough candidates to make evolution practical on commodity hardware.
3. Eliminate look-ahead, survivorship, hindsight universe selection and unintended cash-sharing from the evaluator.
4. Preserve and explore independently evolving lineages, including new random genetic material each generation.
5. Reproduce every meaningful result from data, code, configuration and random seed identifiers.
6. Assess performance across time, regimes, costs, baselines and hidden future observations.
7. Provide transparent lineage, risk metrics, trades and reproducible diagnostics.
8. Deploy a frozen policy in production using the same decision semantics as in research.
9. Fail closed if state, data, authorization or broker status is uncertain.

### Non-goals for v1

- Guaranteed profitability; minute-to-minute market making; FPGA or colocated exchange execution.
- Selling advice, accepting someone else's capital, or running an investment fund.
- LLM-generated executable strategies or autonomous agents with unrestricted system or brokerage access.
- Evolving risk limits, security settings, portfolio capital, commission assumptions or evaluation rules.
- Live self-modification, automatically deploying a newly evolved candidate, or unconstrained scaling.
- Supporting every data vendor, broker, asset class or order type.

### Definition of done

The owner can start a seeded evolutionary experiment using a verified data snapshot, stop and resume it, inspect each genome and its parents, reproduce all reported results, compare search variants, produce a validation dossier and export a signed frozen policy. A clean separate runner executes that artifact in paper mode, demonstrates restart recovery and account reconciliation, and remains incapable of live order submission until the owner explicitly enables and authorizes a separately configured deployment. Any failure of a required gate blocks promotion.

## 3. System architecture

```text
 Licensed historical feeds                     Live market feed
          |                                          |
    Raw immutable lake                          Feed adapter
          |                                          |
    PIT universe + QC                               |
          |                                          |
    Versioned feature store ---------> Common point-in-time observation
          |                                          |
   Evolution controller                            |
      /   |   |   \                                  |
   Island A B   C   D                                 |
      |                                             |
   Fast portfolio evaluator <-- Genome interpreter --> Frozen policy runtime
      |                                             |
   Trial ledger / lineage archive                    v
      |                                      Target portfolio intents
   Candidate freeze                                  |
      |                                        External risk gate
   Independent event replay                          |
      |                                       Order planner / OMS
   Validation + sealed holdout                       |
      |                                     Shadow | Paper | Live
   Human approval                                    |
      +-- Signed artifact --> deployment registry -> Broker adapter
                                                     |
                                            Fills, positions, watchdog
```

Research workers have only read access to development-market data and write access to their trial artifacts. Holdout storage and access credentials belong to a separate validation service. The live runner cannot read the evolution queue and research processes cannot reach broker routes, brokerage secrets or live signing keys. The research server should continue running while the paper/live service uses independently provisioned resources.

### 3.1 Recommended stack

| Layer | Initial choice | Alternatives / tradeoffs |
|---|---|---|
| Language and tooling | Python 3.12 candidate, uv or equivalent lockfile, mypy/pyright, ruff, pytest | Select exact supported versions after Apple Silicon/Linux compatibility spike |
| Genome representation | Pydantic or dataclasses + canonical JSON; DEAP typed GP operators | DEAP is useful for typed GP, but implement custom 4+1 loop instead of its default algorithms |
| Fast evaluator | NumPy, Numba if supported, custom deterministic portfolio ledger | VectorBT useful for cross-checks/indicator research; its generic sizing and cash/order semantics must not silently redefine this spec |
| Parallel execution | Multiprocessing with spawn and read-only memmapped arrays | Ray only if local benchmark warrants distributed scheduling; avoid unnecessary complexity |
| Historical store | Immutable Parquet + DuckDB; Arrow/NumPy arrays for worker inputs | ArcticDB only after verifying license and a genuine storage/versioning bottleneck |
| Reference engine | Plain Python authoritative ledger for golden tests; evaluate NautilusTrader for independent event replay | QuantConnect LEAN or independently written event replay if suitable equity adapter/support is lacking |
| Broker | Paper/live adapter boundary; Alpaca or IBKR candidate | Verify supported instruments, account restrictions, location, feeds, API semantics and credentials with owner before integrating |
| Streaming | Simple adapters initially | Point72 CSP is useful for matching offline and online event processing, but not a substitute for the order manager or pricing data |
| Experiment store | SQLite WAL (single writer) + content-addressed Parquet/JSON artifacts | MLflow may be added; PostgreSQL if multi-machine access requires it |
| Dashboard | FastAPI + lightweight local web UI, Plotly or Perspective optional | Keep research and live dashboards distinct; read-only by default |
| Ops | launchd for local research; dedicated Linux service/container or isolated machine for runner | Do not depend on a laptop remaining awake for a live account |
| Profiling | cProfile, py-spy, Memray on supported host; platform tools otherwise | Profile before optimizing; no need for Flint, TernFS or FPGA libraries for MVP |

Licenses and platform support must be reviewed against the actual pinned versions before adoption. Do not introduce Goldman client data dependencies or commercially restricted ArcticDB versions without explicitly approved access. GS Quant could supplement mathematical primitives later, but v1 daily equities does not require it. The architecture does not require any institutional trading firm's proprietary models.

### 3.2 Repository structure

```text
evo-trader/
  pyproject.toml                # lockfile committed; separate optional extras
  configs/
    research.example.yaml
    validation.example.yaml
    paper.example.yaml
    live.template.yaml          # disabled, intentionally missing approvals
  src/evotrader/
    domain/                     # timestamps, instruments, money, events, IDs
    data/                       # ingest, normalization, calendars, QC, manifests
    features/                   # causal feature definitions, registry, caching
    genome/                     # schema, grammar, validators, operators, interpreter
    evolution/                  # islands, selection, breeder, diversity, cache
    sim/                        # reference ledger, fast evaluator, costs, replay
    evaluation/                 # folds, metrics, baselines, stress tests
    validation/                 # frozen candidate registry, gate decisions
    execution/                  # intents, risk, OMS, adapters, reconciliation
    artifacts/                  # hashing, lineage, signing, persistence
    api/                        # read-only research and ops endpoints
    cli/                        # operator commands
  ui/                           # research views and separate operational status
  tests/
    unit/
    property/
    golden/
    integration/
    leakage/
    fault_injection/
    performance/
    e2e/
  fixtures/                     # synthetic deterministic data; no proprietary data
  docs/
    runbook.md
    data_contract.md
    release_checklist.md
    incident_response.md
  scripts/
  .github/workflows/
```

Research data, secrets, runtime DBs and regulated/licensed data are excluded from Git. Record dependencies, external adapters and supported host architectures in CI.

## 4. Historical market environment

### 4.1 Data contracts

A data manifest is immutable and content-addressed. Each artifact includes provider, license/entitlements, fetch date, source version, checksum, row count, schema version and coverage report. Store UTC timestamps with an exchange calendar and explicit event, session and availability semantics. Point-in-time (PIT) means an observation is not visible to a decision earlier than its actual availability; event time alone is insufficient for revised data.

| Dataset | Minimum fields |
|---|---|
| Security master | stable security_id, exchange, ticker history, listing status, effective_from/to, available_at |
| Daily bars | security_id, market_session, bar_start/end, available_at, open, high, low, close, volume, currency, source_revision |
| Corporate actions | security_id, action type, effective/ex date, payable date, split ratio or cash amount, announced/available_at, revision |
| Universe history | security_id, effective_from/to, available_at, eligibility reason |
| Benchmark/cash | timestamp, availability, total-return observations or equivalent dividends, optional known cash rates |
| Optional quotes/fills | bid/ask, size, timestamps, venue/feed, conditions, availability |

A stable ID must survive ticker changes. Include delisted names, corporate reorganizations and missing prices. Do not create an artificial 2000 universe of today's survivors. Provide audit reports for missing early years, bankruptcies, price anomalies, action coverage and vendor revisions. Begin with a synthetic fixture and a small verified slice; gate full research on a suitable licensed dataset. Evaluate historical equities providers (e.g. QuantConnect Data Library or specialist PIT data vendors) against a procurement checklist: 2000+ span, delisted securities, ticker mappings, dividends/splits/delistings, revision and availability semantics, permitted local storage, coverage, license and cost. A bar endpoint alone does not prove survivorship-free data.

Use raw executable prices for fills and portfolio accounting. Compute causal split-adjusted features when sufficient action history is known. Dividends are credited using entitlement and payment semantics; do not double count dividends by marking positions with a total-return series and separately crediting cash. Treat corporate-action delistings, mergers and unresolved cash settlements explicitly; never quietly drop a position or resurrect a security using future knowledge.

Missing/stale observation: mark unavailable; no new order for that instrument; preserve and report any existing exposure under a conservative mark policy. Suspend affected evaluations if required fields cannot be trusted. No forward fill may become a tradable observation. Reject crossed/inconsistent invalid quotes, negative volumes, impossible OHLC relationships and duplicate keys. Exchange holidays, half-days and daylight saving must be handled by the same calendar in every mode.

### 4.2 Universe and clock

Initial universe rule: historically listed eligible common shares on supported US markets, subject to lagged liquidity/price/availability filters. Exclude unsupported corporate actions/instrument types only via historically knowable rules. Define the exact filters and liquidity thresholds in the pre-registered experiment config; keep them outside the genome except for bounded, permitted further scoring/filtering. Avoid assuming today's index membership.

- At the end of session t, once completed bars and permitted actions are available, construct observations.
- Genome reads only data with available_at <= decision_time.
- Submit simulated target orders for the next eligible regular session. A next-open fill model is an assumption, not a promise that the broker obtains that price. Event replay uses available quotes/trades and executable order rules where available.
- Orders cannot use next-open prices to choose their quantity or ranking. Size using the decision snapshot and conservative cash reserves; execution clips/rejects orders that would violate limits at the actual fill price.
- No same-close execution using a signal derived from that close.
- Indicators requiring N observations return Missing until ready. Warmup context may precede fold start but is never included in scored returns; portfolios are reset at fold boundaries.
- Delayed or missing feed must produce the same eligibility decision in research and production.

### 4.3 Feature registry

Precompute causal features once per data snapshot / feature spec / fold and share read-only numeric arrays across trials. Use masked arrays or NaN plus explicit validity rules. Each feature has input units, availability rule, maximum lookback, warmup, version and output type. Candidate grammar: lagged returns, moving-average ratios, momentum, volatility, volume/liquidity, RSI or similar bounded oscillators, trailing drawdown and market regime features. Cross-sectional ranks use only the eligible contemporaneous instrument set. Include portfolio state (cash fraction, current weight, holding age, unrealized return) computed incrementally, not cached across genomes. No future realized returns, future index membership or full-period normalization as inputs.

New fundamental, news or alternative features require timestamp audit, revision tracking and leakage tests before enabling. Start with inexpensive daily-bar primitives. Avoid calculating all possible lookbacks independently; permit a small discrete, predeclared library. Changing the feature grammar invalidates incompatible cache keys.

## 5. Genome and safe policy runtime

### 5.1 Representation

A genome is an immutable, versioned JSON object encoding multiple typed trees and bounded parameters:

```json
{
  "schema_version": 1,
  "grammar_version": "daily-equity-v1",
  "entry": {"op":"gt","args":[{"feature":"momentum_20"},{"const":0.02}]},
  "exit": {"op":"lt","args":[{"feature":"momentum_20"},{"const":-0.01}]},
  "rank": {"op":"sub","args":[{"feature":"momentum_20"},{"feature":"volatility_20"}]},
  "allocation": {"op":"clip01","args":[{"const":0.05}]},
  "rebalance_period_sessions": 5,
  "max_holdings_gene": 10
}
```

This is a schematic test example, not a validated trading strategy. The interpreter receives a typed observation vector and immutable portfolio state; it returns desired targets, never broker commands. Entry/exit roots are Boolean; ranking and allocation roots are finite scalar types, with allocation interpreted as a desired total-equity fraction. All thresholds and expressions must be unit-compatible; use dimensionless features and explicit numeric types rather than mix dollars and ratios blindly. The risk gate clamps or rejects any targets exceeding external restrictions.

Policy decision semantics must be deterministic:

1. Evaluate exits for existing positions first; exit wins if entry and exit both true.
2. Build eligible candidates from entry predicates. Exclude missing features and stale data.
3. Rank by score descending with a stable security_id tie-breaker; choose up to the genome's bounded capacity and external cap.
4. On scheduled rebalances, determine target weights for selected securities, preserve eligible non-selected positions only if explicitly allowed by a fixed/versioned policy, otherwise target zero. On non-rebalance sessions process exits and mandatory risk changes only.
5. Interpret bounded allocation output as raw nonnegative weight per selected asset; cap each weight and scale downward when sum exceeds the external gross exposure/cash budget. Never scale upward solely to exhaust cash.
6. Return a canonical ordered list of target quantities/weights with reasons. External planner handles funding, pending orders, lot sizes, cash reserves and actual fills.

Resolve all underspecified behavior before coding: for v1, use exit-every-session, entries/re-ranks only on rebalance sessions, drop non-selected holdings at those rebalances; no pyramiding beyond desired targets; a position frozen by missing quotes is not treated as sold. Store the exact interpreter version and rules with each genome.

### 5.2 Grammar and mutation

| Type | Operators / terminals |
|---|---|
| Scalar | feature references; bounded constants; add, subtract, multiply, safe divide, min/max, abs, clipped transforms |
| Boolean | comparisons between compatible scalars; and/or/not; conditional selection with same typed outputs |
| Parameters | approved lookback enum, rebalance period, holdings count, bounded small integer/float parameters |
| Missing | explicitly propagated; comparisons fail closed; required missingness prevents new exposure |

Example hard bounds for research v1, subject to performance profiling: maximum 4 trees, 64 nodes per tree, depth 8, numeric constants within per-type limits, lookbacks <= 252 sessions. Safe divide has a defined epsilon and Missing on invalid denominator. All operators are pure, finite-checked, bounded in CPU/memory and explicitly allowlisted. Ban imports, reflection, eval, file/network access, loops, unrestricted recursion, dynamically loaded code and arbitrary broker instructions. Never deserialize untrusted pickle files. Canonical genome bytes (sorted fields, consistent number representations, normalized trees where semantics are provably unchanged) produce genome_id = SHA-256(schema + grammar + canonical bytes). Store parentage separately from content identity.

Genetic operators:

- Type-compatible subtree crossover within corresponding tree roles; reciprocal exchange yields two children.
- Whole-module crossover for entry/exit/rank/allocation genes and bounded policy parameters.
- Mutate subtree, replace operator/feature with compatible type, perturb bounded threshold, choose another lookback, simplify; always validate after mutation.
- Random immigrant sampled via a grammar with guaranteed terminal availability (variable depth and structure). Avoid generating only variants of a template; log rejection rate, and choose thresholds from predeclared domains.
- Repair structural errors via deterministic bounded repair (e.g. replace oversized subtree with valid terminal); if repair fails, retry with derived seed up to configured attempts. Then create a valid random child or mark failure according to predeclared fallback. Log fallback and reason; never silently clone or omit offspring.
- Disallow risk/security/cost/data configuration mutations.

DEAP provides typed tree primitives and operators; maintain the canonical platform representation rather than serializing executable DEAP/Python objects as deployment artifacts.

## 6. Evolution engine: 4+1 exhaustive breeding

### 6.1 Exact population schedule

The breeding unit is a single island. Generation 0 consists of 25 independently sampled valid genomes. After every evaluated generation, select four eligible distinct parents A, B, C, D and independently generate R. Form all ten unordered pairings.

| Pair class | Pairings | Children per pairing | Children |
|---|---|---:|---:|
| Elite × Elite | AB, AC, AD, BC, BD, CD | 2 | 12 |
| Elite × immigrant | AR, BR, CR, DR | 2 | 8 |
| Total | 10 | 2 | 20 |

Next population = 4 unchanged elites + 12 elite-cross offspring + 8 immigrant-cross offspring + 1 unchanged random immigrant = **25**. The 8 immigrant-cross offspring plus R are 36% of all candidates; 40% of children have a direct immigrant parent. This is parentage, not a guarantee of genetic distance: crossover may transmit little novel material. Track actual changes.

Each child gets a separately derived seed. A parent selected twice by different criteria may not occupy two slots. If fewer than four risk-eligible, distinct viable genomes exist, retain those that qualify and fill missing breeding slots with separately sampled random genomes, label them fallback parents (not elites), and log a degraded-generation warning. Do not lower feasibility requirements mid-experiment. If no valid genomes can be generated, stop and diagnose.

Re-evaluate unchanged survivors when evaluation windows, cost model, inputs or config change. Otherwise use exact-match content-addressed cached results. Never mutate parents in place.

### 6.2 Parent-selection modes

Preserve the owner's original algorithm verbatim as an experiment arm. Default launch research mode is **diversity-aware 4+1**, not a requirement to abandon pure top-four breeding.

- **Classic:** Top four distinct feasible genomes by predeclared scalar fitness; deterministic tie-breaks.
- **Diversity-aware:** A = best robust risk-adjusted score; B = best net absolute return; C = best downside/regime consistency; D = best feasible, behaviorally dissimilar opportunity whose quality exceeds a preset floor. Choose only unused candidates, compute diversity versus already selected parents and archive, tie-break by canonical hash. If candidates have indistinguishable behavior, use a predeclared fallback and record diversity collapse. These criteria rely exclusively on development folds.
- **Alternative:** DEAP NSGA-II / Pareto sorting across profit, risk, turnover and simplicity, or tournament selection, at matched evaluation budgets; compare separately.

Performance is important but not sufficient. The evaluator rejects infeasible portfolios first, then the selector uses quality from comparable windows. A weak genome may enter as the random immigrant, but it cannot waive hard portfolio limits.

### 6.3 Evolution pseudocode

```python
# Illustrative interfaces, not executable package code.
for gen in range(start_generation, config.generations):
    for island in islands:
        results = evaluate_cached(
            island.population, dev_fold_ids, snapshot_id, engine_id, cost_model
        )
        persist_trial_outcomes_and_metrics(results)
        parents = select_four_distinct(results, selection_mode, archive)
        immigrant = sample_genome(seed_for(run_id, island.id, gen, "immigrant"))
        while immigrant.id in {p.id for p in parents}:
            immigrant = bounded_resample_or_fail()
        slots = list(parents) + [immigrant]
        children = []
        for i, j in combinations(range(5), 2):
            child_a, child_b = crossover_pair(slots[i], slots[j], pair_seed(i, j))
            for k, child in enumerate((child_a, child_b)):
                child = mutate_validate(child, mutation_seed(i, j, k))
                children.append(record_lineage(child, slots[i], slots[j]))
        assert len(children) == 20
        island.next_population = slots + children
        assert len(island.next_population) == 25
        update_archive_from_evaluated_results(archive, results)
    if migration_due(gen):
        exchange_migrants_from_evaluated_archives(
            islands, replace_only_designated_offspring=True
        )
    checkpoint_atomic(gen, islands, archive, all_seed_states)
    stop_if_budget_exhausted_or_cancelled()
```

Checkpoint state defines the next unevaluated generation; ensure no skipped/incomplete trials when resuming. For a run of G evaluated generations, do not count any untested newly bred population as a result. Prefer no breeding after the final evaluated generation unless extending the run.

### 6.4 Anti-pigeonholing mechanisms

- **Independent islands:** four islands begin with distinct seeds and the same immutable development data. Avoid premature specialization by enforcing a separate population and RNG stream. Optional objective-specific islands are a separately pre-registered mode; fitness must remain comparable under common validation.
- **Migration:** default every 20 evaluated generations: deterministic ring A→B→C→D→A. Migrate one high-quality, behaviorally novel evaluated genome from the source's archive into a designated newly generated offspring slot of recipient's *next* population; never overwrite elite or R. Mark that migration generations keep 25 slots but include one fewer local child. Deduplicate; if migrant identical or incompatible skip rather than change population size. Keep separate baseline without migration.
- **Archive/Hall of Fame:** immutable genomes plus results, Merkle/content hashes, lineage and provenance. Admit only development results; maintain best by score, behavior cluster and regime. Optional historical-parent experiment substitutes archive member for D at scheduled intervals, never secretly borrows from holdout or deployment results.
- **Diversity:** normalized tree edit/feature-operator distance, unique genome ratio, effective founder ancestry, and behavioral distances on common development windows (positions, turnover, exposure and return correlation; undefined correlations handled explicitly for cash/constant portfolios). Behavioral distance must compare matching timestamps and include holdings overlap, so two strategies that both stay in cash are not counted as meaningfully diverse.
- **Mutation schedule:** proposed base per-child mutation probability 0.30; increase to 0.60 if no robust fitness improvement for 10 generations AND population novelty is below configured floor (e.g. median normalized pairwise behavioral distance < 0.15), return gradually after recovery. These thresholds are research parameters; lock and compare fixed-rate control arms.
- **Duplicate handling:** track scheduled slots, unique hash evaluations and phenotypic duplicates separately. Duplicate children can be regenerated up to fixed cap, with all attempts logged. Identity caching may skip duplicate work; do not hide failed or repeated trials in statistical accounting.

Compare benefits with a random-search arm that samples the same number of candidates from the identical grammar, classic 4+1, diversity-aware 4+1 and optionally tournament/Pareto selection. Use multiple independently chosen seeds and matched total candidate evaluation budgets, plus report CPU-hours and unique evaluation counts. Never pick an algorithm using final holdout scores.

### 6.5 Experiment configuration example

```yaml
experiment:
  seed: 192751
  max_evaluated_generations: 200
  max_candidate_slots: 20000  # 4 * 25 * 200, including initial populations
  stop_on_error: true
  max_workers: 6              # benchmark before choosing host-specific number
  checkpoint_each_generation: true
evolution:
  islands: 4
  elites: 4
  random_parents: 1
  children_per_unordered_pair: 2
  preserve_elites: true
  preserve_immigrant: true
  selection: diversity_aware
  migration_every: 20
  migration_count: 1
  mutation_probability: 0.30
  max_attempts: 20
market:
  asset_class: us_equity
  frequency: 1d
  long_only: true
  allow_leverage: false
simulator:
  mode: fast
  initial_virtual_cash_usd: 100000
  cost_model_id: "cost-v1"
validation:
  protocol: "walk-forward-v1"
  holdout_access: denied
deployment:
  mode: research
  live_enabled: false
```

Virtual cash is a neutral comparison and simulation assumption, not a proposed real-money deposit. Experiments require a validated schema; reject inconsistent population/budget config or unexpected keys. Use a reproducible PRNG seeded by run identity, island, generation, pair and child index; worker completion order cannot affect selection.

## 7. Simulation and fitness

### 7.1 Independent virtual portfolios

Every genome starts each fold with equal virtual capital and no positions, unless a separately pre-registered carryover test is specified. All instruments within one genome compete for that genome's cash; genomes never borrow from, share cash with, or trade directly against other genomes. They are counterfactuals evaluated on the same historical tape, not agents collectively moving historical prices. Later ensemble replay must simulate the actual combined account rather than adding hypothetical returns or double-counting cash.

Ledger state includes available/settled cash (per chosen broker/account rules), reserved cash, pending orders, positions/lots, benchmark marks, accrued/received distributions, fees, realized/unrealized P&L, equity and exposure. Track unsettled proceeds and account restrictions where relevant. Validate account rules and settlement assumptions against the selected broker; do not assume all proceeds are immediately spendable. Never create equity through rounding or selling more shares than held.

Use fixed order sequencing (sells then permissible buys, stable IDs), conservative fractional/lot rounding, partial fills, no-fill conditions, liquidity capacity and cash checks based on prices known at decision or execution as appropriate. For v1, whole shares and one approved regular-session order workflow; execution reference details must match the chosen broker adapter. Pending orders expire or are explicitly canceled under the protocol. A risk reduction may be prevented by lack of executable liquidity; report this, not an imaginary fill.

### 7.2 Two evaluation tiers

**Tier 1: fast daily replay.** Cache static causal features; evaluate tree expression arrays where possible and update state-dependent decisions/ledger sequentially. Daily execution model should use next-session raw prices with explicit spread/slippage stress, fees, participation cap and no fill on invalid sessions. Avoid using full next-day volume to decide the quantity at its open; use lagged ADV for sizing and only time-appropriate execution observations for fills. Daily OHLC is insufficient to infer intraday order or queue priority; v1 avoids order types whose correctness requires intrabar paths. Simplicity is essential for throughput.

**Tier 2: independent event replay.** Independently implement accounting and fill semantics or integrate NautilusTrader following a compatibility spike. Consume timestamped market events, broker-style acknowledgments, partial fills, cancellations, rejections and corporate actions. Use licensed higher-resolution data for finalists where available. Same frozen interpreter, different execution model. Where both evaluators use identical fixture fills, ledger differences must be within documented tolerances; realistic fill differences are measured rather than forced equal. If data or adapter capabilities cannot support a credible second-tier replay, do not advance to paper/live promotion.

Cost model config version: fixed/variable commissions; applicable fees; bid-ask spread or estimated spread, adverse slippage, participation limits and market impact assumption; no double-counting. Develop and calibrate using only development observations and broker terms. Test base, doubled uncertain costs, adverse gaps, delayed decisions, missing quotes and reduced fill rates. Report gross and net results plus the sensitivity to costs and liquidity. Do not assume zero commission means zero execution cost.

### 7.3 Fitness and feasibility

Calculate daily portfolio equity returns net of transaction costs and cash flows per fold, annualized growth, annualized volatility, Sharpe versus a predeclared cash-rate convention, Sortino, maximum drawdown, turnover, net exposure, trade count, holding period, cash fraction, win rate, tail loss, benchmark-relative return, concentration and complexity. Publish formula definitions and annualization convention (e.g. 252 sessions where applicable; CAGR using elapsed time with well-defined start/end). Do not annualize extremely short samples as if robust. Drawdown = maximum decline from a prior equity peak; report positive loss magnitude. For zero volatility/undefined metrics, mark undefined and apply predeclared handling; a no-trade portfolio is not an infinite Sharpe winner.

Hard feasibility: invalid ledger or nonfinite values, unauthorized leverage/short positions, excessive simulated concentration/exposure, insufficient valid observations and unreliable data fail. Additional risk/trade-activity floors for breeding experiments must be fixed in config, not reverse-engineered from winners. Include cash benchmark as a legitimate null alternative; no-trade candidates can be archived but do not qualify as active strategy champions.

A proposed scalar classic score for development only:

```text
quality = median(fold_sharpe)
          - λ1 * max(fold_drawdown)
          - λ2 * median(annualized_turnover)
          - λ3 * (node_count / max_allowed_nodes)
          - λ4 * dispersion(fold_sharpe)
```

All terms use decimals with documented scale, and λ values are fixed before the run. Aggregate folds with equal weights by default; report per-fold results and weighted alternatives separately. For Pareto research, maximize net CAGR/robust Sharpe and minimize drawdown, turnover and complexity. Parent C prioritizes worst-fold net risk-adjusted or downside score. Use only observed data in declared windows for regime labels and compare ex-post market regimes only for reporting.

Baselines: cash under same accrual assumption; broad investable equity exposure with dividends and executable costs; simple predeclared diversified buy-and-hold and momentum/reversal rules; random policies and random genome search. Use same dates, feasible universe, initial capital and comparable constraints. A benchmark may have different risk; report beta, volatility and drawdowns instead of comparing raw returns alone. Performance metrics influence selection solely on development data.

### 7.4 Accounting test example

Begin with $1,000 virtual cash. Buy 10 shares at $10, pay $1 fee: cash $899, shares 10, equity $999 immediately at the identical fill/mark. A 2-for-1 split changes quantity to 20 and price basis to $5; if the mark is $5, equity is unchanged. A cash distribution of $0.10 per entitled share, when paid, increases cash by $2; at unchanged mark, equity increases $2. Sell 20 at $5.50 with $1 fee: cash/equity $1,010. End with zero holdings, cumulative net gain $10. Include fixture-specific ex-date price changes separately when applicable; this arithmetic fixture validates the ledger, not a realistic price path.

## 8. Scientific validation and promotion protocol

Running millions of adaptive trials makes extreme historical scores expected even in uninformative data. Diversity and mutation improve search, not statistical credibility. Treat the entire process (all seeds, feature grammars, algorithms and parameter changes) as a multiple-testing family, not just the winners.

### 8.1 Partition and seal datasets

Proposed timeline if full reliable history exists:

| Partition | Example dates | Access |
|---|---|---|
| Development | 2000–2018 | Evolution and rolling internal walk-forward folds; reuse expected |
| External validation | 2019–2022 | One frozen shortlist per pre-registered search campaign; may become development if iterated upon |
| Locked final historical holdout | 2023–2026 available complete sessions | Independent validator only; one preauthorized batch with frozen candidate(s), fixed metrics and pass/fail rules |
| Genuine forward data | After artifact freeze | Shadow/paper; not used to continue tuning the frozen policy |

These dates are illustrative, not inherently untouched: any period whose outcomes have guided the owner or agent is contaminated. If prior experimentation has used 2023–2026, do not present that period as pristine evidence. Use forward data collected only after freezing a policy. Record which data and aggregate results have been seen by whom. Never choose splits after examining strategy performance. If external validation is queried and used for changes, relabel it development and require fresh validation. If the final holdout is consumed, even by pass/fail feedback, do not rerun new candidates against it and call them independent. Holdout data must not be accessible through caching, UI, workers, logs or metrics APIs.

Before a campaign, lock a manifest: dataset/folds, candidate grammar, evaluation and cost model version, total candidate budget, seeds, fitness weights, risk envelope, baselines, shortlist rule, statistical methods, stress scenarios, promotion thresholds and allowed number of holdout submissions. Specify forward test duration and minimum observations/trades before start. Hash, timestamp and retain every revision.

### 8.2 Internal walk-forward and robustness

Create contiguous chronological folds inside development, including distinct bull/bear/rate/volatility periods without future inputs. For learned transforms or calibration, fit only the preceding training segment and apply to the following scoring segment; causal nonlearned feature state may use historical warmup. Apply purging/embargo where target labels, overlapping performance periods or positions could leak future events across training/evaluation boundaries; explicitly reset positions at fold starts and retain warmup. Do not use shuffled k-fold time series. Aggregate after net costs; report economic results across all folds, not just the best.

Tests for shortlisted policies:

- Different market regimes and historical periods; return concentration by instrument/day/month and top trades.
- Increased execution costs, delayed fills, reduced liquidity/fill rates, random market-data outages and gap stress.
- Sensitivity to small parameter perturbations (a small grammar change should not be treated as a new unregistered live strategy).
- Performance versus baselines with paired, time-aware uncertainty intervals, drawdown/extreme loss analysis.
- Block/bootstrap methods appropriate for serial dependence; use multiple-testing adjustment and Deflated Sharpe Ratio where assumptions and sufficient trial data permit. For highly dependent evolutionary trials, report trial count, effective trial estimate sensitivity and limitations rather than claim independent p-values. Evaluate PBO or comparable selection-bias diagnostics as supporting evidence; none is a proof of edge.
- Simulations on a predeclared null/synthetic market (e.g. known no-signal paths) should not yield apparent validated edge at rates that undermine the test protocol. Calibrate false discovery behavior across repeated seeds and test how many winners disappear out of sample.

Maintain an append-only trial ledger including attempted, cached, rejected, invalid and failed trials; seed, date, parameters and results. Capture not just successful campaigns. Use development to select a bounded number of finalists. Freeze hash, engine, cost model, universe and all code/config before external/final holdout. A separate validator generates signed result reports and blocks unregistered submissions. Acceptance metrics for promotion must be set before seeing finalist results, including both a risk envelope and an economic hurdle versus predeclared baselines. No post-hoc waiver.

### 8.3 Promotion state machine

```text
RESEARCH -> CANDIDATE_FROZEN -> INDEPENDENT_REPLAY_PASSED
  -> EXTERNAL_VALIDATION_PASSED -> FINAL_HOLDOUT_PASSED
  -> SHADOW -> PAPER -> LIVE_PILOT_APPROVED -> LIVE_PILOT
  -> LIVE_REVIEW

Any stage may -> REJECTED / HALTED / RETIRED.
Failed evidence may -> new research campaign, with contaminated sets relabeled.
No automatic path from RESEARCH, PAPER or LIVE_REVIEW to real orders.
```

| Gate | Required evidence |
|---|---|
| Research readiness | Data QA complete; leakage tests and accounting tests pass; reproducible experiment manifest |
| Freeze | Bounded shortlist; complete lineage and trial ledger; artifact hash + locked protocol |
| Replay | Independent ledger parity on fixtures; execution difference documented; meets cost/stress thresholds |
| External validation | Meets preregistered net performance, risk, stability and benchmark requirements |
| Final holdout | One approved evaluation batch; thresholds pass; uncertainty and trial-selection bias documented; no leakage |
| Shadow | Real-time observations and intended orders logged without broker submission; timestamps, entitlement and decision parity reviewed |
| Paper | Broker protocol integration, rejects, fills, order/position reconciliation and restarts tested; required forward window and observation count completed; economics and slippage conservatively re-assessed |
| Live pilot authorization | Owner reviews evidence and chooses funded account, maximum capital and independent limits; verified broker rules, data rights, permissions, market calendar and security; rehearsed stop/recovery; signed explicit approval |
| Live continuation/expansion | Separate owner review of realized execution costs, positions, drawdown, incidents, operational uptime; no automatic increase |

Pass/fail thresholds such as minimum out-of-sample economic hurdle, uncertainty standard, max drawdown, minimum trades, maximum turnover, permitted cost divergence and minimum paper duration must be chosen with the owner before submitting to validation. Start planning with an indicative paper observation window of at least 90 calendar days, extending for low trade counts, outages or atypical markets; duration alone never passes a gate. No numeric live risk budget is set in this TDD. If no candidate meets the gates, ship the research system and remain in paper/shadow, rather than lower the bar. An owner may stop at any stage.

## 9. Paper and live execution architecture

### 9.1 Unified strategy path

The frozen strategy package contains canonical genome JSON, manifest hash, interpreter/grammar version, feature definitions, required data entitlements, instrument universe rule, initial execution assumptions, validation dossier hashes and software build identifier. Deploy the same interpreter in all modes; no retraining, editing or swapping genomes on the runner. Use signed content hashes with a public verification key present on the runner. Unknown grammar, unapproved signer, mismatched build or validation evidence is a fatal startup error.

Observation state, target weights and risk decisions form immutable audit events. An `ExecutionAdapter` interface exposes account snapshot, positions, open orders, submit, cancel, query, event stream and connection health. Research adapters are local; shadow must never hit an order submission endpoint. Paper adapters require paper credentials. Live adapters ship disabled and must require a separate account allowlist, real-mode build/config and time-bounded approval. Verify selected broker endpoint/account identity before any submit. Credentials are never provided to strategy code or research workers.

```python
class Policy:
    def targets(self, observation, portfolio_state) -> list[TargetIntent]: ...

class ExternalRisk:
    def check(self, intents, market, account, limits) -> RiskDecision: ...

class BrokerAdapter:
    def get_account(self) -> AccountSnapshot: ...
    def get_positions(self) -> list[Position]: ...
    def get_open_orders(self) -> list[Order]: ...
    def submit(self, order, idempotency_key) -> OrderAck: ...
    def cancel(self, broker_order_id) -> CancelAck: ...
    def reconcile(self, since) -> ReconciliationReport: ...
```

The concrete adapter must reflect actual broker support. If it lacks native idempotency, persist client correlation IDs and reconcile before retry; do not invent guaranteed exactly-once network delivery. Read-only broker credentials, if available, may be used separately for reconciliation. An owner-provisioned paper account is needed to exercise end-to-end broker integration; do not assume it already exists.

### 9.2 Order lifecycle and risk checks

Target orders -> deterministic deltas accounting for existing holdings and pending quantities -> independent pre-trade risk check -> durable outbox -> broker adapter -> acknowledgement/fill/cancel/rejection -> append-only journal -> portfolio reconciliation. Use unique deterministic intent IDs (strategy artifact, account, session, instrument, decision sequence) plus order IDs for amendments. A single designated writer / execution leader per account prevents split brain. Broker is the source of truth for actual executed orders, fills, positions and account balances; local ledger must converge or halt.

Risk policy MUST be immutable from genome's perspective and include owner-supplied maximum dedicated account capital, per-order and per-symbol notional, position count/concentration, gross exposure, cash reserve, unsettled funds rules, acceptable relative price/spread, daily loss, peak-to-trough loss, turnover/order rate, allowed session, instrument allowlist/eligibility, market-data freshness, participation/size limit and order expiry. Apply risk checks at both plan generation and submission/modify time, include pending reservations and current broker state. Use separate reduce-only behavior under a halt; cancellation/reduction cannot evade broker restrictions. No account use outside an explicit allowlist. Avoid cross-account or opposite-strategy orders; comply with broker terms and applicable rules. Before live approval, the owner should obtain appropriate advice about account restrictions, market-data licensing, tax/reporting and any applicable regulatory obligations. This spec does not determine what restrictions apply to a particular account.

Paper and live might have different data feeds and fill quality. Ensure data feed entitlement parity or explicitly record differences. Broker simulators can omit live market impact, queue position, latency slippage and some costs/actions; paper readiness primarily proves system behavior, not real fill profitability.

### 9.3 Fail-closed controls, incident response and recovery

Block new exposure on stale or missing data, configuration/signer mismatch, clock skew, broker disconnect, insufficient buying power, loss-limit breach, daily schedule mismatch, repeated rejects, pending state ambiguity, failed reconciliation, duplicate leader detection, disk/journal failure or loss of watchdog heartbeat. No credential or account balance from AI messages may override checks.

Halt sequence: persist reason and mode -> disable new exposure -> request cancellation of open orders when connected -> reconcile acknowledgements/fills -> notify owner -> retain logs -> require explicit rearm after incident review. Cancellation is not proof orders are gone. Emergency reduction/flatten is a distinct owner-approved policy and may not execute during halt/illiquidity; never blindly liquidate based on stale state. Owner must know how to stop the system and manage open orders/positions directly through the broker independently of the platform.

On startup: load signed artifact and config; assert mode/account identity, durable state and time sync; acquire exclusive lease; recover unprocessed outbox and client-order IDs; query broker orders/fills/account; resolve discrepancies; resume only after fresh market snapshot and verified reconciliation. On ambiguous timeout, query by known identifiers and reconcile before any possible resubmission. Unknown manual account activity triggers blocked state until owner reconciles it. Never replay a past intent after its valid session/expiry.

Mode changes require explicit operator action and a fresh approval bound to artifact, software build, account ID, risk config hash, expiry, permitted capital and instrument set. The live configuration has no implicit defaults for funding or risk limits; missing values reject promotion. No UI "one-click go live" from research dashboard. Owner reauthorizes any capital increase, new strategy, updated model or account. Pilot exposure cannot grow automatically merely because the strategy performs well.

## 10. Persistence and reproducibility

| Entity | Required persistence |
|---|---|
| experiment | run_id, manifest hash, git commit/build, grammar/features/engine versions, environment, seed, budgets, timestamps, status |
| data_snapshot | provider/version, file hashes, schemas, licenses, coverage/QA report |
| genome | genome_id, canonical bytes, schema/grammar versions, complexity, creation metadata |
| lineage_event | run/island/generation/slot, parent IDs, operation, random seed, mutation/repair, migrated flag |
| evaluation | genome_id, run_id, dataset/fold/engine/cost/portfolio config hashes, trial_type, status, result/metrics/report hashes, time, failure |
| generation | parent selections and reasons, population slots, archive updates, mutation stats, diversity, checkpoint reference |
| validation | protocol hash, frozen candidate ID, split IDs, authorized request count, metric thresholds/results, signature, decision |
| deployment | artifact ID, account alias, mode, signed approval identifier, limits hash, build, expiry, deployment status |
| execution_event | unique event_id, intent/order IDs, observed timestamp, broker timestamp, state, risk reason, idempotency/reconciliation metadata |

Use a content-addressed artifact store for compact JSON and Parquet; SQLite coordination with one durable writer. Do not store every dense portfolio trace indefinitely; retain trade/equity series for all candidate scores necessary for statistics and reproduce from manifests, keep sampled diagnostics for losers and complete traces for finalists. Retention decisions must not erase failed-trial counts or evidence. Journal financial events durably and protect backups. A cache key includes genome hash, snapshot/fold/feature hash, simulator and execution/cost config, initial cash, external constraints, software revision and RNG policy. Invalidate on any semantic change.

Checkpoints are atomic (write temporary, checksum, commit DB pointer, rename/transaction with documented recovery); record RNG derivation, all trial slots, next generation and archive. Restore across machine restarts. Cache and checkpoint cannot grant access to sealed data. Generate reports with clear units, date ranges, net/gross labeling and reproducibility IDs. An experiment dashboard must not imply historical winners are validated or live.

## 11. User interfaces and CLI

Build CLI-first, then a local dashboard.

```text
evo data ingest --config research.yaml
evo data audit --snapshot <id>
evo experiment init --config research.yaml
evo experiment run --id <run_id>
evo experiment pause --id <run_id>
evo experiment resume --id <run_id>
evo experiment compare --runs <ids>
evo genome inspect --id <genome_id>
evo replay --genome <genome_id> --protocol <id>
evo candidate freeze --run <run_id> --protocol <id>
evo validate --candidate <id> --authorized-job <id>
evo report --candidate <id>
evo deploy shadow --artifact <id> --config shadow.yaml
evo deploy paper --artifact <id> --config paper.yaml
evo ops status --deployment <id>
evo ops halt --deployment <id>
```

Commands are proposed interfaces, not existing executables. The live deployment interface is restricted to authenticated owner/operator workflow with separately signed approval and explicit account and limits. CLI cannot convert a paper deployment to live by changing a flag alone. Operations dashboard must show current mode prominently, account alias, artifact/version, approval expiry, latest valid observation, position/balance reconciliation, risk status, pending orders, fills, realized vs expected costs, heartbeat and incident history. Research views: island fitness distributions, not only champion, validation status, generation/lineage tree, behavioral novelty, genetic duplicates, operator outcomes, benchmark/equity/drawdowns for equal windows, trial counts, CPU usage, failures and cache hit rate. Keep holdout/validation access read-only and appropriately permissioned. Show actual scores only when available.

## 12. Testing plan

Tests are a release requirement; passing a profitable scenario does not demonstrate correctness. CI uses synthetic fixtures, no live endpoints and no real credentials.

| Test area | Required cases and acceptance |
|---|---|
| Genome grammar | 10,000 seeded random/crossover/mutation operations: every accepted genome type-valid, finite/explicit Missing, structurally bounded, round-trip stable; no arbitrary code |
| Breeding | Exactly 10 unordered parent pairs and 20 child slots; reciprocal pair children; 4 elites and R unchanged; each elite mates with R; no parent reused across slots; fallback, duplicate, migration and no-feasible cases logged |
| Lineage/RNG | Match event records for seed/re-run; identical hashes/parent choices regardless of worker scheduling; archive immutable; migration replaces one offspring only |
| Data integrity | Duplicate/corrupt bars, timezone/holiday/half-day, IPO/delist/ticker rename, split/dividend, late revisions, missing/stale data; PIT assertions and no invalid trade |
| Look-ahead | Inject future rows/modified future prices and verify earlier outputs bitwise identical (or declared numeric tolerance); future universe membership unavailable; feature warmup and as-of joins correct |
| Ledger | Golden cash/share tests incl. fees, partial fill, unfilled order, pending cash reservation, failed sell, insufficient cash, order sequencing, corporate action, settlements, rounding; no negative positions/cash beyond defined model; equity reconciles |
| Independent replay | Golden fixtures agree on all positions/fees/fills and event ordering under same fill assumptions; candidate outputs match between research and runner for identical observation/account state |
| Baseline/metrics | Manually computed returns, drawdown, volatility, turnover; constant/no-trade, zero variance, short samples and missing data handled as defined |
| Statistical protocol | Holdout denied to workers; one-time authorized batch; cannot tune against paper/holdout; failed trials logged; manually verify fold boundaries and calibration chronology |
| Security | Malicious JSON op/tree size, unsafe serialization, unauthorized signer/version, missing/expired approval, wrong endpoint/account, secret omission, mode escalation attempts, research network isolation |
| Order manager | Duplicate event, partial fill, fill after cancel request, late/reordered events, reject/timeout, client ID reuse, reconnect/restart between every state transition; reconciliation required |
| Risk/kill switch | Each limit fails closed; order blocked on stale data, mismatched funds, expired approval or lost heartbeat; cancellation reported truthfully; rearm explicitly required |
| Chaos | Network disconnect/clock jump, DB/disk full, laptop sleep/restart, broker maintenance, worker crash, feed interruption; no unintended new live orders or lost journal |
| Performance | Measure cold/warm cache, eval/s, memory, feature prep, checkpoint/restart, 1/2/4/8-worker scaling; set budget after benchmark; no correctness drift |
| End-to-end | Synthetic run -> freeze -> mocked validation -> shadow -> broker-paper simulation -> restart/halt. Live adapter tests run only against mocks until separately authorized live pilot. Production runner rejects unapproved artifacts. |

Property tests must compare fast and reference ledgers under generated deterministic fills. Include a no-signal synthetic market and a known injected signal fixture; demonstrate an evolutionary test can recover obvious patterns without claiming the same real-world result. Add adversarial tests where leaked future return or execution-at-close produces deceptive gains and ensure the system detects or structurally prevents it. Run test suite on supported macOS ARM and target Linux runtime; record platform-dependent float differences. Reproducibility contract: identical content/lineage/decisions on supported deterministic fixtures; documented tight numerical tolerance for floating metrics; no unstable tie ordering. Critical accounting and risk use explicit precision rules rather than rely on approximate float comparisons.

## 13. Performance and deployment

Target a practical overnight experiment; do not set unmeasured throughput promises. 4 islands × 25 candidates × 200 evaluated generations = 20,000 scheduled candidate slots per run, fewer distinct evaluations due to unchanged elites and duplicates. Each evaluation covers a configured set of folds, not just one market day. With 6 effective workers and a measured 2-second average per candidate (including all folds), ideal compute is approximately 1.85 hours; at 30 seconds approximately 27.8 hours, before data loading, contention and I/O. Measure actual wall-clock times and unique evaluation counts.

For large daily universes, 6,500 sessions × 2,000 symbols × 32 float32 features is about 1.66 GB before masks, raw data, metadata, state, cache and process overhead. Use memory mapping, chunking, sparse valid universe masks, bounded worker queues, caching and vectorized feature computation. Do not replicate the feature tensor in every spawned macOS worker. Use benchmarking to choose memory and worker limits, and monitor thermal throttling. Avoid multithreaded BLAS oversubscription. Add remote workers/Ray only after local limits are measured; keep tasks deterministic and authenticate private worker network.

Deployment topology:
- Research machine (e.g. spare MacBook): scheduler, immutable data and experiment store; no live routes/credentials; local browser dashboard; backup to encrypted storage. Host may sleep/reboot safely; resume checkpoints.
- Validation process/container: isolated access to protected snapshots, restricted signed submissions and artifacts; no research API exposing holdout contents.
- Paper/live runner: independent service user, machine/runtime and datastore, authenticated private ops dashboard or read-only reporting, encrypted secrets, NTP/clock health, heartbeat and external alerting; live mode can remain entirely absent until approved.
- Broker credential rotation, TLS/network restrictions, package pinning, dependency vulnerability/license scan, signed artifact and reproducible build, log redaction. Least privilege. Never place keys in config examples, prompt messages, Git or research artifact files.
- Failure rehearsal: machine outage, broker outage and duplicate process. Owner can cancel at broker directly. Maintain a documented rollback of software/artifact while reconciling existing positions; rolling back must not replay intents or silently change an active position strategy.

## 14. Build sequence and milestones

Estimates below are rough engineering planning ranges for a solo experienced engineer with coding agents; data procurement, provider approvals and paper forward testing may dominate. No commitment to hitting any duration.

| Milestone | Implementation | Exit criterion |
|---|---|---|
| M0: architecture spike (3–5 working days) | Pin stack; synthetic data; prove typed grammar serialization/crossover; benchmark Numba/multiprocessing on Mac; evaluate reference engine and adapter fit; choose shortlist of historical providers | Small deterministic run builds on target host; documented ADRs, dependencies and data requirements |
| M1: data + ledger (1–3 weeks) | PIT adapters/contracts, audit, causal features, authoritative reference ledger, corporate actions, costs, calendar, baselines, fast evaluator | Golden/properties/leakage tests pass; verified snapshot with provenance; fast/reference fixture parity |
| M2: breeding engine (1–2 weeks) | 4+1 exhaustive scheme, islands, archive, deterministic RNG, checkpoint/cache, diversity metrics, CLI and trial ledger | 4-island synthetic run executes to configured budget; pause/resume identical; classic and diversity-aware control arms reproducible |
| M3: experiments and validation (1–3 weeks) | Dashboards/reports, walk-forward, independent replay, candidate freeze, locked partitions, stress/multiple-testing report | Owner approves protocol before sealed evaluation; candidates evaluated honestly against controls; failure is acceptable |
| M4: shadow and paper (1–3 weeks engineering + forward observation period) | Shared runtime, data feed, OMS, independently risk-limited paper adapter, reconciliation/alerts/fault tests | Verified observations, decisions, restart semantics, paper operational/economic criteria and minimum preregistered forward period; no live keys in research |
| M5: gated live readiness (1–2 weeks engineering, if justified) | Dedicated deployment, signed promotion permission, account/limit verification, owner runbook, incident rehearsal | Explicit owner authorization only if all gates pass; otherwise remain paper-only; no auto-promotion |
| M6: pilot review (duration determined before pilot) | Monitor actual fills, risk, operational incidents, drift; independent owner review | Continue bounded pilot, halt or retire; any larger capital or new artifact requires new approval |

Start with M0. Do not wait on expensive datasets or real brokerage setup to test breeding and accounting using fixtures. Data licensing/broker selection and owner risk choices are decision tickets before any external commitments. In parallel with engineering, investigate historical-data availability and cost; don't claim coverage until verified. Once M1 and M2 are stable, run multi-seed experiments comparing original 4+1 vs diversity variants at fixed budgets. Research can stop without a live-trading deployment.

### 14.1 Agent implementation instructions

1. Read this spec, generate ADRs for unresolved decisions, initialize repo/CI, and implement one vertical slice at a time. Do not write the entire system before testing ledger and timestamps.
2. Build fixtures and acceptance tests before each implementation. Use interfaces with strict schemas and dependency injection; never stub success gates or hide failures.
3. Commit small verifiable changes; record commands, test results, benchmark data and known limitations. Keep all defaults research-only and disable real endpoint access in CI.
4. Make library choices based on actual runtime compatibility and contract tests, not the popularity of a GitHub repo. Keep custom logic confined to grammar, breeding, simulator contracts, validation and deployment safeguards.
5. For each milestone produce runnable commands, configuration sample, automated tests, updated docs, and a short demo report. Raise blocker if historical data cannot establish PIT universe or broker cannot provide necessary semantics.
6. Do not request API keys in a chat transcript. Use secure owner provisioning after explicit decision. Do not use live endpoints during development. Do not alter validation thresholds after observing results.
7. Handoff deliverables: repository with lockfile and reproducible build, dataset manifests (not unlicensed data), tests, reports, signed-artifact format, security model, research usage and live incident runbook. Clearly state incomplete components.

### 14.2 Open decisions for owner review

- Confirm US equities/daily frequency/long-only scope, or change explicitly before building data and execution adapters.
- Approve data provider, data rights and budget (including delistings/corporate actions and higher-resolution replay feeds).
- Choose broker and account type after confirming supported features, costs, restrictions and paper/data entitlements.
- Approve experimental economic/risk objectives, predeclared selection arms, number of seeds, cost stress, and validation/paper criteria.
- Decide whether to use only classic top-four parent selection initially or compare classic and diversity-aware immediately; recommendation: compare both, preserve classic as a control.
- Select live deployment host, monitoring/alert mechanism and owner-approved emergency cancel/reduction procedure.
- Set a dedicated maximum live capital and independent risk envelope only if a validated strategy earns live consideration. Existing investment holdings and liquidity are deliberately not assumed or committed.

## 15. References and implementation verification

Primary documentation reviewed for this design (December 2026); pin versions and recheck before implementation because APIs, entitlements and licenses may change.

1. DEAP, genetic programming / typed grammar: https://deap.readthedocs.io/en/master/tutorials/advanced/gp.html and https://github.com/DEAP/deap
2. Point72 CSP, event processing in simulation and realtime: https://github.com/Point72/csp
3. NautilusTrader, architecture and replay/live capabilities: https://nautilustrader.io/docs/ (use docs matching installed release; verify equity integrations)
4. VectorBT, portfolio simulation and execution assumptions: https://vectorbt.dev/getting-started/features/
5. DuckDB Parquet reader/writer: https://duckdb.org/docs/data/parquet/overview
6. Ray, distributed primitives and serialization: https://docs.ray.io/en/latest/core/index.html and https://docs.ray.io/en/latest/ray-core/objects/serialization.html
7. Alpaca historical equity bars: https://docs.alpaca.markets/us/reference/stockbars ; paper trading differences and feed entitlements: https://docs.alpaca.markets/us/docs/paper-trading
8. Interactive Brokers, paper differences: https://www.interactivebrokers.com/support/faq/content/limitations-paper-trading-account-35807733 ; API order limitations: https://www.interactivebrokers.com/docs/tws-api/order-types/limitations
9. QuantConnect, US equity data and corporate actions: https://www.quantconnect.com/docs/v2/writing-algorithms/securities/asset-classes/us-equity/data-preparation
10. Bailey and López de Prado, *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality*: https://ssrn.com/abstract=2460551

These links support technical decisions, not claims of profitability. No dataset, broker account, genetic engine, integration, license purchase or benchmark has been executed or provisioned as part of drafting this TDD. The illustrative strategy, dates, limits, population and performance examples are design parameters to test; the user-directed 4+1 breeding structure is the central requirement.
