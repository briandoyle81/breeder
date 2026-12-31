# Implementation Plan: Evolutionary Trading Platform

Companion to `evolutionary-trading-platform-TDD.md` (rev 1.0). Section numbers (§) refer to the TDD.
Status: D1-D4 and D8 decided by 2026-12-27; D5-D7 open. Where this plan and the TDD differ, this plan wins.

## 0. Status (2026-12-27)

| Phase | State |
|---|---|
| 0 Spike | Done. 0.04 s per candidate (12 two-year runs, 1,000 stocks); target was 1 s |
| 1 Ledger and evaluator | Done. Fast and reference simulators agree exactly |
| 2 Breeding engine | Done, with one open result below. Behavioral distance beyond exact clones is not built |
| 3 Real data | Importer built and tested on Sharadar's free Dow sample. Full import done 2026-12-27: 35 million rows, 1998-2023; only 1 return that disagrees with the vendor is in a stock that could be bought. Trial 1 failed on later years (`trial-1.md`); trial 2 failed in all four test periods (`trial-2.md`); trial 3, holding 50 or 100 stocks, also failed in all four (`trial-3.md`), so price and volume signals alone are judged not enough. Company fundamentals added 2026-12-28 (41 signals, `data/dev-2023-fundamentals`); trial 4 met its rule, beating the benchmark in three of four periods, but by a margin that could be luck and without taxes (`trial-4.md`). Trial 5, after taxes, failed with two of four periods (`trial-5.md`), so 2024-2026 stays sealed. Trial 6 holds back years from breeding and has stricter pass rules, to make winning by luck less likely (`trial-6.md`); it failed on the held-back years, so its test years were not opened and breeding is not adjusted again on this data. Code and scripts of trials 1-3: `runs/code-trials-1-to-3.tgz` |
| 4-6 | Not started |

**Search test** (8 synthetic markets each, 24 generations, yearly log growth above the market):

| Market | Arm | During evolution | Unseen data |
|---|---|---:|---:|
| Planted pattern | profit, with mutation | +0.50 | +0.33 ± 0.04 |
| | profit, no mutation | +0.50 | +0.28 ± 0.04 |
| | random search | +0.39 | +0.30 ± 0.04 |
| No pattern | profit, with mutation | +0.21 | -0.03 ± 0.03 |
| | random search | +0.12 | -0.04 ± 0.02 |

4+1 beats random search on the scores it optimizes (8 of 8 markets) but not measurably on unseen
data (4 of 8). So the phase 2 decision point is only half met. The next step is choosing the
champion more carefully, not searching harder: see phase 4.

Build decisions are in `adr/0001-phase-0-to-2-decisions.md`.

## 1. Evaluation

**Verdict: sound, and worth building in stages.** The parts that usually sink these projects (look-ahead, survivorship, multiple testing, research/live divergence, fail-closed execution) are handled well. The 4+1 arithmetic (10 pairs, 20 children, 25 slots), the ledger example and the throughput and memory figures all check out.

The issues below should be settled before the code that depends on them.

### Must resolve

**E1. The "original algorithm" is not actually preserved (§1, §6.2, §6.3).** The TDD promises a verbatim classic arm, but the pseudocode mutates every child with probability 0.30. *Resolved (D1):* the original had no mutation and the owner picked the top four by hand. The new default adds mutation and ranks automatically by profit (part 2.1). A no-mutation arm stays as a control, so mutation's effect can be measured.

**E2. Sells funding buys at the same open is not generally executable (§7.1).** The simulator runs sells, then buys, at one open. In reality both orders go to the same auction, and buys must pass the broker's buying-power check before sells fill. The backtest would assume cash the live account may not have. *Resolved (D3):* buys are funded only by cash on hand at decision time; sale proceeds become usable once settled, next session at the earliest.

**E3. The validation windows have little statistical power (§8.1, §8.3).** The standard error of an annualized Sharpe ratio is about 1/sqrt(years):

| Window | Standard error | True Sharpe needed for 80% power at one-sided 5% |
|---|---:|---:|
| 90-day paper | ~2.0 | ~5 (economically uninformative) |
| 4-year validation or holdout | ~0.50 | ~1.25 |
| Both, 8 years pooled | ~0.35 | ~0.9 |
| **Chosen split (D4a): one 3-year test, 2024-2026** | ~0.58 | ~1.45 |

This is before any multiple-testing correction. A real but modest edge will usually fail, and a pass is weaker evidence than it looks. *Plan:* the protocol must state its minimum detectable effect. 90 days of paper trading is an operational gate only; with a 3-year test that saw no long bear market, a longer paper period is the only way to add evidence.

**E4. The compute budget covers one run, not a campaign (§6.4, §13).** Comparing 3 arms over 10 seeds is 600,000 candidate slots. With 6 perfectly efficient workers that is about 56 hours at 2 s per candidate and about 35 days at 30 s. *Plan:* evaluator speed is an explicit target, at most 1 s per candidate over all folds (about 28 hours per campaign), measured in phase 0.

**E5. Missing-value logic can open positions by accident (§5.2).** If a comparison with missing data returns False, `not(...)` turns it into True. *Plan:* three-valued logic. Missing propagates through `not`, and through `and`/`or` unless the other operand decides the result. Only the tree root converts Missing: entry becomes no; exit becomes hold and flag.

**E6. Rebalance phase is undefined (§5.2, §7.1).** "Every 5 sessions" from when? Resetting at each fold start makes results depend on an arbitrary offset, and a paper deployment would have a different one. *Plan:* anchor to a fixed exchange-session index, identical in every mode, and score finalists across all phase offsets.

**E7. Holdout sealing is not enforceable as described on one machine (§3, §8.1).** The same owner, agent and Mac hold everything. In addition, 2024-2026 is not pristine: the owner and the coding model both already know market history from that period. *Plan:* the research snapshot physically excludes data after 2023. Later data is encrypted at ingest with a key only the owner holds. Reports call it "historical holdout" and only post-freeze data "out of sample".

### Should resolve

- **E8. Hash-distinct parents can be clones.** Trees with different dead code behave identically, so four "distinct" elites can be one strategy. Record a behavioral fingerprint (hash of the position history) in every arm. Profit ranking skips behavioral clones by default, so the top four are four different strategies; the clone count is reported.
- **E9. Delisting returns.** Vendors often lack a final value for delisted names. Fix a rule before evolving (for example a pre-registered haircut on the last price, plus a -100% stress), otherwise evolution will exploit the gap.
- **E10. Memory estimate assumes a stable 2,000 names.** Membership turns over across the full history, so a grid keyed by security ID will be several times wider. Use slot-based or sparse layout. This Mac has 16 GB of RAM, so this matters.
- **E11. Missing config values.** The novelty floor, activity floors and external caps are named but absent from §6.5. The strict schema must require them. The §7.3 λ-weighted score is replaced by profit ranking (part 2.1).
- **E12. Pseudocode details.** It breeds after the final generation, which the text says to avoid, and a naive `gen % 20` check would migrate at generation 0.
- **E13. Sequencing.** M1's exit needs a verified licensed snapshot, which would block M2 on procurement despite §14 saying not to wait. Split below.
- **E14. Scope.** Three accounting engines plus dashboards is a lot for one owner. Build the reference and fast engines first; defer the independent event replay until a candidate deserves it, and use CLI and static HTML reports instead of a dashboard until then. Neither removes a gate.

## 2. Decisions needed from the owner

| # | Decision | Recommended default | Blocks |
|---|---|---|---|
| D1 | Mutation and parent ranking | **Decided:** add mutation; rank the top four by profit across varied simulated runs on real data | - |
| D2 | Market scope | **Decided:** US stocks, daily bars, long-only for the first implementation | - |
| D3 | Buy funding (E2) | **Decided:** cash on hand only | - |
| D4a | History length | **Decided:** last 30 years (from about January 1997). **Split changed 2026-12-27, before any run on the full data:** develop on 1998-2023, test once on 2024-2026, then paper trade. This replaces the TDD §8.1 split (2000-2018, 2019-2022, 2023-2026), so there is one historical test instead of two. Reason: the market changed after 2018 and strategies should be bred on it | - |
| D4c | Weight of recent years | **Decided:** half of the runs fall in 2016-2023, half in the years before | - |
| D8 | Breeding process | **Decided 2026-12-27:** 20 random genomes; 10 random one-year runs, redrawn every generation and the same for every genome in it; the best 4 plus 1 new random make 20 children; the parents die; 1,000 generations; rank by profit only. Convergence of the top four is expected. **Changed 2026-12-29 for trial 6**, after the owner asked for less luck: 20 runs, 300 generations, every third year held back from breeding, and the best four of three searches used together (`trial-6.md`) | - |
| D4b | Data source and budget | **Done:** Sharadar Prices, full history. Upgrade to yearly ($299 less credit for unused time) if results hold up | - |
| D5 | Universe size | Top ~1,000 by lagged dollar volume to start | Phase 3 |
| D6 | Pass/fail thresholds and acceptable detectable effect (E3) | Set after a power analysis, before any finalist is seen | Phase 4 |
| D7 | Broker and account type | Defer | Phase 5 |

Phases 0-2 need none of the open decisions.

**Known exposure of the test years.** A 5-generation software check ran on Sharadar's free Dow sample (December 2021 to December 2026), which overlaps 2024-2026. Its strategies and scores are not to be used.

### 2.1 Fitness: profit across varied runs

The owner decided on profit and varied runs. The details below are proposed defaults.

- **How many stocks to hold is a gene, up to 1,000** (owner, 2026-12-28): 50, 75, 100, 150, 200, 300, 400, 500, 750 or 1,000. No stock is bought above 2% of the portfolio. Only whole shares are traded, so with $100,000 a 1,000-stock portfolio has about $100 per stock and cannot buy dearer ones; that costs about 0.014 a year compared with starting from $1,000,000.
- **Fundamentals and technicals are weighed by genes** (owner, 2026-12-28): ranking and sizing each blend a technical and a fundamental formula, from 0 to 100% fundamental. The owner will start with $10,000, so research assumes a broker with fractional shares.
- **Taxes are part of the profit being ranked** (owner, 2026-12-28): gains from stocks held up to a year at the short-term rate; longer gains, dividends and gains still open at the end of a run at the long-term rate; losses earn the same rate back. The benchmark pays the long-term rate on its whole profit. Rates are in `configs/us-stocks.toml` (taxable account, owner 2026-12-28): 32.7% short-term and 23.7% long-term, which is 24% or 15% federal plus 5.5% Maryland and 3.2% county (the most common rate; the owner's county is not known). The wash-sale rule is applied within a run: a loss moves into the cost of shares of the same stock bought within 30 days before or after. Commission is zero; the 0.10% price gap stays.
- **Options are available as genes** (owner, 2026-12-28): covered calls and cash-secured puts, see `options.md`. Off for trial 5, because prices come from a formula until real option quotes are bought.
- **Selling and buying are both decided daily** (owner, 2026-12-28): the sell rule runs every session, and empty places are filled every session. A full re-pick, which also sells what is no longer picked, stays a gene: every 1 to 63 sessions, or never. Before this, buying waited for the re-pick schedule, so runs could start with up to 63 sessions in cash.
- **Runs:** each candidate trades 10 one-year runs of real development data with random start dates. 5 lie in 2016-2023 and 5 end before 2016 (D4c); scored runs start in January 1999, because 1998 is warm-up for one-year features. The settings are in `configs/us-stocks.toml`. Each run starts with the same cash and no positions.
- **Same test for everyone:** every genome in a generation gets the same runs. New runs are drawn for each generation (D8), so a genome cannot profit from memorizing them. Scores from different generations are therefore not comparable.
- **Score:** profit after all costs, as annualized log growth averaged over the windows. This rewards compounding and heavily penalizes near-wipeouts, so one lucky window counts for less than with a plain average.
- **Eligibility before ranking:** valid ledger, minimum trading activity and a maximum drawdown cap. These are pass/fail and do not alter the profit score.
- **Selection:** the four highest-scoring eligible candidates that behave differently from one another (E8). If a converged group has fewer than four, the best clones fill the remaining places.
- **Reported, not ranked on:** Sharpe, drawdown, turnover, worst window, and profit relative to a broad market benchmark. The benchmark matters because long-only strategies can profit just from a rising market.

### 2.2 Mutation

Applied to children after crossover, never to the four best or the random newcomer. Operators follow §5.2: change a threshold, swap a feature or operator, change a lookback, replace a subtree. Starting rate 0.30 per child, fixed within a run. A rate carried in the genome and evolved is a possible later experiment, not part of the first version.

## 3. Phases

Every phase starts with its tests. Nothing before phase 5 contacts a broker.

### Phase 0: spike (TDD M0)

Build:
- Repo skeleton: uv, Python 3.12, ruff, strict type checking, pytest, CI.
- Genome schema, canonical JSON and hashing, typed random generator, crossover.
- Synthetic market generator: a no-signal market and one with a planted signal.
- Benchmark: tree evaluation plus ledger loop, NumPy vs Numba, 1 to 6 spawned workers on memory-mapped arrays.
- ADRs for E1-E14. Decide whether DEAP earns its place; the custom loop and canonical format may leave it little to do.

Exit: seeded run is byte-identical twice; 10,000 genetic operations all yield valid genomes; measured seconds per candidate against the E4 target.

### Phase 1: ledger and evaluator on synthetic data (M1a)

Build, in order:
1. Domain types: sessions, instruments, integer or decimal money.
2. Plain-Python reference ledger, with the §7.4 example as the first golden test.
3. Exchange calendar, costs, splits, dividends, delistings.
4. Causal feature registry.
5. Policy interpreter (E5, E6 rules), shared by every mode.
6. Fast evaluator, checked against the reference ledger by property tests.
7. Metrics and baselines.

Exit: fast and reference agree on generated scenarios; changing future data never changes past decisions; golden tests pass.

### Phase 2: breeding engine (M2)

Build:
- 4+1 breeding for one island, then four islands with migration.
- Arms: profit-ranked 4+1 with mutation (default), the same without mutation (control), and random search. Diversity-aware selection is an optional fourth arm.
- Window-panel fitness (part 2.1), exercised on synthetic data until phase 3.
- SQLite trial ledger, content-addressed cache, atomic checkpoints.
- Diversity metrics, including behavioral fingerprints.
- CLI: `experiment init | run | pause | resume | compare`, `genome inspect`.

Exit: exact slot accounting; a killed and resumed run equals an uninterrupted one; results do not depend on worker count; evolution recovers the planted signal; it finds no validated edge in the no-signal market beyond the expected false-positive rate.

**Decision point.** If 4+1 cannot beat random search on the planted signal at equal budget, fix the search before paying for data.

### Phase 3: real data (M1b)

Free data can be loaded as soon as phase 1 ends, to exercise the pipeline. Runs on it are labeled `survivorship-biased` and cannot be frozen as candidates. The exit needs D4b settled.
- Vendor adapter, immutable snapshot manifest, audit report.
- Point-in-time universe, ticker changes, delisting rule.
- Encrypted 2024-2026 partition (E7).

Exit: audit passes on known bankruptcies, splits, renames and mergers; leakage suite passes on real data; no row after 2023 is readable by research code.

### Phase 4: experiments and validation (M3)

- Power analysis, then the locked protocol manifest with D6 thresholds.
- Multi-seed campaign on real data over the three core arms and baselines. This is where strategies are first ranked on real profit.
- Stress tests, Deflated Sharpe, bootstrap intervals, rebalance-offset test.
- Candidate freeze and signing.
- Independent event replay, only if a shortlist survives development.
- One owner-run test of the frozen shortlist on 2024-2026 (D4a). No second attempt after changes.

Exit: an honest report. "No candidate qualifies" is a valid and fairly likely result.

### Phase 5: shadow and paper (M4)

Order manager with durable outbox, external risk gate, reconciliation, halt and rearm, paper adapter, fault-injection suite, alerts. Runs on an always-on host.

Exit: decision parity with research; clean restart from every order state; the pre-registered forward window completed (at least 90 days).

### Phase 6: live readiness (M5-M6)

Not planned in detail. Revisit only if phase 5 passes and the owner asks.

## 4. What drives the schedule

The waits, not the coding: data selection and licensing, campaign compute (E4), owner review of thresholds, and at least 90 calendar days of paper trading.

## 5. External dependencies: status

Checked by web search on 2026-12-27. Mostly third-party pages, so confirm with each vendor before buying.

| Item | Found | Still to verify |
|---|---|---|
| Sharadar prices | Checked on its own site: $39/month or $299/year, from December 1997, delisted stocks, raw prices and corporate actions included. After a paid year the downloaded data can be kept. Its free ticker list covers 99-100% of historical S&P 500 members | Accuracy of the early years, once bought |
| Norgate | Delisted names and historical index membership; about $630-790 per year | Reported Windows-only, which would need a VM here; history depth by tier |
| NautilusTrader | Nothing conclusive | Equity corporate actions, macOS ARM and Python support |
| Alpaca open-auction orders | Reported 9:28 ET cutoff; paper fills may not use the auction price | Current paper behavior, dividends, settlement rules |

**Sharadar license limits (terms §2, §4 and §10, read 2026-12-27).** Personal use only. A hosted AI service, which includes the coding agent, may see limited excerpts only: never a full table, a security's full history or a bulk file, and only if it does not train on them and deletes them within 30 days. So the agent runs the importer and reads its audit summary, and does not open the CSV files. Data must be deleted within 30 days of cancelling unless a year has been paid for; results and strategies can be kept.

### 5.1 Free data: measured coverage

Compared a free S&P 500 membership history (GitHub, hanshof/sp500_constituents) with Tiingo's public ticker list on 2026-12-27. "Priced" means Tiingo lists that ticker with prices on that date.

| January of | All members priced | Members that later left the index, priced |
|---|---:|---:|
| 1997 | 48% | 25% |
| 2001 | 62% | 36% |
| 2005 | 69% | 42% |
| 2009 | 87% | 69% |
| 2015 | 93% | 81% |
| 2025 | 99% | 100% |

Tickers for Enron, WorldCom, Lehman Brothers, Bear Stearns, Kmart and pre-bankruptcy GM were not found. Of about 8,800 major-exchange stocks on the list that stopped trading, one ended before 2006.

Limits of this check: matching is by ticker, so renamed companies count as missing and true coverage is somewhat higher; the membership list itself has only about 440-470 names in the early years; no prices were downloaded.

Effect: evolution on this data would learn that buying collapsing stocks is safe, because most of the ones that went to zero are absent.

Development machine: M2 Pro (6 performance + 4 efficiency cores), 16 GB RAM, 375 GB free, uv and Python 3.12 installed. Docker is not installed and is not needed before phase 4.
