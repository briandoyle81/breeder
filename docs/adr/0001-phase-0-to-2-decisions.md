# ADR 1: decisions made while building phases 0-3

E-numbers refer to the evaluation in `implementation-plan.md`.

| Topic | Decision |
|---|---|
| DEAP | Not used. The typed grammar, operators and 4+1 loop are small, and DEAP trees would still need converting to the canonical format. |
| Money | Integer micro-dollars and whole shares in both simulators, so they must agree exactly rather than within a tolerance. |
| E1 mutation | Arms: `profit` (0.30 per child), `profit_no_mutation`, `random`. |
| E2 cash | Buys use cash that had settled by the previous close. Settlement is T+3, T+2 or T+1 by date. A buy that cannot be funded is retried for 5 sessions, then dropped. |
| E5 missing data | Three-valued logic inside trees. At the root, Missing means no entry, and hold for exits; missing exits are counted. |
| E6 rebalance timing | Anchored to the snapshot's session number, not the start of a run. **Open:** paper trading must use the same anchor, and finalists still need testing at every offset. |
| E8 clones | Two strategies are clones if they buy and sell the same stocks on the same days in every run. Near-clones that differ by one trade still count as different. |
| E9 delisting | Acquired: last price. Anything else: last price less 50%. Set at import, so a harsher stress means importing again. |
| E10 memory | Only stocks that were ever in the universe get a column. |
| E12 | No breeding after the last generation; no migration at generation 0. |
| Fitness | Mean annualized log growth over a fixed panel. Runs end marked at the close, without charging for a final sale. |
| Dividends | Paid 15 sessions after the ex-date, because the vendor gives no payment date. |
| Spin-offs | Treated as cash equal to the vendor's stated value. |
| Config files | TOML rather than YAML: it is in the standard library. |
| Checkpoints | One SQLite transaction per generation holds results and checkpoint together. |

## Known limits

- Fills are at the open plus 10 basis points, capped at 1% of average volume. No market impact model.
- Exchange listing history is not used. A stock that moves to OTC stays eligible while it passes the price and volume filters.
- Stock category (common, preferred, ADR) is the vendor's current label, not a historical one.
- The vendor's raw files contain the sealed years. The importer never reads rows after the cutoff into a snapshot, but encrypting the raw files (E7) is not built.
