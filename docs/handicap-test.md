# Handicap test: how far behind does a strategy with no skill start?

Written 2026-12-27, before running. Same 16 one-year runs as trial 2's test years (2008-2023).
Not a search: nothing here is selected.

1. **Random portfolios.** Stocks picked at random, equal weight, with 3 to 100 holdings.
   `replaced` draws new stocks at each rebalance; `kept` keeps the same ones all year.
2. **Trial 2's final strategies**, bred and random, rerun as they were.

Each under three rules: as in the trials; without costs; without costs and with sale money usable
the next day. Benchmark: every stock in the universe equally, no costs.
The gap is split into costs, the settlement wait, volatility drag (half the difference in
variance, the price of swinging more than the benchmark) and the rest.

## Result (2026-12-27, 12 draws, `runs/handicap.out`)

Yearly log growth against the benchmark. `luck` is the spread of one year's result between
equally unskilled portfolios.

| Portfolio | Gap | Costs | Settlement wait | Turnover a year | Luck |
|---|---:|---:|---:|---:|---:|
| Random 5 stocks, kept all year | -0.023 | -0.002 | -0.002 | 1 | 0.150 |
| Random 50 stocks, kept all year | -0.013 | -0.002 | -0.002 | 1 | 0.045 |
| Random 5, replaced monthly | -0.084 | -0.026 | -0.016 | 11 | 0.156 |
| Random 50, replaced monthly | -0.057 | -0.025 | -0.017 | 11 | 0.049 |
| Random 5, replaced weekly | -0.185 | -0.111 | -0.022 | 48 | 0.099 |
| Random 50, replaced weekly | -0.170 | -0.106 | -0.021 | 46 | 0.029 |
| Trial 2, bred | -0.088 | -0.022 | -0.005 | 9 | |
| Trial 2, random genomes | -0.151 | -0.037 | 0.000 | 13 | |

- Holding few stocks does **not** explain the average gap. Trading often does: costs plus waiting
  for settlement take about 0.13 a year at weekly replacement and 0.04 at monthly.
- Trial 2's bred strategies trailed about as much as random stock picking with similar turnover, so
  they showed no skill. Without costs and waiting they still trail by about 0.06.
- Holding few stocks makes scores mostly luck. Averaged over 10 runs, luck is about 0.05 with 5
  stocks and 0.015 with 50. The luckiest of 20 equal genomes is then ahead by about 0.09 or 0.03.
