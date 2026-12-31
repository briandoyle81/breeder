# Trial 3: trial 2 again, holding 50 or 100 stocks

Written 2026-12-28, before running. The handicap test showed that with 3 to 20 stocks a score is
mostly luck, so selection may have been breeding from the luckiest four. This trial removes most of
that luck.

**The change:** the holdings gene is 50 or 100 instead of 3, 5, 10, 15 or 20. To make that real, no
stock may be bought above 2% of the portfolio (was 20%); otherwise a strategy could still put
everything in five stocks. Being fully invested therefore takes at least 50 stocks.

Everything else is as in `trial-2.md`: the owner's breeding process, 1,000 generations, ranking by
profit only, the same four periods, seeds 1-3, the `random` control (with the same change) and the
same measure of success: a period succeeds if the average of its three searches beats holding every
stock equally without costs, on the four test years.

- Also reported, for understanding only: earlier generations, and how many stocks the final
  strategies really hold.
- 2008-2023 have all been test years before, so a success here is weaker evidence than it looks.
  2024 onward is not in the data.
- Decided in advance: if no more than one period succeeds, price and volume signals are judged not
  enough on their own, and the next step is new signals, not more tuning of the breeding.

## Result (2026-12-28, `runs/trial-3.out`)

**No period succeeded, so price and volume signals are judged not enough on their own.** Final
four, yearly log growth minus the benchmark, mean of three searches:

| Test years | Bred: breeding | Bred: test | Random: test | Bred, each search |
|---|---:|---:|---:|---|
| 2008-2011 | +0.135 | -0.051 | -0.058 | -0.042, -0.084, -0.028 |
| 2012-2015 | +0.047 | -0.025 | -0.099 | -0.040, -0.029, -0.008 |
| 2016-2019 | +0.037 | -0.047 | -0.018 | -0.069, -0.037, -0.036 |
| 2020-2023 | +0.014 | -0.027 | -0.044 | -0.030, +0.003, -0.053 |

- The gap shrank from -0.088 in trial 2 to -0.038. One of 12 searches beat the benchmark, by 0.003.
- Bred beat random in three of four periods; the average lead fell from 0.063 to 0.017.
- The final strategies held 42 to 90 stocks on average and turned over about 6 times a year. Costs
  explain about 0.013 of the gap. Random stock picking trailed by 0.013 (kept all year, turnover 1)
  to 0.057 (replaced monthly, turnover 11), so -0.038 is what no skill would be expected to give.
- From generation 50 to 1,000 the breeding score rose from +0.024 to +0.058 while the test score
  stayed near -0.04. More generations did not help.
