# Trial 2: parents die, new random years every generation, 1,000 generations

Written 2026-12-27, before running. The process is the owner's:

- 20 random genomes. Each is tested on 10 random one-year runs, the same for every genome in that
  generation. The best 4 and 1 new random genome are bred in pairs into 20 children (mutation
  0.30). The five parents die. New random years are drawn for every generation. 1,000 generations.
- Five of the 10 years come from the most recent third or so of the breeding period, as in the
  real setup.
- Ranking is by profit only.

| Breed on | Recent years | Test on |
|---|---|---|
| 1999-2007 | 2005-2007 | 2008-2011 |
| 1999-2011 | 2008-2011 | 2012-2015 |
| 1999-2015 | 2010-2015 | 2016-2019 |
| 1999-2019 | 2013-2019 | 2020-2023 |

- Three searches (seeds) per period. Each search is one group of 20.
- Control: `random` tries the same number of genomes (20,000) with no breeding, scores them all on
  one fixed set of 10 one-year runs, and keeps the best four.
- **What is judged:** the best four genomes of the last generation, on four one-year runs in the
  test years, as yearly log growth after costs minus holding every stock equally without costs.
- A period counts as a success if the average of its three searches beats the benchmark.
- Also reported, for understanding only: the best four at earlier generations on the same test
  years, and how alike the final fours are (correlation of daily returns), within and between
  searches. No generation will be picked because it did well on the test years.
- 2020-2023 was already seen in trial 1. 2024 onward is not in the data.

## Result (2026-12-27)

**No period succeeded.** Final four, yearly log growth minus the benchmark, mean of three searches:

| Test years | Bred: breeding | Bred: test | Random: test | Bred, each search |
|---|---:|---:|---:|---|
| 2008-2011 | +0.262 | -0.118 | -0.134 | -0.011, -0.198, -0.144 |
| 2012-2015 | +0.196 | -0.060 | -0.182 | -0.052, +0.001, -0.129 |
| 2016-2019 | +0.132 | -0.068 | -0.099 | -0.117, -0.115, +0.027 |
| 2020-2023 | +0.008 | -0.104 | -0.189 | -0.184, -0.023, -0.106 |

- Bred beat random in all four periods on average (8 of 12 paired searches), by 0.063 a year.
- Final fours converged: mean correlation of daily returns 0.90 within a four, 0.29 between searches.
- Averaged over all searches, the breeding score rose from +0.049 at generation 50 to +0.149 at
  1,000, while the test score fell from -0.032 to -0.088. Redrawing the years did not prevent
  overfitting. No checked generation beat the benchmark.
- Hypothesis, not tested: random strategies trail by 0.15 a year, so part of the gap may come from
  holding only 3 to 20 stocks, idle cash and costs rather than from bad choices.
- All years 2008-2023 have now been used as test years.
