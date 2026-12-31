# Trial 1: does breeding on real data carry over to later years?

Written 2026-12-27, before any strategy was scored on the check years.

- Data: `data/dev-2023` (Sharadar, 1998-2023, ends 2023-12-29). 2024 onward is not in it.
- Breed on 1999-2019 with `configs/trial-2019.toml`: 12 runs, 6 of them in 2012-2019.
- Check on 2020-2023: four one-year runs, one per calendar year, each starting with fresh cash.
- Arms: `profit`, `profit_no_mutation`, `random`. Six seeds each, 30 generations, 4 islands.
- From each search: the top four strategies that behave differently, ranked by breeding score.
- Measure: yearly log growth after costs, minus holding every stock in the universe equally with
  no costs, over the same years.
- Main result: the average of the top four in the check years, against the benchmark and against
  `random`.
- The six seeds share one market history. They show how much depends on search luck, not whether
  the result would repeat in other years.
- This is development data. A good result here is a reason to continue, not proof.

## Result (2026-12-27)

Average of each search's top four, yearly log growth minus the benchmark (six searches per arm):

| Arm | Breeding years | Check years | Searches above the benchmark in the check years |
|---|---:|---:|---:|
| profit | +0.083 | -0.061 | 2 of 6 |
| profit_no_mutation | +0.057 | -0.058 | 1 of 6 |
| random | +0.005 | -0.071 | 0 of 6 |

**The breeding advantage did not carry over.** 15 of 72 strategies beat the benchmark in the check
years, and breeding score did not predict check score (correlation -0.10). `profit` minus `random`
in the check years was +0.011 on average, ahead in 3 of 6 seeds. Within most searches the top four
were near-copies with almost identical scores. Raw output: `runs/trial-1`.

The best search (`profit`, seed 3: +0.053, turnover about 50 times a year) was one of 18, so
choosing it now would be selection on the check years. 2020-2023 has now been looked at once.
