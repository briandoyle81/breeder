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
