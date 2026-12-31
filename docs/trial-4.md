# Trial 4: company fundamentals and weight genes

Written 2026-12-28, before running.

**New since trial 3** (all requested by the owner):

- 41 signals from company reports, beside the 27 on price and volume: value, quality, safety, size,
  and changes in the business over a year or a quarter. As-reported figures only, used from the
  first session after the filing date, and dropped 200 days after the last filing.
- Ranking and sizing each have a technical formula and a fundamental formula. A weight gene for each
  (0 to 100% in steps of 10) sets how much say the fundamental one has. Buy and sell rules may
  use any signal.
- The number of stocks is a gene from 50 to 1,000.

**Also changed:** the 2% cap is applied after sizes are scaled to fit, so relative sizes matter
(before, nearly every size was cut to the same 2%). Starting cash is $1,000,000 in whole shares, which
stands in for the owner's $10,000 in fractional shares; the results with $10,000 in whole shares are
reported too.

**Unchanged:** the breeding process, 1,000 generations, ranking by profit only, the four periods,
seeds 1-3, the `random` control, and success: a period succeeds if the average of its three searches
beats holding every stock equally without costs, on the four test years.

- 2008-2023 have now been test years in several trials, so a success is weaker evidence than it looks.
- Because several things changed at once, a different result cannot be credited to one of them.
- If at least three of four periods succeed, the next step is a final freeze and the single test on
  2024-2026. With two or fewer, 2024-2026 stays sealed.

**Seen before the trial, on 2000-2023:** each company signal alone (best 100 stocks, re-picked
quarterly). No signal was added, dropped or tuned because of it. Best: few new shares +0.031 a year
against the benchmark, high payouts +0.027, high sales yield +0.026 (standard error 0.02), but mostly
earned in 2000-2007; in 2008-2023 they made +0.007, +0.003 and +0.016.

## Results (2026-12-28)

Yearly log growth of the final four minus the benchmark, before taxes, average of three searches.

| Bred to | Test years | Breeding years | Test years | Each search | Random search, test | $10,000, whole shares |
|---|---|---:|---:|---|---:|---:|
| 2007 | 2008-2011 | +0.175 | +0.022 | +0.022, +0.058, -0.013 | -0.016 | +0.031 |
| 2011 | 2012-2015 | +0.159 | +0.007 | -0.013, +0.009, +0.024 | -0.024 | -0.020 |
| 2015 | 2016-2019 | +0.107 | -0.034 | -0.015, -0.069, -0.018 | -0.044 | -0.058 |
| 2019 | 2020-2023 | +0.018 | +0.016 | -0.007, +0.063, -0.009 | -0.030 | -0.044 |

- **Three of four periods succeed, so the rule written above is met.** The margin is not
  distinguishable from luck: +0.003 a year on average, standard error 0.014 over 16 test years.
  8 of 16 years and 5 of 12 searches beat the benchmark. Without 2009 (+0.161) the average is -0.008.
- Breeding beat random search in all four periods (+0.003 against -0.029 on average).
- $10,000 in whole shares lost to the benchmark in three of four periods (-0.023 on average).
- Most of the breeding-year advantage (+0.115) did not carry over. Test results rose until about
  generation 600 (+0.017) and fell to +0.003 by 1,000. This was seen after the fact, so it is not a reason to
  pick 600.
- Most of the best strategies re-pick every one or two days, which short-term tax punishes and
  this trial did not count.

**Decision:** the 2024-2026 test is not opened on these strategies, although the rule allows it. They
were bred without taxes, and trial 5, planned before this result was known, replaces them. The
2024-2026 data can be used only once.
