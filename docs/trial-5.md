# Trial 5: taxes and daily buying

Written 2026-12-28, before running and before trial 4's result is known.

**New since trial 4** (requested by the owner): profit is ranked after taxes; empty places are filled
every day instead of waiting for a re-pick; a full re-pick can be "never"; commission is zero.
Tax rates are 32.7% short-term and 23.7% long-term (federal, Maryland and county), with the
wash-sale rule.
The benchmark is after tax too. Everything else, including what counts as success, is as in
`trial-4.md`.

**Seen while testing, on 2008-2023:** the 100 stocks with the highest payouts made about 0.080 to 0.090
a year after tax, against 0.068 for the benchmark (federal tax only). That signal was picked because it had already done
well in these same years, so this is not evidence of an edge.

## Results (2026-12-29)

Yearly log growth of the final four minus the benchmark, after taxes, average of three searches.

| Bred to | Test years | Breeding years | Test years | Each search | Random search, test | $10,000, whole shares |
|---|---|---:|---:|---|---:|---:|
| 2007 | 2008-2011 | +0.112 | -0.006 | +0.014, -0.031, -0.002 | -0.023 | +0.001 |
| 2011 | 2012-2015 | +0.095 | +0.022 | +0.011, +0.039, +0.014 | -0.011 | +0.013 |
| 2015 | 2016-2019 | +0.044 | -0.012 | -0.009, -0.007, -0.020 | -0.012 | -0.048 |
| 2019 | 2020-2023 | +0.032 | +0.021 | +0.016, +0.036, +0.012 | -0.001 | -0.017 |

- **Two of four periods succeed, so the trial fails and 2024-2026 stays sealed.**
- On average +0.006 a year, standard error 0.006 over 16 test years; 9 of 16 years and 7 of 12
  searches beat the benchmark. Without the best year: +0.004. Random search: -0.012.
- $10,000 in whole shares: -0.013 on average.
- Of the +0.071 gained in the breeding years, about a tenth carried over. Test results were flat (about zero)
  from generation 100 on, while breeding results kept rising.
- Yearly turnover was 2.5 to 4.8 times, against 5.0 to 8.4 in trial 4.
