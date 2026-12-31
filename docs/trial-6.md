# Trial 6: less chance of winning by luck

Written 2026-12-29, before running. The owner asked for a plan in which a strategy is less likely to
win by luck.

## Where the luck is

Measured on trial 5's saved populations, on breeding years only (no test year was used):

- **A few years carry everything.** In all 12 searches, the late population's average edge over the breeding years is
  negative without its three best years.
- **More runs help a little.** Picking the best four on 16 years instead of 8 gained 0.2 to 0.5 points
  a year on unseen years after the first generation.
- **Rewarding consistency does not help.** Profit minus a penalty for uneven years, the median year, dropping the
  best year, and the share of years won did about as well as plain profit (3.0 to 3.2 points against 3.2).
- New random years every generation do not prevent memorizing, because they come from the same history.

## What changes

1. **Years breeding never sees.** Each of the three searches per period holds back a different third of the
   breeding years (every third year). Together they cover every year once.
2. **The held-back years decide when to stop**: generation 25, 50, 100, 200 or 300, one choice for all three
   searches of a period.
3. **All three searches' best four are used together**, with equal money in each, instead of betting on one.
4. **20 runs per strategy instead of 10, and 300 generations instead of 1,000.** Trial 5 did not improve on
   test years after about generation 100.
5. Runs last 240 sessions instead of 252, so that they fit between held-back years.

**Unchanged:** ranking by profit after taxes; the same new random years for every strategy in a
generation; best 4 plus 1 random make 20 children and the parents die; mutation 0.30; the genes; costs; half of the runs in
recent years; the four periods; random search as a control; stocks only.

## Rules, fixed now

**Step 1, breeding** (`trial_checked.py breed`) opens no test year. The test years are opened only if, on the
held-back years, the bred mix

- beats the benchmark on average in at least three of four periods, and
- in the longest period (bred to 2019, 21 held-back years) still beats it without its best year.

Otherwise the trial has failed and 2008-2023 is not tested again.

**Step 2, test** (`trial_checked.py test`), once. Success needs all of:

- at least three of four periods beat the benchmark;
- the average over the 16 test years is at least two standard errors above zero;
- it stays above zero without the best year;
- it is higher than random search's.

Success leads to a final freeze and the single test on 2024-2026. Anything else keeps those years sealed,
and breeding is not adjusted again on this data.

## Limits

- With trial 5's spread, a real edge must be about 1.7% a year to pass four times out of five. A smaller real edge will
  often fail. That is the price of rejecting luck.
- The held-back results are slightly flattering, because they also choose the stopping point. The
  periods share years, so their results are not independent.
- 2008-2023 has been tested in several trials, so even a pass is weaker evidence than its numbers.
- Holding 12 strategies at once needs fractional shares or a larger account than $10,000.

## Results (2026-12-29)

Held-back years, equal money in the 12 chosen strategies minus the benchmark, yearly log growth after taxes.

| Bred to | Stopped at | Average | Standard error | Years won | Without best year | Random search |
|---|---:|---:|---:|---:|---:|---:|
| 2007 | 50 | +0.028 | 0.038 | 5 of 9 | +0.006 | -0.004 |
| 2011 | 50 | -0.014 | 0.038 | 5 of 13 | -0.035 | -0.048 |
| 2015 | 50 | -0.019 | 0.027 | 9 of 17 | -0.032 | -0.024 |
| 2019 | 100 | +0.009 | 0.029 | 12 of 21 | -0.001 | -0.016 |

- **The trial failed at step 1.** Two of four periods were positive (three needed), and the longest
  period is just below zero without its best year. The test years were not opened, and 2024-2026 stays sealed.
- Breeding beat random search in all four periods, so it finds something, but not enough to beat
  holding everything.
- In every period the best stopping point was generation 50 or 100, and generation 300 was worse.
- Results swing most in 1999-2002. The largest loss is 1999 in every period (-0.15 to -0.41). Leaving
  1999 out now would be choosing the data after seeing the result.
