# Options: a friend's income strategy, as genes

Written 2026-12-28. Requested by the owner. Changes the "no options" line of the TDD (section 1) for
research only; options are switched on per experiment with `options = true`.

## From the notes to genes

| Note | Gene |
|---|---|
| Covered calls; "sell puts and covered calls" | `call_cover`: 0-100% of each holding; `put_cash`: 0-50% of the portfolio kept in cash behind puts |
| "Sell puts on down days" | `put_when`: a rule that breeding writes, from any signal, checked daily. `call_when`: the same for calls |
| "Same expiration date", "monthly" | `months`: 1, 2, 3 or 6, shared by calls and puts; third Fridays |
| "Sell in tiers", "stacked", "pairs going out a long time" | `tiers`: 1-3, each a month later; `tier_step`: and 0, 5 or 10% further away |
| "330 calls" on a $300 stock, "big window between prices" | `call_distance`: 2-30% above; `put_distance`: 0-30% below |
| "52 weeks low or 5 below support level" | `put_level`: today's price, the 60-day low or the 52-week low |
| "30 is plenty", small budget | `max_price`: buy no stock dearer than $10-100, or any |
| "Collect premium and keep stock" | `take_profit`: hold to expiration, or buy back at 50, 75 or 90% of the premium |

Not included: "expiration beyond earnings call" (we have filing dates, not announcement dates, and
the formula has no earnings premium; rules can use `filing_age`), "Nvidia fives" (unclear), and
rolling, which the notes do not describe.

## Rules

Calls are sold only on shares held and puts only against cash set aside, in lots of 100. Orders are
decided at the close and filled at the next open. At expiration, calls in the money take the shares
at the strike and puts in the money buy at the strike. Selling a stock buys back its calls. Early
assignment, interest on cash and the tax rules for straddles and qualified covered calls are left out.
Premiums are taxed as short-term gains; when an option leads to a stock trade, the premium becomes
part of that trade. Costs: 5% of the option's price (at least $0.02 a share) and $0.65 a contract.

## Prices are a formula

There are no option quotes in our data. `sim/options.py` prices each option at what similar options
turned out to be worth on 1999-2023 stock moves (`scripts/fit_option_prices.py`), so selling them
earns about nothing before costs. `option_richness_bp` raises that. **A strategy bred on these prices
is not evidence of an edge**: breeding will find whatever the formula gets wrong. Real quotes would
replace `fair_price`. Known errors: calls on stocks under $10 paid out 15-50% more than their price,
and the formula has no extra premium before earnings.

**Corrected 2026-12-28.** The first version removed each date's average move, and so market crashes,
before fitting. Options came out about 25% too cheap and every options result was too low. The
tables below use the corrected prices.

## The friend's rules, 2000-2023

`scripts/friend_options.py`: the 30 largest companies, bought each January with $1,000,000 and kept
for the year. Mean yearly log growth. "Vol x1.1" means options sell at 10% more volatility than fair.
Idle cash earns nothing.

| | Vol | After tax | Before tax | Premium a quarter | Worst year |
|---|---|---|---|---|---|
| Stocks only | - | 0.039 | 0.048 | - | -0.367 |
| 70% stocks, 30% idle cash | - | 0.030 | 0.037 | - | -0.243 |
| Calls only | x1.0 | 0.033 | 0.043 | 0.5% | -0.239 |
| Calls only | x1.1 | 0.037 | 0.049 | 0.7% | -0.224 |
| Calls only | x1.2 | 0.042 | 0.056 | 0.9% | -0.207 |
| Calls, puts 5% under the 52-week low | x1.0 | 0.029 | 0.039 | 0.8% | -0.199 |
| Calls, puts 5% under the 52-week low | x1.1 | 0.035 | 0.048 | 1.0% | -0.182 |
| Calls, puts 5% under the 52-week low | x1.2 | 0.042 | 0.058 | 1.3% | -0.139 |
| Calls, puts 10% under the price | x1.0 | 0.031 | 0.042 | 1.0% | -0.241 |
| Calls, puts 10% under the price | x1.1 | 0.038 | 0.052 | 1.3% | -0.235 |
| Calls, puts 10% under the price | x1.2 | 0.047 | 0.066 | 1.7% | -0.192 |

Always smoother. After tax it matches the same stocks if options sell about 10-20% above fair.

## Small accounts on low-priced stocks

`scripts/small_account_options.py`: the largest companies under a price limit, 92 overlapping one-year
runs starting 2000-2022, options 10% from the price, one month out. Yearly return after tax (from mean
log growth) at fair prices, with 20% more volatility in brackets.

| Budget | Price limit | Stocks | Stocks only | Half cash | Calls only | Calls and puts |
|---|---|---|---|---|---|---|
| $10,000 | $5 | 10 | -3.6% | -0.8% | -3.8% (-2.6%) | -7.7% (-4.6%) |
| $10,000 | $10 | 5 | +3.0% | +2.4% | +1.2% (+1.5%) | -2.6% (-0.2%) |
| $10,000 | $20 | 2 | +4.1% | +2.7% | +1.8% (+2.5%) | +1.0% (+2.8%) |
| $100,000 | $10 | 50 | -1.7% | -0.1% | -2.1% (-0.5%) | -7.9% (-3.6%) |
| $100,000 | $16 | 30 | +3.1% | +2.1% | +0.8% (+1.7%) | -2.9% (+1.0%) |
| $100,000 | $25 | 20 | +6.3% | +3.6% | +3.7% (+4.9%) | +1.2% (+4.9%) |

About 8, 42, 100, 148 and 213 stocks of our universe were under $5, $10, $16, $20 and $25.
`configs/options.toml` starts from $100,000 (owner, 2026-12-28).
