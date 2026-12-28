# How the simulation works

## Historical inputs

The workbook uses adjusted ETF prices from Yahoo Finance and CPIAUCSL from FRED. Each annual asset return compares successive December prices. Inflation compares annual average CPI levels, which can smooth within-year changes. The loader checks for 12 distinct month labels when monthly sheets exist. Annual-only sheets are assumed complete. The bundled 2025 observations cover only part of the year and are excluded.

Each simulated year begins with the same normalized asset weights. Years missing a held asset are excluded. With inflation enabled and available, only years with corresponding CPI changes enter the sample. Turning off inflation can therefore change nominal results when coverage differs.

## Drawing a path

Each column represents a separate simulation. Each row advances one year. Independent sampling draws a historical year with replacement for every step. Moving block sampling draws a starting year for each column, then advances through consecutive observations before drawing a fresh block. The last block is truncated at the requested horizon. Inflation follows the same year as the return.

For 2012–2024, there are 11 possible three-year blocks. The year 2012 appears in one block and 2014 appears in three. This unequal representation and the order of returns can both affect the comparison. A difference in medians alone cannot establish that returns are serially correlated.

## Balances and interpretation

At the beginning of year t, add the scheduled nominal deposit to the previous balance. Multiply the sum by one plus the weighted return. Divide the result by cumulative price growth since year zero to express it in starting-year dollars.

Percentiles are computed across paths separately at each date. A path can move between percentile bands. The median line need not describe any single simulated investor.

The model omits fees, taxes, pensions, Social Security and changes in allocation. Sampling more paths reduces Monte Carlo noise but cannot introduce market conditions absent from the history.

## Long-run US proxies

The source for `data/us_returns.csv` is Aswath Damodaran, NYU Stern, [Historical Returns on Stocks, Bonds and Bills](https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histretSP.html), January 5, 2026 update. The snapshot uses the table's annual stock returns including dividends and annual 10-year US Treasury bond returns. The percentages are stored as decimals. The annual columns take precedence over rounded cumulative wealth figures. For example, the table reports 7.80% on Treasuries for 2025 while the cumulative figures imply about 8.29%. This observation enters nominal history only in the bundled version.

SP500 represents a historical US large-cap stock series, including predecessor history. UST10 includes bond price changes as well as interest. A Treasury series differs from BND in maturity, credit exposure and portfolio composition. Neither series replicates ETF implementation costs. The app never appends these observations to ETF returns or invents proxies for VXUS, SCHD or VNQ.

Inflation comes from the workbook's [FRED CPIAUCSL](https://fred.stlouisfed.org/series/CPIAUCSL) series. A calendar-year join limits inflation-adjusted samples to years with both return and inflation data. The model does not impute inflation outside that overlap. Changing the inflation toggle can change the sample used for nominal paths, so hold dates fixed for direct comparisons.

## Import safeguards

SQLite stores one decimal return per source, year and asset, with a separate inflation observation per year. A single transaction replaces the tables' contents. Duplicate years, gaps, nonfinite values and rates outside the supported range of greater than −100% through +300% abort the transaction. This range is an input sanity check for these datasets. It cannot detect every units error.

The sample window filters observations before bootstrap sampling. A single-year sample or a block spanning the entire window offers only one possible path. Sampling a crisis period repeatedly is a sensitivity exercise, not a chronological backtest.

## Withdrawals and first shortfall

Let B be nominal wealth and P the cumulative price index at the start of the year. P begins at one. Saving years use (B + deposit) × (1 + return). Once retired, the next balance is max(B − budget × P, 0) × (1 + return). Only after the payment do we advance P by the year's inflation. Nominal mode holds P at one. The block sampler continues through the transition to preserve market sequences spanning retirement.

Year 35 in the demo is the balance just before the first withdrawal. That payment occurs at the start of simulation year 36. A path succeeds when it can pay the full budget every year. Exact exhaustion on the last payment succeeds. The engine treats differences within a relative tolerance of 1e-12 plus 1e-9 dollars as floating-point noise. Shortfalls are recorded at the first missed payment and the portfolio cannot borrow. There is no estate target. A zero budget always succeeds. Accumulation-only runs have no funding rate.

The dashboard reports the observed share of simulated paths under these assumptions. This is sensitive to the historical sample, cash flows and sampling method. The 13-year ETF example is particularly limited.

## Paired sensitivity analysis

Hold the weights, time spans, sampling method, seed and historical observations fixed. Scale all deposits or the spending budget up or down. Replaying the same random draws for each variant removes differences caused solely by using different market paths. Deposits are summed in nominal dollars. The comparison uses the selected inflation setting for balances and spending.

For a reproducible run, select the complete inflation-matched proxy window (1948–2024), equal SP500 and UST10 weights, zero initial balance, the default 35-year deposit schedule, 30 retirement years, $25,000 in annual real spending, 10,000 paths, independent sampling and seed 42.

| Plan | All payments covered | Change in percentage points |
| --- | ---: | ---: |
| Base | 70.69% | 0.00 |
| Deposits −20% | 53.54% | −17.15 |
| Deposits +20% | 81.88% | +11.19 |
| Spending −20% | 83.96% | +13.27 |
| Spending +20% | 57.18% | −13.51 |

The two levers affect different numbers of years and different dollar amounts. This comparison cannot establish which choice costs less.

## Historical validation

Start with 20 calendar years of training observations. Draw annual growth factors from the training window only and compound $100 for the chosen horizon. With inflation enabled, each factor is (1 + return) / (1 + inflation). Compare terminal percentiles to the next chronological observations. Move the cutoff forward one year, expanding the training window. The last test ends on the final observation. Histories with gaps are rejected. A block must fit entirely in the training window.

This test isolates portfolio growth. It uses no deposits or withdrawals and does not validate a lifetime funding probability. Path count per cutoff is capped at 10,000 in the dashboard. The central 90% interval includes its endpoints. Absolute error measures dollars per $100 invested. Signed error equals forecast median minus actual terminal value.

Using the proxy inputs above and a five-year horizon gives 53 windows, from 1968–1972 to 2020–2024.

| Method | Inside central 90% | Mean absolute error | Mean signed error |
| --- | ---: | ---: | ---: |
| Independent | 42/53 (79.2%) | $26.93 | −$2.58 |
| Three-year blocks | 40/53 (75.5%) | $27.44 | −$1.21 |

Both methods missed more outcomes than nominal coverage suggests. Adjacent windows share four years. These results describe one sequence of markets with revised historical data. They are not independent trials or a real-time reconstruction of data releases.

## Implementation notes

The original Python API retains path matrices by default. The dashboard passes keep_paths=False, retaining current balances, prices, first-shortfall years and summary tables. Scenario runs additionally compute percentiles only at retirement and at the endpoint. Use the same seed and identical input data to reproduce results. Calling the API with missing CPI yields nominal-only balances. The dashboard requires available CPI when enabling inflation.
