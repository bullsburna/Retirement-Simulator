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

The model covers accumulation only. It omits taxes, fees and retirement withdrawals. Sampling more paths reduces Monte Carlo noise but cannot introduce market conditions absent from the history.

## Long-run US proxies

The source for `data/us_returns.csv` is Aswath Damodaran, NYU Stern, [Historical Returns on Stocks, Bonds and Bills](https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histretSP.html), January 5, 2026 update. The snapshot uses the table's annual stock returns including dividends and annual 10-year US Treasury bond returns. The percentages are stored as decimals. The annual columns take precedence over rounded cumulative wealth figures. For example, the table reports 7.80% on Treasuries for 2025 while the cumulative figures imply about 8.29%. This observation enters nominal history only in the bundled version.

SP500 represents a historical US large-cap stock series, including predecessor history. UST10 includes bond price changes as well as interest. A Treasury series differs from BND in maturity, credit exposure and portfolio composition. Neither series replicates ETF implementation costs. The app never appends these observations to ETF returns or invents proxies for VXUS, SCHD or VNQ.

Inflation comes from the workbook's [FRED CPIAUCSL](https://fred.stlouisfed.org/series/CPIAUCSL) series. A calendar-year join limits inflation-adjusted samples to years with both return and inflation data. The model does not impute inflation outside that overlap. Changing the inflation toggle can change the sample used for nominal paths, so hold dates fixed for direct comparisons.

## Import safeguards

SQLite stores one decimal return per source, year and asset, with a separate inflation observation per year. A single transaction replaces the tables' contents. Duplicate years, gaps, nonfinite values and rates outside the supported range of greater than −100% through +300% abort the transaction. This range is an input sanity check for these datasets. It cannot detect every units error.

The sample window filters observations before bootstrap sampling. A single-year sample or a block spanning the entire window offers only one possible path. Sampling a crisis period repeatedly is a sensitivity exercise, not a chronological backtest.
