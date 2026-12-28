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
