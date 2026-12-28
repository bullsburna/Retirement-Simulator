# Retirement Simulator

Study retirement cash flows, compare savings and spending plans, and check forecasts against historical returns. The app runs locally with the bundled snapshots.
**Advanced mode** adds five account types, fund selection, tax estimates, life events and paired withdrawal comparisons. See the [walkthrough and assumptions](ADVANCED.md). The examples below describe Simple mode.


| Dashboard view | What to try |
| --- | --- |
| Projection | Choose a portfolio and edit nominal deposits. Switch between nominal and starting-year balances. The funding curve tracks how many paths still cover every payment. |
| Compare plans | Select a percentage change, then run five paired scenarios. The changes in funding rate are percentage points. |
| Backtest | Select long-run US proxies, choose a horizon and run the expanding-window test. Download annual forecasts and outcomes. |
| Data & exports | Inspect yearly balance percentiles and download CSV files. Year zero is the initial balance. |

The default demo saves for 35 years, then spends $25,000 per year for 30 years in starting-year dollars. With inflation off, spending remains fixed in nominal dollars. Set spending years to zero for accumulation only or saving years to zero for immediate retirement. Results update on input changes. Seed −1 enables new draws on request. The displayed seed replays a run with the same inputs and data.

See [model assumptions and validation](METHODOLOGY.md) and [installation, container checks and performance](DEPLOYMENT.md).

## Run locally

From the repository root, use Python 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The bundled workbook runs offline without API keys. To refresh it, set the FRED_API_KEY environment variable and run `python market_scrape.py`. This replaces the workbook. Without a key or if the CPI request fails, the refresh produces nominal data only.

## A reproducible comparison

Leave the defaults in place (equal weights in VOO and BND, zero starting balance, 35 years, 10,000 paths, seed 42). Run once with iid sampling and again with three-year blocks. Deposits are $5,000 for five years and $10,000 for the remaining 30.

| Sampling | Year 35 real balance, 5th percentile | Median | 95th percentile |
| --- | ---: | ---: | ---: |
| Independent years | $322,374 | $707,519 | $1,363,662 |
| Three-year blocks | $305,850 | $580,124 | $1,044,897 |

These example results use the bundled 2012–2024 sample and NumPy 2.3.5. The difference illustrates sensitivity to sampling assumptions. Only 13 complete years underlie both runs. See [methodology](METHODOLOGY.md) for the effect of block boundaries.

## Tests

Run `python -m unittest discover -s tests -v` from the repository root. Engine tests use synthetic returns and an in-memory spreadsheet. Dashboard tests exercise both sampling modes, immediate retirement, scenario comparisons, backtesting and stale-result invalidation. Run `python benchmark.py` to compare memory use.

## Explore a longer market history

Choose **Long-run US proxies** in the sidebar. Select a historical range and click **Run Simulation**. The inclusive range controls the pool of years the model samples. It does not change the number of years you simulate.

| Source | Nominal returns | With inflation | Holdings |
| --- | --- | --- | --- |
| ETF workbook | 2012–2024 | 2012–2024 | VOO, BND, VXUS, VNQ, SCHD |
| US proxies | 1928–2025 | 1948–2024 | SP500 and UST10 |

These dates describe the bundled files. Turn off inflation adjustment to include the Great Depression. The longer history uses separate benchmarks, so switching sources changes the investments as well as the sample. To isolate the effect of sample length, keep the same proxies and vary only the dates.

With the contribution and simulation defaults above, split equally between SP500 and UST10, the median real ending balance under independent sampling was $627,479 for 2012–2024 and $542,075 for 1948–2024. With three-year blocks the corresponding medians were $531,354 and $541,149. Sampling assumptions affect even the direction of the comparison.

## Local data pipeline

The app builds `data/history.sqlite3` on first launch. The directory must be writable. A fingerprint of the inputs avoids repeated Excel parsing. To rebuild after replacing an input, restart the dashboard or run the first command below. The optional second command contacts NYU and updates the proxy CSV.

```sh
python history_db.py
python history_db.py --refresh-nyu
```

The database stores asset returns and inflation separately. Try this query in SQLite to inspect years when both US proxies lost value.

```sql
SELECT year, ROUND(100 * MIN(rate), 2) AS worse_pct,
       ROUND(100 * MAX(rate), 2) AS better_pct
FROM asset_returns
WHERE dataset = 'proxy'
GROUP BY year
HAVING COUNT(*) = 2 AND MAX(rate) < 0
ORDER BY year;
```

See [data sources and limitations](METHODOLOGY.md#long-run-us-proxies) before comparing results.
