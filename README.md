# Retirement Simulator

Explore how a contribution schedule and portfolio mix affect the range of balances at retirement. The Streamlit dashboard compares nominal dollars with purchasing power and exports annual percentiles as CSV.

## Run locally

From the repository root, use Python 3.11 or 3.12 in a virtual environment.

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

Run `python -m unittest discover -s tests -v` from the repository root. Engine tests use synthetic returns and an in-memory spreadsheet. A dashboard test runs both sampling modes with the bundled workbook.
