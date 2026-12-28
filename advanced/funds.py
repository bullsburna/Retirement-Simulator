"""Independent fund histories. Never shorten one symbol to fit the whole catalog."""

import re
from datetime import date

import numpy as np
import pandas as pd

from history_db import DATA, read_window

MUTUAL = {
    "FXAIX",
    "VFIAX",
    "VTSAX",
    "FSKAX",
    "VTIAX",
    "FTIHX",
    "VIGAX",
    "VSMAX",
    "VBTLX",
    "FXNAX",
}
SYMBOL = re.compile(r"[A-Z][A-Z0-9.-]{0,11}")


def catalog():
    frame = pd.read_csv(DATA / "fund_history.csv", index_col="year")
    return frame.join(
        read_window("proxy", real=False)["returns_annual"], how="outer"
    ).sort_index()


def validate_custom(frame):
    """Accept annual total returns in decimal units from a session-local CSV."""
    if (
        not 1 <= len(frame.columns) <= 10
        or len(frame) > 150
        or frame.index.name != "year"
    ):
        raise ValueError("Supply year and 1–10 symbol columns, with at most 150 rows.")
    if not all(SYMBOL.fullmatch(c) for c in frame.columns):
        raise ValueError("Use uppercase tickers, up to 12 characters.")
    if not pd.api.types.is_integer_dtype(frame.index) or not frame.index.is_unique:
        raise ValueError("Supply one row per integer year.")
    if frame.index.min() < 1900 or frame.index.max() >= date.today().year:
        raise ValueError("Only completed calendar years are accepted.")
    values = frame.astype(float)
    if (
        (values.count() < 2).any()
        or (values <= -1).any().any()
        or (values > 3).any().any()
    ):
        raise ValueError(
            "Need two or more decimal returns per fund, above −1 and at most 3."
        )
    return values.sort_index()


def lookup(symbol):
    """Fetch one US-listed fund on explicit request. Ignore partial calendar years."""
    if not SYMBOL.fullmatch(symbol):
        raise ValueError("Use a single US ticker.")
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    df = ticker.history(period="max", interval="1mo", auto_adjust=True)
    if df.empty or "Close" not in df:
        raise ValueError("No monthly prices returned.")
    prices = df.Close.dropna()
    prices.index = prices.index.tz_localize(None).to_period("M")
    prices = prices.groupby(level=0).last()
    dec = prices[prices.index.month == 12]
    dec.index = dec.index.year
    count = prices.groupby(prices.index.year).size()
    # Require consecutive December prices and a full set of monthly observations.
    series = dec.divide(dec.rename(index=lambda y: y + 1)) - 1
    series = series.reindex(count.index[count == 12]).dropna()
    series = series.loc[series.index < date.today().year]
    frame = validate_custom(series.rename_axis("year").to_frame(symbol))
    return frame


def common_market(frame, symbols):
    """Intersect only assets held by a plan with matched annual inflation."""
    cpi = read_window("proxy")["inflation_annual"]
    selected = frame.loc[:, sorted(symbols)].dropna()
    selected = selected.loc[selected.index.isin(cpi.index)]
    if len(selected) < 2 or not np.isfinite(selected.to_numpy()).all():
        raise ValueError(
            "Select holdings with at least two complete, overlapping CPI years."
        )
    return {"returns_annual": selected, "inflation_annual": cpi.loc[selected.index]}


def stats(frame):
    return pd.DataFrame(
        {
            "Geometric return": (1 + frame).prod() ** (1 / len(frame)) - 1,
            "Annual volatility": frame.std(),
            "Worst year": frame.min(),
        }
    )
