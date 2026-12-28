"""Build a local SQLite database from the two snapshots and query annual windows."""
import argparse
import hashlib
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from Sim import load_market_inputs

DATA = Path(__file__).resolve().parent / "data"
WORKBOOK = DATA / "market_inputs.xlsx"
PROXIES = DATA / "us_returns.csv"
DATABASE = DATA / "history.sqlite3"
SOURCE = "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histretSP.html"


def check_frame(frame):
    """Reject mixed units, gaps and duplicates before replacing stored history."""
    if frame.empty or not pd.api.types.is_integer_dtype(frame.index):
        raise ValueError("Expected annual observations indexed by calendar year.")
    if not (np.diff(frame.index) == 1).all() or frame.index.min() < 1900:
        raise ValueError("Years must be unique, sorted and consecutive.")
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= -1).any() or (values > 3).any():
        raise ValueError("Invalid or missing decimal rate. Check input units.")


def download_proxies():
    """Parse the annual return columns, avoiding the cumulative wealth columns."""
    frames = pd.read_html(SOURCE, header=None, flavor="lxml")
    for table in frames:
        for pos, row in enumerate(table.itertuples(index=False, name=None)):
            labels = [" ".join(str(value).lower().split()) for value in row]
            if len(labels) < 5 or labels[0] != "year":
                continue
            if "s&p 500" not in labels[1] or "10-year" not in labels[4]:
                continue
            raw = table.iloc[pos + 1:, [0, 1, 4]].copy()
            raw.columns = ["year", "SP500", "UST10"]
            raw["year"] = pd.to_numeric(raw["year"], errors="coerce")
            raw = raw.dropna(subset=["year"]).set_index("year")
            raw.index = raw.index.astype(int)
            raw = raw.loc[raw.index < date.today().year]
            for key in raw:
                rates = raw[key].astype(str).str.strip()
                if not rates.str.endswith("%").all():
                    raise ValueError("Expected percent signs in NYU returns.")
                raw[key] = pd.to_numeric(rates.str.rstrip("%")) / 100
            check_frame(raw)
            if raw.index.min() != 1928 or raw.index.max() < 2025:
                raise ValueError("Incomplete NYU history.")
            return raw
    raise ValueError("NYU table layout changed. Existing snapshot retained.")


def build_database(db=DATABASE, workbook=WORKBOOK, proxies=PROXIES):
    """Refresh only on source changes. Commit all observations together."""
    digest = hashlib.sha256(b"history-v1")
    for path in (workbook, proxies):
        digest.update(path.read_bytes())
    version = digest.hexdigest()
    with closing(sqlite3.connect(db, timeout=15)) as conn, conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS snapshot (digest TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS asset_returns (
                dataset TEXT NOT NULL, year INTEGER NOT NULL,
                asset TEXT NOT NULL, rate REAL NOT NULL CHECK(rate > -1),
                PRIMARY KEY(dataset, year, asset)
            );
            CREATE TABLE IF NOT EXISTS inflation (
                year INTEGER PRIMARY KEY, rate REAL NOT NULL CHECK(rate > -1)
            );
        """)
        if conn.execute("SELECT 1 FROM snapshot WHERE digest=?", (version,)).fetchone():
            return
        market = load_market_inputs(workbook)
        proxy = pd.read_csv(proxies, index_col="year")
        if list(proxy.columns) != ["SP500", "UST10"]:
            raise ValueError("Expected SP500 and UST10 in the proxy snapshot.")
        if proxy.index.min() != 1928 or proxy.index.max() < 2025:
            raise ValueError("Truncated proxy history.")
        conn.execute("DELETE FROM asset_returns")
        conn.execute("DELETE FROM inflation")
        for dataset, frame in (("etf", market["returns_annual"]), ("proxy", proxy)):
            check_frame(frame)
            conn.executemany("INSERT INTO asset_returns VALUES (?, ?, ?, ?)", (
                (dataset, int(year), asset, float(value))
                for year, row in frame.iterrows() for asset, value in row.items()
            ))
        cpi = market["inflation_annual"]
        if cpi is not None:
            check_frame(cpi)
            conn.executemany("INSERT INTO inflation VALUES (?, ?)",
                             [(int(y), float(rate)) for y, rate in cpi.items()])
        conn.execute("DELETE FROM snapshot")
        conn.execute("INSERT INTO snapshot VALUES (?)", (version,))


def read_window(dataset, start=1900, end=9999, *, real=True, db=DATABASE):
    """Limit both return and inflation samples to the chosen inclusive years."""
    with closing(sqlite3.connect(db)) as conn:
        data = pd.read_sql_query("""
            SELECT a.year, a.asset, a.rate, i.rate AS cpi
            FROM asset_returns AS a LEFT JOIN inflation AS i ON a.year = i.year
            WHERE a.dataset = ? AND a.year BETWEEN ? AND ?
              AND (? = 0 OR i.rate IS NOT NULL)
            ORDER BY a.year, a.asset
        """, conn, params=(dataset, int(start), int(end), int(real)))
    if data.empty:
        raise ValueError("No matching history. Check the date range and CPI coverage.")
    returns = data.pivot(index="year", columns="asset", values="rate")
    inflation = data.groupby("year").cpi.first() if real else None
    return {"returns_annual": returns, "inflation_annual": inflation}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-nyu", action="store_true", help="Download current US proxy returns")
    if parser.parse_args().refresh_nyu:
        fresh = download_proxies()
        if fresh.index.max() < pd.read_csv(PROXIES).year.max():
            raise ValueError("Download would shorten the existing snapshot.")
        temp = PROXIES.with_suffix(".tmp")
        fresh.to_csv(temp, float_format="%.4f")
        temp.replace(PROXIES)
    build_database()
    for name in ("etf", "proxy"):
        print(name, read_window(name, real=False)["returns_annual"].index.tolist())
