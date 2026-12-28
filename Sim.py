from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class PortfolioConfig:
    """Annual simulation settings. Weights are relative and long-only."""
    weights: Dict[str, float]
    years: int
    n_sims: int = 10000
    initial_balance: float = 0.0
    sampling: str = "iid"
    block_size: int = 3
    seed: Optional[int] = 42


def load_market_inputs(xlsx_path: str | Path) -> dict:
    """Read annual data, checking coverage against monthly sheets when available."""
    with pd.ExcelFile(xlsx_path) as wb:
        def annual(sheet, monthly):
            frame = wb.parse(sheet, index_col=0)
            if monthly in wb.sheet_names:
                data = wb.parse(monthly, index_col=0)
                months = pd.DatetimeIndex(data.index).to_period("M")
                counts = pd.Series(months).groupby(months.year).nunique()
                # A year-end resample can label a partial year as December 31.
                complete = counts.index[counts == 12]
                frame = frame.loc[frame.index.isin(complete)]
            return frame

        returns = annual("Returns_Annual", "Returns_Monthly")
        inflation = None
        if "CPI_Annual" in wb.sheet_names:
            inflation = annual("CPI_Annual", "CPI_Monthly")["inflation_yoy"].dropna()
    return {"returns_annual": returns, "inflation_annual": inflation}


def _portfolio_returns(returns_df: pd.DataFrame, weights: Dict[str, float]) -> pd.Series:
    """Rebalance to target weights annually and exclude incomplete observations."""
    w = pd.Series(weights, dtype=float)
    if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Use finite, nonnegative weights with a positive total.")
    w = w[w > 0]
    missing = w.index.difference(returns_df.columns)
    if len(missing):
        raise ValueError(f"Tickers missing: {list(missing)}")
    # Dropping before summation prevents missing returns from acting like cash.
    assets = returns_df[w.index].dropna().sort_index()
    if not assets.index.is_unique or not np.isfinite(assets.values).all():
        raise ValueError("Expected unique years and finite returns.")
    return assets @ (w / w.sum())


def _draw_years(years, cfg, rng):
    """Yield one vector of historical row positions per simulated year."""
    if cfg.sampling not in ("iid", "block"):
        raise ValueError("Choose iid or block sampling.")
    size = cfg.block_size if cfg.sampling == "block" else 1
    if not 1 <= size <= len(years):
        raise ValueError("Block length must be between one and the history length.")
    # A gap in the data must never become a pair of consecutive years.
    starts = np.flatnonzero(years[size - 1:] - years[:len(years) - size + 1] == size - 1)
    if not len(starts):
        raise ValueError("No complete block available. Choose a shorter block.")
    for t in range(cfg.years):
        offset = t % size
        if offset == 0:
            # Each column keeps its own starting year until its block ends.
            first = rng.choice(starts, size=cfg.n_sims)
        yield first + offset


def simulate_portfolio(
    market: dict,
    cfg: PortfolioConfig,
    contributions_by_year: Optional[pd.Series] = None,
    use_inflation: bool = True,
) -> dict:
    """Simulate annual balances with years in rows and independent paths in columns.

    Inputs use integer calendar years and decimal rates. Contributions use
    zero-based simulation years. Row zero holds the initial balance.
    """
    Y, N = cfg.years, cfg.n_sims
    if Y < 1 or N < 1:
        raise ValueError("Years and number of simulations must be positive.")
    portfolio = _portfolio_returns(market["returns_annual"], cfg.weights)
    inflation = market.get("inflation_annual") if use_inflation else None
    rates = None
    if inflation is not None and not inflation.empty:
        inflation = inflation.reindex(portfolio.index).dropna()
        if not np.isfinite(inflation).all() or (inflation <= -1).any():
            raise ValueError("Inflation must be finite and above -100%.")
        portfolio = portfolio.loc[inflation.index]
        rates = inflation.to_numpy()
    if portfolio.empty:
        raise ValueError("No complete historical years for these inputs.")
    returns = portfolio.to_numpy()
    years = portfolio.index.to_numpy()
    rng = np.random.default_rng(cfg.seed)
    contributions = pd.Series(dtype=float) if contributions_by_year is None else contributions_by_year
    deposits = contributions.reindex(range(Y)).fillna(0).to_numpy(dtype=float)
    nominal = np.empty((Y + 1, N))
    nominal[0] = cfg.initial_balance
    real = None
    if rates is not None:
        real = np.empty_like(nominal)
        real[0] = nominal[0]
        price_index = np.ones(N)

    for t, rows in enumerate(_draw_years(years, cfg, rng)):
        # Beginning-of-year deposits earn the entire year's return.
        nominal[t + 1] = (nominal[t] + deposits[t]) * (1 + returns[rows])
        if real is not None:
            # Use the same historical year for both sides of the real return.
            price_index *= 1 + rates[rows]
            real[t + 1] = nominal[t + 1] / price_index

    def percentiles(paths):
        levels = [5, 25, 50, 75, 95]
        return pd.DataFrame(
            np.percentile(paths, levels, axis=1).T,
            index=pd.RangeIndex(Y + 1, name="Year"),
            columns=[f"p{level}" for level in levels],
        )

    return {
        "nominal_paths": nominal,
        "percentiles_nominal": percentiles(nominal),
        "real_paths": real,
        "percentiles_real": percentiles(real) if real is not None else None,
        "history_years": years.tolist(),
    }
