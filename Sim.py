from __future__ import annotations
from dataclasses import dataclass, replace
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


@dataclass(frozen=True)
class Spending:
    """Annual budget in starting-year dollars, or fixed dollars without CPI."""
    years: int = 0
    annual: float = 0.0


def aligned_history(market, weights, use_inflation):
    """Use identical calendar years for portfolio growth and purchasing power."""
    portfolio = _portfolio_returns(market["returns_annual"], weights)
    if (portfolio < -1).any():
        raise ValueError("Annual portfolio loss cannot exceed 100%.")
    inflation = market.get("inflation_annual") if use_inflation else None
    if inflation is not None and not inflation.empty:
        inflation = inflation.reindex(portfolio.index).dropna()
        if not np.isfinite(inflation).all() or (inflation <= -1).any():
            raise ValueError("Inflation must be finite and above -100%.")
        portfolio = portfolio.loc[inflation.index]
    else:
        inflation = None
    if portfolio.empty:
        raise ValueError("No complete historical years for these inputs.")
    return portfolio, inflation


LEVELS = [5, 25, 50, 75, 95]


def simulate_portfolio(
    market: dict,
    cfg: PortfolioConfig,
    contributions_by_year: Optional[pd.Series] = None,
    use_inflation: bool = True,
    *,
    spending: Spending = Spending(),
    keep_paths: bool = True,
    endpoints_only: bool = False,
) -> dict:
    """Simulate accumulation followed by withdrawals on uninterrupted market paths.

    Year zero holds the initial balance. Row cfg.years is the retirement boundary,
    immediately before the first withdrawal. Disable path retention for dashboards.
    """
    total = cfg.years + spending.years
    if cfg.years < 0 or spending.years < 0 or total < 1 or cfg.n_sims < 1:
        raise ValueError("Provide at least one year and one simulation.")
    if spending.years == 0 and spending.annual:
        raise ValueError("A withdrawal requires retirement years.")
    cash = np.array([cfg.initial_balance, spending.annual])
    if not np.isfinite(cash).all() or (cash < 0).any():
        raise ValueError("Balances and spending must be finite and nonnegative.")
    portfolio, inflation = aligned_history(market, cfg.weights, use_inflation)
    rates = None if inflation is None else inflation.to_numpy()
    returns = portfolio.to_numpy()
    years = portfolio.index.to_numpy()
    schedule = pd.Series(dtype=float) if contributions_by_year is None else contributions_by_year
    deposits = schedule.reindex(range(cfg.years), fill_value=0).to_numpy(dtype=float)
    if not np.isfinite(deposits).all() or (deposits < 0).any():
        raise ValueError("Deposits must be finite and nonnegative.")

    n = cfg.n_sims
    balance = np.full(n, cfg.initial_balance, dtype=float)
    prices = np.ones(n)
    missed = np.zeros(n, dtype=np.int32)
    nominal = np.empty((total + 1, n)) if keep_paths else None
    real = np.empty_like(nominal) if keep_paths and rates is not None else None
    nominal_q, real_q, funded = {}, {}, {}

    def record(t):
        if keep_paths:
            nominal[t] = balance
            if real is not None:
                real[t] = balance / prices
        if t >= cfg.years:
            funded[t - cfg.years] = float(np.mean(missed == 0))
        if endpoints_only and t not in (cfg.years, total):
            return
        nominal_q[t] = np.percentile(balance, LEVELS)
        if rates is not None:
            real_q[t] = np.percentile(balance / prices, LEVELS)

    record(0)
    rng = np.random.default_rng(cfg.seed)
    draws = _draw_years(years, replace(cfg, years=total), rng)
    for t, rows in enumerate(draws):
        if t < cfg.years:
            balance += deposits[t]
        else:
            # Today's payment uses prices through the previous year only.
            due = spending.annual * prices
            short = (balance < due) & ~np.isclose(balance, due, rtol=1e-12, atol=1e-9)
            missed[(missed == 0) & short] = t - cfg.years + 1
            np.maximum(balance - due, 0, out=balance)
        balance *= 1 + returns[rows]
        if rates is not None:
            prices *= 1 + rates[rows]
        record(t + 1)

    def table(values):
        frame = pd.DataFrame.from_dict(values, orient="index", columns=[f"p{x}" for x in LEVELS])
        return frame.rename_axis("Year")

    return {
        "nominal_paths": nominal,
        "percentiles_nominal": table(nominal_q),
        "real_paths": real,
        "percentiles_real": table(real_q) if real_q else None,
        "history_years": years.tolist(),
        "funded": pd.Series(funded, name="fully_funded").rename_axis("retirement_year"),
        "first_shortfall": missed,
        "success": funded[spending.years] if spending.years else None,
    }
