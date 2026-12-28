"""Historical forecast diagnostics and paired retirement comparisons."""
from dataclasses import replace

import numpy as np
import pandas as pd

from Sim import _draw_years, aligned_history, simulate_portfolio


def backtest(market, cfg, real=True, *, horizon=5, minimum=20):
    """Forecast growth of $100 from each cutoff using only earlier annual observations."""
    returns, inflation = aligned_history(market, cfg.weights, real)
    if real and inflation is None:
        raise ValueError("Real validation needs inflation data.")
    if horizon < 1 or minimum < 2 or cfg.n_sims < 1:
        raise ValueError("Invalid horizon, minimum training history or simulation count.")
    if cfg.sampling == "block" and minimum <= cfg.block_size:
        raise ValueError("Training history must exceed block length.")
    years = returns.index.to_numpy()
    if not np.all(np.diff(years) == 1):
        raise ValueError("Backtesting needs consecutive calendar years.")
    if len(years) < minimum + horizon:
        raise ValueError(f"Need at least {minimum + horizon} years. Widen the window or choose long-run proxies.")
    growth = 1 + returns.to_numpy()
    if inflation is not None:
        growth /= 1 + inflation.to_numpy()
    rng = np.random.default_rng(cfg.seed)
    forecast = replace(cfg, years=horizon)
    scores = []
    for cut in range(minimum, len(years) - horizon + 1):
        wealth = np.full(cfg.n_sims, 100.0)
        for rows in _draw_years(years[:cut], forecast, rng):
            wealth *= growth[rows]
        low, median, high = np.percentile(wealth, [5, 50, 95])
        observed = 100 * np.prod(growth[cut:cut + horizon])
        scores.append({
            "train_end": years[cut - 1], "start": years[cut], "end": years[cut + horizon - 1],
            "p5": low, "p50": median, "p95": high, "actual": observed,
            "covered": low <= observed <= high, "absolute_error": abs(observed - median),
            "directional_error": median - observed,
        })
    return pd.DataFrame(scores)


def compare(market, cfg, deposits, spending, real, change=0.2):
    """Vary one assumption at a time with common random draws for all five runs."""
    if not 0 < change < 1 or cfg.seed is None or not spending.years:
        raise ValueError("Use a fixed seed, retirement years and a change between 0 and 1.")
    rows = []
    for name, deposit_factor, budget_factor in [
        ("Base plan", 1, 1),
        (f"Save {change:.0%} less", 1 - change, 1),
        (f"Save {change:.0%} more", 1 + change, 1),
        (f"Spend {change:.0%} less", 1, 1 - change),
        (f"Spend {change:.0%} more", 1, 1 + change),
    ]:
        plan = replace(spending, annual=spending.annual * budget_factor)
        result = simulate_portfolio(market, cfg, deposits * deposit_factor, real,
                                    spending=plan, keep_paths=False, endpoints_only=True)
        q = result["percentiles_real" if real else "percentiles_nominal"]
        if q is None:
            raise ValueError("Real comparisons need inflation data.")
        rows.append({
            "scenario": name, "total_deposits": deposits.sum() * deposit_factor,
            "budget": plan.annual, "median_at_retirement": q.loc[cfg.years, "p50"],
            "median_ending": q.iloc[-1].p50, "success": result["success"],
        })
    frame = pd.DataFrame(rows)
    frame["change_pp"] = 100 * (frame.success - frame.success.iloc[0])
    return frame
