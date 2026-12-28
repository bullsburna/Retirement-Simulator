"""Compare peak traced allocations and verify the displayed values are identical."""
from time import perf_counter
import tracemalloc

import pandas as pd

from history_db import build_database, read_window
from Sim import PortfolioConfig, Spending, simulate_portfolio


def measure(market, keep):
    cfg = PortfolioConfig({"SP500": 1, "UST10": 1}, 35, n_sims=50000)
    deposits = pd.Series([5000] * 5 + [10000] * 30)
    tracemalloc.start()
    start = perf_counter()
    result = simulate_portfolio(market, cfg, deposits, spending=Spending(30, 25000),
                                keep_paths=keep)
    elapsed = perf_counter() - start
    peak = tracemalloc.get_traced_memory()[1] / 1024**2
    tracemalloc.stop()
    print(f"keep_paths={keep}: {peak:.1f} MiB peak traced, {elapsed:.3f} s")
    return result["percentiles_real"], result["percentiles_nominal"], result["funded"]


if __name__ == "__main__":
    build_database()
    market = read_window("proxy", 1948, 2024)
    full = measure(market, True)
    summary = measure(market, False)
    for expected, observed in zip(full, summary):
        assert expected.equals(observed), "Summary differs from full simulation"
