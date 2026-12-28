import unittest

import numpy as np
import pandas as pd

from Sim import PortfolioConfig, load_market_inputs, simulate_portfolio


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.market = {"returns_annual": pd.DataFrame(
            {"A": [.10, .20, .30, .40]}, index=[2018, 2019, 2020, 2021]
        )}
        self.cfg = PortfolioConfig({"A": 1}, years=5, n_sims=40, initial_balance=100,
                                   sampling="block", block_size=3)

    def test_blocks_run_down_columns_including_partial_last_block(self):
        paths = simulate_portfolio(self.market, self.cfg)["nominal_paths"]
        returns = paths[1:] / paths[:-1] - 1
        for i in [1, 2, 4]:
            np.testing.assert_allclose(returns[i] - returns[i - 1], .10)
        self.assertGreater(np.ptp(returns[0]), 0)

    def test_matching_inflation_cancels_returns(self):
        self.market["inflation_annual"] = self.market["returns_annual"]["A"].iloc[::-1]
        for mode in ("iid", "block"):
            self.cfg.sampling = mode
            result = simulate_portfolio(self.market, self.cfg)
            np.testing.assert_allclose(result["real_paths"], 100)

    def test_missing_asset_does_not_bridge_gap(self):
        self.market["returns_annual"]["B"] = [.1, np.nan, .1, .1]
        self.cfg.weights["B"] = 1
        with self.assertRaises(ValueError):
            simulate_portfolio(self.market, self.cfg)
        self.cfg.block_size = 2
        result = simulate_portfolio(self.market, self.cfg)
        np.testing.assert_allclose(result["nominal_paths"][1], 120)

    def test_deposit_timing_and_percentiles(self):
        self.cfg.block_size = 4
        result = simulate_portfolio(self.market, self.cfg, pd.Series([10, 20]))
        np.testing.assert_allclose(result["percentiles_nominal"].iloc[:3, 2], [100, 121, 169.2])
        self.assertIsNone(result["real_paths"])

    def test_bad_block_lengths(self):
        for length in (0, 5):
            self.cfg.block_size = length
            with self.assertRaises(ValueError):
                simulate_portfolio(self.market, self.cfg)

    def test_reproducible_without_changing_global_state(self):
        state = np.random.get_state()
        a = simulate_portfolio(self.market, self.cfg)
        b = simulate_portfolio(self.market, self.cfg)
        np.testing.assert_array_equal(a["nominal_paths"], b["nominal_paths"])
        np.testing.assert_equal(state, np.random.get_state())

    def test_partial_year_in_workbook(self):
        from io import BytesIO

        book = BytesIO()
        dates = pd.date_range("2023-01-01", periods=20, freq="MS")
        with pd.ExcelWriter(book, engine="openpyxl") as writer:
            pd.DataFrame({"A": [.1, .2]}, index=[2023, 2024]).to_excel(
                writer, sheet_name="Returns_Annual")
            pd.DataFrame({"A": .01}, index=dates).to_excel(
                writer, sheet_name="Returns_Monthly")
        self.assertEqual(list(load_market_inputs(book)["returns_annual"].index), [2023])
