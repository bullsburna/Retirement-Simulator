import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from analysis_tools import backtest, compare
from Sim import PortfolioConfig, Spending, simulate_portfolio


def history(values, inflation=0.0):
    years = range(2000, 2000 + len(values))
    return {"returns_annual": pd.DataFrame({"A": values}, index=years),
            "inflation_annual": pd.Series(inflation, index=years)}


class WithdrawalTests(unittest.TestCase):
    def setUp(self):
        self.cfg = PortfolioConfig({"A": 1}, 0, n_sims=100, initial_balance=100)

    def test_exact_last_payment_is_funded(self):
        result = simulate_portfolio(history([0]), self.cfg, spending=Spending(2, 50))
        self.assertEqual(result["success"], 1)
        np.testing.assert_array_equal(result["nominal_paths"][-1], 0)

    def test_missed_payment_is_absorbing(self):
        result = simulate_portfolio(history([0]), self.cfg, spending=Spending(4, 40))
        self.assertEqual(result["success"], 0)
        np.testing.assert_array_equal(result["first_shortfall"], 3)
        np.testing.assert_array_equal(result["funded"], [1, 1, 1, 0, 0])
        self.assertEqual(result["real_paths"].min(), 0)

    def test_spending_uses_prior_prices_through_accumulation(self):
        result = simulate_portfolio(history([0], .1), replace(self.cfg, years=1),
                                    pd.Series([10]), spending=Spending(2, 30))
        np.testing.assert_allclose(result["nominal_paths"][:, 0], [100, 110, 77, 40.7])
        self.assertAlmostEqual(result["real_paths"][-1, 0], 40.7 / 1.1**3)

    def test_nominal_and_start_of_year_timing(self):
        result = simulate_portfolio(history([.1], .5), self.cfg, use_inflation=False,
                                    spending=Spending(2, 20))
        np.testing.assert_allclose(result["nominal_paths"][:, 0], [100, 88, 74.8])
        self.assertIsNone(result["real_paths"])

    def test_sequence_risk(self):
        cfg = replace(self.cfg, sampling="block", block_size=2)
        def run(values):
            return simulate_portfolio(history(values), cfg, spending=Spending(2, 40))["success"]
        self.assertEqual(run([-.5, 1]), 0)
        self.assertEqual(run([1, -.5]), 1)

    def test_bad_cash_flows(self):
        for value in [-1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                simulate_portfolio(history([0]), self.cfg, spending=Spending(5, value))
            with self.assertRaises(ValueError):
                simulate_portfolio(history([0]), replace(self.cfg, years=1), pd.Series([value]))

    def test_summary_matches_full_paths(self):
        for mode in ("iid", "block"):
            cfg = replace(self.cfg, years=4, sampling=mode)
            data = history([-.4, .5, .1, .2], [.03, -.01, .05, .04])
            full = simulate_portfolio(data, cfg, spending=Spending(6, 20))
            summary = simulate_portfolio(data, cfg, spending=Spending(6, 20), keep_paths=False)
            for unit in ("real", "nominal"):
                self.assertIsNone(summary[unit + "_paths"])
                expected = np.percentile(full[unit + "_paths"], [5, 25, 50, 75, 95], axis=1)
                np.testing.assert_allclose(summary["percentiles_" + unit], expected.T)
            np.testing.assert_array_equal(summary["first_shortfall"], full["first_shortfall"])


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.cfg = PortfolioConfig({"A": 1}, 3, n_sims=500, initial_balance=50)

    def test_no_future_leakage(self):
        first = backtest(history([0] * 8), self.cfg, horizon=2, minimum=4)
        shock = backtest(history([0] * 4 + [-.5] + [0] * 3), self.cfg, horizon=2, minimum=4)
        self.assertEqual(len(shock), 3)
        self.assertEqual(shock.iloc[0].train_end, 2003)
        self.assertEqual(shock.iloc[0].end, 2005)
        self.assertEqual(first.iloc[0].p50, shock.iloc[0].p50)
        self.assertEqual(shock.iloc[0].actual, 50)
        self.assertFalse(shock.iloc[0].covered)
        self.assertEqual(shock.iloc[0].absolute_error, 50)

    def test_real_validation_with_blocks(self):
        scores = backtest(history([.1] * 6, .1), replace(self.cfg, sampling="block"),
                          horizon=2, minimum=4)
        self.assertEqual(len(scores), 1)
        self.assertEqual(scores.iloc[0].actual, 100)
        self.assertTrue(scores.covered.all())

    def test_reject_short_or_gapped_history(self):
        with self.assertRaises(ValueError):
            backtest(history([0] * 13), self.cfg)
        data = history([0] * 26)
        data["returns_annual"].loc[2005, "A"] = np.nan
        with self.assertRaises(ValueError):
            backtest(data, self.cfg)

    def test_paired_comparison_and_monotonicity(self):
        data = history([-.3, .08, .2, .4], .03)
        deposits = pd.Series([10, 20, 30])
        plan = Spending(6, 25)
        base = simulate_portfolio(data, self.cfg, deposits, spending=plan)
        scores = compare(data, self.cfg, deposits, plan, True)
        self.assertEqual(scores.success[0], base["success"])
        self.assertTrue(scores.change_pp[[1, 4]].le(0).all())
        self.assertTrue(scores.change_pp[[2, 3]].ge(0).all())
        self.assertEqual(scores.median_at_retirement[[0, 3, 4]].nunique(), 1)
