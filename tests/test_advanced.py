import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from advanced.funds import catalog, common_market, lookup, stats, validate_custom
from advanced.plan import ACCOUNTS, ORDERS, Plan, project, schedule, settle
from advanced.taxes import income_tax, ordinary_tax, rmd_divisor
from history_db import build_database


class History(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_database()

    def test_overlap(self):
        data = catalog()
        self.assertEqual(len(data.columns), 30)
        for symbol in data:
            series = data[symbol].dropna()
            self.assertEqual(
                len(series), series.index.max() - series.index.min() + 1, symbol
            )
        long = common_market(data, ["SP500", "UST10"])["returns_annual"]
        short = common_market(data, ["VOO", "FXAIX"])["returns_annual"]
        self.assertGreater(len(long), len(short))
        self.assertTrue(np.isfinite(stats(short)).all().all())

    def test_csv(self):
        for values in [[0, 8], [-1, 0], [0, np.nan]]:
            with self.assertRaises(ValueError):
                validate_custom(
                    pd.DataFrame(
                        {"AAA": values}, index=pd.Index([2000, 2001], name="year")
                    )
                )

    @patch("yfinance.Ticker")
    def test_lookup(self, ticker):
        dates = pd.date_range("2010-12-01", "2013-11-01", freq="MS")
        ticker.return_value.history.return_value = pd.DataFrame(
            {"Close": 100 * 1.1 ** (dates.year - 2010)}, index=dates
        )
        data = lookup("CUSTOM")
        self.assertEqual(data.index.tolist(), [2011, 2012])
        np.testing.assert_allclose(data.CUSTOM, 0.1)


class Calculations(unittest.TestCase):
    def test_tax(self):
        self.assertEqual(ordinary_tax(12400), 1240)
        self.assertEqual(ordinary_tax(50400), 5800)
        self.assertEqual(income_tax(16100, 59450, 0, 0), 1500)
        self.assertEqual(income_tax(0, 0, 18000, 0), 0)
        self.assertEqual(income_tax(90000, 0, 10000, 0), ordinary_tax(82400))
        self.assertEqual(income_tax(26100, 0, 0, 0.05), 1500)

    def test_limits(self):
        s = schedule(Plan(age=60, salary=200000, growth=0), [0.2, 0.1, 0.1, 0.1, 0], [])
        self.assertEqual(s.iloc[0][ACCOUNTS[0]], 35750)
        self.assertEqual(s.iloc[1][ACCOUNTS[1]], 11250)
        self.assertEqual(s.iloc[1].match, 6000)
        self.assertEqual(s.iloc[1][ACCOUNTS[3]], 0)
        self.assertGreater(s.iloc[1].unallocated, 0)
        s = schedule(Plan(salary=70000), [0.05, 0, 0.08, 0.08, 0], [])
        self.assertEqual(s.iloc[0][list(ACCOUNTS[2:4])].sum(), 7500)

    def test_life_events(self):
        s = schedule(
            Plan(growth=0),
            [0] * 5,
            [
                ("Career break", 31, 2, 0),
                ("Promotion %", 33, 1, 25),
                ("Saving rate change (pp)", 34, 1, 5),
                ("Other taxable income", 65, 2, 20000),
                ("Spending change", 66, 1, -5000),
            ],
        )
        self.assertEqual(s.loc[31].salary, 0)
        self.assertEqual(s.loc[34, ACCOUNTS[0]], 5000)
        self.assertEqual(s.loc[66].spending, 40000)
        self.assertEqual(s.loc[67].other, 0)
        with self.assertRaises(ValueError):
            schedule(Plan(), [0] * 5, [("Promotion %", 66, 1, 5)])

    def test_basis_and_penalty(self):
        bal = np.array([[50000, 0, 0, 50000, 50000]], float).T
        basis = np.array([[0, 20000, 25000]], float).T
        ordinary = np.zeros(1)
        gains = np.zeros(1)
        tax, penalty, sales, short = settle(
            bal, basis, ORDERS["Brokerage first"], 45, 60000, ordinary, gains, 0, 0
        )
        self.assertAlmostEqual(gains[0], 25000)
        self.assertEqual(basis[2, 0], 0)
        self.assertAlmostEqual(sales[0] - tax[0], 60000, places=2)
        self.assertAlmostEqual(penalty[0], 0.1 * ordinary[0])
        self.assertFalse(short[0])

    def flat(self, plan, balances, events=(), strategy="Brokerage first"):
        market = {
            "returns_annual": pd.DataFrame({"A": [0.0, 0.0]}),
            "inflation_annual": pd.Series([0.0, 0.0]),
        }
        return project(
            plan,
            schedule(plan, [0] * 5, events),
            balances,
            [0] * 3,
            [{"A": 1}] * 5,
            market,
            strategy,
        )

    def test_shortfall_persists(self):
        rows, result = self.flat(
            Plan(age=64, retire=65, end=68, social=50000),
            [0] * 5,
            [("One-time cost", 64, 1, 1)],
        )
        self.assertEqual(result["Funded"], 0)
        self.assertGreater(rows.loc[67, "p50"], 0)

    def test_rmd_and_conversion(self):
        self.assertIsNone(rmd_divisor(73, 30))
        self.assertEqual(rmd_divisor(73, 68), 26.5)
        rows, _ = self.flat(
            Plan(
                age=75,
                retire=75,
                end=76,
                budget=0,
                social=0,
                conversion=30000,
                convert_until=75,
            ),
            [0, 0, 24600, 0, 0],
        )
        self.assertAlmostEqual(rows.iloc[0].RMD, 1000)
        self.assertEqual(rows.iloc[0].Converted, 23600)

    def test_paired_orders(self):
        plan = Plan(age=64, retire=65, end=66, budget=50000)
        results = [
            self.flat(plan, [100000, 0, 0, 100000, 0], strategy=k)[1] for k in ORDERS
        ]
        self.assertEqual(len({r["At retirement"] for r in results}), 1)
        self.assertGreater(results[1]["Retirement tax"], results[2]["Retirement tax"])
        self.assertLess(results[1]["After tax"], results[1]["At retirement"])
