import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from history_db import PROXIES, build_database, download_proxies, read_window


class HistoryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / "test.sqlite3"
        build_database(self.db)

    def test_common_coverage_and_stress_years(self):
        real = read_window("proxy", db=self.db)
        nominal = read_window("proxy", db=self.db, real=False)["returns_annual"]
        self.assertEqual(nominal.index.min(), 1928)
        self.assertGreaterEqual(len(nominal), 98)
        self.assertGreaterEqual(len(real["returns_annual"]), 77)
        self.assertTrue(real["returns_annual"].index.equals(real["inflation_annual"].index))
        self.assertAlmostEqual(nominal.loc[1974, "SP500"], -.259)
        self.assertAlmostEqual(nominal.loc[2008, "UST10"], .201)
        self.assertAlmostEqual(nominal.loc[2022, "UST10"], -.1783)

    def test_inclusive_range_and_source_separation(self):
        years = read_window("proxy", 2007, 2009, db=self.db)["returns_annual"]
        self.assertEqual(list(years.index), [2007, 2008, 2009])
        self.assertEqual(set(years.columns), {"SP500", "UST10"})
        with self.assertRaises(ValueError):
            read_window("etf", 2007, 2009, db=self.db)
        with self.assertRaises(ValueError):
            read_window("proxy", 1928, 1939, db=self.db)

    def test_failed_refresh_rolls_back(self):
        bad = self.db.with_suffix(".csv")
        frame = pd.read_csv(PROXIES)
        frame.loc[3, "SP500"] = -36.55
        frame.to_csv(bad, index=False)
        before = read_window("proxy", db=self.db)["returns_annual"]
        with self.assertRaises(ValueError):
            build_database(self.db, proxies=bad)
        pd.testing.assert_frame_equal(before, read_window("proxy", db=self.db)["returns_annual"])

    def test_import_reads_annual_percentages(self):
        header = "<tr><td>Year</td><td>S&amp;P 500</td><td></td><td></td><td>US T. Bond (10-year)</td></tr>"
        rows = "".join(f"<tr><td>{year}</td><td>-4.1%</td><td></td><td></td><td>2%</td></tr>"
                       for year in range(1928, 2026))
        tables = pd.read_html(StringIO(f"<table>{header}{rows}</table>"), flavor="lxml")
        with patch("history_db.pd.read_html", return_value=tables):
            data = download_proxies()
        self.assertAlmostEqual(data.loc[2001, "SP500"], -0.041)
        self.assertAlmostEqual(data.loc[2001, "UST10"], 0.02)
