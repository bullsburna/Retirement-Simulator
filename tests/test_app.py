import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_bundled_data_in_both_modes(self):
        script = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(script), default_timeout=30).run()
        for mode in ("iid", "block"):
            with self.subTest(mode=mode):
                app.selectbox[0].select(mode)
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.get("plotly_chart")), 2)
                self.assertEqual(len(app.get("download_button")), 2)

    def test_historical_window(self):
        script = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(script), default_timeout=30).run()
        app.radio[0].set_value("proxy").run()
        app.slider[1].set_range(1970, 2009).run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("1970–2009" in item.value for item in app.caption))
        self.assertEqual(len(app.get("plotly_chart")), 2)
