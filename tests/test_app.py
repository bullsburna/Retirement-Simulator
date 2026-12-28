import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_bundled_data_in_both_modes(self):
        script = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(script), default_timeout=30).run()
        for mode in ("iid", "block"):
            with self.subTest(mode=mode):
                app.sidebar.selectbox[0].select(mode)
                app.button(key="simulate").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.get("plotly_chart")), 2)
                self.assertEqual(len(app.get("download_button")), 2)

    def test_historical_window(self):
        script = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(script), default_timeout=30).run()
        app.sidebar.radio[0].set_value("proxy").run()
        app.sidebar.slider[1].set_range(1970, 2009).run()
        app.button(key="simulate").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("1970–2009" in item.value for item in app.caption))
        self.assertEqual(len(app.get("plotly_chart")), 2)

    def test_compare_and_backtest(self):
        script = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(script), default_timeout=30).run()
        app.sidebar.radio[0].set_value("proxy").run()
        app.button(key="compare").click().run()
        app.button(key="backtest").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("plotly_chart")), 4)
        self.assertEqual(len(app.get("download_button")), 4)
        app.sidebar.number_input[2].set_value(30000.0).run()
        self.assertEqual(len(app.get("download_button")), 2)

    def test_immediate_retirement_and_nominal_mode(self):
        script = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(script), default_timeout=30).run()
        app.sidebar.number_input[0].set_value(0)
        app.sidebar.checkbox[0].uncheck().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[2].value, "0.0%")
        self.assertEqual(len(app.get("download_button")), 1)
