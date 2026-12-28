import unittest

from streamlit.testing.v1 import AppTest


class AdvancedUI(unittest.TestCase):
    def test_mode_and_invalidation(self):
        app = AppTest.from_file("../app.py", default_timeout=45).run()
        app.toggle[0].set_value(True).run()
        self.assertFalse(app.exception or app.error)
        app.button(key="run_advanced").click().run()
        self.assertFalse(app.exception or app.error)
        self.assertEqual(len(app.metric), 3)
        self.assertEqual(len(app.get("download_button")), 3)
        app.radio[0].set_value("Roth first").run()
        self.assertEqual(len(app.metric), 3)
        app.sidebar.number_input[0].set_value(31).run()
        self.assertEqual(len(app.metric), 0)
        app.toggle[0].set_value(False).run()
        self.assertEqual(len(app.metric), 3)
