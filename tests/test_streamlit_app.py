import unittest

from streamlit.testing.v1 import AppTest

from src.matching import ARTIFACT, METHODS
from src.rjdb import ROOT


class AppTests(unittest.TestCase):
    def open(self):
        return AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()

    def enter_jobs(self, app):
        app.text_area[1].input("Python data engineer\nBuild SQL pipelines.\n---\nGarden manager\nGrow plants.")

    def test_empty_input(self):
        app = self.open()
        app.button[0].click().run()
        self.assertTrue(app.error)
        self.assertFalse(app.exception)

    def test_pasted_resume_and_ranked_jobs(self):
        app = self.open()
        app.text_area[0].input("Experienced in Python data engineering and SQL pipelines.")
        self.enter_jobs(app)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[0].value["Job"].tolist(), [1, 2])

    def test_txt_upload_and_invalid_bytes(self):
        app = self.open()
        self.enter_jobs(app)
        app.file_uploader[0].set_value(("resume.txt", b"\xff", "text/plain"))
        app.button[0].click().run()
        self.assertIn("UTF-8", app.error[0].value)
        app.file_uploader[0].set_value(("resume.txt", b"Python and SQL pipelines.", "text/plain"))
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value), 2)

    @unittest.skipUnless(ARTIFACT.is_file(), "Run the experiment first to test trained methods.")
    def test_all_methods_use_working_artifacts(self):
        for method in METHODS[1:]:
            with self.subTest(method=method):
                app = self.open()
                app.text_area[0].input("I design Python data pipelines and query databases with SQL.")
                self.enter_jobs(app)
                app.selectbox[0].set_value(method)
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertEqual(len(app.dataframe[0].value), 2)


if __name__ == "__main__":
    unittest.main()
