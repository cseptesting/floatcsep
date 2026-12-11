import unittest
from datetime import datetime

from floatcsep.utils.helpers import timewindow2str, str2timewindow, parse_bytes, task_seed


class TestWindowKeys(unittest.TestCase):

    def test_daily_keys_unchanged(self):
        w = [datetime(2020, 1, 1), datetime(2020, 1, 2)]
        self.assertEqual(timewindow2str(w), "2020-01-01_2020-01-02")
        self.assertEqual(list(str2timewindow("2020-01-01_2020-01-02")), w)

    def test_keys_with_hour(self):
        w = [datetime(2020, 1, 1, 12), datetime(2020, 1, 2, 12, 30)]
        key = timewindow2str(w)
        self.assertEqual(key, "2020-01-01T120000_2020-01-02T123000")
        self.assertEqual(list(str2timewindow(key)), w)
        self.assertEqual(timewindow2str([w, w]), [key, key])

    def test_start_at_midnight_keeps_date_keys(self):
        w = [datetime(2010, 1, 1), datetime(2011, 1, 1, 4, 48)]
        self.assertEqual(timewindow2str(w), "2010-01-01_2011-01-01")


class TestSmallHelpers(unittest.TestCase):

    def test_parse_bytes(self):
        self.assertEqual(parse_bytes("4g"), 4 << 30)
        self.assertEqual(parse_bytes("512MB"), 512 << 20)
        self.assertEqual(parse_bytes(None), 0)
        self.assertEqual(parse_bytes(100), 100)

    def test_task_seed(self):
        a = task_seed(23, ("forecast", "m", "w1", None))
        self.assertEqual(a, task_seed(23, ("forecast", "m", "w1", None)))
        self.assertNotEqual(a, task_seed(23, ("forecast", "m", "w2", None)))
        self.assertTrue(0 <= a < 2**32)
        for w in range(50):
            k = ("forecast", "m", f"w{w}", None)
            self.assertTrue(0 <= task_seed(23, k, bits=31) < 2**31)
            self.assertEqual(task_seed(23, k, bits=31), task_seed(23, k) % 2**31)


if __name__ == "__main__":
    unittest.main()


class TestSourceVersion(unittest.TestCase):

    def test_git_listed_files(self):
        import subprocess
        import tempfile
        from pathlib import Path

        from floatcsep.utils.helpers import source_version

        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "init", "-q", tmp], check=True)
            model = Path(tmp, "model")
            model.mkdir()
            Path(model, "run.py").write_text("print(1)")
            Path(tmp, ".gitignore").write_text("store/\n")
            v0 = source_version(model)
            self.assertTrue(v0.startswith("git:"))
            Path(model, "forecasts").mkdir()
            Path(model, "forecasts", "f.csv").write_text("x")
            Path(model, "store").mkdir()
            Path(model, "store", "cache").write_text("x")
            Path(tmp, "other.py").write_text("x")
            self.assertEqual(source_version(model), v0)
            Path(model, "run.py").write_text("print(2)")
            self.assertNotEqual(source_version(model), v0)
