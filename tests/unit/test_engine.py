import logging
import time
import unittest
from unittest.mock import patch

from floatcsep.infrastructure.engine import Task, TaskGraph, Profiler, fmt_wall


def ok(x=None):
    return x


def boom():
    raise RuntimeError("boom")


def interrupt():
    raise KeyboardInterrupt


class TestTask(unittest.TestCase):

    def test_key_and_run(self):
        t = Task("forecast", ok, model="m", window="w1", kwargs={"x": 10})
        self.assertEqual(t.key, ("forecast", "m", "w1", None))
        self.assertEqual(t.run(), 10)

    def test_str(self):
        t = Task("evaluation", ok, model="m", window="w1", test="N-test")
        self.assertEqual(str(t), "evaluation m w1 N-test")


class TestTaskGraph(unittest.TestCase):

    def test_add(self):
        g = TaskGraph()
        a = g.add(Task("test_catalog", ok, window="w1"))
        g.add(Task("forecast", ok, model="m", window="w1"), [a.key, a.key])
        self.assertEqual(g.ntasks, 2)
        self.assertEqual(g.deps[("forecast", "m", "w1", None)], [a.key])

    def test_add_duplicate_raises(self):
        g = TaskGraph()
        g.add(Task("test_catalog", ok, window="w1"))
        with self.assertRaises(KeyError):
            g.add(Task("test_catalog", ok, window="w1"))

    def test_add_unknown_dependency_raises(self):
        g = TaskGraph()
        with self.assertRaisesRegex(KeyError, "unknown"):
            g.add(Task("forecast", ok, model="m", window="w1"), [("test_catalog", None, "w1", None)])

    def test_parallel_concurrency(self):
        g = TaskGraph()
        for i in range(6):
            g.add(Task("other", time.sleep, window=str(i), kwargs={"secs": 0.2}))
        t0 = time.perf_counter()
        g.run_parallel(max_workers=6)
        self.assertLess(time.perf_counter() - t0, 0.8)

    def test_parallel_runs_dependency_first(self):
        calls = []
        g = TaskGraph()
        a = g.add(Task("test_catalog", lambda: calls.append("a"), window="w1"))
        g.add(Task("forecast", lambda: calls.append("b"), model="m", window="w1"), [a.key])
        g.run_parallel(max_workers=2)
        self.assertEqual(calls, ["a", "b"])


class TestFailureHandling(unittest.TestCase):

    def build(self):
        self.calls = []
        g = TaskGraph()
        bad = g.add(Task("forecast", boom, model="bad", window="w1"))
        g.add(
            Task("evaluation", lambda: self.calls.append("child"), "bad", "w1", "T"), [bad.key]
        )
        g.add(Task("forecast", lambda: self.calls.append("other"), model="good", window="w2"))
        return g

    def check(self, g):
        fail, child, other = g.tasks
        self.assertIsInstance(g.failed[fail], RuntimeError)
        self.assertIn("skipped", g.failed[child])
        self.assertNotIn(other, g.failed)
        self.assertEqual(self.calls, ["other"])

    def test_sequential(self):
        g = self.build()
        g.run()
        self.check(g)

    def test_parallel(self):
        g = self.build()
        g.run_parallel(max_workers=1)
        self.check(g)


class TestInterrupt(unittest.TestCase):

    @patch("floatcsep.infrastructure.engine.os._exit")
    @patch("floatcsep.infrastructure.engine.DockerManager.kill_containers")
    def test_sequential(self, mock_kill, mock_exit):
        g = TaskGraph()
        g.add(Task("other", interrupt))
        g.run()
        mock_kill.assert_called_once_with(label_key="model_timewindow")
        self.assertEqual(mock_exit.call_args[0][0], 130)

    @patch("floatcsep.infrastructure.engine.os._exit")
    @patch("floatcsep.infrastructure.engine.DockerManager.kill_containers")
    def test_parallel(self, mock_kill, mock_exit):
        g = TaskGraph()
        g.add(Task("other", interrupt))
        g.run_parallel(max_workers=1)
        mock_kill.assert_called_once_with(label_key="model_timewindow")
        self.assertEqual(mock_exit.call_args[0][0], 130)


class TestProfiler(unittest.TestCase):

    def test_groups(self):
        self.assertEqual(Profiler.group_for(Task("forecast", ok, model="STEP")), "Forecasts / STEP")
        self.assertEqual(Profiler.group_for(Task("input_catalog", ok)), "Catalogs")
        self.assertEqual(Profiler.group_for(Task("evaluation", ok)), "Evaluations")
        self.assertEqual(Profiler.group_for(Task("other", ok)), "Other")

    def test_debug_breakdown(self):
        logger = logging.getLogger("floatLogger")
        old = logger.level
        logger.setLevel(logging.DEBUG)
        try:
            g = TaskGraph()
            g.add(Task("test_catalog", ok))
            g.add(Task("forecast", ok, model="STEP"))
            g.run()
        finally:
            logger.setLevel(old)


class TestFmtWall(unittest.TestCase):

    def test_fmt_wall(self):
        self.assertIn("5.00s", fmt_wall(5.0))
        self.assertIn("1m", fmt_wall(75.0))
        self.assertIn("1h", fmt_wall(3700.0))


if __name__ == "__main__":
    unittest.main()
