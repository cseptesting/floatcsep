import logging
import time
import unittest
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from floatcsep.infrastructure.engine import Task, TaskGraph, Profiler, fmt_wall


class Funcs(dict):
    """Maps task keys to callables, and runs a task by its key (the test's ``execute``)."""

    def add(self, graph, fn, *args, deps=(), **kwargs):
        task = graph.add(Task(*args, **kwargs), deps)
        self[task.key] = fn
        return task

    def __call__(self, task):
        return self[task.key]()


def boom():
    raise RuntimeError("boom")


def interrupt():
    raise KeyboardInterrupt


def square(task):
    return task.kwargs["x"] ** 2


class TestTask(unittest.TestCase):

    def test_key_and_str(self):
        t = Task("evaluation", model="m", window="w1", test="N-test", kwargs={"seed": 1})
        self.assertEqual(t.key, ("evaluation", "m", "w1", "N-test"))
        self.assertEqual(str(t), "evaluation m w1 N-test")


class TestTaskGraph(unittest.TestCase):

    def test_add(self):
        g = TaskGraph()
        a = g.add(Task("test_catalog", window="w1"))
        g.add(Task("forecast", model="m", window="w1"), [a.key, a.key])
        self.assertEqual(g.ntasks, 2)
        self.assertEqual(g.deps[("forecast", "m", "w1", None)], [a.key])

    def test_add_duplicate_raises(self):
        g = TaskGraph()
        g.add(Task("test_catalog", window="w1"))
        with self.assertRaises(KeyError):
            g.add(Task("test_catalog", window="w1"))

    def test_add_unknown_dependency_raises(self):
        g = TaskGraph()
        with self.assertRaisesRegex(KeyError, "unknown"):
            g.add(Task("forecast", model="m", window="w1"), [("test_catalog", None, "w1", None)])

    def test_parallel_concurrency(self):
        g, f = TaskGraph(), Funcs()
        for i in range(6):
            f.add(g, lambda: time.sleep(0.2), "other", window=str(i))
        t0 = time.perf_counter()
        g.run_parallel(f, max_workers=6)
        self.assertLess(time.perf_counter() - t0, 0.8)

    def test_parallel_runs_dependency_first(self):
        calls = []
        g, f = TaskGraph(), Funcs()
        a = f.add(g, lambda: calls.append("a"), "test_catalog", window="w1")
        f.add(g, lambda: calls.append("b"), "forecast", model="m", window="w1", deps=[a.key])
        g.run_parallel(f, max_workers=2)
        self.assertEqual(calls, ["a", "b"])

    def test_process_pool(self):
        g = TaskGraph()
        for x in range(4):
            g.add(Task("other", window=str(x), kwargs={"x": x}))
        with ProcessPoolExecutor(2) as pool:
            g.run_parallel(square, max_workers=2, pool=pool)
        self.assertEqual(g.failed, {})

    def test_resource_budget(self):
        live, peak = [0], [0]

        def work():
            live[0] += 1
            peak[0] = max(peak[0], live[0])
            time.sleep(0.05)
            live[0] -= 1

        g, f = TaskGraph(), Funcs()
        for i in range(4):
            f.add(g, work, "forecast", model=str(i), cpus=2)
        f.add(g, work, "forecast", model="big", cpus=8)
        g.run_parallel(f, max_workers=8, cpus=4)
        self.assertEqual(peak[0], 2)
        self.assertEqual(g.failed, {})


class TestAdaptiveDispatch(unittest.TestCase):

    def test_unknown_estimate_one_per_model(self):
        live, peak, per = [0], [0], {}

        def work(m):
            live[0] += 1
            per[m] = per.get(m, 0) + 1
            peak[0] = max(peak[0], live[0])
            self.assertEqual(per[m], 1)
            time.sleep(0.05)
            per[m] -= 1
            live[0] -= 1

        g, f = TaskGraph(), Funcs()
        for i in range(4):
            for w in range(3):
                f.add(g, lambda m=str(i): work(m), "forecast", model=str(i), window=str(w))
        g.run_parallel(f, max_workers=8, cpus=8, estimate=lambda t: None)
        self.assertEqual((peak[0], g.failed), (4, {}))

    def test_full_pool_does_not_rescan_ready(self):
        g, f = TaskGraph(), Funcs()
        for i in range(200):
            f.add(g, lambda: time.sleep(0.001), "evaluation", window=str(i))
        skip, calls = g._skip, []
        g._skip = lambda k: calls.append(k) or skip(k)
        g.run_parallel(f, max_workers=2, cpus=2)
        self.assertEqual((len(calls), g.failed), (200, {}))

    def peak(self, free):
        live, peak = [0], [0]

        def work():
            live[0] += 1
            peak[0] = max(peak[0], live[0])
            time.sleep(0.05)
            live[0] -= 1

        g, f = TaskGraph(), Funcs()
        for i in range(4):
            f.add(g, work, "forecast", model=str(i))
        with patch("floatcsep.infrastructure.engine.free_memory", return_value=free):
            g.run_parallel(f, max_workers=4, cpus=8, memory=10 << 30,
                           estimate=lambda t: (1, 4 << 30))
        return peak[0]

    def test_memory_budget(self):
        self.assertEqual(self.peak(free=100 << 30), 2)

    def test_free_memory_checked_live(self):
        self.assertEqual(self.peak(free=int(4.2 * 2**30)), 1)

    def test_out_of_memory_retried_alone(self):
        calls = []

        def oom():
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("[m] Container abc exited with code 137:\nKilled")

        g, f = TaskGraph(), Funcs()
        f.add(g, oom, "forecast", model="m")
        g.run_parallel(f, max_workers=2)
        self.assertEqual((len(calls), g.failed), (2, {}))


class TestFailureHandling(unittest.TestCase):

    def build(self):
        self.calls = []
        g, self.f = TaskGraph(), Funcs()
        bad = self.f.add(g, boom, "forecast", model="bad", window="w1")
        self.f.add(g, lambda: self.calls.append("child"), "evaluation", "bad", "w1", "T", deps=[bad.key])
        self.f.add(g, lambda: self.calls.append("other"), "forecast", model="good", window="w2")
        return g

    def check(self, g):
        fail, child, other = g.tasks
        self.assertIsInstance(g.failed[fail], RuntimeError)
        self.assertIn("skipped", g.failed[child])
        self.assertNotIn(other, g.failed)
        self.assertEqual(self.calls, ["other"])

    def test_sequential(self):
        g = self.build()
        g.run(self.f)
        self.check(g)

    def test_parallel(self):
        g = self.build()
        g.run_parallel(self.f, max_workers=1)
        self.check(g)


class TestInterrupt(unittest.TestCase):

    @patch("floatcsep.infrastructure.engine.os._exit")
    @patch("floatcsep.infrastructure.engine.DockerManager.kill_containers")
    def test_sequential(self, mock_kill, mock_exit):
        g, f = TaskGraph(), Funcs()
        f.add(g, interrupt, "other")
        g.run(f)
        mock_kill.assert_called_once_with(label_key="model_timewindow")
        self.assertEqual(mock_exit.call_args[0][0], 130)

    @patch("floatcsep.infrastructure.engine.os._exit")
    @patch("floatcsep.infrastructure.engine.DockerManager.kill_containers")
    def test_parallel(self, mock_kill, mock_exit):
        g, f = TaskGraph(), Funcs()
        f.add(g, interrupt, "other")
        g.run_parallel(f, max_workers=1)
        mock_kill.assert_called_once_with(label_key="model_timewindow")
        self.assertEqual(mock_exit.call_args[0][0], 130)


class TestProfiler(unittest.TestCase):

    def test_groups(self):
        self.assertEqual(Profiler.group_for(Task("forecast", model="STEP")), "Forecasts / STEP")
        self.assertEqual(Profiler.group_for(Task("input_catalog")), "Catalogs")
        self.assertEqual(Profiler.group_for(Task("evaluation")), "Evaluations")
        self.assertEqual(Profiler.group_for(Task("other")), "Other")

    def test_debug_breakdown(self):
        logger = logging.getLogger("floatLogger")
        old = logger.level
        logger.setLevel(logging.DEBUG)
        try:
            g, f = TaskGraph(), Funcs()
            f.add(g, lambda: None, "test_catalog")
            f.add(g, lambda: None, "forecast", model="STEP")
            g.run(f)
        finally:
            logger.setLevel(old)


class TestFmtWall(unittest.TestCase):

    def test_fmt_wall(self):
        self.assertIn("5.00s", fmt_wall(5.0))
        self.assertIn("1m", fmt_wall(75.0))
        self.assertIn("1h", fmt_wall(3700.0))


if __name__ == "__main__":
    unittest.main()
