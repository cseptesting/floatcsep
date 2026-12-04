import time
import unittest
import logging

from floatcsep.infrastructure.engine import TaskGraph, Task


class CatalogRepository:
    def __init__(self):
        self.name = "CatRepo"
        self.calls = []

    def set_test_cats(self, tstring):
        self.calls.append(("set_test_cats", tstring))
        time.sleep(0.01)
        return "ok"


class Model:
    def __init__(self, name="Dummy"):
        self.name = name
        self.calls = []

    def create_forecast(self, tstring, force=False):
        self.calls.append(("create_forecast", tstring, force))
        time.sleep(0.01)
        return "fc-ok"


class TestEngineModelIntegration(unittest.TestCase):
    def setUp(self):
        self.logger = logging.getLogger("floatLogger")
        self._old = self.logger.level
        self.logger.setLevel(logging.DEBUG)

    def tearDown(self):
        self.logger.setLevel(self._old)

    def test_serial_with_dependency(self):
        cat = CatalogRepository()
        mdl = Model("Dummy")

        g = TaskGraph()
        t_cat = g.add(Task("test_catalog", cat.set_test_cats, window="W1", kwargs={"tstring": "W1"}))
        g.add(
            Task(
                "forecast",
                mdl.create_forecast,
                model=mdl.name,
                window="W1",
                kwargs={"tstring": "W1", "force": False},
            ),
            [t_cat.key],
        )

        g.run()

        self.assertIn(("set_test_cats", "W1"), cat.calls)
        self.assertIn(("create_forecast", "W1", False), mdl.calls)

    def test_parallel_dependency_and_profiler_groups(self):
        cat = CatalogRepository()
        mdl = Model("STEP")

        g = TaskGraph()
        t_cat = g.add(Task("test_catalog", cat.set_test_cats, window="W2", kwargs={"tstring": "W2"}))
        g.add(
            Task(
                "forecast",
                mdl.create_forecast,
                model=mdl.name,
                window="W2",
                kwargs={"tstring": "W2", "force": True},
            ),
            [t_cat.key],
        )

        g.run_parallel(max_workers=2)

        self.assertIn(("set_test_cats", "W2"), cat.calls)
        self.assertIn(("create_forecast", "W2", True), mdl.calls)
