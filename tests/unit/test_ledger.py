import tempfile
import unittest
from pathlib import Path

from floatcsep.infrastructure.engine import Task, TaskGraph
from floatcsep.infrastructure.ledger import Ledger


class TestLedger(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def writer(self, name, text):
        def f():
            self.calls.append(name)
            Path(self.root, name).write_text(text)
            return {"exit_code": 0} if name == "fc" else None

        return f

    def graph(self, cat="cat-1", spec=1, ledger=None, fail=False):
        g = TaskGraph(ledger=ledger or Ledger(self.root / "ledger.db", self.root))
        funcs = {}
        c = g.add(Task("test_catalog", window="w", always=True, outputs=[self.root / "cat"]))
        funcs[c.key] = self.writer("cat", cat)
        f = g.add(
            Task("forecast", model="m", window="w", spec={"p": spec}, outputs=[self.root / "fc"],
                 adopt=True)
        )
        funcs[f.key] = self.boom if fail else self.writer("fc", f"fc-{spec}")
        e = g.add(Task("evaluation", "m", "w", "N", outputs=[self.root / "res"]), [c.key, f.key])
        funcs[e.key] = self.writer("res", "res")

        def execute(task):
            return funcs[task.key]()

        g.run = lambda: TaskGraph.run(g, execute)
        g.run_parallel = lambda max_workers: TaskGraph.run_parallel(g, execute, max_workers)
        return g

    def boom(self):
        self.calls.append("fc")
        raise RuntimeError("model crashed")

    def test_skip_done_and_unchanged(self):
        self.graph().run()
        self.assertEqual(self.calls, ["cat", "fc", "res"])
        self.calls.clear()
        self.graph().run()
        self.assertEqual(self.calls, ["cat"])

    def test_changed_catalog_marks_evaluation_stale(self):
        self.graph().run()
        self.calls.clear()
        g = self.graph(cat="cat-2")
        g.run()
        self.assertEqual(self.calls, ["cat"])
        self.assertEqual(g.ledger.stale, [("evaluation", "m", "w", "N")])
        self.assertEqual(g.ledger.get(("evaluation", "m", "w", "N"))["status"], "stale")

    def test_rerun_stale(self):
        self.graph().run()
        self.calls.clear()
        ledger = Ledger(self.root / "ledger.db", self.root, rerun_stale=True)
        self.graph(spec=2, ledger=ledger).run()
        self.assertEqual(self.calls, ["cat", "fc", "res"])
        self.assertEqual(ledger.stale, [])
        self.assertEqual(ledger.get(("forecast", "m", "w", None))["status"], "done")

    def test_failed_is_recorded_and_rerun(self):
        g = self.graph(fail=True)
        g.run()
        row = g.ledger.get(("forecast", "m", "w", None))
        self.assertEqual(row["status"], "failed")
        self.assertIn("model crashed", row["error"])
        self.calls.clear()
        self.graph().run()
        self.assertEqual(self.calls, ["cat", "fc", "res"])

    def test_missing_output_reruns(self):
        self.graph().run()
        Path(self.root, "fc").unlink()
        self.calls.clear()
        self.graph().run()
        self.assertEqual(self.calls, ["cat", "fc"])

    def test_adopt_existing_forecast(self):
        Path(self.root, "fc").write_text("fc-1")
        g = self.graph()
        g.run()
        self.assertEqual(self.calls, ["cat", "res"])
        self.assertEqual(g.ledger.get(("forecast", "m", "w", None))["status"], "done")

    def test_force(self):
        self.graph().run()
        self.calls.clear()
        self.graph(ledger=Ledger(self.root / "ledger.db", self.root, force=True)).run()
        self.assertEqual(self.calls, ["cat", "fc", "res"])

    def test_row_fields(self):
        g = self.graph()
        g.run_parallel(max_workers=2)
        row = g.ledger.get(("forecast", "m", "w", None))
        self.assertEqual(row["outputs"][0][0], "fc")
        self.assertEqual(len(row["outputs"][0][3]), 64)
        self.assertIn("floatcsep", row["versions"])
        self.assertEqual(row["record"], '{"exit_code": 0}')
        self.assertTrue(row["host"])
        self.assertEqual(len(g.ledger.rows()), 3)

    def test_pending_runs_later(self):
        ledger = Ledger(self.root / "ledger.db", self.root)
        ledger.mark(("evaluation", "m", "w", "N"), "pending")
        self.assertEqual(ledger.get(("evaluation", "m", "w", "N"))["status"], "pending")
        self.graph(ledger=ledger).run()
        self.assertEqual(self.calls, ["cat", "fc", "res"])
        ledger.mark(("evaluation", "m", "w", "N"), "pending")
        self.assertEqual(ledger.get(("evaluation", "m", "w", "N"))["status"], "done")

    def test_run_records_and_rebuild(self):
        self.graph().run()
        rec = Path(self.root, ".fc.run.json")
        self.assertTrue(rec.exists())
        self.assertFalse(Path(self.root, ".cat.run.json").exists())
        self.assertTrue(Path(self.root, ".res.run.json").exists())
        Path(self.root, "ledger.db").unlink()
        ledger = Ledger(self.root / "ledger.db", self.root)
        self.assertEqual(ledger.rebuild([self.root]), 2)
        self.assertEqual(ledger.get(("forecast", "m", "w", None))["status"], "done")
        self.calls.clear()
        self.graph(ledger=ledger).run()
        self.assertEqual(self.calls, ["cat"])


if __name__ == "__main__":
    unittest.main()
