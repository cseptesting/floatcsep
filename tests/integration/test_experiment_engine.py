import logging
import queue
import threading
import unittest
from unittest.mock import patch, MagicMock, PropertyMock
from floatcsep.experiment import Experiment, init_worker, _worker


class FakeTaskGraph:
    def __init__(self):
        self.ran_serial = False
        self.ran_parallel = False
        self.failed = {}
        self._ntasks = 3

    @property
    def ntasks(self):
        return self._ntasks

    def run(self, execute):
        self.ran_serial = True

    def run_parallel(self, execute, max_workers: int, pool=None, estimate=None):
        self.ran_parallel = True
        self.max_workers = max_workers


class TestExperimentEngineInterface(unittest.TestCase):
    def make_minimal_experiment(self):
        exp = Experiment.__new__(Experiment)
        exp.task_graph = FakeTaskGraph()
        exp.run_mode = "serial"
        exp.seed = None
        exp.concurrent_tasks = None
        exp.executor = "threads"
        exp.time_windows = []
        exp.registry = MagicMock()
        exp.models = []
        exp.tests = []

        return exp

    @patch("floatcsep.experiment.log_results_tree")
    @patch("floatcsep.experiment.log_models_tree")
    def test_serial_dispatch(self, _lm, _lr):
        exp = self.make_minimal_experiment()
        exp.run()
        self.assertTrue(exp.task_graph.ran_serial)
        self.assertFalse(exp.task_graph.ran_parallel)

    @patch("floatcsep.experiment.numpy.random.seed")
    @patch("floatcsep.experiment.log_results_tree")
    @patch("floatcsep.experiment.log_models_tree")
    def test_seed_and_parallel_dispatch(self, _lm, _lr, mock_seed):
        exp = self.make_minimal_experiment()
        exp.run_mode = "parallel"
        exp.concurrent_tasks = 5
        exp.seed = 1234

        exp.run()

        mock_seed.assert_not_called()
        self.assertTrue(exp.task_graph.ran_parallel)
        self.assertEqual(exp.task_graph.max_workers, 5)

    @patch("floatcsep.experiment.log_results_tree")
    @patch("floatcsep.experiment.log_models_tree")
    def test_parallel_fallback_to_cpu_count(self, _lm, _lr):
        exp = self.make_minimal_experiment()
        exp.run_mode = "parallel"
        with patch("floatcsep.experiment.os.cpu_count", return_value=7):
            exp.run()
        self.assertTrue(exp.task_graph.ran_parallel)
        self.assertEqual(exp.task_graph.max_workers, 7)

    @patch("floatcsep.experiment.log_results_tree")
    @patch("floatcsep.experiment.log_models_tree")
    def test_processes_dispatch(self, _lm, _lr):
        exp = self.make_minimal_experiment()
        exp.run_mode = "parallel"
        exp.concurrent_tasks = 2
        del exp.executor
        exp.init_kwargs = {"name": "test"}
        calls = []
        repo = MagicMock()
        type(repo).catalog = PropertyMock(side_effect=lambda: calls.append("catalog"))
        repo.cat_path = "catalog.json"
        exp.catalog_repo = repo
        exp.registry.abs.return_value.as_posix.return_value = "/abs/catalog.json"

        def pool(*args, **kwargs):
            calls.append("pool")
            return MagicMock()

        with patch("floatcsep.experiment.ProcessPoolExecutor", side_effect=pool) as mock_pool:
            exp.run()
        self.assertEqual(calls, ["catalog", "pool"])
        self.assertTrue(exp.task_graph.ran_parallel)
        kw, queue = mock_pool.call_args.kwargs["initargs"]
        self.assertEqual(kw["catalog"], "/abs/catalog.json")
        self.assertFalse(kw["logging"])
        self.assertEqual(mock_pool.call_args.kwargs["mp_context"].get_start_method(), "spawn")

    def test_worker_logs_to_queue(self):
        log = logging.getLogger("floatLogger")
        handlers, level = log.handlers[:], log.level
        q = queue.Queue()

        def fake_experiment(**kwargs):
            log.info("Setting up experiment")
            return MagicMock(models=[])

        try:
            with patch("floatcsep.experiment.Experiment", side_effect=fake_experiment):
                init_worker({}, q)
            log.info("Running model")
        finally:
            log.handlers, log.level = handlers, level
            _worker.clear()
        self.assertEqual([q.get_nowait().getMessage()], ["Running model"])
        self.assertTrue(q.empty())

    def test_worker_exits_with_parent(self):
        log = logging.getLogger("floatLogger")
        handlers, level, propagate = log.handlers[:], log.level, log.propagate
        parent = MagicMock()
        try:
            with patch("floatcsep.experiment.Experiment", return_value=MagicMock(models=[])), \
                    patch("multiprocessing.parent_process", return_value=parent), \
                    patch("os._exit") as mock_exit:
                init_worker({}, queue.Queue())
                for t in threading.enumerate():
                    if t is not threading.current_thread() and t.daemon:
                        t.join(1)
        finally:
            log.handlers, log.level, log.propagate = handlers, level, propagate
            _worker.clear()
        parent.join.assert_called_once()
        mock_exit.assert_called_once_with(1)
