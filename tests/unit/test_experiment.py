import os.path
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy
from unittest import TestCase
from datetime import datetime
from floatcsep.experiment import Experiment, plan_tasks, execute
from floatcsep.evaluation import Evaluation
from floatcsep.model import TimeDependentModel, TimeIndependentModel
from csep.core import poisson_evaluations

_dir = os.path.dirname(__file__)
_model_cfg = os.path.normpath(os.path.join(_dir, "../artifacts", "models", "model_cfg.yml"))
_region = os.path.normpath(os.path.join(_dir, "../artifacts", "regions", "mock_region"))
_time_config = {"start_date": datetime(2021, 1, 1), "end_date": datetime(2022, 1, 1)}
_region_config = {
    "region": _region,
    "mag_max": 10.0,
    "mag_min": 1.0,
    "mag_bin": 0.1,
    "depth_min": 0,
    "depth_max": 1,
}
_cat = os.path.normpath(os.path.join(_dir, "../artifacts", "catalog.json"))


class TestExperiment(TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        pass

    def setUp(self):
        self.makedirs_patch = patch("os.makedirs", autospec=True)
        self.mock_makedirs = self.makedirs_patch.start()

    def tearDown(self):
        self.makedirs_patch.stop()

    def assertEqualExperiment(self, exp_a, exp_b):
        self.assertEqual(exp_a.name, exp_b.name)
        self.assertEqual(exp_a.registry.workdir, Path(os.getcwd()))
        self.assertEqual(exp_a.registry.workdir, Path(exp_b.registry.workdir))
        self.assertEqual(exp_a.start_date, exp_b.start_date)
        self.assertEqual(exp_a.time_windows, exp_b.time_windows)
        self.assertEqual(exp_a.exp_class, exp_b.exp_class)
        self.assertEqual(exp_a.region, exp_b.region)
        numpy.testing.assert_equal(exp_a.magnitudes, exp_b.magnitudes)
        numpy.testing.assert_equal(exp_a.depths, exp_b.depths)
        self.assertEqual(exp_a.catalog, exp_b.catalog)

    def test_init(self):
        exp_a = Experiment(**_time_config, **_region_config, catalog=_cat)
        exp_b = Experiment(time_config=_time_config, region_config=_region_config, catalog=_cat)
        self.assertEqualExperiment(exp_a, exp_b)

    def test_concurrent_tasks_and_coverage(self):
        exp = Experiment(**_time_config, **_region_config, catalog=_cat, concurrent_tasks=3, coverage="2021-06-01")
        self.assertEqual(exp.concurrent_tasks, 3)
        self.assertEqual(exp.catalog_repo.release, datetime(2021, 6, 1))
        self.assertIsNone(Experiment(**_time_config, **_region_config, catalog=_cat).concurrent_tasks)
        self.assertNotIn("concurrent_tasks", Experiment(**_time_config, **_region_config, catalog=_cat).as_dict())
        exp = Experiment(**_time_config, **_region_config, catalog=_cat, test_latency="7days")
        self.assertEqual(exp.test_latency.days, 7)

    def test_from_yml_command_line_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp, "c.yml")
            cfg.write_text("time_config: {start_date: 2021-01-01, end_date: 2022-01-01}\n"
                           "test_latency: 7days\nseed: 3\n")
            with patch.object(Experiment, "__init__", return_value=None) as init:
                Experiment.from_yml(str(cfg), test_latency="2days", seed=None, coverage=None)
            kw = init.call_args.kwargs
            self.assertEqual((kw["test_latency"], kw["seed"], kw["coverage"]), ("2days", 3, None))

    def test_to_dict(self):
        time_config = {
            "start_date": datetime(2020, 1, 1),
            "end_date": datetime(2021, 1, 1),
            "horizon": "6 month",
            "growth": "cumulative",
        }

        region_config = {
            "region": "california_relm_region",
            "mag_max": 9.0,
            "mag_min": 3.0,
            "mag_bin": 0.1,
            "depth_min": -2,
            "depth_max": 70,
        }

        exp_a = Experiment(name="test", **time_config, **region_config, catalog=_cat)
        dict_ = {
            "name": "test",
            "path": os.getcwd(),
            "run_dir": os.path.relpath("results", os.getcwd()),
            "config_file": None,
            "models": [],
            "tests": [],
            "time_config": {
                "exp_class": "ti",
                "start_date": datetime(2020, 1, 1),
                "end_date": datetime(2021, 1, 1),
                "horizon": "6-months",
                "growth": "cumulative",
            },
            "region_config": {
                "region": "california_relm_region",
                "mag_max": 9.0,
                "mag_min": 3.0,
                "mag_bin": 0.1,
                "depth_min": -2,
                "depth_max": 70,
            },
            "catalog": os.path.relpath(_cat, os.getcwd()),
        }
        self.assertEqual(dict_, exp_a.as_dict())

    def test_input_config(self):
        input_config = {
            "catalog": {
                "region": "italy_csep_collection_region",
                "mag_min": 2.5,
                "depth_max": 30,
                "start_date": datetime(2005, 1, 1),
            }
        }
        exp = Experiment(
            name="test",
            **_time_config,
            **_region_config,
            input_config=input_config,
            catalog=_cat,
        )
        self.assertEqual(2.5, exp.catalog_repo.input_cat_config["mag_min"])
        self.assertEqual(10.0, exp.catalog_repo.input_cat_config["mag_max"])
        self.assertEqual(
            "italy_csep_collection_region", exp.input_config["catalog"]["region"].name
        )
        # the testing settings are untouched
        self.assertEqual(1.0, exp.mag_min)

        dict_ = exp.as_dict()
        self.assertEqual(
            {
                "catalog": {
                    "region": "italy_csep_collection_region",
                    "mag_min": 2.5,
                    "mag_max": 10.0,
                    "depth_max": 30,
                    "start_date": datetime(2005, 1, 1),
                }
            },
            dict_["input_config"],
        )
        keys = list(dict_)
        self.assertLess(keys.index("region_config"), keys.index("input_config"))
        exp_b = Experiment(**{**dict_, "path": os.getcwd()})
        self.assertEqual(
            exp.catalog_repo.input_cat_config["mag_min"],
            exp_b.catalog_repo.input_cat_config["mag_min"],
        )

        exp_c = Experiment(name="test", **_time_config, **_region_config, catalog=_cat)
        self.assertEqual({}, exp_c.input_config)
        self.assertNotIn("input_config", exp_c.as_dict())

    def test_to_yml(self):
        time_config = {
            "start_date": datetime(2021, 1, 1),
            "end_date": datetime(2022, 1, 1),
            "intervals": 12,
        }

        region_config = {
            "region": "california_relm_region",
            "mag_max": 9.0,
            "mag_min": 3.0,
            "mag_bin": 0.1,
            "depth_min": -2,
            "depth_max": 70,
        }

        exp_a = Experiment(**time_config, **region_config, catalog=_cat)
        file_ = tempfile.mkstemp()[1]
        exp_a.to_yml(file_)
        exp_b = Experiment.from_yml(file_)

        self.assertEqualExperiment(exp_a, exp_b)

        file_ = tempfile.mkstemp()[1]
        exp_a.to_yml(file_)
        exp_c = Experiment.from_yml(file_)
        self.assertEqualExperiment(exp_a, exp_c)

    def test_set_models(self):
        exp = Experiment(
            **_time_config, **_region_config, model_config=_model_cfg, catalog=_cat
        )
        names = [i.name for i in exp.models]
        self.assertEqual(["mock", "qtree@team10", "qtree@team25"], names)
        m1_path = os.path.normpath(
            os.path.join(_dir, "../artifacts", "models", "qtree", "TEAM=N10L11.csv")
        )

    def test_stage_models(self):
        exp = Experiment(
            **_time_config, **_region_config, model_config=_model_cfg, catalog=_cat
        )
        exp.stage_models()

        self.assertEqual(
            exp.models[0].registry.path.resolve(),
            Path(f"{_dir}/../artifacts/models/model.csv").resolve(),
        )

    def test_set_tests(self):
        test_cfg = os.path.normpath(
            os.path.join(_dir, "../artifacts", "evaluations", "tests_cfg.yml")
        )
        exp = Experiment(**_time_config, **_region_config, test_config=test_cfg, catalog=_cat)

        funcs = [i.func for i in exp.tests]
        funcs_expected = [
            poisson_evaluations.number_test,
            poisson_evaluations.spatial_test,
            poisson_evaluations.paired_t_test,
        ]
        for i, j in zip(funcs, funcs_expected):
            self.assertIs(i, j)

    def test_prepare_subcatalog(self):
        time_config = {**_time_config}
        exp = Experiment(**time_config, **_region_config, catalog=_cat)
        tstring = "2020-08-01_2021-01-02"

        with tempfile.NamedTemporaryFile() as file_:

            def filetree(*args):
                return file_.name

            exp.path = filetree
            # with patch.object(exp, 'filetree', filetree):
            #     print(file_.name)
            #     exp.set_test_cat(tstring)
            #     cat = CSEPCatalog.load_json(file_.name)
            #     numpy.testing.assert_equal(1609455600000, cat.data[0][1])

    @patch("floatcsep.experiment.Ledger", return_value=None)
    @patch("floatcsep.experiment.log_results_tree")
    @patch("floatcsep.experiment.log_models_tree")
    @patch.object(Experiment, "set_tree")
    def test_set_tasks_td_order_and_dependencies(self, *args):
        exp = Experiment(
            start_date=datetime(2020, 1, 1),
            end_date=datetime(2020, 1, 3),
            horizon="1days",
            exp_class="td",
            **_region_config,
            catalog=_cat,
        )
        models = []
        for name in ("a", "b"):
            m = MagicMock(spec=TimeDependentModel)
            m.name, m.func, m.registry = name, "run", MagicMock()
            models.append(m)
        exp.models = models
        exp.registry = MagicMock()
        exp.set_tasks()

        w1, w2 = "2020-01-01_2020-01-02", "2020-01-02_2020-01-03"
        self.assertEqual(
            [
                ("catalog", None, None, None),
                ("test_catalog", None, w1, None),
                ("input_catalog", None, w1, None),
                ("forecast", "a", w1, None),
                ("forecast", "b", w1, None),
                ("test_catalog", None, w2, None),
                ("input_catalog", None, w2, None),
                ("forecast", "a", w2, None),
                ("forecast", "b", w2, None),
            ],
            list(exp.task_graph.tasks),
        )
        for (kind, _, win, _), deps in exp.task_graph.deps.items():
            if kind == "forecast":
                self.assertEqual([("input_catalog", None, win, None)], deps)

    @patch("floatcsep.experiment.Ledger", return_value=None)
    def test_run_raises_after_all_tasks(self, *args):
        exp = Experiment(
            start_date=datetime(2020, 1, 1),
            end_date=datetime(2020, 1, 3),
            horizon="1days",
            exp_class="td",
            **_region_config,
            catalog=_cat,
        )
        m = MagicMock(spec=TimeDependentModel)
        m.name, m.func, m.registry = "a", "run", MagicMock()
        m.create_forecast.side_effect = [RuntimeError("model crashed"), None]
        exp.models = [m]
        exp.catalog_repo = MagicMock()
        exp.catalog_repo.coverage = None
        exp.registry = MagicMock()
        exp.set_tasks()

        with patch("floatcsep.experiment.log_models_tree"), patch(
            "floatcsep.experiment.log_results_tree"
        ):
            with self.assertRaisesRegex(RuntimeError, "1 of 7 tasks failed"):
                exp.run()
        self.assertEqual(m.create_forecast.call_count, 2)

    def test_plan_tasks_evaluations(self):
        w = ["w1", "w2"]
        models = []
        for name in ("a", "b"):
            m = MagicMock(spec=TimeDependentModel)
            m.name, m.registry, m.func_kwargs = name, MagicMock(), {}
            models.append(m)
        tests = []
        for name, type_, ref in (
            ("N", "consistency", None),
            ("T", "comparative", "b"),
            ("S", "sequential", None),
            ("SI", "sequential_comparative", "b"),
            ("B", "batch", None),
        ):
            t = MagicMock(spec=Evaluation)
            t.name, t.type, t.ref_model = name, type_, ref
            t.takes_seed, t.func_kwargs = True, {}
            t.fingerprint.return_value = {}
            tests.append(t)
        g = plan_tasks(w, models, tests, MagicMock(), td=False)

        def fc(m, w_):
            return "forecast", m, w_, None

        def cat(w_):
            return "test_catalog", None, w_, None

        d = g.deps
        self.assertEqual(d[("evaluation", "a", "w2", "N")], [fc("a", "w2"), cat("w2")])
        self.assertEqual(d[("evaluation", "a", "w1", "T")], [fc("a", "w1"), fc("b", "w1"), cat("w1")])
        self.assertEqual(d[("evaluation", "b", "w1", "T")], [fc("b", "w1"), cat("w1")])
        self.assertEqual(
            d[("evaluation", "a", "w2", "S")], [fc("a", "w1"), fc("a", "w2"), cat("w1"), cat("w2")]
        )
        self.assertEqual(len(d[("evaluation", "a", "w2", "SI")]), 6)
        self.assertEqual(d[("evaluation", "b", "w2", "B")], [fc("a", "w2"), fc("b", "w2"), cat("w2")])
        self.assertEqual(g.ntasks, 2 + 4 + 4 + 4 + 2 + 2 + 2)
        self.assertNotIn("seed", g.tasks[("evaluation", "a", "w2", "N")].kwargs)

    def test_plan_tasks_groups_tests_by_window_and_model(self):
        models = []
        for name in ("a", "b"):
            m = MagicMock(spec=TimeDependentModel)
            m.name, m.registry, m.func_kwargs = name, MagicMock(), {}
            models.append(m)
        tests = []
        for name in ("N", "S"):
            t = MagicMock(spec=Evaluation)
            t.name, t.type, t.ref_model, t.takes_seed, t.func_kwargs = name, "consistency", None, False, {}
            t.fingerprint.return_value = {}
            tests.append(t)
        g = plan_tasks(["w1", "w2"], models, tests, MagicMock())
        evals = [k[1:] for k in g.tasks if k[0] == "evaluation"]
        self.assertEqual(evals[:4], [("a", "w1", "N"), ("a", "w1", "S"), ("b", "w1", "N"), ("b", "w1", "S")])

    def test_plan_tasks_pending(self):
        import datetime as dt

        m = MagicMock(spec=TimeDependentModel)
        m.name, m.registry, m.func_kwargs = "a", MagicMock(), {}
        t = MagicMock(spec=Evaluation)
        t.name, t.type, t.ref_model, t.takes_seed, t.func_kwargs = "N", "consistency", None, False, {}
        t.fingerprint.return_value = {}
        w = ["2020-01-01_2020-01-02", "2020-01-02_2020-01-03"]
        m.func = "run"
        g = plan_tasks(w, [m], [t], MagicMock(), td=True, coverage=dt.datetime(2020, 1, 2, 12))
        self.assertIn(("evaluation", "a", w[0], "N"), g.tasks)
        self.assertIn(("forecast", "a", w[1], None), g.tasks)
        self.assertEqual(
            g.pending, [("test_catalog", None, w[1], None), ("evaluation", "a", w[1], "N")]
        )
        g = plan_tasks(w, [m], [t], MagicMock(), td=True, coverage=dt.datetime(2020, 1, 1, 12))
        self.assertNotIn(("forecast", "a", w[1], None), g.tasks)
        self.assertIn(("input_catalog", None, w[1], None), g.pending)
        # forecasts with the real-time coverage, tests a week after the window end
        cov, lag = dt.datetime(2020, 1, 9, 12), dt.timedelta(days=7)
        g = plan_tasks(w, [m], [t], MagicMock(), td=True, coverage=cov, test_latency=lag)
        self.assertIn(("forecast", "a", w[1], None), g.tasks)
        self.assertIn(("evaluation", "a", w[0], "N"), g.tasks)
        self.assertIn(("evaluation", "a", w[1], "N"), g.pending)
        g = plan_tasks(w, [m], [t], MagicMock(), td=True, coverage=cov + dt.timedelta(days=1), test_latency=lag)
        self.assertEqual(g.pending, [])

    def test_estimate(self):
        exp = Experiment.__new__(Experiment)
        m = MagicMock(spec=TimeDependentModel)
        m.name, m.func, m.resources = "etas", "run", None
        m.input_size.return_value = 100
        exp.models = [m]
        exp.ledger = MagicMock()
        task = MagicMock(kind="forecast", model="etas", window="w")
        exp.ledger.history.return_value = []
        self.assertIsNone(exp.estimate(task))
        exp.ledger.history.return_value = [
            {"n_input": 90, "peak_memory": 1000, "cpu": 2.0},
            {"n_input": 1000, "peak_memory": 9000, "cpu": 2.0},
        ]
        self.assertEqual(exp.estimate(task), (2.0, 1200))
        m.input_size.return_value = 5000
        self.assertEqual(exp.estimate(task), (2.0, int(9000 * 5 * 1.2)))
        m.input_size.return_value = 10
        self.assertEqual(exp.estimate(task), (2.0, 1200))
        m.resources = {"cpus": 3, "memory": "1g"}
        self.assertEqual(exp.estimate(task), (3.0, 1 << 30))
        self.assertEqual(exp.estimate(MagicMock(kind="evaluation")), (1.0, 0))

    def test_plan_tasks_seeds(self):
        m = MagicMock(spec=TimeDependentModel)
        m.name, m.registry, m.func, m.func_kwargs = "a", MagicMock(), "run", {"seed": True}
        m.fingerprint.return_value = {}
        t = MagicMock(spec=Evaluation)
        t.name, t.type, t.ref_model, t.takes_seed, t.func_kwargs = "N", "consistency", None, True, {}
        t.fingerprint.return_value = {}
        g = plan_tasks(["w1", "w2"], [m], [t], MagicMock(), seed=23)
        seeds = [g.tasks[k].kwargs["seed"] for k in g.tasks if k[0] in ("forecast", "evaluation")]
        self.assertEqual(len(set(seeds)), 4)
        fs = [g.tasks[k].kwargs["seed"] for k in g.tasks if k[0] == "forecast"]
        self.assertTrue(all(0 <= x < 2**31 for x in fs))
        self.assertEqual(g.tasks[("forecast", "a", "w1", None)].spec["seed"], seeds[0])
        g2 = plan_tasks(["w1", "w2"], [m], [t], MagicMock(), seed=23)
        self.assertEqual(seeds, [g2.tasks[k].kwargs["seed"] for k in g2.tasks if "seed" in g2.tasks[k].kwargs])
        t.func_kwargs = {"seed": 5}
        g3 = plan_tasks(["w1"], [m], [t], MagicMock(), seed=23)
        self.assertNotEqual(g3.tasks[("evaluation", "a", "w1", "N")].kwargs["seed"], seeds[1])

    def test_run_id(self):
        cfg = dict(time_config=_time_config, region_config=_region_config, catalog=_cat)
        a = Experiment(name="exp a", run_dir="results_a", **cfg)
        b = Experiment(name="exp a", run_dir="results_b", **cfg)
        self.assertTrue(a.run_id.startswith("exp_a_"))
        self.assertNotEqual(a.run_id, b.run_id)
        self.assertEqual(a.run_id, Experiment(name="exp a", run_dir="results_a", **cfg).run_id)

    def test_stage_models_incremental_inputs_per_window(self):
        exp = Experiment(
            **_time_config, **_region_config, catalog={"source": _cat, "mode": "incremental"}
        )
        model = MagicMock()
        exp.models = [model]
        with patch.object(exp.registry, "add_model_registry"):
            exp.stage_models(build=False)
        self.assertEqual(model.stage.call_args.kwargs["run_mode"], "parallel")
        exp.stage_dir = "tmp"
        with patch.object(exp.registry, "add_model_registry"):
            exp.stage_models(build=False)
        self.assertEqual(model.stage.call_args.kwargs["stage_dir"], exp.run_dir)
        exp.catalog_repo.mode = "fixed"
        with patch.object(exp.registry, "add_model_registry"):
            exp.stage_models(build=False)
        self.assertEqual(model.stage.call_args.kwargs["run_mode"], "sequential")

    def test_execute_input_catalog_only_td_models(self):
        td = MagicMock(spec=TimeDependentModel)
        ti = MagicMock(spec=TimeIndependentModel)
        exp = MagicMock()
        exp.models = [ti, td]
        execute(exp, MagicMock(kind="input_catalog", window="w1"))
        exp.catalog_repo.set_input_cats.assert_called_once_with("w1", [td])

    @classmethod
    def tearDownClass(cls) -> None:
        path_ = os.path.join(_dir, "../artifacts", "models", "model.hdf5")
        if os.path.isfile(path_):
            os.remove(path_)
