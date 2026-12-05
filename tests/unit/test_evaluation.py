import unittest
from unittest.mock import MagicMock

from floatcsep.evaluation import Evaluation, register


@register("batch")
def registered_test(forecast, ref_forecasts, catalog):
    return None


class TestEvaluation(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        def mock_eval():
            return

        setattr(cls, "mock_eval", mock_eval)

    @staticmethod
    def init_noreg(name, func, **kwargs):
        evaluation = Evaluation(name=name, func=func, **kwargs)
        return evaluation

    def test_init(self):
        name = "N_test"
        with self.assertRaisesRegex(ValueError, "type"):
            self.init_noreg(name=name, func=self.mock_eval)
        eval_ = self.init_noreg(name=name, func=self.mock_eval, type="consistency")
        self.assertEqual("consistency", eval_.type)
        dict_ = {
            "name": "N_test",
            "func": self.mock_eval,
            "func_kwargs": {},
            "ref_model": None,
            "plot_func": None,
            "plot_args": None,
            "plot_kwargs": None,
            "plot_modes": [],
            "markdown": "",
            "_type": "consistency",
            "results_repo": None,
            "catalog_repo": None,
        }
        self.assertEqual(dict_, eval_.__dict__)

    def test_builtin_kinds(self):
        self.assertEqual(Evaluation("N", "poisson_evaluations.number_test").type, "consistency")
        t = Evaluation("T", "poisson_evaluations.paired_t_test", ref_model="a")
        self.assertEqual(t.type, "comparative")
        b = Evaluation("B", "binomial_evaluations.binary_spatial_test")
        self.assertEqual(b.type, "consistency")

    def test_comparative_needs_ref_model(self):
        with self.assertRaisesRegex(ValueError, "ref_model"):
            Evaluation("T", "poisson_evaluations.paired_t_test")

    def test_bad_type(self):
        with self.assertRaisesRegex(ValueError, "not one of"):
            Evaluation("N", self.mock_eval, type="other")

    def test_registered_by_path(self):
        e = Evaluation("R", f"{registered_test.__module__}:registered_test")
        self.assertEqual(e.func.__name__, "registered_test")
        self.assertEqual(e.type, "batch")
        self.assertEqual(e.as_dict()["R"]["type"], "batch")

    def test_plot_modes(self):
        e = Evaluation("N", "poisson_evaluations.number_test", plot_func="plot_consistency_test")
        self.assertEqual(e.plot_modes, ["aggregate"])
        e = Evaluation("R", registered_test, plot_func="plot_consistency_test")
        self.assertEqual(e.plot_modes, ["aggregate"])
        with self.assertRaises(AttributeError):
            Evaluation("N", "poisson_evaluations.number_test", plot_func="plot_nothing")

    def test_seed_passed_if_taken(self):
        calls = []

        def with_seed(fc, cat, seed=None):
            calls.append(seed)

        def without(fc, cat):
            calls.append("none")

        for f in (with_seed, without):
            e = Evaluation("N", f, type="consistency")
            e.results_repo = MagicMock()
            e.prepare_args = MagicMock(return_value=(1, 2))
            model = MagicMock()
            model.name = "m"
            e.compute("w", model, seed=7)
        self.assertEqual(calls, [7, "none"])

    def test_not_applicable_is_written(self):
        e = Evaluation("N", lambda *a: None, type="consistency")
        e.results_repo = MagicMock()
        e.prepare_args = MagicMock(return_value=())
        model = MagicMock()
        model.name = "m"
        e.compute("w", model)
        result = e.results_repo.write_result.call_args[0][0]
        self.assertEqual((result.status, result.sim_name), ("not_applicable", "m"))

    @classmethod
    def tearDownClass(cls) -> None:
        pass
