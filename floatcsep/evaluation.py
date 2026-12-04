import datetime
import hashlib
import inspect
import logging
import os
from typing import Dict, Callable, Union, Sequence, List, Any

from csep.core.catalogs import CSEPCatalog
from csep.core.forecasts import GriddedForecast
from csep.models import EvaluationResult
from matplotlib import pyplot

from floatcsep.model import Model
from floatcsep.infrastructure.registries import ExperimentRegistry
from floatcsep.utils.helpers import parse_csep_func

log = logging.getLogger("floatLogger")


class Evaluation:
    """
    Class representing a Scoring Test, which wraps the evaluation function, its arguments,
    parameters and hyperparameters.

    Args:
        name (str): Name of the Test.
        func (str, ~typing.Callable): Test function/callable.
        func_kwargs (dict): Keyword arguments of the test function.
        ref_model (str): String of the reference model, if any.
        plot_func (str, ~typing.Callable): Test's plotting function.
        plot_args (list,dict): Positional arguments of the plotting function.
        plot_kwargs (list,dict): Keyword arguments of the plotting function.
        markdown (str): The caption to be placed beneath the result figure.
        type (str): Kind of test (see :attr:`KINDS`), which sets its arguments and tasks.
            Needed for functions that are neither built in nor registered with
            :func:`register`.
    """

    KINDS = ("consistency", "comparative", "sequential", "sequential_comparative", "batch")

    _TYPES = {
        "number_test": "consistency",
        "pseudolikelihood_test": "consistency",
        "MLL_magnitude_test": "consistency",
        "resampled_magnitude_test": "consistency",
        "spatial_test": "consistency",
        "magnitude_test": "consistency",
        "likelihood_test": "consistency",
        "conditional_likelihood_test": "consistency",
        "negative_binomial_number_test": "consistency",
        "binary_spatial_test": "consistency",
        "binary_conditional_likelihood_test": "consistency",
        "brier_score_test": "consistency",
        "paired_t_test": "comparative",
        "w_test": "comparative",
        "vector_poisson_t_w_test": "batch",
        "sequential_likelihood": "sequential",
        "sequential_information_gain": "sequential_comparative",
    }

    _PLOTS = {
        "csep.plots.plot_consistency_test": "aggregate",
        "csep.plots.plot_comparison_test": "aggregate",
        "csep.plots.plot_test_distribution": "per_model",
        "csep.plots.plot_calibration_test": "per_model",
        "floatcsep.utils.helpers.plot_matrix_comparative_test": "aggregate",
        "floatcsep.utils.helpers.plot_sequential_likelihood": "sequential",
    }

    _REGISTRY = {}

    def __init__(
        self,
        name: str,
        func: Union[str, Callable],
        func_kwargs: Dict = None,
        ref_model: (str, Model) = None,
        plot_func: Callable = None,
        plot_args: Sequence = None,
        plot_kwargs: Dict = None,
        markdown: str = "",
        type: str = None,
    ) -> None:

        self.name = name

        self.func = parse_csep_func(func)
        self.func_kwargs = func_kwargs or {}
        self.ref_model = ref_model
        fname = f"{self.func.__module__}.{self.func.__name__}"
        self.type = (
            type or self._REGISTRY.get(fname) or Evaluation._TYPES.get(self.func.__name__)
        )

        self.plot_func = None
        self.plot_args = None
        self.plot_kwargs = None
        self.plot_modes = []
        self.parse_plots(plot_func, plot_args, plot_kwargs)

        self.markdown = markdown

        self.results_repo = None
        self.catalog_repo = None

    @property
    def type(self):
        """
        Returns the type of the test, mapped from the class attribute Evaluation._TYPES.
        """
        return self._type

    @type.setter
    def type(self, kind: str):
        if kind is None:
            raise ValueError(
                f"Test '{self.name}': the kind of {self.func.__name__} is unknown. Set `type:`"
                f" to one of {self.KINDS} in the tests configuration"
            )
        if kind not in self.KINDS:
            raise ValueError(f"Test '{self.name}': type '{kind}' is not one of {self.KINDS}")
        if kind in ("comparative", "sequential_comparative") and self.ref_model is None:
            raise ValueError(f"Test '{self.name}': a {kind} test needs a ref_model")
        self._type = kind

    def parse_plots(
        self,
        plot_func: Any,
        plot_args: Any,
        plot_kwargs: Any,
    ) -> None:
        """
        It parses the plot function(s) and its(their) arguments from the test configuration
        file. The plot function can belong to :mod:`csep.utils.plots` or a custom function.
        Each plotting function is parsed by using the function
        :func:`~floatcsep.utils.helpers.parse_csep_function`, and assigned to its respective
        `args` and `kwargs`

        Args:
            plot_func: The name of the plotting function
            plot_args: The arguments of the plotting function
            plot_kwargs: The keyword arguments of the plotting function


        """
        if isinstance(plot_func, str):
            self.plot_func = [parse_csep_func(plot_func)]
            self.plot_args = [plot_args] if plot_args else [{}]
            self.plot_kwargs = [plot_kwargs] if plot_kwargs else [{}]

        elif isinstance(plot_func, (list, dict)):
            if isinstance(plot_func, dict):
                plot_func = [{i: j} for i, j in plot_func.items()]

            if plot_args is not None or plot_kwargs is not None:
                raise ValueError(
                    "If multiple plot functions are passed,"
                    "each func should be a dictionary with "
                    "plot_args and plot_kwargs passed as "
                    "dictionaries beneath each func."
                )

            func_names = [list(i.keys())[0] for i in plot_func]
            self.plot_func = [parse_csep_func(func) for func in func_names]
            self.plot_args = [i[j].get("plot_args", {}) for i, j in zip(plot_func, func_names)]
            self.plot_kwargs = [
                i[j].get("plot_kwargs", {}) for i, j in zip(plot_func, func_names)
            ]
        else:
            return
        for func_obj in self.plot_func:
            func_name = f"{func_obj.__module__}.{func_obj.__name__}"
            mode = self._PLOTS.get(func_name)
            if mode is None:
                if self.type in ["sequential", "sequential_comparative", "batch"]:
                    mode = "sequential"
                else:
                    mode = "aggregate"
            self.plot_modes.append(mode)

    def prepare_args(
        self,
        timewindow: Union[str, list],
        model: Union[Model, Sequence[Model]],
        ref_model: Union[Model, Sequence] = None,
        region=None,
    ) -> tuple:
        """
        Prepares the positional argument for the Evaluation function.

        Args:
            timewindow (str, list): Time window string (or list of str)
             formatted from :meth:`floatcsep.utils.timewindow2str`
            model (:class:`floatcsep:model.Model`): Model to be evaluated
            ref_model (:class:`floatcsep:model.Model`, list): Reference model (or
             models) reference for the evaluation.
            region (:class:`csep:core.regions.CartesianGrid2D`): Experiment region

        Returns:
            A tuple of the positional arguments required by the evaluation
            function :meth:`Evaluation.func`.
        """
        # Subtasks
        # ========
        # Get forecast from model
        # Read Catalog
        # Share forecast region with catalog
        # Check if ref_model is None, Model or List[Model]
        # Prepare argument tuple

        forecast = model.get_forecast(timewindow, region)
        catalog = self.get_catalog(timewindow, forecast)

        if isinstance(ref_model, Model):
            # Args: (Fc, RFc, Cat)
            ref_forecast = ref_model.get_forecast(timewindow, region)
            test_args = (forecast, ref_forecast, catalog)
        elif isinstance(ref_model, list):
            # Args: (Fc, [RFc], Cat)
            ref_forecasts = [i.get_forecast(timewindow, region) for i in ref_model]
            test_args = (forecast, ref_forecasts, catalog)
        else:
            # Args: (Fc, Cat)
            test_args = (forecast, catalog)

        return test_args

    def get_catalog(
        self,
        timewindow: Union[str, Sequence[str]],
        forecast: Union[GriddedForecast, Sequence[GriddedForecast]],
    ) -> Union[CSEPCatalog, List[CSEPCatalog]]:
        """
        Reads the catalog(s) from the given path(s). References the catalog region to the
        forecast region.

        Args:
            timewindow (str): Time window of the testing catalog
            forecast (:class:`~csep.core.forecasts.GriddedForecast`): Forecast
             object, onto which the catalog will be confronted for testing.

        Returns:
        """

        if isinstance(timewindow, str):
            # eval_cat = CSEPCatalog.load_json(catalog_path)
            eval_cat = self.catalog_repo.get_test_cat(timewindow)
            eval_cat.region = getattr(forecast, "region")

        else:
            eval_cat = [self.catalog_repo.get_test_cat(i) for i in timewindow]
            if (len(forecast) != len(eval_cat)) or (not isinstance(forecast, Sequence)):
                raise IndexError("Amount of passed catalogs and forecasts must " "be the same")
            for cat, fc in zip(eval_cat, forecast):
                cat.region = getattr(fc, "region", None)

        return eval_cat

    def compute(
        self,
        timewindow: Union[str, list],
        model: Model,
        ref_model: Union[Model, Sequence[Model]] = None,
        region=None,
        seed: int = None,
    ) -> None:
        """
        Runs the test, structuring the arguments according to the
        test-typology/function-signature

        Args:
            timewindow (list[~datetime.datetime, ~datetime.datetime]): A pair of datetime
             objects representing the testing time span
            catalog (str):  Path to the filtered catalog
            model (Model, list[Model]): Model(s) to be evaluated
            ref_model: Model to be used as reference
            region: region to filter a catalog forecast.
            seed: Seed of this task (see :func:`~floatcsep.utils.helpers.task_seed`), passed
                as ``seed`` if the test function takes one.

        Returns:
        """
        test_args = self.prepare_args(
            timewindow, model=model, ref_model=ref_model, region=region
        )
        kwargs = dict(self.func_kwargs)
        if seed is not None and self.takes_seed:
            kwargs["seed"] = seed
        evaluation_result = self.func(*test_args, **kwargs)
        if evaluation_result is None:
            log.info(f"[{self.name}] {model.name} in {timewindow}: test not applicable")
            evaluation_result = EvaluationResult(
                name=self.name, sim_name=model.name, status="not_applicable", test_distribution=[]
            )

        if self.type in ["sequential", "sequential_comparative"]:
            self.results_repo.write_result(evaluation_result, self, model, timewindow[-1])
        else:
            self.results_repo.write_result(evaluation_result, self, model, timewindow)

    @property
    def takes_seed(self) -> bool:
        try:
            return "seed" in inspect.signature(self.func).parameters
        except (TypeError, ValueError):
            return False

    def fingerprint(self) -> dict:
        """
        Configuration that defines the test's results, hashed by the run ledger. For a test
        outside pyCSEP and floatCSEP, the hash of its module source is included, so editing a
        custom test makes its results stale. pyCSEP and floatCSEP are covered by their
        versions, recorded in the ledger without invalidating results.
        """
        mod = self.func.__module__
        src = None
        if mod.split(".")[0] not in ("csep", "floatcsep"):
            try:
                path = inspect.getsourcefile(self.func)
                src = hashlib.sha256(open(path, "rb").read()).hexdigest() if path else None
            except (TypeError, OSError):
                src = None
        return {
            "func": f"{mod}.{self.func.__name__}",
            "func_kwargs": self.func_kwargs,
            "ref_model": self.ref_model,
            "type": self.type,
            "module": src,
        }

    def read_results(
        self, window: Union[str, Sequence[datetime.datetime]], models: Union[Model, List[Model]]
    ) -> List:
        """
        Reads an Evaluation result for a given time window and returns a list of the results for
        all tested models.
        """

        test_results = self.results_repo.load_results(self, window, models)

        return test_results

    def as_dict(self) -> dict:
        """
        Represents an Evaluation instance as a dictionary, which can be serialized and then
        parsed
        """
        out = {"type": self.type}
        included = ["model", "ref_model", "func_kwargs"]
        for k, v in self.__dict__.items():
            if k in included and v:
                out[k] = v
        mod = self.func.__module__
        sep = "." if mod.split(".")[0] in ("csep", "floatcsep") else ":"
        func_str = f"{mod}{sep}{self.func.__name__}"

        plot_func_str = []
        for i, j, k in zip(self.plot_func or [], self.plot_args or [], self.plot_kwargs or []):
            pfunc = {f"{i.__module__}.{i.__name__}": {"plot_args": j, "plot_kwargs": k}}
            plot_func_str.append(pfunc)

        return {self.name: {**out, "func": func_str, "plot_func": plot_func_str}}

    def __str__(self):
        return (
            f"name: {self.name}\n"
            f"function: {self.func.__name__}\n"
            f"reference model: {self.ref_model}\n"
            f"kwargs: {self.func_kwargs}\n"
        )

    @classmethod
    def from_dict(cls, record):
        """Parses a dictionary and re-instantiate an Evaluation object."""
        if len(record) != 1:
            raise IndexError("A single test has not been passed")
        name = next(iter(record))
        return cls(name=name, **record[name])


def register(kind: str) -> Callable:
    """
    Registers a test function with its kind, so it can be used in a tests configuration
    without ``type:``. The function is then referenced as ``func: module:function``.

    Args:
        kind (str): One of :attr:`Evaluation.KINDS`.

    Example:
        ::

            @register("consistency")
            def zero_rate_s_test(forecast, catalog, alpha=1000.0):
                ...
    """
    if kind not in Evaluation.KINDS:
        raise ValueError(f"kind '{kind}' is not one of {Evaluation.KINDS}")

    def wrap(func):
        Evaluation._REGISTRY[f"{func.__module__}.{func.__name__}"] = kind
        return func

    return wrap
