import datetime
import filecmp
import functools
import hashlib
import logging
import multiprocessing
import os
import re
import shutil
import threading
from os.path import join, abspath, relpath, dirname, isfile, split, exists
from concurrent.futures import ProcessPoolExecutor
from logging.handlers import QueueHandler, QueueListener
from pathlib import Path
from typing import Union, List, Dict, Sequence, Optional

import numpy
import pandas
import yaml
import scipy


from floatcsep.evaluation import Evaluation
from floatcsep.infrastructure.logger import add_fhandler
from floatcsep.model import Model, TimeDependentModel
from floatcsep import schema
from floatcsep.schema import check_experiment, check_entries
from floatcsep.space import TestingSpace
from floatcsep.infrastructure.registries import ExperimentRegistry
from floatcsep.infrastructure.repositories import parse_coverage, ResultsRepository, CatalogRepository
from floatcsep.utils.helpers import (
    NoAliasLoader,
    read_time_cfg,
    read_region_cfg,
    read_input_cfg,
    timewindow2str,
    parse_nested_dicts,
    task_seed,
    parse_bytes,
    str2timewindow,
)
from floatcsep.infrastructure.engine import Task, TaskGraph
from floatcsep.infrastructure.ledger import Ledger
from floatcsep.infrastructure.logger import log_models_tree, log_results_tree

log = logging.getLogger("floatLogger")


class Experiment:
    """
    Main class that handles an Experiment's context. Contains all the specifications,
    instructions and methods to carry out an experiment.

    Args:
        name (str): Experiment name
        time_config (dict): Contains all the temporal specifications.
            It can contain the following keys:

            - start_date (:class:`datetime.datetime`):
              Experiment start date
            - end_date (:class:`datetime.datetime`):
              Experiment end date
            - exp_class (:class:`str`):
              `ti` (Time-Independent) or `td` (Time-Dependent)
            - intervals (:class:`int`): Number of testing intervals/windows
            - horizon (:class:`str`, :py:class:`float`): Time length of the
              forecasts (e.g. 1, 10, `1 year`, `2 days`). `ti` defaults to
              years, `td` to days.
            - growth (:class:`str`): `incremental` or `cumulative`
            - offset (:class:`float`): recurrence of forecast creation.

            For further details, see :func:`~floatcsep.utils.time_windows_ti`
            and :func:`~floatcsep.utils.time_windows_td`

        region_config (dict): Contains all the spatial and magnitude
            specifications. It must contain the following keys:

            - region (:py:class:`str`,
              :class:`csep.core.regions.CartesianGrid2D`): The geographical
              region, which can be specified as:
              (i) the name of a :mod:`csep`/:mod:`floatcsep` default region
              function (e.g. :func:`~csep.core.regions.california_relm_region`)
              (ii) the name of a user function or
              (iii) the path to a lat/lon file
            - mag_min (:class:`float`): Minimum magnitude of the experiment
            - mag_max (:class:`float`): Maximum magnitude of the experiment
            - mag_bin (:class:`float`): Magnitud bin size
            - magnitudes (:class:`list`, :class:`numpy.ndarray`): Explicit
              magnitude bins
            - depth_min (:class:`float`): Minimum depth. Defaults to -2
            - depth_max (:class:`float`): Maximum depth. Defaults to 6000

        input_config (dict): Settings of the data handed to the models, as opposed to the
            testing settings above. Contains a ``catalog`` block with the filters applied to
            the main catalog before it is written as a model's input catalog:

            - region: Spatial domain of the input catalog (same options as the testing
              ``region``). Defaults to no spatial filter.
            - mag_min, mag_max (:class:`float`): Magnitude range of the input catalog.
              Default to the testing magnitude range.
            - depth_min, depth_max (:class:`float`): Depth range of the input catalog.
              Default to no depth filter.
            - start_date (:class:`datetime.datetime`): Earliest event of the input catalog.
              Defaults to no lower bound. The upper bound is always the forecast start.

            See :func:`~floatcsep.utils.helpers.read_input_cfg`.

        model_config (str): Path to the models' configuration file
        test_config (str): Path to the evaluations' configuration file
        run_mode (str): 'sequential' or 'parallel'
        default_test_kwargs (dict): Default values for the testing
         (seed, number of simulations, etc.)
        postprocess (dict): Contains the instruction for postprocessing
         (e.g. plot forecasts, catalogs)
        **kwargs: see Note

    Note:
        Instead of using `time_config` and `region_config`, an Experiment can
        be instantiated using these dicts as keywords. (e.g. ``Experiment(
        **time_config, **region_config)``, ``Experiment(start_date=start_date,
        intervals=1, region='csep-italy', ...)``
    """

    def __init__(
        self,
        name: str = None,
        doi: str = None,
        authors: str = None,
        journal: str = None,
        manuscript_doi: str = None,
        catalog_doi: str = None,
        last_run: str = None,
        floatcsep_version: str = None,
        pycsep_version: str = None,
        exp_time: str = None,
        LICENSE: str = None,
        time_config: dict = None,
        region_config: dict = None,
        input_config: dict = None,
        catalog: str = None,
        models: str = None,
        tests: str = None,
        postprocess: str = None,
        default_test_kwargs: dict = None,
        run_dir: str = "results",
        run_mode: str = "sequential",
        stage_dir: ... = "results",
        report_hook: dict = None,
        **kwargs,
    ) -> None:
        init = {k: v for k, v in locals().items() if k not in ("self", "kwargs", "__class__")}
        self.init_kwargs = {**init, **kwargs}
        # todo
        #  - instantiate from full experiment register (ignoring test/models
        #  config), or self-awareness functions?
        #  - instantiate as python objects (models/tests config)
        #  - check if model region matches experiment region for nonQuadTree?
        #    Or filter region?
        # Instantiate

        workdir = Path(kwargs.get("path", os.getcwd())).resolve()
        if kwargs.get("timestamp", False):
            run_dir = Path(run_dir, f"run_{datetime.datetime.utcnow().date().isoformat()}")
        os.makedirs(Path(workdir, run_dir), exist_ok=True)

        self.name = name if name else "floatingExp"
        self.authors = authors if authors else None
        self.doi = doi if doi else None
        self.journal = journal if journal else None
        self.manuscript_doi = manuscript_doi if manuscript_doi else None
        self.catalog_doi = catalog_doi if catalog_doi else None
        self.last_run = last_run if last_run else None
        self.floatcsep_version = floatcsep_version if floatcsep_version else None
        self.pycsep_version = pycsep_version if pycsep_version else None
        self.exp_time = exp_time if exp_time else None
        self.LICENSE = LICENSE if LICENSE else None

        self.registry = ExperimentRegistry.factory(workdir=workdir, run_dir=run_dir)
        self.results_repo = ResultsRepository(self.registry)
        self.catalog_repo = CatalogRepository(self.registry)
        run_hash = hashlib.sha1(self.registry.run_dir.as_posix().encode()).hexdigest()[:8]
        self.run_id = f"{re.sub(r'[^A-Za-z0-9._-]', '_', self.name)}_{run_hash}"

        self.config_file = kwargs.get("config_file", None)
        self.original_config = kwargs.get("original_config", None)
        self.original_run_dir = kwargs.get("original_run_dir", None)
        self.run_dir = run_dir
        self.run_mode = run_mode
        self.stage_dir = stage_dir
        self.seed = kwargs.get("seed", None)
        self.time_config = read_time_cfg(time_config, **kwargs)
        self.region_config = read_region_cfg(region_config, **kwargs)
        self.input_config = read_input_cfg(input_config, self.region_config, **kwargs)
        self.space = TestingSpace.from_config(self.region_config)
        self.model_config = models if isinstance(models, str) else None
        self.test_config = tests if isinstance(tests, str) else None

        logger = kwargs.get("logging", False)
        if logger:
            filename = "experiment.log" if logger is True else logger
            self.registry.logger = os.path.join(workdir, run_dir, filename)
            log.info(f"Logging at {self.registry.logger}")
            add_fhandler(self.registry.logger)

        log.debug("-------- BEGIN OF RUN --------")
        log.info(f"Setting up experiment {self.name}:")
        log.info(f"\tStart: {self.start_date}")
        log.info(f"\tEnd: {self.end_date}")
        log.info(f"\tTime windows: {len(self.time_windows)}")
        log.info(f"\tRegion: {self.region.name if self.region else None}")
        log.info(
            f"\tMagnitude range: [{numpy.min(self.magnitudes)},"
            f" {numpy.max(self.magnitudes)}]"
        )
        exp_class_str = (
            "Time-Dependent"
            if self.exp_class in ("td", "time-dependent")
            else "Time-Independent"
        )
        log.info(f"\tExperiment class: {exp_class_str}")
        if self.input_config:
            inp = self.input_config["catalog"]
            inp_region = inp["region"].name if inp["region"] is not None else None
            log.info(
                f"\tInput catalog: region {inp_region}, "
                f"magnitudes [{inp['mag_min']}, {inp['mag_max']}), "
                f"depths [{inp.get('depth_min')}, {inp.get('depth_max')}), "
                f"from {inp.get('start_date')}"
            )

        self.catalog = None
        self.models = []
        self.tests = []

        self.postprocess = postprocess if postprocess else {}
        self.default_test_kwargs = default_test_kwargs
        self.catalog_repo.set_main_catalog(
            catalog, self.time_config, self.region_config, self.input_config, self.space
        )
        if kwargs.get("coverage") is not None:
            self.catalog_repo.release = parse_coverage(kwargs["coverage"])

        self.models = self.set_models(
            models or kwargs.get("model_config"), kwargs.get("order", None)
        )
        self.tests = self.set_tests(tests or kwargs.get("test_config"))

        self.task_graph = None

        self.report_hook = report_hook if report_hook else {}
        self.force_rerun = kwargs.get("force_rerun", False)
        self.rerun_stale = kwargs.get("rerun_stale", False)
        self.latency = pandas.Timedelta(kwargs.get("latency") or 0).to_pytimedelta()
        self.test_latency = pandas.Timedelta(kwargs.get("test_latency") or 0).to_pytimedelta()
        self.concurrent_tasks = kwargs.get("concurrent_tasks", None)
        self.executor = kwargs.get("executor", "processes")
        if self.executor not in ("threads", "processes"):
            raise ValueError(f"executor must be 'threads' or 'processes', not '{self.executor}'")
        self.ledger = None

    def __getattr__(self, item: str) -> object:
        """
        Override built-in method to return the experiment attributes by also using the command
        ``experiment.{attr}``. Adds also to the experiment scope the keys of
        :attr:`region_config` or :attr:`time_config`. These are: ``start_date``, ``end_date``,
        ``time_windows``, ``horizon``, ``offset``, ``region``, ``magnitudes``, ``mag_min``,
        `mag_max``, ``mag_bin``, ``depth_min`` depth_max .
        """

        try:
            return self.__dict__[item]
        except KeyError:
            try:
                return self.time_config[item]
            except KeyError:
                try:
                    return self.region_config[item]
                except KeyError:
                    raise AttributeError(
                        f"Experiment '{self.name}'" f" has no attribute '{item}'"
                    ) from None

    def __dir__(self):
        """Adds the time and region configs keys the to instance scope."""

        _dir = (
            list(super().__dir__()) + list(self.time_config.keys()) + list(self.region_config)
        )
        return sorted(_dir)

    def set_models(self, model_config: Union[Dict, str, List], order: List = None) -> List:
        """
        Parse the models' configuration file/dict. Instantiates all the models as
        :class:`floatcsep.model.Model` and store them into :attr:`Experiment.models`.

        Args:
            model_config (dict, list, str): configuration file or dictionary
             containing the model initialization attributes, as defined in
             :meth:`~floatcsep.model.Model`
            order (list): desired order of models
        """

        models = []
        if isinstance(model_config, str):
            modelcfg_path = self.registry.abs(model_config)
            _dir = self.registry.abs_dir(model_config)
            with open(modelcfg_path, "r") as file_:
                config_dict = yaml.load(file_, NoAliasLoader)
        elif isinstance(model_config, (dict, list)):
            config_dict = model_config
            _dir = self.registry.workdir
        elif model_config is None:
            return models
        else:
            raise NotImplementedError(
                f"Load for model type" f" {model_config.__class__}" f"not implemented "
            )
        check_entries(config_dict, schema.MODEL, "model")
        for element in config_dict:
            # Check if the model is unique or has multiple submodels

            if not any("flavours" in i for i in element.values()):
                name_ = next(iter(element))
                path_ = self.registry.rel(_dir, element[name_]["path"])
                model_i = {
                    name_: {
                        **element[name_],
                        "model_path": path_,
                        "workdir": self.registry.workdir,
                    }
                }
                model_i[name_].pop("path")
                models.append(Model.factory(model_i))

            else:
                model_flavours = list(element.values())[0]["flavours"].items()
                for flav, flav_path in model_flavours:
                    name_super = next(iter(element))
                    path_super = element[name_super].get("path", "")
                    path_sub = self.registry.rel(_dir, path_super, flav_path)
                    # updates name of submodel
                    name_flav = f"{name_super}@{flav}"
                    model_ = {
                        name_flav: {
                            **element[name_super],
                            "model_path": path_sub,
                            "workdir": self.registry.workdir,
                        }
                    }
                    model_[name_flav].pop("path")
                    model_[name_flav].pop("flavours")
                    models.append(Model.factory(model_))

        # Checks if there is any repeated model.
        names_ = [i.name for i in models]
        if len(names_) != len(set(names_)):
            reps = set([i for i in names_ if (sum([j == i for j in names_]) > 1)])
            one = not bool(len(reps) - 1)
            log.warning(
                f'Warning: Model{"s" * (not one)} {reps}'
                f' {"is" * one + "are" * (not one)} repeated'
            )
        log.info(f"\tModels: {[i.name for i in models]}")
        for m in models:
            m.space = self.space
        if order:
            models = [models[i] for i in order]

        return models

    def get_model(self, name: str) -> Model:
        """Returns a Model by its name string."""
        for model in self.models:
            if model.name == name:
                return model
        raise Exception(f"No existing model with name {name}")

    def get_test(self, name: str) -> Evaluation:
        """Returns an Evaluation by its name string."""
        for test in self.tests:
            if test.name == name:
                return test
        raise Exception(f"No existing evaluation with name {name}")

    def stage_models(self, build: bool = True) -> None:
        """
        Stages all the experiment's models. See :meth:`floatcsep.model.Model.stage`

        Args:
            build: If False, only the forecast paths are set (no clone, download or
                environment build), to read the outputs of a previous run.
        """
        log.info("Staging models" if build else "Reading models")
        # inputs of an incremental experiment are made once, so they are kept per window and not in tmp
        inc = self.catalog_repo.mode == "incremental"
        mode = "parallel" if inc else self.run_mode
        stage_dir = self.run_dir if inc and self.stage_dir == "tmp" else self.stage_dir
        for i in self.models:
            i.stage(
                self.time_windows,
                run_mode=mode,
                stage_dir=stage_dir,
                run_id=self.run_id,
                build=build,
            )
            self.registry.add_model_registry(i)

    def set_tests(self, test_config: Union[str, Dict, List]) -> list:
        """
        Parse the tests' configuration file/dict. Instantiate them as
        :class:`floatcsep.evaluation.Evaluation` and store them into
        :attr:`Experiment.tests`.

        Args:
            test_config (dict, list, str): configuration file or dictionary
             containing the evaluation initialization attributes, as defined in
             :meth:`~floatcsep.evaluation.Evaluation`
        """
        tests = []

        if isinstance(test_config, str):

            with open(self.registry.abs(test_config), "r") as config:
                config_dict = yaml.load(config, NoAliasLoader)
            check_entries(config_dict, schema.TEST, "test")

            for eval_dict in config_dict:
                eval_i = Evaluation.from_dict(eval_dict)
                eval_i.results_repo = self.results_repo
                eval_i.catalog_repo = self.catalog_repo
                tests.append(eval_i)

        elif isinstance(test_config, (dict, list)):
            check_entries(test_config, schema.TEST, "test")
            for eval_dict in test_config:
                eval_i = Evaluation.from_dict(eval_dict)
                eval_i.results_repo = self.results_repo
                eval_i.catalog_repo = self.catalog_repo
                tests.append(eval_i)

        log.info(f"\tEvaluations: {[i.name for i in tests]}")

        return tests

    def set_tree(self):
        self.registry.build_tree(self.time_windows, self.models, self.tests, self.run_mode)

    def set_tasks(self) -> None:
        """
        Lazy definition of the experiment core tasks by wrapping instances,
        methods and arguments. Creates a graph with task nodes, while assigning
        task-parents to each node, depending on each Evaluation signature.
        The tasks can then be run in sequential as a list or asynchronous
        using the graph's node dependencies.
        For instance:

        * A forecast can only be made if catalog was filtered to its window
        * A consistency test can be run if the forecast exists in a window
        * A comparison test requires the forecast and ref forecast
        * A sequential test requires the forecasts exist for all windows
        * A batch test requires all forecast exist for a given window.

        See :func:`plan_tasks`.
        """

        self.set_tree()

        log.debug("Pre-run forecast summary")
        log_models_tree(log, self.registry, self.time_windows)
        log.debug("Pre-run result summary")
        log_results_tree(log, self.registry)

        log.info("Setting up experiment's tasks")
        self.catalog_repo.update()
        coverage = self.catalog_repo.coverage
        if coverage is not None:
            coverage -= self.latency
            log.info(f"Catalog coverage: windows up to {coverage} can be forecast")
            log.info(f"Windows up to {coverage - self.test_latency} can be tested")
        self.ledger = Ledger(
            Path(self.registry.run_dir, "ledger.db"),
            self.registry.workdir,
            rerun_stale=self.rerun_stale,
            force=self.force_rerun,
        )
        self.task_graph = plan_tasks(
            timewindow2str(self.time_windows),
            self.models,
            self.tests,
            self.registry,
            td=self.exp_class in ("td", "time_dependent"),
            force=self.force_rerun,
            ledger=self.ledger,
            seed=self.seed,
            catalog=self.registry.abs(self.catalog_repo.cat_path) if self.catalog_repo.cat_path else None,
            coverage=coverage,
            test_latency=self.test_latency,
            frozen=self.catalog_repo.mode == "incremental",
            filters={
                "test": self.space.filters(),
                "region": getattr(self.region, "name", None),
                "input": {
                    k: getattr(v, "name", v) for k, v in self.catalog_repo.input_cat_config.items()
                },
            },
        )

    def run(self) -> None:
        """
        Run the task tree.

        todo:
         - Cleanup forecast (perhaps add a clean task in self.prepare_tasks,
            after all test had been run for a given forecast)
         - Memory monitor?
         - Queuer?
        """

        ledger = self.__dict__.get("ledger")
        pending = getattr(self.task_graph, "pending", [])
        if pending:
            if ledger:
                for key in pending:
                    ledger.mark(key, "pending")
            log.info(f"{len(pending)} tasks are pending until the catalog covers their windows")
        run = functools.partial(execute, self)
        executor = self.__dict__.get("executor", "processes")
        threads = self.run_mode == "parallel" and executor != "processes"
        for m in self.models:
            m.reuse_forecast = not threads
        if self.run_mode == "parallel":
            cpu_count = os.cpu_count() or 4
            workers = getattr(self, "concurrent_tasks", None) or min(cpu_count, 32)
            if executor == "processes":
                self.catalog_repo.catalog
                kw = dict(self.init_kwargs, logging=False)
                kw["catalog"] = self.registry.abs(self.catalog_repo.cat_path).as_posix()
                ctx = multiprocessing.get_context("spawn")
                queue = ctx.Queue()
                listener = QueueListener(queue, *log.handlers, respect_handler_level=True)
                listener.start()
                try:
                    with ProcessPoolExecutor(
                        workers, mp_context=ctx, initializer=init_worker, initargs=(kw, queue)
                    ) as pool:
                        self.task_graph.run_parallel(
                            execute_in_worker, workers, pool=pool, estimate=self.estimate
                        )
                finally:
                    listener.stop()
            else:
                self.task_graph.run_parallel(run, workers, estimate=self.estimate)
        else:
            self.task_graph.run(run)
        log.debug("Post-run forecast registry")
        log_models_tree(log, self.registry, self.time_windows)
        log.debug("Post-run result summary")
        log_results_tree(log, self.registry)

        stale = ledger.stale if ledger else []
        if stale:
            names = "\n".join(f"  {self.task_graph.tasks[k]}" for k in stale[:20])
            more = f"\n  ... and {len(stale) - 20} more" if len(stale) > 20 else ""
            log.warning(
                f"{len(stale)} tasks are stale (their inputs changed since they ran) and kept"
                f" their old outputs:\n{names}{more}\nRerun them with --rerun-stale"
            )

        failed = self.task_graph.failed
        if failed:
            errors = "\n".join(f"  {self.task_graph.tasks[k]}: {e}" for k, e in failed.items())
            n = self.task_graph.ntasks
            raise RuntimeError(f"{len(failed)} of {n} tasks failed:\n{errors}")

    def estimate(self, task: Task) -> Optional[tuple]:
        """
        CPUs and memory a task needs, for the parallel dispatch. Catalog tasks, evaluations
        and forecasts given as files are light (1 cpu, no memory reserved). A model run uses
        its ``resources`` if set; otherwise what its earlier runs used (see
        :meth:`Ledger.history`): the largest peak memory among runs with an input catalog of
        similar size (half to twice), or else the smallest among larger inputs, or else the
        largest peak scaled to this input, times 1.2; and the median CPU use. Without earlier
        runs it returns None: the run goes with the model's declared needs (1 cpu), one at a
        time per model, and is measured.
        """
        model = self.get_model(task.model) if task.kind == "forecast" else None
        if model is None or not getattr(model, "func", None):
            return 1.0, 0
        res = getattr(model, "resources", None) or {}
        if "cpus" in res or "memory" in res:
            return float(res.get("cpus", 1)), parse_bytes(res.get("memory"))
        ledger = self.__dict__.get("ledger")
        hist = [h for h in (ledger.history(model.name) if ledger else []) if h.get("peak_memory")]
        if not hist:
            return None
        n = model.input_size(task.window)
        peaks = [(h.get("n_input", 0), h["peak_memory"]) for h in hist]
        similar = [p for k, p in peaks if n / 2 <= k <= max(2 * n, 1)]
        larger = [p for k, p in peaks if k > max(2 * n, 1)]
        if similar:
            mem = max(similar)
        elif larger:
            mem = min(larger)
        else:
            top = max(peaks, key=lambda x: x[1])
            mem = top[1] * max(1.0, n / max(top[0], 1))
        cpu = sorted(h.get("cpu", 1.0) for h in hist)[len(hist) // 2]
        return max(0.5, round(cpu, 1)), int(mem * 1.2)

    def read_results(self, test: Evaluation, window: str) -> List:
        """
        Reads an Evaluation result for a given time window and returns a list of the results
        for all tested models.
        """

        return test.read_results(window, self.models)

    def make_repr(self) -> None:
        """
        Creates a reproducibility configuration file, re-directing the forecasts/catalog paths,
        in order to reproduce the existing results and compare them with previous runs.

        """
        log.info("Creating reproducibility config file")
        repr_config = self.registry.get_attr("repr_config")

        # Dropping region to results folder if it is a file
        configs = [self.region_config]
        if self.input_config:
            configs.append(self.input_config["catalog"])
        for cfg in configs:
            region_path = cfg.get("path", False)
            if isinstance(region_path, str):
                if isfile(region_path) and region_path:
                    new_path = join(self.registry.run_dir, cfg["path"])
                    shutil.copy2(region_path, new_path)
                    cfg.pop("path")
                    cfg["region"] = self.registry.rel(new_path)

        # Dropping catalog to results folder
        target_cat = join(
            self.registry.workdir, self.registry.run_dir, split(self.catalog_repo.cat_path)[-1]
        )
        if not exists(target_cat):
            shutil.copy2(self.registry.abs(self.catalog_repo.cat_path), target_cat)

        relative_path = Path(
            os.path.relpath(self.registry.workdir.as_posix(), self.registry.run_dir.as_posix())
        )
        self.registry.workdir = relative_path

        self.to_yml(repr_config.as_posix(), extended=True)

    def as_dict(self, extra: Sequence = (), extended=False) -> dict:
        """
        Converts an Experiment instance into a dictionary.

        Args:
            extra: additional instance attribute to include in the dictionary.
            extended: Include explicit parameters

        Returns:
            A dictionary with serialized instance's attributes, which are
            floatCSEP readable
        """

        dict_walk = {
            "name": self.name,
            "config_file": self.config_file,
            "path": self.registry.workdir.as_posix(),
            "run_dir": Path(self.registry.workdir, self.registry.run_dir.name),
            "time_config": {
                i: j
                for i, j in self.time_config.items()
                if (i not in ("time_windows",) or extended)
            },
            "region_config": {
                i: j
                for i, j in self.region_config.items()
                if (i not in ("magnitudes", "depths") or extended)
            },
        }
        if self.input_config:
            dict_walk["input_config"] = {
                "catalog": {
                    i: j for i, j in self.input_config["catalog"].items() if j is not None
                }
            }
        dict_walk.update(
            {
                "catalog": self.registry.rel(self.catalog_repo.cat_path).as_posix(),
                "models": [i.as_dict() for i in self.models],
                "tests": [i.as_dict() for i in self.tests],
            }
        )
        dict_walk.update(extra)
        return parse_nested_dicts(dict_walk)

    def to_yml(self, filename: str, **kwargs) -> None:
        """
        Serializes the :class:`~floatcsep.experiment.Experiment` instance into a .yml file.

        Note:
            This instance can then be reinstantiated using
            :meth:`~floatcsep.experiment.Experiment.from_yml`

        Args:
            filename: Name of the file onto which dump the instance
            **kwargs: Pass to :meth:`~floatcsep.experiment.Experiment.as_dict`

        Returns:
        """

        class NoAliasDumper(yaml.Dumper):
            def ignore_aliases(self, data):
                return True

        with open(filename, "w") as f_:
            yaml.dump(
                self.as_dict(**kwargs),
                f_,
                Dumper=NoAliasDumper,
                sort_keys=False,
                default_flow_style=False,
                indent=1,
                width=70,
            )

    @classmethod
    def from_yml(cls, config_yml: str, repr_dir=None, **kwargs):
        """
        Initializes an experiment from a .yml file. It must contain the.

        attributes described in the :class:`~floatcsep.experiment.Experiment`,
        :func:`~floatcsep.utils.read_time_config` and
        :func:`~floatcsep.utils.read_region_config` descriptions

        Args:
            config_yml (str): The path to the .yml file
            repr_dir (str): folder where to reproduce results

        Returns:
            An :class:`~floatcsep.experiment.Experiment` class instance
        """
        log.info(f"Initializing experiment from {config_yml} file")
        with open(config_yml, "r") as yml:

            # experiment configuration file
            _dict = yaml.load(yml, NoAliasLoader)
            check_experiment(_dict)
            _dir_yml = dirname(config_yml)

            # Only ABSOLUTE PATH
            _dict["path"] = abspath(join(_dir_yml, _dict.get("path", "")))

            # replaces run_dir case reproduce option is used
            if repr_dir:
                _dict["original_run_dir"] = _dict.get("run_dir", "results")
                _dict["run_dir"] = relpath(join(_dir_yml, repr_dir), _dict["path"])
                _dict["original_config"] = abspath(join(_dict["path"], _dict["config_file"]))
            else:
                _dict["run_dir"] = _dict.get("run_dir", kwargs.pop("run_dir", "results"))
            _dict["config_file"] = relpath(config_yml, _dir_yml)
            if "logging" in _dict:
                kwargs.pop("logging")

        # options given both in the file and the command line: the command line wins, if set
        for k in [k for k in kwargs if k in _dict]:
            v = kwargs.pop(k)
            if v is not None:
                _dict[k] = v
        return cls(**_dict, **kwargs)


def plan_tasks(
    windows: List[str],
    models: List[Model],
    tests: List[Evaluation],
    registry: ExperimentRegistry,
    td: bool = False,
    force: bool = False,
    ledger: Ledger = None,
    seed: int = None,
    catalog: str = None,
    coverage: datetime.datetime = None,
    frozen: bool = False,
    filters: dict = None,
    test_latency: datetime.timedelta = None,
) -> TaskGraph:
    """
    Plans the tasks of an experiment: test and input catalogs, forecasts and evaluations, each
    keyed by ``(kind, model, window, test)`` and linked to the tasks whose outputs it uses.
    The tasks are plain data, run by :func:`execute`.

    * A forecast of a time-dependent model run from source needs the input catalog of its
      window.
    * A consistency test needs the forecast and test catalog of its window, a comparative test
      also the reference forecast.
    * A sequential test needs the forecasts and test catalogs of all windows, a batch test the
      forecasts of all models in the last window.

    Windows go one after the other, so in sequential mode each window's input catalog is
    written right before its forecasts. Catalogs and forecasts given as files are always
    (re)read; forecasts run from source and evaluations are run when the ledger says so.

    Args:
        windows: Time window strings.
        models: Experiment models.
        tests: Experiment evaluations.
        registry: The experiment registry, with its tree built.
        td: Whether input catalogs are needed (time-dependent experiment).
        force: Whether to recreate existing forecasts (without a ledger).
        ledger: Run ledger. If given, it decides which tasks run.
        seed: Experiment seed. Each evaluation whose function takes a ``seed``, and each model
            with ``seed`` in its ``func_kwargs``, gets its own seed derived from this one (or
            from its own ``seed``, if an integer) and its task key, see
            :func:`~floatcsep.utils.helpers.task_seed`. The seed is part of the task spec.
        catalog: Path of the stored main catalog. A ``catalog`` task records its hash, and the
            test and input catalogs depend on it (unless ``frozen``).
        coverage: Time up to which the catalog is complete. A window is forecast once the
            coverage reaches its start and tested once it reaches its end; until then its
            tasks are not planned and are listed in :attr:`TaskGraph.pending`. None: no limit.
        frozen: Catalogs of an incremental experiment: the test and input catalogs of a
            window are made once, from the snapshot current at that time, and kept (they do
            not depend on the main catalog).
        filters: The settings the test and input catalogs are filtered with, part of their
            spec, so changing them makes the catalogs (and what uses them) stale.
        test_latency: Time a window waits after its end before it is tested, e.g. so that its
            events are revised (forecasts from the real-time catalog, tests a week later): a
            window is tested once ``coverage - test_latency`` reaches its end. None: no wait.

    Returns:
        The task graph.
    """
    graph = TaskGraph(ledger=ledger)
    specs = {m.name: m.fingerprint() for m in models}
    tdm = [m for m in models if isinstance(m, TimeDependentModel)]

    def fc(m, w):
        return "forecast", m, w, None

    def cat(w):
        return "test_catalog", None, w, None

    def covered(w, edge):
        if coverage is None:
            return True
        lag = test_latency if edge == 1 and test_latency else datetime.timedelta(0)
        return str2timewindow(w)[edge] <= coverage - lag

    def add(task, deps=(), ready=True):
        if ready and all(d in graph.tasks for d in deps):
            graph.add(task, deps)
        else:
            graph.pending.append(task.key)

    main = []
    if catalog and not frozen:
        main = [graph.add(Task("catalog", outputs=[catalog], always=True)).key]
    for w in windows:
        test_cat = Task(
            "test_catalog",
            window=w,
            spec={"window": w, **(filters or {})},
            outputs=[registry.get_test_catalog_key(w)],
            always=not frozen,
        )
        add(test_cat, main, covered(w, 1))
        if td:
            input_cat = Task(
                "input_catalog",
                window=w,
                spec={"window": w, **(filters or {})},
                outputs=[m.registry.get_input_catalog_key(w) for m in tdm],
                always=not frozen,
            )
            add(input_cat, main, covered(w, 0))
        for m in models:
            src = bool(getattr(m, "func", None))
            deps = [("input_catalog", None, w, None)] if td and src else []
            kw = {"force": force or (src and ledger is not None)}
            spec = specs[m.name]
            fk = getattr(m, "func_kwargs", None) or {}
            if src and "seed" in fk:
                base = fk["seed"] if isinstance(fk["seed"], int) else seed
                if base is not None:
                    kw["seed"] = task_seed(base, fc(m.name, w), bits=31)
                    spec = {**spec, "seed": kw["seed"]}
            res = getattr(m, "resources", None) or {}
            forecast = Task(
                "forecast",
                model=m.name,
                window=w,
                kwargs=kw,
                spec=spec,
                outputs=[m.registry.get_forecast_key(w)],
                always=not src,
                adopt=True,
                cpus=float(res.get("cpus", 1)),
                memory=parse_bytes(res.get("memory")),
            )
            add(forecast, deps, covered(w, 0))

    def evaluation(t, m, w, deps):
        key = ("evaluation", m.name, w, t.name)
        spec, kw = t.fingerprint(), {}
        base = t.func_kwargs.get("seed", seed) if t.takes_seed else None
        if base is not None:
            kw["seed"] = spec["seed"] = task_seed(base, key)
        outputs = [registry.get_result_key(w, t.name, m.name)]
        add(Task(*key, kwargs=kw, spec=spec, outputs=outputs), deps, covered(w, 1))

    # one window and model at a time, so its forecast is read once for all its tests
    for w in windows:
        for m in models:
            for t in tests:
                if t.type in ("consistency", "comparative"):
                    ref = [fc(t.ref_model, w)] if t.ref_model else []
                    evaluation(t, m, w, [fc(m.name, w)] + ref + [cat(w)])
    for t in tests:
        if t.type in ("sequential", "sequential_comparative"):
            for m in models:
                deps = [fc(m.name, w) for w in windows]
                if t.type == "sequential_comparative":
                    deps += [fc(t.ref_model, w) for w in windows]
                evaluation(t, m, windows[-1], deps + [cat(w) for w in windows])
        elif t.type == "batch":
            w = windows[-1]
            for m in models:
                evaluation(t, m, w, [fc(i.name, w) for i in models] + [cat(w)])
    return graph


def execute(exp: "Experiment", task: Task):
    """
    Runs a task of an experiment, resolving its key to the experiment's catalogs, models and
    tests.

    Args:
        exp: The experiment, with models staged and its tree built.
        task: The task.

    Returns:
        What the task returns (e.g. the run record of a model run).
    """
    if task.kind == "catalog":
        exp.catalog_repo.catalog
        return None
    if task.kind == "test_catalog":
        return exp.catalog_repo.set_test_cats(task.window)
    if task.kind == "input_catalog":
        tdm = [m for m in exp.models if isinstance(m, TimeDependentModel)]
        return exp.catalog_repo.set_input_cats(task.window, tdm)
    if task.kind == "forecast":
        return exp.get_model(task.model).create_forecast(task.window, **task.kwargs)
    if task.kind == "evaluation":
        test = exp.get_test(task.test)
        windows = timewindow2str(exp.time_windows)
        tw = windows if test.type in ("sequential", "sequential_comparative") else task.window
        ref = exp.get_model(test.ref_model) if test.ref_model else None
        if test.type == "batch":
            ref = exp.models
        return test.compute(
            tw, exp.get_model(task.model), ref_model=ref, region=exp.region, **task.kwargs
        )
    raise ValueError(f"Unknown task kind '{task.kind}'")


_worker = {}


def init_worker(kwargs: dict, queue) -> None:
    """
    Loads the experiment once in a worker process of a process pool. The worker logs to the
    parent through ``queue``, and only errors while the experiment is loaded. It exits when the
    parent process dies, so a killed run leaves no idle workers.
    """
    parent = multiprocessing.parent_process()
    if parent is not None:
        threading.Thread(target=lambda: (parent.join(), os._exit(1)), daemon=True).start()
    log.handlers = [QueueHandler(queue)]
    log.propagate = False
    log.setLevel(logging.ERROR)
    exp = Experiment(**kwargs)
    exp.stage_models(build=False)
    exp.set_tree()
    for m in exp.models:
        m.reuse_forecast = True
    _worker["exp"] = exp
    log.setLevel(logging.DEBUG)


def execute_in_worker(task: Task):
    return execute(_worker["exp"], task)


class ExperimentComparison:

    def __init__(self, original, reproduced, **kwargs):
        """"""
        self.original = original
        self.reproduced = reproduced

        self.num_results = {}
        self.file_comp = {}

    @staticmethod
    def obs_diff(obs_orig, obs_repr):

        return numpy.abs(
            numpy.divide((numpy.array(obs_orig) - numpy.array(obs_repr)), numpy.array(obs_orig))
        )

    @staticmethod
    def test_stat(test_orig, test_repr):

        if isinstance(test_orig[0], str):
            if not isinstance(test_orig[1], str):
                stats = numpy.array(
                    [0, numpy.divide((test_repr[1] - test_orig[1]), test_orig[1]), 0, 0]
                )
            else:
                stats = None
        else:
            stats_orig = numpy.array(
                [numpy.mean(test_orig), numpy.std(test_orig), scipy.stats.skew(test_orig)]
            )
            stats_repr = numpy.array(
                [numpy.mean(test_repr), numpy.std(test_repr), scipy.stats.skew(test_repr)]
            )

            ks = scipy.stats.ks_2samp(test_orig, test_repr)
            stats = [*numpy.divide(numpy.abs(stats_repr - stats_orig), stats_orig), ks.pvalue]
        return stats

    def get_results(self):

        win_orig = timewindow2str(self.original.time_windows)

        tests_orig = self.original.tests

        models_orig = [i.name for i in self.original.models]

        results = dict.fromkeys([i.name for i in tests_orig])

        for test in tests_orig:
            if test.type in ["consistency", "comparative"]:
                results[test.name] = dict.fromkeys(win_orig)
                for tw in win_orig:
                    results_orig = self.original.read_results(test, tw)
                    results_repr = self.reproduced.read_results(test, tw)
                    results[test.name][tw] = {
                        models_orig[i]: {
                            "observed_statistic": self.obs_diff(
                                results_orig[i].observed_statistic,
                                results_repr[i].observed_statistic,
                            ),
                            "test_statistic": self.test_stat(
                                results_orig[i].test_distribution,
                                results_repr[i].test_distribution,
                            ),
                        }
                        for i in range(len(models_orig))
                    }

            else:
                results_orig = self.original.read_results(test, win_orig[-1])
                results_repr = self.reproduced.read_results(test, win_orig[-1])
                results[test.name] = {
                    models_orig[i]: {
                        "observed_statistic": self.obs_diff(
                            results_orig[i].observed_statistic,
                            results_repr[i].observed_statistic,
                        ),
                        "test_statistic": self.test_stat(
                            results_orig[i].test_distribution, results_repr[i].test_distribution
                        ),
                    }
                    for i in range(len(models_orig))
                }

        return results

    @staticmethod
    def get_hash(filename):

        with open(filename, "rb") as f:
            bytes_file = f.read()
            readable_hash = hashlib.sha256(bytes_file).hexdigest()
        return readable_hash

    def get_filecomp(self):

        win_orig = timewindow2str(self.original.time_windows)

        tests_orig = self.original.tests

        models_orig = [i.name for i in self.original.models]

        results = dict.fromkeys([i.name for i in tests_orig])

        for test in tests_orig:
            if test.type in ["consistency", "comparative"]:
                results[test.name] = dict.fromkeys(win_orig)
                for tw in win_orig:
                    results[test.name][tw] = dict.fromkeys(models_orig)
                    for model in models_orig:
                        orig_path = self.original.registry.get_result_key(tw, test, model)
                        repr_path = self.reproduced.registry.get_result_key(tw, test, model)

                        results[test.name][tw][model] = {
                            "hash": (self.get_hash(orig_path) == self.get_hash(repr_path)),
                            "byte2byte": filecmp.cmp(orig_path, repr_path),
                        }
            else:
                results[test.name] = dict.fromkeys(models_orig)
                for model in models_orig:
                    orig_path = self.original.registry.get_result_key(win_orig[-1], test, model)
                    repr_path = self.reproduced.registry.get_result_key(
                        win_orig[-1], test, model
                    )
                    results[test.name][model] = {
                        "hash": (self.get_hash(orig_path) == self.get_hash(repr_path)),
                        "byte2byte": filecmp.cmp(orig_path, repr_path),
                    }
        return results

    def compare_results(self):

        self.num_results = self.get_results()
        self.file_comp = self.get_filecomp()
