# python libraries
import copy
import functools
import hashlib
import importlib
import logging
import os
import re
import subprocess
from pathlib import Path
from datetime import datetime, date, time
from typing import Union, Mapping, Sequence, Any, Optional

import matplotlib

# third-party libraries
import numpy
import pandas
import seaborn
import yaml
from matplotlib import pyplot
from matplotlib.lines import Line2D

# pyCSEP libraries
import csep.core
import csep.core.binomial_evaluations
import csep.core.brier_evaluations
import csep.utils
from csep.core.catalogs import CSEPCatalog
from csep.core.exceptions import CSEPCatalogException
from csep.core.forecasts import GriddedForecast
from csep.core.poisson_evaluations import (
    paired_t_test,
    w_test,
    _poisson_likelihood_test,
)
from csep.core.regions import CartesianGrid2D
from csep.models import EvaluationResult
from csep.utils.calc import cleaner_range
from matplotlib.dates import AutoDateLocator, DateFormatter
from csep.utils.constants import SECONDS_PER_DAY, SECONDS_PER_HOUR

# floatCSEP libraries
import floatcsep.utils.accessors
import floatcsep.utils.file_io

_UNITS = ["years", "months", "weeks", "days"]


log = logging.getLogger("floatLogger")


def parse_csep_func(func):
    """
    Search in pyCSEP and floatCSEP a function or method whose name matches the provided string.

    Args:
        func (str, obj) : representing the name of the pycsep/floatcsep function
            or method

    Returns:

        The callable function/method object. If it was already callable,
        returns the same input
    """

    def recgetattr(obj, attr, *args):
        def _getattr(obj_, attr_):
            return getattr(obj_, attr_, *args)

        return functools.reduce(_getattr, [obj] + attr.split("."))

    if callable(func):
        return func
    elif func is None:
        return func
    elif ":" in func:
        module, name = func.split(":", 1)
        return recgetattr(importlib.import_module(module), name)
    else:
        _target_modules = [
            csep,
            csep.core,
            csep.utils,
            csep.plots,
            csep.core.regions,
            floatcsep.utils.helpers,
            floatcsep.utils.accessors,
            floatcsep.utils.file_io.HDF5Serializer,
            floatcsep.utils.file_io.GriddedForecastParsers,
            floatcsep.utils.file_io.CatalogForecastParsers,
        ]
        for module in _target_modules:
            try:
                return recgetattr(module, func)
            except AttributeError:
                pass
        raise AttributeError(
            f"Evaluation/Plot/Region function {func} has not yet been"
            f" implemented in floatcsep or pycsep"
        )


def parse_bytes(value) -> int:
    """Memory size as bytes, from a number or a string such as ``512m`` or ``4g``."""
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    units = {"k": 1 << 10, "m": 1 << 20, "g": 1 << 30, "t": 1 << 40}
    v = str(value).strip().lower().rstrip("b")
    if v and v[-1] in units:
        return int(float(v[:-1]) * units[v[-1]])
    return int(float(v))


def task_seed(seed: int, key: Sequence, bits: int = 32) -> int:
    """
    Seed of one task, derived from a base seed and the task key, so every task gets its own
    stream of random numbers that does not depend on the order or the process the tasks run in.

    Args:
        seed: Base seed.
        key: Task key.
        bits: Size of the seed. Model seeds use 31 bits, so that they fit a signed 32-bit
            integer (e.g. R's ``set.seed``); evaluation seeds keep 32 bits.

    Returns:
        An integer in ``[0, 2**bits)``, valid for ``numpy.random.seed`` and ``default_rng``.
    """
    blob = f"{seed}|" + "|".join("" if k is None else str(k) for k in key)
    return int(hashlib.sha256(blob.encode()).hexdigest()[:8], 16) % (1 << bits)


def dir_hash(root: Union[str, Path], skip: Sequence[str] = ("input", "forecasts")) -> str:
    """
    MD5 of the files (paths and contents) of a folder, skipping the top-level folders in
    ``skip`` and, at any level, hidden folders, ``__pycache__``, ``*.egg-info`` and virtual
    environments.
    """
    root = Path(root)
    md5 = hashlib.md5()
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = sorted(
            d
            for d in dirs
            if not (Path(dirpath) == root and d in skip)
            and not d.startswith(".")
            and d != "__pycache__"
            and not d.endswith(".egg-info")
            and not Path(dirpath, d, "pyvenv.cfg").exists()
        )
        for fn in sorted(files):
            path = Path(dirpath, fn)
            if not path.is_file():
                continue
            md5.update(path.relative_to(root).as_posix().encode())
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    md5.update(chunk)
    return md5.hexdigest()


def source_version(path: Union[str, Path], skip: Sequence[str] = ("input", "forecasts")) -> str:
    """
    Version of a model source folder. Inside a git repository (the model's own or a parent
    one), the hash of the files git lists as source in the folder: tracked files plus new
    files that are not ignored, with their contents. So commits of a parent repository and
    files the model writes and ignores (forecasts, caches) do not count, while uncommitted
    edits do. The top-level ``input`` and ``forecasts`` folders, written by floatCSEP at run
    time, are always left out. Outside git, the :func:`dir_hash` of the folder.
    """
    path = Path(path)
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "ls-files", "-z", "--cached", "--others",
             "--exclude-standard", "--", "."],
            capture_output=True,
            check=True,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError):
        return f"md5:{dir_hash(path, skip)}"
    md5 = hashlib.md5()
    files = [f for f in out.decode().split("\0") if f and f.split("/")[0] not in skip]
    for rel in sorted(files):
        f = path / rel
        if f.is_file():
            md5.update(rel.encode())
            md5.update(f.read_bytes())
    return f"git:{md5.hexdigest()}"


def parse_timedelta_string(window, exp_class="ti"):
    """
    Parses a number or string representing the length of a time window.

    Note:

        Numbers without unit are taken as years in time-independent experiments and as days in
        time-dependent ones.

    Args:

        window (str, int, float): length of the time window (e.g. ``1-days``, ``2.5 years``)
        exp_class (str): experiment class

    Returns:

        Formatted :py:class:`str` representing the length and
        unit (year, month, week, day) of the time window
    """
    if window is None:
        return None
    if isinstance(window, (int, float)) and not isinstance(window, bool):
        unit = "years" if exp_class == "ti" else "days"
        return f"{window:g}-{unit}"
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*-?\s*([a-zA-Z]+)\s*", str(window))
    units = [u for u in _UNITS if match and match.group(2).lower().rstrip("s") == u[:-1]]
    if not units:
        raise ValueError(
            f"Time window '{window}' is misspecified. Try the amount followed by the time unit"
            " (e.g. 1 day, 1 months, 3 years)"
        )
    return f"{match.group(1)}-{units[0]}"


def _time_offset(window: str) -> Union[pandas.DateOffset, pandas.Timedelta]:
    """
    Converts a time window string (e.g. ``7-days``) into a pandas offset. Months and years are
    calendar offsets, so windows keep the day of the month of their start.
    """
    n, unit = window.split("-")
    n = float(n)
    if unit in ("days", "weeks"):
        return pandas.Timedelta(**{unit: n})
    months = n * 12 if unit == "years" else n
    if not float(months).is_integer():
        raise ValueError(f"Time window '{window}' must be a whole number of months")
    return pandas.DateOffset(months=int(months))


def read_time_cfg(time_config, **kwargs):
    """
    Builds the temporal configuration of an experiment.

    Args:
        time_config (dict): Dictionary containing the explicit temporal
            attributes of the experiment (see `_attrs` local variable)
        **kwargs: Only the keywords contained in the local variable `_attrs`
            are captured. This ensures to capture the keywords passed
            to an :class:`~floatcsep.core.Experiment` object

    Returns:
        A dictionary containing the experiment time attributes and the time
        windows to be evaluated
    """
    _attrs = ["start_date", "end_date", "intervals", "horizon", "offset", "growth", "exp_class"]
    time_config = copy.deepcopy(time_config)
    if time_config is None:
        time_config = {}

    time_config.update({i: j for i, j in kwargs.items() if i in _attrs})
    experiment_class = str(time_config.get("exp_class", "ti")).lower().replace("-", "_")
    experiment_class = {"time_independent": "ti", "time_dependent": "td"}.get(
        experiment_class, experiment_class
    )
    if experiment_class not in ("ti", "td"):
        raise ValueError(f"exp_class must be 'ti' or 'td', not '{time_config['exp_class']}'")
    time_config["exp_class"] = experiment_class

    for key in ("start_date", "end_date"):
        value = time_config.get(key)
        if isinstance(value, date) and not isinstance(value, datetime):
            time_config[key] = datetime.combine(value, time(0))
    for key in ("horizon", "offset"):
        if time_config.get(key) is not None:
            time_config[key] = parse_timedelta_string(time_config[key], experiment_class)

    if not time_config.get("time_windows"):
        if experiment_class == "ti":
            time_config["time_windows"] = time_windows_ti(**time_config)
        elif experiment_class == "td":
            time_config["time_windows"] = time_windows_td(**time_config)
    else:
        time_config["start_date"] = time_config["time_windows"][0][0]
        time_config["end_date"] = time_config["time_windows"][-1][-1]

    return time_config


def _infer_grid_spacing(origins):
    """Infer square cell size from at least one pair of adjacent coordinates."""
    if origins.ndim != 2 or origins.shape[1] != 2 or not numpy.isfinite(origins).all():
        raise ValueError("Expected finite longitude and latitude pairs for grid spacing.")

    # Missing rows or columns can make a multiple of the cell size more common
    # than the actual spacing. A constant axis contributes no gaps.
    gaps = numpy.concatenate([numpy.diff(numpy.unique(axis)) for axis in origins.T])
    if not gaps.size or numpy.isclose(gaps.min(), 0):
        raise ValueError("Cannot infer grid spacing from indistinguishable coordinates.")

    # Avoid subtraction noise (e.g. 80.1 - 80.0) in the pyCSEP bin edges.
    dh = numpy.round(gaps.min(), 12)
    offsets = (origins - origins.min(axis=0)) / dh
    if not numpy.allclose(offsets, numpy.rint(offsets), rtol=0, atol=1e-6):
        raise ValueError("Region origins are not aligned at the inferred grid spacing.")
    return dh


def parse_region(region_data, magnitudes=None, path=""):
    """
    Resolves a region specification into a :class:`csep.core.regions.CartesianGrid2D`.

    Args:
        region_data (str, dict, CartesianGrid2D): Name of a pyCSEP/floatCSEP region function,
            a path to a text file with the cells' origins, or a region dictionary.
        magnitudes (array-like): Magnitude bins bound to the region. Can be None if the region
            is only used for spatial filtering.
        path (str): Directory from which to resolve a region file.

    Returns:
        A tuple ``(region, region_file)``. ``region_file`` is the path of the region file as
        given, or None if the region was not read from a file.
    """
    if region_data is None:
        return None, None
    if isinstance(region_data, CartesianGrid2D):
        return region_data, None
    try:
        return parse_csep_func(region_data)(name=region_data, magnitudes=magnitudes), None
    except AttributeError:
        pass

    if isinstance(region_data, str):
        filename = os.path.join(path, region_data)
        with open(filename, "r") as file_:
            parsed_region = file_.readlines()
        try:
            data = numpy.array(
                [re.split(r"\s+|,", i.strip()) for i in parsed_region], dtype=float
            )
        except ValueError:
            data = numpy.array(
                [re.split(r"\s+|,", i.strip()) for i in parsed_region[1:]], dtype=float
            )
        dh = _infer_grid_spacing(data)
        region = CartesianGrid2D.from_origins(
            data, name=region_data, magnitudes=magnitudes, dh=dh
        )
        return region, region_data

    region_data = dict(region_data)
    region_data["magnitudes"] = magnitudes
    return CartesianGrid2D.from_dict(region_data), None


def read_region_cfg(region_config, **kwargs):
    """
    Builds the region configuration of an experiment.

    Args:
        region_config (dict): Dictionary containing the explicit region
            attributes of the experiment (see `_attrs` local variable)
        **kwargs: Only the keywords contained in the local variable `_attrs`
            are captured. This ensures to capture the keywords passed
            to an :class:`~floatcsep.core.Experiment` object

    Returns:
        A dictionary containing the region attributes of the experiment
    """
    region_config = copy.deepcopy(region_config)
    _attrs = [
        "region",
        "mag_min",
        "mag_max",
        "mag_bin",
        "magnitudes",
        "last_bin",
        "depth_min",
        "depth_max",
        "mc_map",
        "mask",
    ]
    if region_config is None:
        region_config = {}
    region_config.update({i: j for i, j in kwargs.items() if i in _attrs})

    dmin = region_config.get("depth_min", -2)
    dmax = region_config.get("depth_max", 6000)
    depths = cleaner_range(dmin, dmax, dmax - dmin)
    magnitudes = region_config.get("magnitudes", None)
    if magnitudes is None:
        magmin = region_config["mag_min"]
        magmax = region_config["mag_max"]
        magbin = region_config["mag_bin"]
        magnitudes = cleaner_range(magmin, magmax, magbin)
    else:
        magnitudes = numpy.asarray(magnitudes, dtype=float)
        region_config.setdefault("mag_min", float(magnitudes[0]))
        region_config.setdefault("mag_max", float(magnitudes[-1]))

    for key in ("mc_map", "mask"):
        if region_config.get(key):
            region_config[key] = os.path.join(kwargs.get("path", ""), region_config[key])
    region, region_file = parse_region(
        region_config.get("region", None), magnitudes, kwargs.get("path", "")
    )
    if region_file:
        region_config["path"] = region_file

    region_config.update({"depths": depths, "magnitudes": magnitudes, "region": region})

    return region_config


def read_input_cfg(input_config, region_config=None, **kwargs):
    """
    Builds the configuration of the input data handed to the models (e.g., the input catalog of
    a time-dependent model), as opposed to the testing data defined by ``region_config`` and
    ``time_config``.

    The ``catalog`` block defines how the main catalog is filtered before being written as a
    model's input catalog, for each time window. Only the window end (the forecast start date)
    is set by the experiment. Admissible keys are ``region``, ``mag_min``, ``mag_max``,
    ``depth_min``, ``depth_max`` and ``start_date``. Missing magnitudes default to those of
    ``region_config``. A missing region, depths or start date means no filter, which is also
    what an absent ``input_config`` does.

    Args:
        input_config (dict): Dictionary with an (optional) ``catalog`` block.
        region_config (dict): Parsed experiment region configuration, used for defaults.
        **kwargs: ``path`` is used to resolve a region file relative to the config file.

    Returns:
        A dictionary with a ``catalog`` block holding the resolved input catalog settings, or
        an empty dictionary if no input configuration was given.
    """
    if not input_config:
        return {}
    input_config = copy.deepcopy(input_config)
    region_config = region_config or {}
    cat_cfg = input_config.get("catalog") or {}
    _attrs = ["region", "mag_min", "mag_max", "depth_min", "depth_max", "start_date"]
    unknown = set(cat_cfg) - set(_attrs) - {"path"}
    if unknown:
        raise ValueError(
            f"Unknown keys in input_config.catalog: {sorted(unknown)}. "
            f"Admissible keys are {_attrs}"
        )

    cat_cfg.setdefault("mag_min", region_config.get("mag_min"))
    cat_cfg.setdefault("mag_max", region_config.get("mag_max"))

    start = cat_cfg.get("start_date")
    if isinstance(start, str):
        cat_cfg["start_date"] = datetime.fromisoformat(start)
    elif isinstance(start, date) and not isinstance(start, datetime):
        cat_cfg["start_date"] = datetime(start.year, start.month, start.day)

    region, region_file = parse_region(
        cat_cfg.get("region", None), magnitudes=None, path=kwargs.get("path", "")
    )
    cat_cfg["region"] = region
    if region_file:
        cat_cfg["path"] = region_file
    else:
        cat_cfg.pop("path", None)

    input_config["catalog"] = cat_cfg
    return input_config


def timewindow2str(datetimes: Sequence) -> Union[str, list[str]]:
    """
    Converts a time window (list/tuple of datetimes) to a string that represents it.  Can be a
    single timewindow or a list of time windows. Windows that start at midnight are written as
    dates (``2020-01-01_2020-01-02``), as always; windows that start at another hour are
    written with their time (``2020-01-01T120000_2020-01-02T120000``).

    Args:
        datetimes: A sequence (of sequences) of datetimes, representing a list of time_windows

    Returns:
        A sequence of strings for each time window
    """

    def fmt(window):
        if window[0].time() == time(0):
            return "_".join(j.date().isoformat() for j in window)
        return "_".join(j.strftime("%Y-%m-%dT%H%M%S") for j in window)

    if all(isinstance(i, datetime) for i in datetimes):
        return fmt(datetimes)

    elif all(isinstance(i, (list, tuple)) for i in datetimes):
        return [fmt(i) for i in datetimes]


def str2timewindow(
    tw_string: Union[str, Sequence[str]],
) -> Union[Sequence[datetime], Sequence[Sequence[datetime]]]:
    """
    Converts a string representation of a time window into a list of datetimes representing the
    time window edges.

    Args:
        tw_string: A string representing the time window ('{datetime}_{datetime}')

    Returns:
        A list (of list) containing the pair of datetimes objects
    """

    def parse(s):
        if "T" in s and ":" not in s:
            return datetime.strptime(s, "%Y-%m-%dT%H%M%S")
        return datetime.fromisoformat(s)

    if isinstance(tw_string, str):
        start_date, end_date = [parse(i) for i in tw_string.split("_")]
        return start_date, end_date

    elif isinstance(tw_string, (list, tuple)):
        return [[parse(i) for i in twstr.split("_")] for twstr in tw_string]


def time_windows_ti(
    start_date=None, end_date=None, intervals=None, horizon=None, growth="incremental", **_
):
    """
    Creates the testing intervals for a time-independent experiment.

    Note:

        The following argument combinations are possible:
            - (start_date, end_date)
            - (start_date, end_date, intervals)
            - (start_date, end_date, horizon)
            - (start_date, intervals, horizon)

    Args:
        start_date (datetime.datetime): Start of the experiment
        end_date  (datetime.datetime): End of the experiment
        intervals (int): number of intervals to discretize the time span
        horizon (str): time length of each interval
        growth (str): incremental or cumulative time windows

    Returns:

        List of tuples containing the lower and upper boundaries of each
        testing window, as :py:class:`datetime.datetime`.
    """
    if intervals is None and horizon is None:
        intervals = 1
    windows = time_windows_td(start_date, end_date, intervals=intervals, horizon=horizon)
    if growth == "cumulative":
        return [(windows[0][0], i[1]) for i in windows]
    return windows


def time_windows_td(
    start_date=None,
    end_date=None,
    intervals=None,
    horizon=None,
    offset=None,
    timeintervals=None,
    timeoffset=None,
    **_,
):
    """
    Creates the testing intervals for a time-dependent experiment.

    A window of length ``horizon`` starts at ``start_date`` and every ``offset`` after it (e.g.
    7-day forecasts issued every day with ``horizon: 7-days`` and ``offset: 1-days``). Windows
    end at or before ``end_date``. Month and year lengths are calendar offsets from the start.

    Note:
        The following are combinations are possible:
            - (start_date, end_date, intervals)
            - (start_date, end_date, horizon)
            - (start_date, intervals, horizon)
            - (start_date, end_date, horizon, offset)
            - (start_date, intervals, horizon, offset)

    Args:
        start_date (datetime.datetime): Start of the experiment
        end_date  (datetime.datetime): End of the experiment
        intervals (int): number of time windows. Without horizon, the time span is divided
            into equal windows.
        horizon (str): time length of each time window
        offset (str): time between the start of consecutive windows. If None or equal to
            horizon, windows do not overlap.
        timeintervals (int): former name of ``intervals``
        timeoffset (str): former name of ``offset``

    Returns:
        List of tuples containing the lower and upper boundaries of each
        testing window, as :py:class:`datetime.datetime`.
    """
    intervals = intervals or timeintervals
    offset = offset or timeoffset
    combinations = (
        "The following experiment parameters combinations are possible:\n"
        "   (start_date, end_date, intervals)\n"
        "   (start_date, end_date, horizon)\n"
        "   (start_date, intervals, horizon)\n"
        "   (start_date, end_date, horizon, offset)\n"
        "   (start_date, intervals, horizon, offset)\n"
    )
    if start_date is None or (horizon is None and (offset or not (end_date and intervals))):
        raise ValueError(combinations)
    if horizon is None:
        edges = pandas.date_range(start_date, end_date, periods=intervals + 1).to_pydatetime()
        return list(zip(edges[:-1], edges[1:]))
    if not (end_date or intervals):
        raise ValueError(combinations)

    start = pandas.Timestamp(start_date)
    end = pandas.Timestamp(end_date) if end_date else None
    length = _time_offset(parse_timedelta_string(horizon, "td"))
    step = _time_offset(parse_timedelta_string(offset, "td")) if offset else length

    windows = []
    while not intervals or len(windows) < intervals:
        lower = start + step * len(windows)
        upper = lower + length
        if end is not None and upper > end:
            if lower < end:
                win = timewindow2str([lower.to_pydatetime(), upper.to_pydatetime()])
                log.warning(
                    f"Time window {win} ends after end_date {end_date} and is not tested"
                )
            break
        windows.append((lower.to_pydatetime(), upper.to_pydatetime()))
    if not windows:
        raise ValueError(f"No time window of length {horizon} fits before end_date {end_date}")
    return windows


def parse_nested_dicts(nested_dict: dict) -> dict:
    """
    Parses nested dictionaries to return appropriate parsing on each element
    """

    def _get_value(x):
        # For each element type, transforms to desired string/output
        if hasattr(x, "as_dict"):
            # e.g. model, test, etc.
            o = x.as_dict()
        else:
            try:
                try:
                    o = getattr(x, "__name__")
                except AttributeError:
                    o = getattr(x, "name")
            except AttributeError:
                if isinstance(x, numpy.ndarray):
                    o = x.tolist()
                else:
                    o = x
        return o

    def iter_attr(val):
        # recursive iter through nested dicts/lists
        if isinstance(val, Mapping):
            return {item: iter_attr(val_) for item, val_ in val.items()}
        elif isinstance(val, Sequence) and not isinstance(val, str):
            return [iter_attr(i) for i in val]
        else:
            return _get_value(val)

    return iter_attr(nested_dict)


class NoAliasLoader(yaml.Loader):
    @staticmethod
    def ignore_aliases(self):
        return True


#######################
# Perhaps add to pycsep
#######################


def sequential_likelihood(
    gridded_forecasts: Sequence[GriddedForecast],
    observed_catalogs: Sequence[CSEPCatalog],
    seed: int = None,
    random_numbers=None,
):
    """
    Performs the likelihood test on Gridded Forecast using an Observed Catalog.

    Note: The forecast and the observations should be scaled to the same time period before
    calling this function. This increases transparency as no assumptions are being made about
    the length of the forecasts. This is particularly important for gridded forecasts that
    supply their forecasts as rates.

    Args:
        gridded_forecasts: list csep.core.forecasts.GriddedForecast
        observed_catalogs: list csep.core.catalogs.Catalog
        seed (int): used fore reproducibility, and testing
        random_numbers (numpy.ndarray): random numbers used to override the random number
         generation injection point for testing.

    Returns:
        evaluation_result: csep.core.evaluations.EvaluationResult
    """

    # grid catalog onto spatial grid
    # grid catalog onto spatial grid

    likelihoods = []

    for gridded_forecast, observed_catalog in zip(gridded_forecasts, observed_catalogs):
        try:
            _ = observed_catalog.region.magnitudes
        except CSEPCatalogException:
            observed_catalog.region = gridded_forecast.region

        gridded_catalog_data = observed_catalog.spatial_magnitude_counts()

        # simply call likelihood test on catalog and forecast
        qs, obs_ll, simulated_ll = _poisson_likelihood_test(
            gridded_forecast.data,
            gridded_catalog_data,
            num_simulations=1,
            seed=seed,
            random_numbers=random_numbers,
            use_observed_counts=False,
            normalize_likelihood=False,
        )
        likelihoods.append(obs_ll)
        # populate result data structure

    result = EvaluationResult()
    result.test_distribution = numpy.arange(len(gridded_forecasts))
    result.name = "Sequential Likelihood"
    result.observed_statistic = likelihoods
    result.quantile = 1
    result.sim_name = gridded_forecast.name
    result.obs_name = observed_catalog.name
    result.status = "normal"
    result.min_mw = numpy.min(gridded_forecast.magnitudes)

    return result


def sequential_information_gain(
    gridded_forecasts: Sequence[GriddedForecast],
    benchmark_forecasts: Sequence[GriddedForecast],
    observed_catalogs: Sequence[CSEPCatalog],
    seed: int = None,
    random_numbers: numpy.ndarray = None,
):
    """
    Evaluates the Information Gain for multiple time-windows.

    Args:

        gridded_forecasts: list csep.core.forecasts.GriddedForecast
        benchmark_forecasts: list csep.core.forecasts.GriddedForecast
        observed_catalogs: list csep.core.catalogs.Catalog
        seed (int): used fore reproducibility, and testing
        random_numbers (numpy.ndarray): random numbers used to override the random number
            generation injection point for testing.

    Returns:
        evaluation_result: csep.core.evaluations.EvaluationResult
    """

    information_gains = []

    gridded_forecast = None
    observed_catalog = None

    for gridded_forecast, reference_forecast, observed_catalog in zip(
        gridded_forecasts, benchmark_forecasts, observed_catalogs
    ):
        try:
            _ = observed_catalog.region.magnitudes
        except CSEPCatalogException:
            observed_catalog.region = gridded_forecast.region

        gridded_catalog_data = observed_catalog.spatial_magnitude_counts()

        # simply call likelihood test on catalog and forecast
        qs, obs_ll, simulated_ll = _poisson_likelihood_test(
            gridded_forecast.data,
            gridded_catalog_data,
            num_simulations=1,
            seed=seed,
            random_numbers=random_numbers,
            use_observed_counts=False,
            normalize_likelihood=False,
        )
        qs, ref_ll, simulated_ll = _poisson_likelihood_test(
            reference_forecast.data,
            gridded_catalog_data,
            num_simulations=1,
            seed=seed,
            random_numbers=random_numbers,
            use_observed_counts=False,
            normalize_likelihood=False,
        )

        information_gains.append(obs_ll - ref_ll)

    result = EvaluationResult()
    result.test_distribution = numpy.arange(len(gridded_forecasts))
    result.name = "Sequential Likelihood"
    result.observed_statistic = information_gains
    result.quantile = 1
    result.sim_name = gridded_forecast.name
    result.obs_name = observed_catalog.name
    result.status = "normal"
    result.min_mw = numpy.min(gridded_forecast.magnitudes)

    return result


def vector_poisson_t_w_test(
    forecast: GriddedForecast,
    benchmark_forecasts: Sequence[GriddedForecast],
    catalog: CSEPCatalog,
):
    """
    Computes Student's t-test for the information gain per earthquake over.

    a list of forecasts and w-test for normality

    Uses all ref_forecasts to perform pair-wise t-tests against the
    forecast provided to the function.

    Args:
        forecast (csep.GriddedForecast): forecast to evaluate
        benchmark_forecasts (list of csep.GriddedForecast): list of forecasts to evaluate
        catalog (csep.AbstractBaseCatalog): evaluation catalog filtered consistent with forecast
        **kwargs: additional default arguments

    Returns:
        results (list of csep.EvaluationResult): iterable of evaluation results
    """
    results_t = []
    results_w = []

    for bmf_j in benchmark_forecasts:
        results_t.append(paired_t_test(forecast, bmf_j, catalog))
        results_w.append(w_test(forecast, bmf_j, catalog))
    result = EvaluationResult()
    result.name = "Paired T-Test"
    result.test_distribution = "normal"
    result.observed_statistic = [t.observed_statistic for t in results_t]
    result.quantile = (
        [numpy.abs(t.quantile[0]) - t.quantile[1] for t in results_t],
        [w.quantile for w in results_w],
    )
    result.sim_name = forecast.name
    result.obs_name = catalog.name
    result.status = "normal"
    result.min_mw = numpy.min(forecast.magnitudes)

    return result


def plot_sequential_likelihood(evaluation_results, plot_args=None):
    """
    Plot of likelihood against time.

    Args:
        evaluation_results (list): An evaluation result containing the likelihoods
        plot_args (dict): A configuration dictionary for the plotting.

    Returns:
        Ax object

    """
    if plot_args is None:
        plot_args = {}
    title = plot_args.get("title", None)
    titlesize = plot_args.get("titlesize", None)
    ylabel = plot_args.get("ylabel", None)
    colors = plot_args.get("colors", [None] * len(evaluation_results))
    linestyles = plot_args.get("linestyles", [None] * len(evaluation_results))
    markers = plot_args.get("markers", [None] * len(evaluation_results))
    markersize = plot_args.get("markersize", 1)
    linewidth = plot_args.get("linewidth", 0.5)
    figsize = plot_args.get("figsize", (6, 4))
    timestrs = plot_args.get("timestrs", None)
    if timestrs:
        startyear = [date.fromisoformat(j.split("_")[0]) for j in timestrs][0]
        endyears = [date.fromisoformat(j.split("_")[1]) for j in timestrs]
        years = [startyear] + endyears
    else:
        startyear = 0
        years = numpy.arange(0, len(evaluation_results[0].observed_statistic) + 1)

    seaborn.set_style("white", {"axes.facecolor": ".9", "font.family": "Ubuntu"})
    pyplot.rcParams.update(
        {
            "xtick.bottom": True,
            "axes.labelweight": "bold",
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 9,
        }
    )

    if isinstance(colors, list):
        assert len(colors) == len(evaluation_results)
    elif isinstance(colors, str):
        colors = [colors] * len(evaluation_results)
    if isinstance(linestyles, list):
        assert len(linestyles) == len(evaluation_results)
    elif isinstance(linestyles, str):
        linestyles = [linestyles] * len(evaluation_results)
    if isinstance(markers, list):
        assert len(markers) == len(evaluation_results)
    elif isinstance(markers, str):
        markers = [markers] * len(evaluation_results)

    fig, ax = pyplot.subplots(figsize=figsize)
    for i, result in enumerate(evaluation_results):
        data = [0] + result.observed_statistic
        ax.plot(
            years,
            data,
            color=colors[i],
            linewidth=linewidth,
            linestyle=linestyles[i],
            marker=markers[i],
            markersize=markersize,
            label=result.sim_name,
        )
        ax.set_ylabel(ylabel)
        ax.set_xlim([startyear, None])
        ax.set_title(title, fontsize=titlesize)
        ax.grid(True)
    ax.legend(loc=(1.04, 0), fontsize=7)
    fig.tight_layout()


def magnitude_vs_time(
    catalog: "CSEPCatalog",
    color: str = "steelblue",
    size: int = 15,
    max_size: int = 300,
    power: int = 4,
    alpha: float = 0.5,
    reset_times: bool = False,
    ax: Optional[matplotlib.axes.Axes] = None,
    show: bool = False,
    **kwargs: Any,
) -> matplotlib.axes.Axes:
    """
    Scatter plot of the catalog magnitudes and origin times. The size of each event is scaled
    exponentially by its magnitude using the parameters ``size``, ``max_size`` and ``power``.


    Args:
        catalog (CSEPCatalog): Catalog of seismic events to be plotted.
        color (str, optional): Color of the scatter plot. Defaults to `'steelblue'`.
        size (int, optional): Marker size for the event with the minimum magnitude. Defaults
            to `4`.
        max_size (int, optional): Marker size for the event with the maximum magnitude.
            Defaults to `300`.
        power (int, optional): Power scaling of the scatter sizing. Defaults to `4`.
        alpha (float, optional): Transparency level for the scatter points. Defaults to `0.5`.
        reset_times (bool, optional): If True, x-axis shows time in days since first event.
            Defaults to False.
        ax (matplotlib.axes.Axes, optional): Axis object on which to plot. If not provided, a
            new figure and axis are created. Defaults to `None`.
        show (bool, optional): Whether to display the plot. Defaults to `False`.
        **kwargs:
            Additional keyword arguments to customize the plot:

            - **figsize** (`tuple`): The size of the figure.
            - **title** (`str`): Plot title. Defaults to `None`.
            - **title_fontsize** (`int`): Font size for the plot title.
            - **xlabel** (`str`): Label for the X-axis. Defaults to `'Datetime'`.
            - **xlabel_fontsize** (`int`): Font size for the X-axis label.
            - **ylabel** (`str`): Label for the Y-axis. Defaults to `'Magnitude'`.
            - **ylabel_fontsize** (`int`): Font size for the Y-axis label.
            - **datetime_locator** (`matplotlib.dates.Locator`): Locator for the
              X-axis datetime ticks.
            - **datetime_formatter** (`str` or `matplotlib.dates.Formatter`):
              Formatter for the datetime axis. Defaults to `'%Y-%m-%d'`.
            - **grid** (`bool`): Whether to show grid lines. Defaults to `True`.
            - **tight_layout** (`bool`): Whether to use a tight layout for the figure.
              Defaults to `True`.

    Returns:
        matplotlib.axes.Axes: The Matplotlib axes object with the plotted data.

    """
    # Initialize plot

    DEFAULT_PLOT_ARGS = {
        # General figure/axes handling
        "figsize": (8, 4),
        "tight_layout": True,
        "grid": True,
        "title": None,
        "title_fontsize": 16,
        "xlabel": None,
        "ylabel": None,
        "xlabel_fontsize": 12,
        "ylabel_fontsize": 12,
        # Line/Scatter parameters
        "color": "steelblue",
        "alpha": 0.8,
        "size": 5,
        "marker": "o",
        "markersize": 5,
        "markercolor": "steelblue",
        "markeredgecolor": "black",
        "datetime_locator": AutoDateLocator(),
        "datetime_formatter": DateFormatter("%Y-%m-%d"),
    }
    plot_args = {**DEFAULT_PLOT_ARGS, **kwargs.get("plot_args", {}), **kwargs}
    fig, ax = pyplot.subplots(figsize=plot_args["figsize"]) if ax is None else (ax.figure, ax)

    # Get data
    mag = catalog.data["magnitude"]
    datetimes = catalog.get_datetimes()

    if reset_times:
        # Convert to days since first event
        timestamps = numpy.array([dt.timestamp() for dt in datetimes])
        xdata = (timestamps - timestamps[0]) / SECONDS_PER_DAY
        xlabel = plot_args["xlabel"] or "Days since first event"
    else:
        xdata = datetimes
        xlabel = plot_args["xlabel"] or "Datetime"

    # Plot data
    ax.scatter(
        xdata,
        mag,
        marker="o",
        c=color,
        s=_autosize_scatter(mag, min_size=size, max_size=max_size, power=power),
        alpha=alpha,
    )

    # Set labels and title
    ax.set_xlabel(xlabel, fontsize=plot_args["xlabel_fontsize"])
    ax.set_ylabel(plot_args["ylabel"] or "Magnitude", fontsize=plot_args["ylabel_fontsize"])
    ax.set_title(plot_args["title"], fontsize=plot_args["title_fontsize"])

    # Autoformat ticks and labels
    if not reset_times:
        ax.xaxis.set_major_locator(plot_args["datetime_locator"])
        ax.xaxis.set_major_formatter(plot_args["datetime_formatter"])
        fig.autofmt_xdate()
    ax.grid(plot_args["grid"])

    if plot_args["tight_layout"]:
        fig.tight_layout()
    if show:
        pyplot.show()

    return ax


def plot_matrix_comparative_test(evaluation_results, p=0.05, order=True, plot_args={}):
    """Produces matrix plot for comparative tests for all models (TBI in pyCSEP)

    Args:
        evaluation_results (list of result objects): paired t-test results
        p (float): significance level
        order (bool): columns/rows ordered by ranking

    Returns:
        ax (matplotlib.Axes): handle for figure
    """
    names = [i.sim_name for i in evaluation_results]

    t_value = numpy.array([Tw_i.observed_statistic for Tw_i in evaluation_results])
    t_quantile = numpy.array([Tw_i.quantile[0] for Tw_i in evaluation_results])
    w_quantile = numpy.array([Tw_i.quantile[1] for Tw_i in evaluation_results])
    score = numpy.sum(t_value, axis=1) / t_value.shape[0]

    if order:
        arg_ind = numpy.flip(numpy.argsort(score))
    else:
        arg_ind = numpy.arange(len(score))

    # Flip rows/cols if ordered by value
    data_t = t_value[arg_ind, :][:, arg_ind]
    data_w = w_quantile[arg_ind, :][:, arg_ind]
    data_tq = t_quantile[arg_ind, :][:, arg_ind]
    fig, ax = pyplot.subplots(1, 1, figsize=(7, 6))

    cmap = seaborn.diverging_palette(220, 20, as_cmap=True)
    seaborn.heatmap(
        data_t,
        vmin=-3,
        vmax=3,
        center=0,
        cmap=cmap,
        ax=ax,
        cbar_kws={
            "pad": 0.01,
            "shrink": 0.7,
            "label": "Information Gain",
            "anchor": (0.0, 0.0),
        },
    ),
    ax.set_yticklabels([names[i] for i in arg_ind], rotation="horizontal")
    ax.set_xticklabels([names[i] for i in arg_ind], rotation="vertical")
    for n, i in enumerate(data_tq):
        for m, j in enumerate(i):
            if j > 0 and data_w[n, m] < p:
                ax.scatter(n + 0.5, m + 0.5, marker="o", s=5, color="black")

    legend_elements = [
        Line2D(
            [0],
            [0],
            marker="o",
            lw=0,
            label=r"T and W significant",
            markerfacecolor="black",
            markeredgecolor="black",
            markersize=4,
        )
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower right",
        bbox_to_anchor=(0.75, 0.0, 0.2, 0.2),
        handletextpad=0,
    )
    pyplot.tight_layout()


def _autosize_scatter(
    values: numpy.ndarray,
    min_size: float = 50.0,
    max_size: float = 400.0,
    power: float = 3.0,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> numpy.ndarray:
    """
    Auto-sizes scatter plot markers based on values.

    Args:
        values (numpy.ndarray): The data values (e.g., magnitude) to base the sizing on.
        min_size (float): The minimum marker size.
        max_size (float): The maximum marker size.
        power (float): The power to apply for scaling.
        min_val (Optional[float]): The minimum value (e.g., magnitude) for normalization.
        max_val (Optional[float]): The maximum value (e.g., magnitude) for normalization.

    Returns:
        numpy.ndarray: The calculated marker sizes.
    """
    min_val = min_val or numpy.min(values)
    max_val = max_val or numpy.max(values)
    normalized_values = ((values - min_val) / (max_val - min_val)) ** power
    marker_sizes = min_size + normalized_values * (max_size - min_size) * bool(power)
    return marker_sizes
