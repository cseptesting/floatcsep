import math
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy

import pymock
from pymock import libs


def default_args_path():
    return Path(pymock.__file__).parent.parent / "input" / "args.txt"


def default_forecast_folder():
    return Path.cwd() / "forecasts"


def main(arg_path: str = None, folder: str = None, verbose: bool = False) -> None:
    """
    Creates a forecast for the time window given in an arguments file.

    1. Parses the arguments file
    2. Reads the input catalog
    3. Creates the forecast as synthetic catalogs
    4. Writes the synthetic catalogs

    Args:
        arg_path: Path to the input arguments file. Defaults to ``input/args.txt``
        folder: Path to save the forecast. Defaults to ``forecasts`` in the working directory
        verbose: Print the model parameters
    """
    if arg_path is None:
        arg_path = default_args_path()

    if folder is None:
        folder = default_forecast_folder()
    os.makedirs(folder, exist_ok=True)

    args = libs.read_args(arg_path)
    n_sims = args.get("n_sims", 1000)
    seed = args.get("seed", None)

    catalog = libs.load_cat(path=args.get("catalog"))
    forecast = make_forecast(catalog, args, n_sims=n_sims, seed=seed, verbose=verbose)
    libs.write_forecast(args["start_date"], args["end_date"], forecast, folder)


def spin_cpu(work_iters: int = 500_000) -> float:
    """
    Busy loop that makes this copy slow, to test parallel runs.
    """
    s = 0.0
    for i in range(work_iters):
        x = (i % 1000) / 1000.0
        s += math.sin(x) * math.cos(x)
    return s


def negbinom_params(mean: float, var: float) -> tuple:
    """
    Returns the parameters (n, p) of numpy's negative binomial for a given mean and variance.
    The variance is raised to the mean if lower (the negative binomial cannot be
    underdispersed), and a large n is used when both are equal (Poisson limit).
    """
    if mean == 0:
        return 1, 1.0
    var = max(var, mean)
    if var == mean:
        n = 1e6
        return n, n / (n + mean)
    n = mean**2 / (var - mean)
    return n, mean / var


def make_forecast(
    input_catalog: list, args: dict, n_sims: int = 1000, seed: int = None, verbose: bool = True
) -> list:
    """
    Creates a forecast from an input catalog and a dictionary of arguments.

    Args:
        input_catalog: Events as returned by :func:`pymock.libs.load_cat`
        args: Model arguments (see ``input/args.txt``)
        n_sims: Number of synthetic catalogs
        seed: Seed of the random number generator
        verbose: Print the model parameters

    Returns:
        A list of events [lon, lat, mag, datetime, depth, catalog_id, event_id]
    """
    t0: datetime = args["start_date"]
    end_date: datetime = args["end_date"]
    dt_forecast = end_date - t0
    dt_prev = timedelta(days=args.get("lookback_days", dt_forecast.total_seconds() / 86400))
    mag_min = args.get("mag_min", 4.0)
    mag_compl = args.get("mag_compl", 2.0)
    dist = args.get("distribution", "poisson")
    apply_mc = args.get("apply_mc_to_lambda", False)

    if dist not in ("poisson", "negbinom"):
        raise ValueError(f"Distribution '{dist}' not implemented. Use poisson or negbinom")

    if seed is not None:
        numpy.random.seed(seed)

    cat_past = [i for i in input_catalog if i[3] < t0]
    if not cat_past:
        print(f"No events before {t0} in the input catalog. Returning empty catalogs")
        return []

    # The scaling from mag_compl to mag_min needs the catalog to reach mag_compl
    mag_low = min(i[2] for i in cat_past)
    if mag_low > mag_compl + 0.2:
        raise ValueError(
            f"The input catalog starts at M{mag_low}, above mag_compl={mag_compl}. Set "
            f"mag_compl to the catalog's completeness, or give a catalog down to mag_compl"
        )

    cat_compl = [i for i in cat_past if i[2] >= mag_compl]
    mag_thresh_prev = mag_compl if apply_mc else mag_min
    cat_prev = [i for i in cat_compl if t0 - dt_prev <= i[3] and i[2] >= mag_thresh_prev]

    if dist == "poisson":
        mu = (
            len(cat_compl)
            * dt_forecast.total_seconds()
            / (t0 - min(i[3] for i in cat_compl)).total_seconds()
        )
        mu *= 10 ** (mag_compl - mag_min)
        lambd = len(cat_prev) / dt_prev.total_seconds() * dt_forecast.total_seconds()
        lambd *= 10 ** (mag_thresh_prev - mag_min)
        if verbose:
            print(f"\tmu: {mu:.2e}\n\tlambda: {lambd:.2e}")

    else:
        # The dispersion does not scale with magnitude, so both terms use events >= mag_min
        times = [i[3].timestamp() for i in cat_past if i[2] >= mag_min]
        start = min(i[3] for i in cat_past).timestamp()
        step = dt_forecast.total_seconds()
        n_windows = int((t0.timestamp() - start) // step)
        if n_windows < 2:
            raise ValueError("The input catalog is too short to fit the negative binomial")
        edges = t0.timestamp() - step * numpy.arange(n_windows, -1, -1)
        counts, _ = numpy.histogram(times, edges)
        mean_bg = counts.mean()
        var_bg = max(counts.var(), mean_bg)
        tau_bg, theta_bg = negbinom_params(mean_bg, var_bg)

        n_prev = sum(1 for i in cat_prev if i[2] >= mag_min)
        mean = n_prev / dt_prev.total_seconds() * step
        dispersion = var_bg / mean_bg if mean_bg > 0 else 1.0
        tau, theta = negbinom_params(mean, mean * dispersion)
        if verbose:
            print(f"\tmean_bg: {mean_bg:.2e}\tvar_bg: {var_bg:.2e}")
            print(f"\tmean: {mean:.2e}\tvar: {mean * dispersion:.2e}")

    mag_bins = numpy.arange(mag_min, 8.1, 0.1)
    prob_mag = 10 ** (-mag_bins[:-1]) - 10 ** (-mag_bins[1:])
    prob_mag /= numpy.sum(prob_mag)

    forecast = []
    for n_cat in range(n_sims):
        spin_cpu(10000)
        if dist == "poisson":
            n_events_bg = numpy.random.poisson(mu)
            n_events = numpy.random.poisson(lambd)
        else:
            n_events_bg = numpy.random.negative_binomial(tau_bg, theta_bg)
            n_events = numpy.random.negative_binomial(tau, theta) if cat_prev else 0

        idx_bg = numpy.random.choice(len(cat_compl), size=n_events_bg)
        random_cat = [cat_compl[i] for i in idx_bg]
        if n_events:
            idx = numpy.random.choice(len(cat_prev), size=n_events)
            random_cat.extend([cat_prev[i] for i in idx])

        for i, event in enumerate(random_cat):
            mag = numpy.random.choice(mag_bins[:-1], p=prob_mag)
            t = t0 + numpy.random.random() * dt_forecast
            forecast.append([*event[0:2], mag, t, event[4], n_cat, i])

    if verbose:
        print(f"\tTotal of {len(forecast)} events M>={mag_min} in {n_sims} synthetic catalogs")
    return forecast


def run():
    """
    Command line entry point: ``pymock [args_path] [forecast_folder]``
    """
    main(*sys.argv[1:3])
