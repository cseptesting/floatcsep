import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import yaml

from floatcsep import __version__
from floatcsep.experiment import Experiment, ExperimentComparison
from floatcsep.infrastructure.ledger import Ledger, run_lock
from floatcsep.infrastructure.logger import setup_logger, set_console_log_level
from floatcsep.postprocess.plot_handler import (
    plot_results,
    plot_forecasts,
    plot_catalogs,
    plot_custom,
)
from floatcsep.postprocess.reporting import generate_report, reproducibility_report
from floatcsep.postprocess.web import export_experiment, serve as serve_dashboard

setup_logger()
log = logging.getLogger("floatLogger")


def stage(config: str, **_) -> None:
    """
    This function is a preliminary step that stages the models before the experiment is run. It
    is helpful to deal with models that generate forecasts from a source code. Staging means to
    get a source code from a web repository (e.g., zenodo, github) or locate the model in the
    filesystem. It will build the computational environment, install each model dependencies and
    build the source codes.

    Example usage from a terminal:
    ::

        floatcsep stage <config>

    Args:
        config (str): Path to the experiment configuration file (YAML format).
        **_: Additional keyword arguments are not used.

    Returns:
        None
    """
    log.info(f"floatCSEP v{__version__} | Stage")
    exp = Experiment.from_yml(config_yml=config)
    exp.stage_models()

    log.info("Finalized")
    log.debug("")


def run(config: str, **kwargs) -> None:
    """
    Core routine of the floatCSEP workflow. It runs the experiment using the specified YAML
    configuration file. The main steps are:

    1) An Experiment is initialized from the configuration parameters, setting
       the time window, region, testing catalogs, models and evaluations.
    2) Stages the models by accessing the model's forecast files or source code, or by
       detecting them in the filesystem. If necessary, the computational environment is built
       for each model.
    3) According to the experiment and model characteristics (e.g., time-dependent,
       time-windows, evaluations) a set of tasks is created to create/load the forecasts, filter
       testing catalogs, and evaluate each forecasts with its corresponding test catalog.
    4) The tasks are executed according to the experiment logic. Soon to be parallelized.
    5) Postprocessing, such as plotting the catalogs, forecasts, results and user-based
       functions is carried out, as well as creating a human-readable report.
    6) Makes the experiment reproducible, by creating a new configuration file that can be run
       in the future and then compared to old results.

    Example usage from a terminal:
    ::

        floatcsep run <config>

    Args:
        config (str): Path to the experiment configuration file (YAML format).
        **kwargs: Additional configuration parameters to pass to the experiment.

    Returns:
        None
    """
    log.info(f"floatCSEP v{__version__} | Run")
    exp = Experiment.from_yml(config_yml=config, **kwargs)
    with run_lock(exp.registry.run_dir):
        exp.stage_models()
        exp.set_tasks()
        exp.run()

        plot_catalogs(experiment=exp)
        plot_forecasts(experiment=exp)
        plot_results(experiment=exp)
        plot_custom(experiment=exp)

        generate_report(experiment=exp)
        exp.make_repr()

    log.info("Finalized")
    log.debug("-------- END OF RUN --------")


def plot(config: str, **kwargs) -> None:
    """
    Generates plots for an already executed experiment. It will not create any forecasts nor run
    any evaluation.

    This function loads the experiment configuration, stages the models to identify the required
    time-windows and results to be plotted.

    Example usage from a terminal:
    ::

        floatcsep plot <config>


    Args:
        config (str): Path to the experiment configuration file (YAML format).
        **kwargs: Additional configuration parameters to pass to the experiment.

    Returns:
        None
    """
    log.info(f"floatCSEP v{__version__} | Plot")

    exp = Experiment.from_yml(config_yml=config, **kwargs)
    exp.stage_models(build=False)
    exp.set_tree()

    plot_catalogs(experiment=exp)
    plot_forecasts(experiment=exp)
    plot_results(experiment=exp)
    plot_custom(experiment=exp)

    generate_report(experiment=exp)
    log.debug("")


def view(config: str, out: str = None, port: int = 8765, no_browser: bool = False, **kwargs) -> None:
    """
    Exports an existing experiment as a static web dashboard and opens it in the browser.

    It always re-exports, so the dashboard reflects the current results. Use
    :func:`export` and :func:`serve` to do the two steps separately.

    Example usage from a terminal:
    ::

        floatcsep view <config>
        floatcsep view <config> --port 8080

    Args:
        config (str): Path to the experiment configuration file (YAML format).
        out (str): Dashboard folder. Defaults to ``<run_dir>/dashboard``.
        port (int): TCP port to serve on.
        no_browser (bool): Do not open the browser automatically.
        **kwargs: Additional configuration parameters forwarded to `Experiment.from_yml`.
    """
    log.info(f"floatCSEP v{__version__} | View")
    exp = Experiment.from_yml(config_yml=config, **kwargs)
    with run_lock(exp.registry.run_dir):
        exp.stage_models(build=False)
        exp.set_tree()
        folder = export_experiment(exp, out_dir=out)
    serve_dashboard(folder, port=port, open_browser=not no_browser)


def export(config: str, out: str = None, **kwargs) -> None:
    """
    Exports an existing experiment as a static web dashboard (``<run_dir>/dashboard``).

    The folder holds the experiment manifest, catalog, forecasts and results as JSON, plus
    the front-end files, and can be served by any static web server or published as is.

    Example usage from a terminal:
    ::

        floatcsep export <config>

    Args:
        config (str): Path to the experiment configuration file (YAML format).
        out (str): Output folder. Defaults to ``<run_dir>/dashboard``.
        **kwargs: Additional configuration parameters forwarded to `Experiment.from_yml`.
    """
    log.info(f"floatCSEP v{__version__} | Export")
    kwargs.pop("port", None)
    kwargs.pop("no_browser", None)
    exp = Experiment.from_yml(config_yml=config, **kwargs)
    with run_lock(exp.registry.run_dir):
        exp.stage_models(build=False)
        exp.set_tree()
        export_experiment(exp, out_dir=out)
    log.info("Finalized")


def fair(config: str, out: str = None, **_) -> None:
    """
    Assesses the experiment's DOI with F-UJI and stores the FAIR scores for the dashboard.

    The scores are written to the file named in ``postprocess: dashboard: fair`` (by default
    ``fair.json`` next to the configuration), which ``floatcsep export`` reads. With ``-o``,
    the scores are also written into that exported dashboard, so it needs no new export. The
    F-UJI server is set with ``FUJI_URL``, ``FUJI_USER`` and ``FUJI_PASSWORD`` (default: a
    local ``docker run -p 1071:1071 ghcr.io/pangaea-data-publisher/fuji``).

    Example usage from a terminal:
    ::

        floatcsep fair <config>
        floatcsep fair <config> -o <dashboard folder>

    Args:
        config (str): Path to the experiment configuration file (YAML format).
        out (str): An exported dashboard folder to update.
    """
    from floatcsep.postprocess.web.fair import assess, patch_dashboard

    log.info(f"floatCSEP v{__version__} | FAIR")
    path = Path(config).resolve()
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if not cfg.get("doi"):
        raise ValueError(f"{config} has no `doi`: F-UJI assesses a published DOI")
    dest = ((cfg.get("postprocess") or {}).get("dashboard") or {}).get("fair") or "fair.json"
    dest = path.parent / dest
    log.info(f"Assessing {cfg['doi']} with F-UJI (this can take a few minutes)")
    record = assess(cfg["doi"])
    dest.write_text(json.dumps(record, indent=2))
    pct = record.get("score_percent") or {}
    log.info(f"FAIR {pct.get('FAIR')}% (F {pct.get('F')}, A {pct.get('A')}, I {pct.get('I')}, R {pct.get('R')}) written to {dest}")
    if not ((cfg.get("postprocess") or {}).get("dashboard") or {}).get("fair"):
        log.info("Add `postprocess: dashboard: fair: fair.json` to the configuration so `export` reads it")
    if out:
        if patch_dashboard(Path(out), record):
            log.info(f"Updated the dashboard in {out}")
        else:
            log.warning(f"No manifest.json in {out}; export the dashboard first")


def serve(config: str, out: str = None, port: int = 8765, no_browser: bool = False, **kwargs) -> None:
    """
    Serves the static dashboard of an experiment, exporting it first if it does not exist.

    Example usage from a terminal:
    ::

        floatcsep serve <config>
        floatcsep serve <config> --port 8080

    Args:
        config (str): Path to the experiment configuration file (YAML format).
        out (str): Dashboard folder. Defaults to ``<run_dir>/dashboard``.
        port (int): TCP port to serve on.
        no_browser (bool): Do not open the browser automatically.
    """
    log.info(f"floatCSEP v{__version__} | Serve")
    exp = Experiment.from_yml(config_yml=config, **kwargs)
    folder = Path(out) if out else exp.registry.run_dir / "dashboard"
    if not (folder / "manifest.json").exists():
        exp.stage_models(build=False)
        exp.set_tree()
        folder = export_experiment(exp, out_dir=out)
    serve_dashboard(folder, port=port, open_browser=not no_browser)


def ledger_path(config: str) -> tuple:
    with open(config) as f:
        cfg = yaml.safe_load(f)
    root = Path(config).resolve().parent / cfg.get("path", "")
    return root, root / cfg.get("run_dir", "results") / "ledger.db"


def status(config: str, **_) -> None:
    """
    Prints the state of an experiment run from its ledger (``<run_dir>/ledger.db``): the
    number of tasks of each kind by status, and the failed and stale tasks. It does not load
    the experiment, so it needs no catalog, models or Docker.

    Example usage from a terminal:
    ::

        floatcsep status <config>

    Args:
        config (str): Path to the experiment configuration file (YAML format).
    """
    root, path = ledger_path(config)
    if not path.exists():
        log.info(f"No ledger found at {path}")
        return
    rows = Ledger(path, root).rows()
    counts = Counter((r["kind"], r["status"]) for r in rows)
    log.info(f"Ledger {path}: {len(rows)} tasks")
    for kind in dict.fromkeys(r["kind"] for r in rows):
        line = ", ".join(f"{n} {st}" for (k, st), n in sorted(counts.items()) if k == kind)
        log.info(f"  {kind}: {line}")
    for st in ("failed", "stale"):
        sel = [r for r in rows if r["status"] == st]
        if sel:
            log.info(f"{st.capitalize()} tasks:")
        for r in sel:
            name = " ".join(r[k] for k in ("kind", "model", "window", "test") if r[k])
            log.info(f"  {name}" + (f": {r['error']}" if r["error"] else ""))


def reproduce(config: str, **kwargs) -> None:
    """
    Reproduces the results of a previously run experiment.

    This function re-runs an experiment based on its original configuration and compares the new
    results with the original run. It generates a reproducibility report by comparing the two
    sets of results.

    Example usage from a terminal:
    ::

        floatcsep reproduce <config>

    Args:
        config (str): Path to the experiment configuration file (YAML format).
        **kwargs: Additional configuration parameters to pass to the experiment.

    Returns:
        None
    """
    log.info(f"floatCSEP v{__version__} | Reproduce")

    reproduced_exp = Experiment.from_yml(config, repr_dir="reproduced", **kwargs)
    reproduced_exp.stage_models()
    reproduced_exp.set_tasks()
    reproduced_exp.run()

    original_config = reproduced_exp.original_config
    original_exp = Experiment.from_yml(original_config, run_dir=reproduced_exp.original_run_dir)
    original_exp.stage_models(build=False)
    original_exp.set_tree()

    comp = ExperimentComparison(original_exp, reproduced_exp)
    comp.compare_results()

    reproducibility_report(exp_comparison=comp)
    log.info("Finalized")
    log.debug("")


def floatcsep() -> None:
    """
    Entry point for the floatCSEP command-line interface (CLI).

    This function parses command-line arguments and executes the appropriate function
    (`run`, `stage`, `plot`, or `reproduce`) based on the user's input. It also supports
    logging and debugging options

    Example usage from a terminal:
    ::

        floatcsep run <config>

    Args:
        None (arguments are parsed via the command-line interface).

    Returns:
        None
    """
    parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)
    parser.add_argument(
        "func",
        type=str,
        choices=[
            "run",
            "stage",
            "plot",
            "view",
            "export",
            "serve",
            "fair",
            "reproduce",
            "status",
        ],
        help="Run a calculation",
    )
    parser.add_argument("config", type=str, help="Experiment Configuration file")
    parser.add_argument(
        "-l", "--logging", action="store_true", default=False, help="Don't log experiment"
    )
    parser.add_argument(
        "-t", "--timestamp", action="store_true", default=False, help="Timestamp results"
    )

    parser.add_argument(
        "--rerun-stale",
        action="store_true",
        help="Rerun tasks whose inputs changed since they ran (see `floatcsep status`)",
    )
    parser.add_argument(
        "--coverage",
        type=str,
        help="Time up to which an incremental catalog is complete (e.g. the date of a reviewed"
        " release), instead of the time it is read",
    )
    parser.add_argument(
        "--test-latency",
        dest="test_latency",
        type=str,
        help="Time a window waits after its end before it is tested (e.g. 7days)",
    )
    parser.add_argument("-o", "--out", type=str, help="Dashboard folder (export/serve/fair)")
    parser.add_argument("-p", "--port", type=int, help="Port for `serve` (default 8765)")
    parser.add_argument(
        "--no-browser", action="store_true", help="Do not open the browser on `serve`"
    )
    parser.add_argument(
        "-d",
        "--debug",
        action="store_true",
        help="Set the logging level to DEBUG for console output.",
    )
    args = parser.parse_args()

    if hasattr(args, "debug") and args.debug:
        set_console_log_level("DEBUG")

    try:
        func = globals()[args.func]
        args.__delattr__("func")

    except AttributeError:
        raise AttributeError("Function not implemented")
    func(**vars(args))
