import datetime
import difflib
from typing import Iterable, Union

SCHEMA = 1

TIME = {
    "start_date",
    "end_date",
    "intervals",
    "horizon",
    "offset",
    "growth",
    "exp_class",
    "time_windows",
}
REGION = {
    "region",
    "mag_min",
    "mag_max",
    "mag_bin",
    "magnitudes",
    "last_bin",
    "depth_min",
    "depth_max",
    "depths",
    "path",
    "mc_map",
    "mask",
}
INPUT_CATALOG = {"region", "mag_min", "mag_max", "depth_min", "depth_max", "start_date", "path"}
EXPERIMENT = {
    "schema",
    "name",
    "doi",
    "authors",
    "journal",
    "manuscript_doi",
    "catalog_doi",
    "last_run",
    "floatcsep_version",
    "pycsep_version",
    "exp_time",
    "LICENSE",
    "license",
    "time_config",
    "region_config",
    "input_config",
    "catalog",
    "models",
    "model_config",
    "tests",
    "test_config",
    "postprocess",
    "default_test_kwargs",
    "run_dir",
    "run_mode",
    "stage_dir",
    "report_hook",
    "path",
    "config_file",
    "original_config",
    "original_run_dir",
    "timestamp",
    "logging",
    "seed",
    "order",
    "force_rerun",
    "rerun_stale",
    "concurrent_tasks",
    "executor",
    "latency",
    "test_latency",
    *TIME,
    *REGION,
}
MODEL = {
    "path",
    "class",
    "forecast_type",
    "forecast_unit",
    "func",
    "func_kwargs",
    "build",
    "force_build",
    "resources",
    "args_file",
    "input_cat",
    "fmt",
    "prefix",
    "n_sims",
    "zenodo_id",
    "giturl",
    "repo_hash",
    "authors",
    "doi",
    "flavours",
    "lazy_load",
    "reader",
    "cache_size",
    "store_db",
    "model_path",
    "workdir",
}
TEST = {
    "func",
    "func_kwargs",
    "ref_model",
    "plot_func",
    "plot_args",
    "plot_kwargs",
    "markdown",
    "type",
}


NUM = (int, float)
DATE = (str, datetime.date)
TYPES = {
    "experiment": {
        "name": str,
        "run_mode": {"sequential", "parallel"},
        "executor": {"threads", "processes"},
        "seed": int,
        "force_rerun": bool,
        "rerun_stale": bool,
        "concurrent_tasks": int,
        "time_config": dict,
        "region_config": dict,
        "input_config": dict,
        "catalog": (str, dict),
        "models": (str, list),
        "model_config": (str, list),
        "tests": (str, list),
        "test_config": (str, list),
        "postprocess": dict,
        "latency": (str, *NUM),
        "test_latency": (str, *NUM),
    },
    "time_config": {
        "start_date": DATE,
        "end_date": DATE,
        "intervals": int,
        "horizon": (str, *NUM),
        "offset": (str, *NUM),
        "growth": {"incremental", "cumulative"},
        "exp_class": {"ti", "td", "time_independent", "time_dependent"},
    },
    "region_config": {
        "region": str,
        "mag_min": NUM,
        "mag_max": NUM,
        "mag_bin": NUM,
        "magnitudes": list,
        "last_bin": {"closed", "open"},
        "depth_min": NUM,
        "depth_max": NUM,
        "mc_map": str,
        "mask": str,
    },
    "model": {
        "path": str,
        "class": {"ti", "td", "time_independent", "time_dependent"},
        "forecast_type": {"gridded", "catalog"},
        "forecast_unit": (*NUM, type(None)),
        "func": str,
        "func_kwargs": dict,
        "build": {"conda", "venv", "docker"},
        "resources": dict,
        "args_file": str,
        "input_cat": str,
        "fmt": str,
        "n_sims": int,
        "flavours": dict,
        "reader": str,
        "cache_size": int,
    },
    "test": {
        "func": str,
        "func_kwargs": dict,
        "ref_model": str,
        "plot_func": (str, list, dict),
        "markdown": str,
        "type": {"consistency", "comparative", "sequential", "sequential_comparative", "batch"},
    },
}


class ConfigError(ValueError):
    pass


def check_types(cfg: dict, types: dict, where: str) -> None:
    """Raises :class:`ConfigError` for values of the wrong type or not among the choices."""
    for key, rule in types.items():
        if key not in cfg or cfg[key] is None and rule is not dict:
            continue
        val = cfg[key]
        if isinstance(rule, set):
            if val not in rule:
                raise ConfigError(f"{where}: '{key}' must be one of {sorted(rule)}, not {val!r}")
        else:
            rule = rule if isinstance(rule, tuple) else (rule,)
            bad = isinstance(val, bool) and bool not in rule
            if bad or not isinstance(val, rule):
                names = ", ".join(r.__name__ for r in rule)
                raise ConfigError(
                    f"{where}: '{key}' must be {names}, not {type(val).__name__} ({val!r})"
                )


def check(cfg: dict, allowed: Iterable[str], where: str) -> None:
    """
    Raises :class:`ConfigError` if ``cfg`` has keys that are not in ``allowed``, naming the
    closest admissible key of each.
    """
    if not isinstance(cfg, dict):
        raise ConfigError(f"{where} must be a mapping, not {type(cfg).__name__}")
    unknown = [k for k in cfg if k not in allowed]
    if unknown:
        hints = []
        for k in unknown:
            close = difflib.get_close_matches(str(k), list(allowed), n=1)
            hints.append(f"'{k}'" + (f" (did you mean '{close[0]}'?)" if close else ""))
        raise ConfigError(f"Unknown keys in {where}: {', '.join(hints)}")


def check_experiment(cfg: dict) -> None:
    """Validates the keys of an experiment configuration (the main config file)."""
    check(cfg, EXPERIMENT, "the experiment configuration")
    check_types(cfg, TYPES["experiment"], "the experiment configuration")
    check_types(cfg, TYPES["time_config"], "the experiment configuration")
    check_types(cfg, TYPES["region_config"], "the experiment configuration")
    version = cfg.get("schema", SCHEMA)
    if version != SCHEMA:
        raise ConfigError(
            f"The configuration has schema {version}, but this floatCSEP reads schema {SCHEMA}"
        )
    for key, allowed in (("time_config", TIME), ("region_config", REGION)):
        if cfg.get(key) is not None:
            check(cfg[key], allowed, key)
            check_types(cfg[key], TYPES[key], key)
    inp = cfg.get("input_config")
    if inp:
        check(inp, {"catalog"}, "input_config")
        if inp.get("catalog"):
            check(inp["catalog"], INPUT_CATALOG, "input_config.catalog")


def check_entries(entries: Union[list, dict], allowed: Iterable[str], kind: str) -> None:
    """
    Validates the keys of a list of models or tests, each given as ``{name: {key: value}}``.
    """
    if isinstance(entries, dict):
        entries = [{k: v} for k, v in entries.items()]
    if not isinstance(entries, list):
        raise ConfigError(f"The {kind}s must be a list of {{name: settings}}")
    for entry in entries:
        if not isinstance(entry, dict) or len(entry) != 1:
            raise ConfigError(f"Each {kind} must be a single {{name: settings}} mapping: {entry}")
        name, settings = next(iter(entry.items()))
        check(settings or {}, allowed, f"{kind} '{name}'")
        check_types(settings or {}, TYPES.get(kind, {}), f"{kind} '{name}'")
