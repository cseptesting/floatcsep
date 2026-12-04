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
    "now",
    "latency",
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


class ConfigError(ValueError):
    pass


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
    version = cfg.get("schema", SCHEMA)
    if version != SCHEMA:
        raise ConfigError(
            f"The configuration has schema {version}, but this floatCSEP reads schema {SCHEMA}"
        )
    for key, allowed in (("time_config", TIME), ("region_config", REGION)):
        if cfg.get(key) is not None:
            check(cfg[key], allowed, key)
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
