import datetime
import re
from typing import Any, Dict, List

from floatcsep import __version__
from floatcsep.utils.helpers import timewindow2str


def _str(v: Any):
    if v is None:
        return None
    return ", ".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)


def _iso(v: Any):
    if isinstance(v, datetime.datetime):
        v = v if v.tzinfo else v.replace(tzinfo=datetime.timezone.utc)
        return v.astimezone(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    return _str(v)


def _duration(v: Any):
    """'1-days', '10years' or a timedelta as '1 day', '10 years'."""
    if isinstance(v, datetime.timedelta):
        n, unit = (v.days // 365, "year") if v.days and v.days % 365 == 0 else (v.days, "day")
        if not v.days:
            n, unit = v.seconds // 3600, "hour"
    elif isinstance(v, str) and (m := re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*-?\s*([a-zA-Z]+?)s?\s*", v)):
        n, unit = m.groups()
    else:
        return _str(v)
    return f"{n} {unit}{'' if str(n) in ('1', '1.0') else 's'}"


def _plain(v: Any):
    if isinstance(v, dict):
        return {str(k): _plain(i) for k, i in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(i) for i in v]
    return v if isinstance(v, (int, float, str, bool)) or v is None else str(v)


def window_entries(experiment) -> List[Dict[str, Any]]:
    out = []
    for i, tw in enumerate(experiment.time_windows):
        key = timewindow2str(tw)
        out.append({"id": f"w{i}", "key": key, "label": key.replace("_", " – "), "start": _iso(tw[0]), "end": _iso(tw[1])})
    return out


def build_manifest(experiment) -> Dict[str, Any]:
    """
    Description of an experiment read by the dashboard pages.

    Parameters
    ----------
    experiment : floatcsep.experiment.Experiment
        A staged experiment (``stage_models`` and ``set_tree`` already called).

    Returns
    -------
    dict
        Keys ``experiment``, ``region``, ``magnitudes``, ``time_windows``, ``models`` and
        ``tests``. The exporter adds the file references.
    """
    tcfg = experiment.time_config or {}
    rcfg = experiment.region_config or {}
    region = getattr(experiment, "region", None)
    reg = experiment.registry
    rel = lambda p: str(reg.rel(p)) if p else None

    exp = {
        "name": experiment.name,
        "authors": _str(experiment.authors),
        "doi": experiment.doi,
        "catalog_doi": experiment.catalog_doi,
        "license": experiment.LICENSE,
        "journal": experiment.journal,
        "manuscript_doi": experiment.manuscript_doi,
        "floatcsep_version": experiment.floatcsep_version or __version__,
        "pycsep_version": experiment.pycsep_version,
        "last_run": _str(experiment.last_run),
        "exp_class": "Time-Dependent" if tcfg.get("exp_class", "ti") in ("td", "time-dependent") else "Time-Independent",
        "start_date": _iso(experiment.start_date),
        "end_date": _iso(experiment.end_date),
        "horizon": _duration(tcfg.get("horizon")),
        "offset": _duration(tcfg.get("offset")),
        "growth": tcfg.get("growth"),
        "run_mode": experiment.run_mode,
        "config_file": rel(experiment.config_file),
        "model_config": rel(experiment.model_config),
        "test_config": rel(experiment.test_config),
    }

    regn = {k: rcfg.get(k) for k in ("mag_min", "mag_max", "mag_bin", "depth_min", "depth_max")}
    if region is not None:
        x0, x1, y0, y1 = region.get_bbox()
        regn.update({
            "name": getattr(region, "name", None) or rcfg.get("region"),
            "dh": round(float(region.dh), 8),
            "n_cells": int(len(region.origins())),
            "bbox": [float(x0), float(y0), float(x1), float(y1)],
        })

    models = [{
        "id": f"m{i}",
        "name": m.name,
        "authors": _str(getattr(m, "authors", None)),
        "doi": getattr(m, "doi", None),
        "giturl": getattr(m, "giturl", None),
        "git_hash": getattr(m, "repo_hash", None),
        "zenodo_id": getattr(m, "zenodo_id", None),
        "path": str(m.registry.rel(m.registry.path)),
        "func": _str(getattr(m, "func", None)),
        "func_kwargs": _plain(getattr(m, "func_kwargs", None)),
        "fmt": getattr(m, "fmt", None),
        "forecast_unit": getattr(m, "forecast_unit", None),
        "forecast_class": m.repository.__class__.__name__,
        "forecasts": {},
        "totals": {},
    } for i, m in enumerate(experiment.models)]

    tests = []
    for i, t in enumerate(experiment.tests):
        func, ref = getattr(t, "func", None), getattr(t, "ref_model", None)
        tests.append({
            "id": f"t{i}",
            "name": t.name,
            "func": f"{func.__module__}.{func.__name__}" if func else None,
            "type": getattr(t, "type", None),
            "func_kwargs": _plain(getattr(t, "func_kwargs", None)),
            "ref_model": [str(r) for r in ref] if isinstance(ref, (list, tuple)) else _str(ref),
            "plot_func": [f"{p.__module__}.{p.__name__}" for p in (t.plot_func or [])],
        })

    return {
        "schema": 1,
        "generated": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "experiment": exp,
        "region": regn,
        "magnitudes": [float(m) for m in experiment.magnitudes],
        "time_windows": window_entries(experiment),
        "models": models,
        "tests": tests,
    }
