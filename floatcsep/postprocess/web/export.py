import json
import logging
import shutil
import zlib
from pathlib import Path

import numpy as np

from .fair import citation, fair_scores, read_record
from .manifest import _iso, build_manifest

log = logging.getLogger("floatLogger")

STATIC = Path(__file__).resolve().parent / "static"
SPAN = 10.0
COLUMNS = ("id", "t", "lat", "lon", "depth", "mag")


def _dump(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, separators=(",", ":"), allow_nan=False)


def _fresh(dest, *srcs):
    """Whether ``dest`` exists and is not older than any of ``srcs``."""
    try:
        t = dest.stat().st_mtime
        return all(Path(src).stat().st_mtime <= t for src in srcs)
    except (OSError, TypeError):
        return False


def _round(a, nd):
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def _finite(v):
    if isinstance(v, dict):
        return {k: _finite(i) for k, i in v.items()}
    if isinstance(v, (list, tuple)):
        return [_finite(i) for i in v]
    return None if isinstance(v, float) and not np.isfinite(v) else v


def _outline(origins, dh):
    """Union of the grid cells as GeoJSON."""
    from shapely.geometry import box, mapping
    from shapely.ops import unary_union

    eps = dh * 0.02
    cells = unary_union([box(x - eps, y - eps, x + dh + eps, y + dh + eps) for x, y in origins])
    return mapping(cells.buffer(-eps, join_style=2).simplify(dh * 0.01))


def _columns(cat):
    d = cat.data
    return {
        "id": [i.decode() if isinstance(i, bytes) else str(i) for i in d["id"]],
        "t": np.asarray(d["origin_time"], dtype=np.int64).tolist(),
        "lat": _round(d["latitude"], 4),
        "lon": _round(d["longitude"], 4),
        "depth": _round(d["depth"], 2),
        "mag": _round(d["magnitude"], 2),
    }


def _encode_rates(rates):
    """
    Rates per cell and magnitude bin as quantized log10 values.

    Parameters
    ----------
    rates : numpy.ndarray
        Expected events per cell and magnitude bin, shape ``(n_cells, n_mags)``.

    Returns
    -------
    tuple
        A header with ``vmin``, ``vmax`` (log10) and ``totals`` (expected events at or above
        each bin), and the uint8 bytes, cells x bins. 0 is no rate and 1..255 map linearly
        onto ``[vmin, vmax]``. Rates more than ``SPAN`` decades below the largest are stored
        as ``vmin``.
    """
    totals = _round(np.cumsum(rates[:, ::-1], axis=1)[:, ::-1].sum(axis=0), 4)
    pos = rates > 0
    q = np.zeros(rates.shape, dtype=np.uint8)
    if not pos.any():
        return {"vmin": 0.0, "vmax": 1.0, "totals": totals}, q.tobytes()
    lg = np.log10(rates[pos])
    vmax = float(lg.max())
    vmin = max(float(lg.min()), vmax - SPAN)
    if vmax <= vmin:
        vmax = vmin + 1.0
    q[pos] = np.round((np.maximum(lg, vmin) - vmin) / (vmax - vmin) * 254).astype(np.uint8) + 1
    return {"vmin": vmin, "vmax": vmax, "totals": totals}, q.tobytes()


def _summary(rec, test_type):
    dist, obs = rec.get("test_distribution"), rec.get("observed_statistic")
    out = {k: rec.get(k) for k in ("name", "observed_statistic", "quantile", "status", "min_mw")}
    if isinstance(dist, list) and dist and isinstance(dist[0], str):
        out["dist"] = {"type": dist[0], "params": dist[1:]}
    elif test_type == "comparative" and isinstance(dist, list) and len(dist) == 2:
        out["ci"] = dist
    elif isinstance(dist, list) and dist and isinstance(obs, (int, float)):
        arr = np.asarray(dist, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            out["n_sim"] = int(arr.size)
            out["dist_q"] = _round(np.percentile(arr, [2.5, 5, 25, 50, 75, 95, 97.5]), 5)
            out["dist_mean"] = round(float(arr.mean()), 5)
    return out


def export_grid(region, out):
    if region is None:
        return None
    origins = np.asarray(region.origins(), dtype=float)
    dh = round(float(region.dh), 8)
    _dump({"dh": dh, "origins": _round(origins, 5), "outline": _outline(origins, dh)}, out / "grid.json")
    return {"file": "grid.json", "n_cells": len(origins)}


def export_catalog(experiment, manifest, out):
    """
    Writes the testing and input catalogs.

    The testing catalog joins the catalogs stored in ``results/<window>/catalog/``, and each
    event keeps the windows it belongs to (``w``). The input catalog is the one handed to the
    models before the last window starts; for an earlier window, it is cut at its start.
    """
    repo, rcfg = experiment.catalog_repo, experiment.region_config or {}
    test = {k: [] for k in COLUMNS + ("w",)}
    seen = {}
    for wi, win in enumerate(manifest["time_windows"]):
        try:
            cols = _columns(repo.get_test_cat(win["key"]))
        except Exception as exc:
            log.warning(f"No testing catalog for window {win['label']}: {exc}")
            continue
        for j, key in enumerate(zip(cols["id"], cols["t"])):
            if key not in seen:
                seen[key] = len(test["id"])
                for c in COLUMNS:
                    test[c].append(cols[c][j])
                test["w"].append([])
            test["w"][seen[key]].append(wi)
    test["n"] = len(test["id"])
    test["filters"] = {"region": manifest["region"].get("name")}
    test["filters"].update({k: rcfg.get(k) for k in ("mag_min", "mag_max", "depth_min", "depth_max")})

    inp = None
    if manifest["experiment"]["exp_class"] == "Time-Dependent" or experiment.input_config:
        try:
            inp = _columns(repo.get_input_cat(manifest["time_windows"][-1]["key"]))
            cfg = repo.input_cat_config
            inp["n"] = len(inp["id"])
            inp["filters"] = {"region": getattr(cfg.get("region"), "name", None), "start_date": _iso(cfg.get("start_date"))}
            inp["filters"].update({k: cfg.get(k) for k in ("mag_min", "mag_max", "depth_min", "depth_max")})
        except Exception as exc:
            log.warning(f"Could not build the input catalog: {exc}")
            inp = None

    _dump({"testing": test, "input": inp}, out / "catalog.json")
    return {"file": "catalog.json", "n_testing": test["n"], "n_input": inp["n"] if inp else None}


def _read_forecast(model, tstr, region):
    try:
        fc = model.get_forecast(tstr, region=region)
    except ValueError as exc:
        if "more catalogs than" not in str(exc):
            raise
        log.warning(f"{model.name} / {tstr}: {exc}. Reading it with the catalogs found in the file")
        fc = model.repository.load_forecast(tstr, name=model.name, region=region)
    if hasattr(fc, "get_expected_rates"):
        fc = fc.get_expected_rates(verbose=False)
    rates = np.asarray(fc.data, dtype=float)
    return np.where(np.isfinite(rates), rates, 0.0), fc.region, np.asarray(fc.magnitudes, dtype=float)


def export_forecasts(experiment, manifest, out, incremental=False, windows=None):
    """
    Writes each forecast as a JSON header and its quantized rates (``.bin``, deflate). With
    ``incremental``, a forecast already in ``out`` and not older than its source is kept;
    ``windows`` limits the export to those window ids.
    """
    region = getattr(experiment, "region", None)
    ref = np.asarray(region.origins(), dtype=float) if region is not None else None
    wins = [w for w in manifest["time_windows"] if windows is None or w["id"] in windows]
    for model, mrec in zip(experiment.models, manifest["models"]):
        for win in wins:
            rel = f"forecasts/{mrec['id']}_{win['id']}"
            if incremental:
                try:
                    src = model.registry.get_forecast_key(win["key"])
                except Exception:
                    src = None
                if src and _fresh(out / f"{rel}.json", src) and _fresh(out / f"{rel}.bin", src):
                    rec = json.loads((out / f"{rel}.json").read_text())
                    mrec["forecasts"][win["id"]] = f"{rel}.json"
                    mrec["totals"][win["id"]] = rec["totals"]
                    mrec.setdefault("mags", rec["mags"])
                    continue
            try:
                rates, fregion, mags = _read_forecast(model, win["key"], region)
            except Exception as exc:
                log.warning(f"Could not read forecast {model.name} / {win['key']}: {exc}")
                continue
            head, data = _encode_rates(rates)
            (out / "forecasts").mkdir(parents=True, exist_ok=True)
            (out / f"{rel}.bin").write_bytes(zlib.compress(data, 9))
            origins = np.asarray(fregion.origins(), dtype=float)
            same = ref is not None and origins.shape == ref.shape and np.allclose(origins, ref)
            rec = {
                "enc": "deflate",
                "model": mrec["id"],
                "window": win["id"],
                "mags": _round(mags, 3),
                "n_cells": int(rates.shape[0]),
                "data": f"{rel}.bin",
                "grid": "region" if same else {"dh": round(float(fregion.dh), 8), "origins": _round(origins, 5)},
                **head,
            }
            _dump(rec, out / f"{rel}.json")
            mrec["forecasts"][win["id"]] = f"{rel}.json"
            mrec["totals"][win["id"]] = rec["totals"]
            mrec.setdefault("mags", rec["mags"])
            log.debug(f"Forecast {model.name} / {win['label']}")


def export_results(experiment, manifest, out, incremental=False, points=None):
    """
    Writes the results index and the simulated distributions (all values, or ``points``
    quantiles). With ``incremental``, entries of the previous index whose result file is not
    newer than it are kept as they are.
    """
    reg = experiment.registry
    pidx = out / "results" / "index.json"
    prev = {}
    if incremental and pidx.exists():
        prev = {(e["window"], e["test"], e["model"]): e for e in json.loads(pidx.read_text())}
    wid = {w["key"]: w["id"] for w in manifest["time_windows"]}
    tests = {t["name"]: t for t in manifest["tests"]}
    mid = {m["name"]: m["id"] for m in manifest["models"]}
    index = []
    for wkey, by_test in (reg.results or {}).items():
        for tname, by_model in by_test.items():
            for mname, rel in by_model.items():
                path = reg.abs(reg.run_dir, rel)
                if not path.exists() or tname not in tests or mname not in mid:
                    continue
                key = (wid.get(wkey, wkey), tests[tname]["id"], mid[mname])
                if key in prev and _fresh(pidx, path):
                    index.append(prev[key])
                    continue
                try:
                    rec = json.loads(path.read_text())
                except Exception as exc:
                    log.warning(f"Could not read result {path}: {exc}")
                    continue
                if rec.get("status") == "not_applicable":
                    continue
                t = tests[tname]
                entry = {"window": wid.get(wkey, wkey), "test": t["id"], "model": mid[mname], **_summary(rec, t["type"])}
                dist = rec.get("test_distribution")
                if "dist_q" in entry:
                    if points:
                        arr = np.asarray(dist, dtype=float)
                        dist = _round(np.percentile(arr[np.isfinite(arr)], np.linspace(0, 100, points)), 5)
                    entry["dist_file"] = f"results/{entry['window']}_{t['id']}_{entry['model']}.json"
                    _dump({"test_distribution": _finite(dist)}, out / entry["dist_file"])
                elif isinstance(dist, list) and "ci" not in entry and "dist" not in entry:
                    entry["test_distribution"] = dist
                index.append(_finite(entry))
    _dump(index, out / "results" / "index.json")
    return {"index": "results/index.json", "n": len(index)}


def export_figures(experiment, manifest, out):
    """Copies the pyCSEP test figures."""
    reg = experiment.registry
    figs = reg.figures or {}
    result = {"windows": {}}
    for win in manifest["time_windows"]:
        wf, found = figs.get(win["key"]) or {}, {}
        for t in manifest["tests"]:
            keys = [(t["name"], t["id"])] + [(f"{t['name']}_{m['name']}", f"{t['id']}:{m['id']}") for m in manifest["models"]]
            for key, fid in keys:
                src = reg.abs(reg.run_dir, wf[key]) if key in wf else None
                if src is not None and src.exists():
                    dest = f"figures/{win['id']}/{src.name}"
                    (out / dest).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, out / dest)
                    found[fid] = dest
        result["windows"][win["id"]] = {"tests": found}
    return result


def map_windows(experiment, manifest, days):
    """Window ids to export forecasts for: ``events`` (windows with testing events, and the latest
    ones, forecast but not tested yet) or a file of start dates."""
    if not days:
        return None
    wins = manifest["time_windows"]
    if days == "events":
        repo = experiment.catalog_repo

        def keep(w):
            try:
                return repo.get_test_cat(w["key"]).get_number_of_events() > 0
            except FileNotFoundError:
                return any(Path(m.registry.get_forecast_key(w["key"])).exists() for m in experiment.models)

        return {w["id"] for w in wins if keep(w)}
    keep = {line.strip()[:10] for line in Path(experiment.registry.abs(days)).read_text().splitlines() if line.strip()}
    return {w["id"] for w in wins if w["key"][:10] in keep}


def export_logos(reg, logos, out):
    """Copies the footer logos, each a path or a dict with ``path``, ``alt`` and ``url``."""
    result = []
    for item in logos or []:
        item = item if isinstance(item, dict) else {"path": item}
        src = Path(reg.abs(item["path"]))
        if not src.exists():
            log.warning(f"Logo {src} not found")
            continue
        (out / "logos").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out / "logos" / src.name)
        result.append({"src": f"logos/{src.name}", "alt": item.get("alt", src.stem), "url": item.get("url")})
    return result


def export_experiment(experiment, out_dir=None, forecasts=True, results=True, figures=True, incremental=None):
    """
    Exports an experiment as a static dashboard folder.

    Parameters
    ----------
    experiment : floatcsep.experiment.Experiment
        A staged experiment whose results exist on disk.
    out_dir : str, optional
        Output folder. Defaults to ``<run_dir>/dashboard``.
    forecasts, results, figures : bool
        Which parts to export besides the manifest and the catalog.
    incremental : bool, optional
        Keep the forecasts and results already in ``out_dir`` that are not older than their
        sources. Defaults to ``postprocess: dashboard: incremental``.

    Returns
    -------
    pathlib.Path
        The output folder.
    """
    reg = experiment.registry
    out = Path(out_dir) if out_dir else Path(reg.run_dir) / "dashboard"
    out.mkdir(parents=True, exist_ok=True)
    log.info(f"Exporting dashboard to {out}")

    opts = (experiment.postprocess or {}).get("dashboard") or {}
    path = lambda k: Path(reg.abs(opts[k])) if opts.get(k) else None
    manifest = build_manifest(experiment)
    exp = manifest["experiment"]
    exp["citation"] = citation(exp, read_record(path("citation"), exp.get("doi")))
    exp["fair"] = fair_scores(read_record(path("fair"), exp.get("doi")))
    manifest["grid"] = export_grid(getattr(experiment, "region", None), out)
    manifest["catalog"] = export_catalog(experiment, manifest, out)
    inc = opts.get("incremental", False) if incremental is None else incremental
    if forecasts:
        export_forecasts(experiment, manifest, out, inc, map_windows(experiment, manifest, opts.get("map_days")))
    manifest["results"] = export_results(experiment, manifest, out, inc, opts.get("dist_points")) if results else None
    manifest["figures"] = export_figures(experiment, manifest, out) if figures else None
    if path("summary") and path("summary").exists():
        shutil.copy2(path("summary"), out / "summary.json")
        manifest["summary"] = "summary.json"
    shutil.copytree(STATIC, out, dirs_exist_ok=True)
    manifest["branding"] = {"logos": export_logos(reg, opts.get("logos"), out)}
    _dump(manifest, out / "manifest.json")
    log.info("Dashboard exported")
    return out
