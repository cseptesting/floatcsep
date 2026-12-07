"""
Reference outputs of the tutorials, frozen to check that refactors do not change results.

Each case is copied (git-tracked files only) to a scratch folder, run with ``floatcsep run``
and its evaluations, forecast summaries, catalogs and figures are collected.

    python tests/e2e/reference.py freeze [a b ...]
    python tests/e2e/reference.py compare [a b ...]

``freeze`` stores the outputs in tests/artifacts/reference/case_x. ``compare`` reruns the
cases with the stored catalogs and model commits, and diffs against the references. A diff
that comes from a bug fix is logged in tests/artifacts/reference/CHANGELOG.md and the case is
frozen again.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy
import yaml

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "tests" / "artifacts" / "reference"
WORK = Path(os.environ.get("FLOATCSEP_REFERENCE_WORKDIR", Path(tempfile.gettempdir(), "floatcsep_reference")))
CASES = list("abcdefghij")
SEED = 23

# Tolerances
RTOL = 1e-6
ATOL = 1e-9
QUANTILE_ATOL = 0.05
STOCH_RTOL = 0.05
STOCH_LEN = 50


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def dump_yaml(obj, path):
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def model_list(cfg, folder):
    key = "models" if isinstance(cfg.get("models"), (str, list)) else "model_config"
    models = cfg.get(key)
    if isinstance(models, str):
        return load_yaml(folder / models), folder / models
    return models, None


def prepare(case, meta=None):
    """Copy the tracked files of a case to the scratch folder and patch its configuration."""
    src = Path("tutorials", f"case_{case}")
    dst = WORK / f"case_{case}"
    shutil.rmtree(dst, ignore_errors=True)
    files = subprocess.run(
        ["git", "ls-files", str(src)], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    for f in files:
        out = dst / Path(f).relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, out)

    cfg = load_yaml(dst / "config.yml")
    cfg.setdefault("seed", SEED)
    if os.environ.get("FLOATCSEP_REFERENCE_RUN_MODE"):
        cfg["run_mode"] = os.environ["FLOATCSEP_REFERENCE_RUN_MODE"]
    models, models_path = model_list(cfg, dst)
    for m in models:
        name, conf = next(iter(m.items()))
        if conf.get("func") and "func_kwargs" in conf:
            conf["func_kwargs"].setdefault("seed", SEED)
        if conf.get("giturl"):
            conf["repo_hash"] = (meta or {}).get("commits", {}).get(name) or resolve(conf)
        if conf.get("build") == "conda":
            conf["force_build"] = True
    if meta and meta.get("catalog"):
        shutil.copy2(REF / f"case_{case}" / meta["catalog"], dst / meta["catalog"])
        cfg["catalog"] = meta["catalog"]
    if models_path:
        dump_yaml(models, models_path)
    dump_yaml(cfg, dst / "config.yml")
    return dst, cfg, models


def run(case, dst):
    log = dst / "run.log"
    with open(log, "w") as f:
        p = subprocess.run(
            [shutil.which("floatcsep") or Path(sys.executable).with_name("floatcsep"), "run", "config.yml"],
            cwd=dst,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    if p.returncode:
        tail = log.read_text().splitlines()[-15:]
        print(f"[case_{case}] floatcsep exited with {p.returncode}:\n" + "\n".join(tail))
    return p.returncode


def summarize_forecast(path):
    """Compact summary of a forecast file: exact hash plus marginals to diff with tolerance."""
    path = Path(path)
    s = {"sha256": sha(path)}
    if path.suffix == ".csv":
        cols = numpy.genfromtxt(path, delimiter=",", skip_header=1, usecols=(0, 1, 2, 4, 5))
        cols = numpy.atleast_2d(cols)
        cols = cols[~numpy.isnan(cols[:, 2])] if cols.size else cols
        if cols.size:
            ids = cols[:, 4].astype(int)
            s["counts"] = numpy.bincount(ids - ids.min()).tolist()
            s["n_events"] = int(len(cols))
            s["mag_hist"] = numpy.histogram(cols[:, 2], bins=numpy.arange(2, 10.01, 0.1))[0].tolist()
            s["mean_lonlatdepth"] = cols[:, [0, 1, 3]].mean(axis=0).tolist()
        else:
            s["n_events"] = 0
    else:
        data = numpy.loadtxt(path)
        _, cell = numpy.unique(data[:, [0, 2]], axis=0, return_inverse=True)
        mags, mbin = numpy.unique(data[:, 6], return_inverse=True)
        s["total_rate"] = float(data[:, 8].sum())
        s["mag_rates"] = numpy.bincount(mbin.ravel(), weights=data[:, 8]).tolist()
        s["cell_rates"] = numpy.bincount(cell.ravel(), weights=data[:, 8]).tolist()
    return s


def collect(dst, models):
    """Paths (relative to the case folder) of the outputs to store."""
    out = {"evaluations": [], "forecasts": [], "figures": [], "catalogs": []}
    res = dst / "results"
    if not res.is_dir():
        return out
    windows = sorted(p for p in res.iterdir() if p.is_dir() and p.name[:1].isdigit())
    for w in windows:
        out["evaluations"] += sorted(
            f for f in (w / "evaluations").glob("*.json") if not f.name.startswith(".")
        )
    figs = sorted((windows[-1] / "figures").glob("*.png")) if windows else []
    out["figures"] = [f for f in figs if not f.name.startswith("forecast_")]
    out["catalogs"] = sorted(res.glob("catalog.*"))
    for m in models:
        name, conf = next(iter(m.items()))
        fc = dst / conf.get("path", "") / "forecasts"
        if fc.is_dir():
            out["forecasts"] += sorted(f for f in fc.iterdir() if f.suffix in (".csv", ".dat"))
    return {k: [p.relative_to(dst).as_posix() for p in v] for k, v in out.items()}


def resolve(conf):
    """Commit of a model's git branch or tag, so a case reruns the same model source."""
    ref = conf.get("repo_hash") or "HEAD"
    out = subprocess.run(
        ["git", "ls-remote", conf["giturl"], ref], capture_output=True, text=True, check=True
    ).stdout.split()
    return out[0] if out else ref


def git_commits(models):
    return {
        name: conf["repo_hash"]
        for m in models
        for name, conf in m.items()
        if conf.get("giturl")
    }


def freeze(case, catalog=None):
    """Runs a case and stores its outputs. ``catalog`` replaces a queried catalog."""
    ref = REF / f"case_{case}"
    shutil.rmtree(ref, ignore_errors=True)
    ref.mkdir(parents=True)
    if catalog:
        shutil.copy2(catalog, ref / Path(catalog).name)
        catalog = Path(catalog).name
    dst, cfg, models = prepare(case, {"catalog": catalog})
    code = run(case, dst)
    files = collect(dst, models)
    for kind in ("evaluations", "figures"):
        for f in files[kind]:
            (ref / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst / f, ref / f)
    forecasts = {f: summarize_forecast(dst / f) for f in files["forecasts"]}
    with open(ref / "forecasts.json", "w") as f:
        json.dump(forecasts, f)
    query = str(load_yaml(ROOT / "tutorials" / f"case_{case}" / "config.yml")["catalog"])
    if query.startswith("query") and not catalog and (dst / "catalog.json").is_file():
        catalog = "catalog.json"
        shutil.copy2(dst / catalog, ref / catalog)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    meta = {
        "frozen": datetime.now().isoformat(timespec="seconds"),
        "floatcsep_commit": head.stdout.strip(),
        "exit_code": code,
        "commits": git_commits(models),
        "catalog": catalog,
        "files": files,
    }
    with open(ref / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[case_{case}] frozen: {sum(len(v) for v in files.values())} outputs, exit {code}")
    return code


def diff_values(a, b, stochastic=False, key=""):
    """Returns 'same', 'close', 'stochastic' or a message describing the difference."""
    if isinstance(a, dict) and isinstance(b, dict):
        worst = "same"
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{k}: missing key"
            r = diff_values(a[k], b[k], stochastic, k)
            if r not in ("same", "close", "stochastic"):
                return f"{k}: {r}"
            worst = max(worst, r, key=["same", "close", "stochastic"].index)
        return worst
    if isinstance(a, str) or a is None or isinstance(a, bool):
        return "same" if a == b else f"{a!r} != {b!r}"
    try:
        x = numpy.asarray(a, dtype=float)
        y = numpy.asarray(b, dtype=float)
    except (TypeError, ValueError):
        return "same" if a == b else f"{a!r} != {b!r}"
    if x.shape != y.shape:
        if stochastic and x.ndim == 1 and y.ndim == 1 and min(len(x), len(y)) >= STOCH_LEN:
            return diff_stats(x, y)
        return f"shape {x.shape} != {y.shape}"
    if numpy.array_equal(x, y, equal_nan=True):
        return "same"
    if numpy.allclose(x, y, rtol=RTOL, atol=ATOL, equal_nan=True):
        return "close"
    if stochastic and key == "quantile" and numpy.allclose(x, y, atol=QUANTILE_ATOL):
        return "stochastic"
    if stochastic and x.ndim == 1 and len(x) >= STOCH_LEN:
        return diff_stats(x, y)
    d = numpy.nanmax(numpy.abs(x - y))
    return f"max abs diff {d:.4g} ({numpy.ravel(x)[:3]} vs {numpy.ravel(y)[:3]})"


def diff_stats(x, y):
    x, y = x[numpy.isfinite(x)], y[numpy.isfinite(y)]
    scale = max(numpy.std(x), abs(numpy.mean(x)) * 1e-3, 1e-12)
    dm = abs(numpy.mean(x) - numpy.mean(y)) / scale
    ds = abs(numpy.std(x) - numpy.std(y)) / scale
    if dm <= 0.2 and ds <= max(STOCH_RTOL * 4, 0.2):
        return "stochastic"
    return f"distribution changed (mean {numpy.mean(x):.4g} vs {numpy.mean(y):.4g}, std {numpy.std(x):.4g} vs {numpy.std(y):.4g})"


def compare_figure(a, b, tol=10):
    from matplotlib.testing.compare import compare_images

    try:
        r = compare_images(str(a), str(b), tol=tol, in_decorator=True)
    except Exception as e:
        return str(e).splitlines()[0]
    return "same" if r is None else f"rms {r['rms']:.2f}"


def compare(case, rerun=True):
    """Reruns a case and returns a list of (kind, file, status, detail) rows."""
    ref = REF / f"case_{case}"
    meta = json.loads((ref / "meta.json").read_text())
    dst = WORK / f"case_{case}"
    if rerun:
        dst, cfg, models = prepare(case, meta)
        code = run(case, dst)
    else:
        cfg = load_yaml(dst / "config.yml")
        models, _ = model_list(cfg, dst)
        code = None
    files = collect(dst, models)
    rows = []
    if code is not None and code != meta["exit_code"]:
        rows.append(("run", "exit code", "DIFF", f"{meta['exit_code']} -> {code}"))

    def missing(kind):
        for f in sorted(set(meta["files"][kind]) - set(files[kind])):
            rows.append((kind, f, "DIFF", "missing in new run"))
        for f in sorted(set(files[kind]) - set(meta["files"][kind])):
            rows.append((kind, f, "DIFF", "new file"))

    for kind in ("evaluations", "forecasts", "figures"):
        missing(kind)

    for f in sorted(set(meta["files"]["evaluations"]) & set(files["evaluations"])):
        a = json.loads((ref / f).read_text())
        b = json.loads((dst / f).read_text())
        stochastic = isinstance(a.get("test_distribution"), list) and len(a["test_distribution"]) >= STOCH_LEN
        r = diff_values(a, b, stochastic)
        rows.append(("evaluations", f, *status(r)))

    forecasts = json.loads((ref / "forecasts.json").read_text())
    for f in sorted(set(forecasts) & set(files["forecasts"])):
        a, b = dict(forecasts[f]), summarize_forecast(dst / f)
        if a.pop("sha256") == b.pop("sha256"):
            rows.append(("forecasts", f, "same", ""))
        else:
            rows.append(("forecasts", f, *status(diff_values(a, b, stochastic=True))))

    for f in sorted(set(meta["files"]["figures"]) & set(files["figures"])):
        rows.append(("figures", f, *status(compare_figure(ref / f, dst / f))))
    return rows


def status(r):
    if r in ("same", "close", "stochastic"):
        return r, ""
    if r.startswith("rms"):
        return "figure", r
    return "DIFF", r


def report(results, path=None):
    lines = []
    for case, rows in results.items():
        counts = {}
        for r in rows:
            counts[r[2]] = counts.get(r[2], 0) + 1
        lines.append(f"case_{case}: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
        for kind, f, st, detail in rows:
            if st not in ("same", "close"):
                lines.append(f"  [{st}] {kind}: {f} {detail}")
    text = "\n".join(lines)
    print(text)
    if path:
        Path(path).write_text(text + "\n")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["freeze", "compare"])
    parser.add_argument("cases", nargs="*", default=CASES)
    parser.add_argument("--no-rerun", action="store_true", help="compare the last scratch run")
    parser.add_argument("--report", help="write the comparison report to this file")
    parser.add_argument(
        "--catalog", action="append", default=[], metavar="CASE=PATH",
        help="freeze with this catalog in place of the case's query, e.g. e=catalog.json",
    )
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if args.action == "freeze":
        cats = dict(c.split("=", 1) for c in args.catalog)
        codes = {c: freeze(c, cats.get(c)) for c in args.cases}
        sys.exit(int(any(codes.values())))
    results = {c: compare(c, rerun=not args.no_rerun) for c in args.cases}
    report(results, args.report)
    sys.exit(int(any(r[2] == "DIFF" for rows in results.values() for r in rows)))


if __name__ == "__main__":
    main()
