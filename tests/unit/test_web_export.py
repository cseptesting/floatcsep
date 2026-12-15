import json
from pathlib import Path

import numpy as np

from floatcsep.postprocess.web.export import _encode_rates, _summary, _outline, STATIC


def test_encode_rates_roundtrip():
    rates = np.array([[1.0, 0.5, 0.0], [0.0, 0.0, 0.0], [0.01, 0.02, 0.03], [1e-15, 0.0, 0.0]])
    head, data = _encode_rates(rates)
    q = np.frombuffer(data, dtype=np.uint8).reshape(4, 3)
    cum = np.cumsum(rates[:, ::-1], axis=1)[:, ::-1]

    assert (q[1] == 0).all()
    assert q[0, 2] == 0 and q[0, 1] > 0
    assert q[3, 0] == 1 and head["vmin"] == head["vmax"] - 10
    decoded = head["vmin"] + (q[:3][q[:3] > 0] - 1) / 254 * (head["vmax"] - head["vmin"])
    np.testing.assert_allclose(10**decoded, rates[:3][rates[:3] > 0], rtol=0.05)
    np.testing.assert_allclose(head["totals"], cum.sum(axis=0), atol=1e-4)


def test_summary_shapes():
    cons = _summary({"name": "S", "observed_statistic": -3.0, "quantile": 0.2, "status": "normal",
                     "test_distribution": list(np.linspace(-5, 0, 100))}, "consistency")
    assert cons["n_sim"] == 100 and len(cons["dist_q"]) == 7 and cons["dist_mean"] == -2.5

    ntest = _summary({"name": "N", "observed_statistic": 7, "quantile": [0.3, 0.8],
                      "test_distribution": ["poisson", 6.5]}, "consistency")
    assert ntest["dist"] == {"type": "poisson", "params": [6.5]}

    ttest = _summary({"name": "T", "observed_statistic": 0.4, "quantile": [1.2, 2.0, 0.05],
                      "test_distribution": [0.1, 0.7]}, "comparative")
    assert ttest["ci"] == [0.1, 0.7]


def test_outline_is_single_polygon():
    xs, ys = np.meshgrid(np.arange(0, 1, 0.1), np.arange(0, 0.5, 0.1))
    origins = np.column_stack([xs.ravel(), ys.ravel()])
    geom = _outline(origins, 0.1)
    assert geom["type"] == "Polygon"


def test_static_files_present():
    for rel in ["index.html", "js/app.js", "css/app.css", "vendor/leaflet/leaflet.js", "vendor/echarts/echarts.min.js"]:
        assert (STATIC / rel).exists(), rel


def test_citation_and_fair_files(tmp_path):
    from floatcsep.postprocess.web.fair import citation, fair_scores, read_record

    doi = "10.5281/zenodo.1"
    f = tmp_path / "fair.json"
    f.write_text(json.dumps({f"https://doi.org/{doi}": {"summary": {"score_percent": {"F": 80, "FAIR": 70}}}}))
    assert fair_scores(read_record(f, doi)) == {"F": 80.0, "FAIR": 70.0}
    f.write_text(json.dumps({"F": 50, "A": 60}))
    assert fair_scores(read_record(f, doi)) == {"F": 50.0, "A": 60.0}
    assert read_record(tmp_path / "none.json", doi) is None

    exp = {"name": "Test", "authors": "A, B", "doi": doi, "last_run": "2026-01-01"}
    assert citation(exp, None)["apa"].startswith("A, B (2026). Test.")
    c = tmp_path / "cite.json"
    c.write_text(json.dumps({"apa": "A (2026). Test.", "bibtex": "@misc{x}", "ris": "TY  - DATA"}))
    assert citation(exp, read_record(c, doi))["apa"] == "A (2026). Test."


def test_export_logos(tmp_path):
    from floatcsep.postprocess.web.export import export_logos

    class Reg:
        def abs(self, p):
            return tmp_path / p

    (tmp_path / "gfz.png").write_bytes(b"png")
    out = tmp_path / "site"
    logos = export_logos(Reg(), ["gfz.png", {"path": "missing.png"}, {"path": "gfz.png", "alt": "GFZ", "url": "https://gfz.de"}], out)
    assert [l["src"] for l in logos] == ["logos/gfz.png", "logos/gfz.png"]
    assert logos[1]["alt"] == "GFZ" and (out / "logos" / "gfz.png").exists()
    assert export_logos(Reg(), None, out) == []


def test_fair_assess_and_patch(tmp_path, monkeypatch):
    import io
    from floatcsep.postprocess.web import fair

    resp = {"software_version": "3.5.1", "summary": {"score_percent": {"F": 85.71, "A": 66.67, "I": 75.0, "R": 70.0, "FAIR": 75.0}}}
    seen = {}

    def urlopen(req, timeout):
        seen["body"] = json.loads(req.data)
        return io.BytesIO(json.dumps(resp).encode())

    monkeypatch.setattr(fair.request, "urlopen", urlopen)
    rec = fair.assess("10.5281/zenodo.1")
    assert seen["body"]["object_identifier"] == "https://doi.org/10.5281/zenodo.1"
    assert rec["score_percent"]["FAIR"] == 75.0 and rec["fuji_version"] == "3.5.1"

    (tmp_path / "manifest.json").write_text(json.dumps({"experiment": {"name": "x"}}))
    assert fair.patch_dashboard(tmp_path, rec)
    f = json.loads((tmp_path / "manifest.json").read_text())["experiment"]["fair"]
    assert f["FAIR"] == 75.0 and f["assessed"] == rec["assessed"]
    assert not fair.patch_dashboard(tmp_path / "none", rec)


class _Region:
    dh = 0.1

    def origins(self):
        return np.array([[0.0, 0.0], [0.1, 0.0]])


class _Fc:
    def __init__(self, rates):
        self.data, self.region, self.magnitudes = rates, _Region(), np.array([4.0, 4.1])


def _fake_experiment(tmp_path, calls):
    import os
    from types import SimpleNamespace

    src = tmp_path / "fc_w0.csv"
    src.write_text("x")

    def get_forecast(tstr, region=None):
        calls.append(tstr)
        return _Fc(np.array([[0.5, 0.1], [0.0, 0.02]]))

    model = SimpleNamespace(
        name="m", get_forecast=get_forecast, registry=SimpleNamespace(get_forecast_key=lambda t: str(src))
    )
    manifest = {
        "time_windows": [{"id": "w0", "key": "2020-01-01_2020-01-02", "label": "w0"},
                         {"id": "w1", "key": "2020-01-02_2020-01-03", "label": "w1"}],
        "models": [{"id": "m0", "forecasts": {}, "totals": {}}],
    }
    return SimpleNamespace(region=_Region(), models=[model]), manifest, src, os


def test_export_forecasts_deflate_and_incremental(tmp_path):
    import zlib
    from floatcsep.postprocess.web.export import export_forecasts

    calls = []
    exp, man, src, os = _fake_experiment(tmp_path, calls)
    out = tmp_path / "site"
    export_forecasts(exp, man, out, windows={"w0"})
    head = json.loads((out / "forecasts/m0_w0.json").read_text())
    q = np.frombuffer(zlib.decompress((out / "forecasts/m0_w0.bin").read_bytes()), np.uint8)
    assert head["enc"] == "deflate" and q.size == 4 and q[2] == 0
    assert list(man["models"][0]["forecasts"]) == ["w0"] and calls == ["2020-01-01_2020-01-02"]

    calls.clear()
    man["models"][0] = {"id": "m0", "forecasts": {}, "totals": {}}
    export_forecasts(exp, man, out, incremental=True)
    assert calls == ["2020-01-02_2020-01-03"]
    assert set(man["models"][0]["forecasts"]) == {"w0", "w1"}

    calls.clear()
    t = (out / "forecasts/m0_w0.json").stat().st_mtime + 10
    os.utime(src, (t, t))
    export_forecasts(exp, man, out, incremental=True)
    assert len(calls) == 2


def test_export_results_incremental_and_points(tmp_path):
    import os
    from types import SimpleNamespace
    from floatcsep.postprocess.web.export import export_results

    run = tmp_path / "results"
    run.mkdir()

    def write(name, n):
        rec = {"name": "S", "observed_statistic": -1.0, "quantile": 0.5, "status": "normal",
               "test_distribution": list(np.linspace(-5, 0, n))}
        (run / name).write_text(json.dumps(rec))

    write("a.json", 1000)
    write("b.json", 1000)
    reg = SimpleNamespace(run_dir=run, abs=lambda *p: Path(*p),
                          results={"k0": {"S": {"m": "a.json"}}, "k1": {"S": {"m": "b.json"}}})
    man = {"time_windows": [{"id": "w0", "key": "k0"}, {"id": "w1", "key": "k1"}],
           "tests": [{"name": "S", "id": "t0", "type": "consistency"}],
           "models": [{"name": "m", "id": "m0"}]}
    exp = SimpleNamespace(registry=reg)
    out = tmp_path / "site"
    assert export_results(exp, man, out, points=50)["n"] == 2
    dist = json.loads((out / "results/w0_t0_m0.json").read_text())["test_distribution"]
    assert len(dist) == 50 and dist[0] == -5.0 and dist[-1] == 0.0

    idx = out / "results/index.json"
    t = idx.stat().st_mtime - 10
    os.utime(run / "a.json", (t, t))
    os.utime(run / "b.json", (t + 100, t + 100))
    entries = json.loads(idx.read_text())
    entries[0]["observed_statistic"] = 99.0
    entries[1]["observed_statistic"] = 99.0
    idx.write_text(json.dumps(entries))
    os.utime(idx, (t + 50, t + 50))
    export_results(exp, man, out, incremental=True, points=50)
    new = {e["window"]: e["observed_statistic"] for e in json.loads(idx.read_text())}
    assert new == {"w0": 99.0, "w1": -1.0}


def test_map_windows(tmp_path):
    from types import SimpleNamespace
    from floatcsep.postprocess.web.export import map_windows

    man = {"time_windows": [{"id": "w0", "key": "2020-01-01_2020-01-02"}, {"id": "w1", "key": "2020-01-02_2020-01-03"}]}
    man["time_windows"] += [{"id": "w2", "key": "2020-01-03_2020-01-04"}, {"id": "w3", "key": "2020-01-04_2020-01-05"}]
    cats = {"2020-01-01_2020-01-02": 0, "2020-01-02_2020-01-03": 2}

    def get_test_cat(k):
        if k not in cats:
            raise FileNotFoundError(k)
        return SimpleNamespace(get_number_of_events=lambda: cats[k])

    (tmp_path / "fc_2020-01-03_2020-01-04.csv").write_text("x")
    model = SimpleNamespace(registry=SimpleNamespace(get_forecast_key=lambda k: tmp_path / f"fc_{k}.csv"))
    (tmp_path / "days.txt").write_text("2020-01-01\n")
    exp = SimpleNamespace(catalog_repo=SimpleNamespace(get_test_cat=get_test_cat), models=[model],
                          registry=SimpleNamespace(abs=lambda p: tmp_path / p))
    assert map_windows(exp, man, None) is None
    assert map_windows(exp, man, "events") == {"w1", "w2"}
    assert map_windows(exp, man, "days.txt") == {"w0"}
