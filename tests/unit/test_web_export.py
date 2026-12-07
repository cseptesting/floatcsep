import json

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
    assert cons["n_sim"] == 100 and len(cons["dist_q"]) == 7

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
    assert geom is None or geom["type"] == "Polygon"


def test_static_files_present():
    for rel in ["index.html", "js/app.js", "css/app.css", "vendor/leaflet/leaflet.js", "vendor/echarts/echarts.min.js"]:
        assert (STATIC / rel).exists(), rel


def test_citation_and_fair_files(tmp_path):
    from floatcsep.postprocess.web.meta import citation, fair_scores, read_record

    doi = "10.5281/zenodo.1"
    f = tmp_path / "fair.json"
    f.write_text(json.dumps({f"https://doi.org/{doi}": {"summary": {"score_percent": {"F": 80, "FAIR": 70}}}}))
    assert fair_scores(read_record(f, doi)) == {"F": 80.0, "FAIR": 70.0}
    f.write_text(json.dumps({"F": 50, "A": 60}))
    assert fair_scores(read_record(f, doi)) == {"F": 50.0, "A": 60.0}
    assert read_record(tmp_path / "none.json", doi) is None

    exp = {"name": "Test", "authors": "A, B", "doi": doi, "last_run": "2026-01-01"}
    assert citation(exp, None)["source"] == "experiment fields"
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
