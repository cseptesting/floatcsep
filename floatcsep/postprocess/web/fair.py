import base64
import datetime
import json
import os
import re
from pathlib import Path
from urllib import request

FUJI_URL = "http://localhost:1071/fuji/api/v1/evaluate"
METRICS = "metrics_v0.5"
PUBLISHER = "Collaboratory for the Study of Earthquake Predictability (CSEP)"


def _doi_url(doi):
    doi = (doi or "").strip()
    return "" if not doi else doi if doi.startswith("http") else f"https://doi.org/{doi}"


def read_record(path, doi):
    """A JSON record from ``path``, taking the entry keyed by the DOI url when there is one."""
    if path is None or not Path(path).exists():
        return None
    data = json.loads(Path(path).read_text())
    url = _doi_url(doi)
    return data.get(url, data) if url and isinstance(data, dict) else data


def citation(exp, rec=None):
    """APA, BibTeX and RIS of the experiment, from a citation record or the experiment fields."""
    if rec and any(rec.get(k) for k in ("apa", "bibtex", "ris")):
        return {k: rec.get(k, "") for k in ("apa", "bibtex", "ris")}

    name = exp.get("name") or "Experiment"
    authors = exp.get("authors") or "CSEP Working Group"
    m = re.search(r"\d{4}", str(exp.get("last_run") or ""))
    year = m.group(0) if m else str(datetime.date.today().year)
    doi, url = (exp.get("doi") or "").strip(), _doi_url(exp.get("doi"))

    key = (re.sub(r"[^A-Za-z0-9]+", "", name)[:20] or "experiment") + year
    bib = [f"author = {{{authors}}}", f"title = {{{name}}}", f"year = {{{year}}}", f"publisher = {{{PUBLISHER}}}"]
    ris = ["TY  - DATA", f"TI  - {name}", f"PY  - {year}", f"PB  - {PUBLISHER}"]
    ris += [f"AU  - {a.strip()}" for a in authors.split(",") if a.strip()]
    if doi:
        bib += [f"doi = {{{doi}}}", f"url = {{{url}}}"]
        ris += [f"DO  - {doi}", f"UR  - {url}"]
    return {
        "apa": f"{authors} ({year}). {name}. CSEP." + (f" {url}" if url else ""),
        "bibtex": f"@misc{{{key},\n" + ",\n".join("  " + b for b in bib) + "\n}",
        "ris": "\n".join(ris + ["ER  - "]),
    }


def fair_scores(rec):
    """F, A, I, R and FAIR percentages, and the assessment date, from an F-UJI record."""
    if not isinstance(rec, dict):
        return None
    pct = rec.get("score_percent") or (rec.get("summary") or {}).get("score_percent") or rec
    if not isinstance(pct, dict):
        return None
    out = {k: float(pct[k]) for k in ("F", "A", "I", "R", "FAIR") if pct.get(k) is not None}
    if out and rec.get("assessed"):
        out["assessed"] = rec["assessed"]
    return out or None


def assess(doi, url=None, user=None, password=None, timeout=600):
    """
    Assesses the FAIRness of a DOI with an F-UJI server.

    Parameters
    ----------
    doi : str
        The DOI, with or without ``https://doi.org/``.
    url, user, password : str, optional
        F-UJI endpoint and credentials. Default to ``FUJI_URL``, ``FUJI_USER`` and
        ``FUJI_PASSWORD``, or to a local F-UJI server.
    timeout : int
        Seconds to wait for the assessment.

    Returns
    -------
    dict
        ``doi``, ``assessed`` (date), ``metric_version``, ``fuji_version``, ``score_percent``,
        ``score_earned`` and ``score_total``.
    """
    pid = _doi_url(doi)
    url = url or os.environ.get("FUJI_URL", FUJI_URL)
    user = user or os.environ.get("FUJI_USER", "marvel")
    password = password or os.environ.get("FUJI_PASSWORD", "wonderwoman")
    body = {"object_identifier": pid, "use_datacite": True, "metric_version": METRICS}
    req = request.Request(url, data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "application/json")
    req.add_header("Authorization", "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode())
    with request.urlopen(req, timeout=timeout) as resp:
        res = json.loads(resp.read().decode())
    summary = res.get("summary") or {}
    return {
        "doi": pid,
        "assessed": datetime.date.today().isoformat(),
        "metric_version": res.get("metric_version", METRICS),
        "fuji_version": res.get("software_version"),
        "score_percent": summary.get("score_percent"),
        "score_earned": summary.get("score_earned"),
        "score_total": summary.get("score_total"),
    }


def patch_dashboard(folder, rec):
    """Writes FAIR scores into an exported dashboard's manifest."""
    path = Path(folder) / "manifest.json"
    if not path.exists():
        return False
    manifest = json.loads(path.read_text())
    manifest["experiment"]["fair"] = fair_scores(rec)
    path.write_text(json.dumps(manifest, separators=(",", ":"), allow_nan=False))
    return True
