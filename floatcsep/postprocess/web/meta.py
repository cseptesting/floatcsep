"""
Citation and FAIR metadata for the dashboard.

Both come from files named in the configuration, under ``postprocess: dashboard:``
(``citation`` and ``fair``, paths relative to the configuration file). A file holds either
one record or records keyed by ``https://doi.org/<doi>``. Without a citation file, the
citation is built from the experiment fields.
"""

import datetime
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

PUBLISHER = "Collaboratory for the Study of Earthquake Predictability (CSEP)"


def _doi_url(doi: Optional[str]) -> str:
    doi = (doi or "").strip()
    if not doi:
        return ""
    return doi if doi.startswith("http") else f"https://doi.org/{doi}"


def read_record(path: Optional[Path], doi: Optional[str]) -> Optional[Dict[str, Any]]:
    """The record for ``doi`` in a JSON file, or the whole file when it is not keyed by DOI."""
    if path is None or not path.exists():
        return None
    data = json.loads(path.read_text())
    url = _doi_url(doi)
    return data.get(url, data) if url and isinstance(data, dict) else data


def citation(exp: Dict[str, Any], hit: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """APA, BibTeX and RIS strings for the experiment."""
    url = _doi_url(exp.get("doi"))
    if hit and any(hit.get(k) for k in ("apa", "bibtex", "ris")):
        return {k: hit.get(k, "") for k in ("apa", "bibtex", "ris")} | {"source": "citation file"}

    name = exp.get("name") or "Experiment"
    authors = exp.get("authors") or "CSEP Working Group"
    m = re.search(r"(\d{4})", str(exp.get("last_run") or ""))
    year = m.group(1) if m else str(datetime.date.today().year)
    doi = (exp.get("doi") or "").strip()

    apa = f"{authors} ({year}). {name}. CSEP." + (f" {url}" if url else "")
    slug = (re.sub(r"[^A-Za-z0-9]+", "", name)[:20] or "experiment") + year
    bib = [f"  author = {{{authors}}}", f"  title = {{{name}}}", f"  year = {{{year}}}", f"  publisher = {{{PUBLISHER}}}"]
    if doi:
        bib += [f"  doi = {{{doi}}}", f"  url = {{{url}}}"]
    bibtex = f"@misc{{{slug},\n" + ",\n".join(bib) + "\n}"
    ris = ["TY  - DATA", f"TI  - {name}", f"PY  - {year}", f"PB  - {PUBLISHER}"]
    ris += [f"AU  - {a.strip()}" for a in authors.split(",") if a.strip()]
    if doi:
        ris += [f"DO  - {doi}", f"UR  - {url}"]
    ris.append("ER  - ")
    return {"apa": apa, "bibtex": bibtex, "ris": "\n".join(ris), "source": "experiment fields"}


def fair_scores(res: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """F, A, I, R and FAIR percentages (and the assessment date) from an F-UJI record."""
    if not isinstance(res, dict):
        return None
    pct = res.get("score_percent") or (res.get("summary") or {}).get("score_percent") or res
    if not isinstance(pct, dict):
        return None
    out: Dict[str, Any] = {k: float(pct[k]) for k in ("F", "A", "I", "R", "FAIR") if pct.get(k) is not None}
    if out and res.get("assessed"):
        out["assessed"] = res["assessed"]
    return out or None
