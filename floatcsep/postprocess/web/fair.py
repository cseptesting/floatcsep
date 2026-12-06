"""
FAIR assessment of an experiment's DOI with F-UJI (https://github.com/pangaea-data-publisher/fuji).

The assessment is slow (it crawls the DOI's metadata) and needs an F-UJI server, so it runs
once, when an experiment is published, and its scores are stored in a small JSON file that
the dashboard reads. The server, user and password are taken from the ``FUJI_URL``,
``FUJI_USER`` and ``FUJI_PASSWORD`` environment variables, and default to a local F-UJI
started with ``docker run -p 1071:1071 ghcr.io/pangaea-data-publisher/fuji``.
"""

import base64
import datetime
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional
from urllib import request

FUJI_URL = "http://localhost:1071/fuji/api/v1/evaluate"
METRIC_VERSION = "metrics_v0.5"


def assess(doi: str, url: Optional[str] = None, user: Optional[str] = None,
           password: Optional[str] = None, timeout: int = 600) -> Dict[str, Any]:
    """
    Assesses a DOI with F-UJI.

    Parameters
    ----------
    doi : str
        The DOI, with or without ``https://doi.org/``.
    url, user, password : str, optional
        F-UJI endpoint and credentials. Default to the environment variables or a local server.
    timeout : int
        Seconds to wait for the assessment.

    Returns
    -------
    dict
        ``doi``, ``assessed`` (date), ``metric_version``, ``fuji_version``, ``score_percent``
        (F, A, I, R, FAIR and the sub-metrics) and ``score_earned`` / ``score_total``.
    """
    pid = doi if doi.startswith("http") else f"https://doi.org/{doi.strip()}"
    url = url or os.environ.get("FUJI_URL", FUJI_URL)
    user = user or os.environ.get("FUJI_USER", "marvel")
    password = password or os.environ.get("FUJI_PASSWORD", "wonderwoman")
    body = {"object_identifier": pid, "use_datacite": True, "metric_version": METRIC_VERSION}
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
        "metric_version": res.get("metric_version", METRIC_VERSION),
        "fuji_version": res.get("software_version"),
        "score_percent": summary.get("score_percent"),
        "score_earned": summary.get("score_earned"),
        "score_total": summary.get("score_total"),
    }


def patch_dashboard(folder: Path, record: Dict[str, Any]) -> bool:
    """Writes the FAIR scores into an exported dashboard's manifest, without exporting it again."""
    from .meta import fair_scores

    path = Path(folder) / "manifest.json"
    if not path.exists():
        return False
    manifest = json.loads(path.read_text())
    manifest["experiment"]["fair"] = fair_scores(record)
    path.write_text(json.dumps(manifest, separators=(",", ":"), allow_nan=False))
    return True
