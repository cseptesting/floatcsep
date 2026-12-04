import hashlib
import json
import logging
import os
import socket
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

try:
    import fcntl
except ImportError:
    fcntl = None

log = logging.getLogger("floatLogger")

FIELDS = (
    "kind",
    "model",
    "window",
    "test",
    "status",
    "inputs",
    "outputs",
    "started",
    "duration",
    "host",
    "versions",
    "error",
    "record",
)


def file_sha(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def versions() -> dict:
    from importlib.metadata import version, PackageNotFoundError

    out = {}
    for pkg in ("floatcsep", "pycsep"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


class Ledger:
    """
    Record of the tasks of a run, stored as a SQLite file in the run folder. Each task (keyed by
    ``(kind, model, window, test)``) has a row with its status, the hash of its inputs, the
    signature of its outputs (path, size, mtime and sha256), the host, versions, timings and
    error.

    The inputs hash of a task combines its ``spec`` (its own configuration) with the outputs
    of the tasks it uses, so a change propagates down the graph. Before a task runs,
    :meth:`check` decides whether it is run:

    * no row: run, unless ``adopt`` is set and all outputs exist (e.g. forecasts of a run made
      before the ledger existed), which are then recorded as done.
    * failed, or an output missing: run.
    * done with the same inputs: skip.
    * done with other inputs: stale. Run if ``rerun_stale``, otherwise keep the old outputs and
      list the task in :attr:`stale`.

    The floatCSEP and pyCSEP versions, the host and the run record of each task are stored
    but are not part of its inputs, so they never make results stale; rerun with
    ``force_rerun: true`` to recompute everything with a new version.

    Args:
        path (str): Path of the SQLite file.
        root (str): Folder to which the output paths are stored relative.
        rerun_stale (bool): Rerun tasks whose inputs changed since they were done.
        force (bool): Rerun every task.
    """

    def __init__(self, path, root, rerun_stale: bool = False, force: bool = False):
        self.path = Path(path)
        self.root = Path(root)
        self.rerun_stale = rerun_stale
        self.force = force
        self.stale = []
        self.host = socket.gethostname()
        self.versions = json.dumps(versions())
        self.lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS tasks (kind TEXT, model TEXT, window TEXT, test TEXT,"
            " status TEXT, inputs TEXT, outputs TEXT, started TEXT, duration REAL, host TEXT,"
            " versions TEXT, error TEXT, record TEXT, PRIMARY KEY (kind, model, window, test))"
        )
        cols = [r[1] for r in self.db.execute("PRAGMA table_info(tasks)")]
        if "record" not in cols:
            self.db.execute("ALTER TABLE tasks ADD COLUMN record TEXT")
        self.db.commit()

    @staticmethod
    def _key(key: Sequence) -> tuple:
        return tuple("" if k is None else str(k) for k in key)

    def get(self, key: Sequence) -> Optional[dict]:
        with self.lock:
            row = self.db.execute(
                "SELECT * FROM tasks WHERE kind=? AND model=? AND window=? AND test=?",
                self._key(key),
            ).fetchone()
        if row is None:
            return None
        row = dict(zip(FIELDS, row))
        row["outputs"] = json.loads(row["outputs"] or "[]")
        return row

    def rows(self) -> list:
        with self.lock:
            rows = self.db.execute("SELECT * FROM tasks ORDER BY rowid").fetchall()
        return [dict(zip(FIELDS, r)) for r in rows]

    def _put(self, key, **kw) -> None:
        if "outputs" in kw:
            kw["outputs"] = json.dumps(kw["outputs"])
        row = dict(zip(FIELDS[:4], self._key(key)), **kw)
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        update = ", ".join(f"{c}=excluded.{c}" for c in kw)
        with self.lock:
            self.db.execute(
                f"INSERT INTO tasks ({cols}) VALUES ({marks}) ON CONFLICT(kind, model, window, "
                f"test) DO UPDATE SET {update}",
                tuple(row.values()),
            )
            self.db.commit()

    def signature(self, paths: Sequence, old: Sequence = ()) -> Optional[list]:
        """
        Output signature ``[path, size, mtime_ns, sha256]`` of each file, or None if one is
        missing. The sha256 of an old signature is reused when size and mtime match.
        """
        known = {o[0]: o for o in old}
        sig = []
        for p in paths:
            p = Path(p)
            if not p.is_file():
                return None
            rel = Path(os.path.relpath(p.resolve(), self.root.resolve())).as_posix()
            st = p.stat()
            prev = known.get(rel)
            if prev and prev[1] == st.st_size and prev[2] == st.st_mtime_ns:
                sig.append(prev)
            else:
                sig.append([rel, st.st_size, st.st_mtime_ns, file_sha(p)])
        return sig

    def inputs(self, task, deps: Sequence) -> str:
        used = []
        for d in deps:
            row = self.get(d)
            used.append([list(d), [o[3] for o in row["outputs"]] if row else None])
        blob = json.dumps({"spec": task.spec, "uses": used}, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()

    def check(self, task, deps: Sequence) -> tuple:
        """
        Decides whether a task is run.

        Args:
            task: The task, with ``key``, ``spec``, ``outputs``, ``always`` and ``adopt``.
            deps: Keys of the tasks whose outputs it uses.

        Returns:
            A tuple ``(run, inputs)`` with a bool and the inputs hash.
        """
        inputs = self.inputs(task, deps)
        if self.force or task.always:
            return True, inputs
        row = self.get(task.key)
        if row is None:
            sig = self.signature(task.outputs) if task.adopt and task.outputs else None
            if sig is None:
                return True, inputs
            log.info(f"[Ledger] Recording existing output of {task}")
            self._put(task.key, status="done", inputs=inputs, outputs=sig, error=None)
            return False, inputs
        if row["status"] in ("failed", "pending"):
            return True, inputs
        sig = self.signature(task.outputs, row["outputs"])
        if sig is None:
            return True, inputs
        if [o[3] for o in sig] != [o[3] for o in row["outputs"]]:
            log.warning(f"[Ledger] Output of {task} changed on disk since it was recorded")
        if row["inputs"] == inputs:
            if sig != row["outputs"] or row["status"] != "done":
                self._put(task.key, status="done", outputs=sig)
            return False, inputs
        if self.rerun_stale:
            log.info(f"[Ledger] Rerunning stale {task}")
            return True, inputs
        self.stale.append(task.key)
        self._put(task.key, status="stale", outputs=sig)
        return False, inputs

    def record(
        self, task, inputs: str, started: datetime, duration: float, error=None, out=None
    ) -> None:
        """
        Stores the result of a task that was run. ``out`` is what the task returned, kept as
        its run record if it is a dict (e.g. environment, image digest and log of a model run).
        """
        sig = None if error else self.signature(task.outputs)
        row = dict(
            status="failed" if error else "done",
            inputs=inputs,
            outputs=sig or [],
            started=started.isoformat(),
            duration=duration,
            host=self.host,
            versions=self.versions,
            error=None if error is None else f"{error.__class__.__name__}: {error}",
            record=json.dumps(out, default=str) if isinstance(out, dict) else None,
        )
        self._put(task.key, **row)

    def history(self, model: str, limit: int = 50) -> list:
        """Run records of the latest forecasts of a model that were run and are done."""
        with self.lock:
            rows = self.db.execute(
                "SELECT record FROM tasks WHERE kind='forecast' AND model=? AND status='done'"
                " AND record IS NOT NULL ORDER BY started DESC LIMIT ?",
                (str(model), limit),
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def mark(self, key: Sequence, status: str) -> None:
        """Sets the status of a task that is not done (e.g. ``pending``)."""
        row = self.get(key)
        if row is None or row["status"] != "done":
            self._put(key, status=status)

    def close(self) -> None:
        with self.lock:
            self.db.close()


def now() -> datetime:
    return datetime.now(timezone.utc)


@contextmanager
def run_lock(run_dir):
    """
    Holds ``<run_dir>/.lock`` while a run writes its results, so that two runs of the same
    experiment (e.g. a scheduled run starting while the previous one is still going) never
    write the same folder at once. The second run stops with an error.
    """
    path = Path(run_dir, ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    if fcntl is None:
        yield
        return
    with open(path, "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another run is using {run_dir}; try again when it ends") from None
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
