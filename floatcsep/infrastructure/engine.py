import os
import threading
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable, Iterable, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from floatcsep.infrastructure.environments import DockerManager
from floatcsep.infrastructure.ledger import now
import logging

log = logging.getLogger("floatLogger")


@dataclass(eq=False)
class Task:
    """
    A unit of work of an experiment, identified by its key ``(kind, model, window, test)``.

    Args:
        kind (str): Task kind, e.g. ``test_catalog``, ``input_catalog``, ``forecast`` or
            ``evaluation``.
        func (Callable): Callable that performs the task.
        model (str): Name of the model the task belongs to, if any.
        window (str): Time window string of the task, if any.
        test (str): Name of the evaluation, if any.
        kwargs (dict): Keyword arguments passed to ``func``.
        spec (dict): Configuration of the task, hashed by the run ledger as its inputs.
        outputs (list): Files the task writes.
        always (bool): Run the task even if the ledger has it as done (e.g. cheap catalog
            filters, or forecasts given as files).
        adopt (bool): Record existing outputs as done if the ledger has no row of the task.
    """

    kind: str
    func: Callable
    model: Optional[str] = None
    window: Optional[str] = None
    test: Optional[str] = None
    kwargs: dict = field(default_factory=dict)
    spec: Any = None
    outputs: list = field(default_factory=list)
    always: bool = False
    adopt: bool = False

    @property
    def key(self) -> tuple:
        return self.kind, self.model, self.window, self.test

    def __str__(self) -> str:
        return " ".join(str(i) for i in self.key if i is not None)

    def run(self) -> Any:
        return self.func(**self.kwargs)


class TaskGraph:
    """
    Graph of the experiment tasks, keyed by :attr:`Task.key`. A task can only depend on tasks
    already in the graph, so the insertion order is a valid sequential order. With a
    :class:`~floatcsep.infrastructure.ledger.Ledger`, tasks that are done and unchanged are
    skipped and every task run is recorded.

    Args:
        ledger: Run ledger, optional.
    """

    def __init__(self, ledger=None) -> None:
        self.ledger = ledger
        self.tasks = OrderedDict()
        self.deps = {}
        self.failed = OrderedDict()
        self.profiler = Profiler()

    @property
    def ntasks(self) -> int:
        return len(self.tasks)

    def add(self, task: Task, deps: Iterable[tuple] = ()) -> Task:
        """
        Adds a task to the graph.

        Args:
            task (Task): The task to add.
            deps: Keys of the tasks it depends on.

        Returns:
            The added task.
        """
        if task.key in self.tasks:
            raise KeyError(f"Task {task.key} is already in the graph")
        deps = list(dict.fromkeys(deps))
        missing = [d for d in deps if d not in self.tasks]
        if missing:
            raise KeyError(f"Task {task.key} depends on unknown tasks {missing}")
        self.tasks[task.key] = task
        self.deps[task.key] = deps
        return task

    def _run_task(self, task: Task) -> Any:
        if self.ledger is not None:
            run, inputs = self.ledger.check(task, self.deps[task.key])
            if not run:
                log.debug(f"[Engine] Up to date {task}")
                return None
        started, t0 = now(), perf_counter()
        error = out = None
        try:
            out = task.run()
            return out
        except BaseException as e:
            error = e
            raise
        finally:
            dt = perf_counter() - t0
            self.profiler.record(task, dt * 1000.0)
            if self.ledger is not None:
                self.ledger.record(task, inputs, started, dt, error, out)

    def _skip(self, key: tuple) -> bool:
        if any(d in self.failed for d in self.deps[key]):
            self.failed[key] = "skipped, a dependency failed"
            log.warning(f"[Engine] Skip {self.tasks[key]}")
            return True
        return False

    @staticmethod
    def _interrupt() -> None:
        log.warning("[Engine] Keyboard Interrupt")
        try:
            DockerManager.kill_containers(label_key="model_timewindow")
        except Exception as e:
            log.error(f"[Engine] Cleanup failed: {e}")
        finally:
            log.warning("[Engine] Exiting after cleanup.")
            os._exit(130)

    def run(self) -> None:
        """
        Runs the tasks sequentially, in insertion order. A failed task is recorded in
        :attr:`failed` and its dependents are skipped.
        """
        log.info(f"[Engine] Running {self.ntasks} tasks.")
        self.profiler.begin(mode="sequential", ntasks=self.ntasks)
        try:
            for key, task in self.tasks.items():
                if self._skip(key):
                    continue
                log.debug(f"[Engine] Running {task}")
                try:
                    self._run_task(task)
                except Exception as e:
                    self.failed[key] = e
                    log.error(f"[Engine] Fail {task}: {e}")
        except KeyboardInterrupt:
            self._interrupt()
        finally:
            self.profiler.end()

    def run_parallel(self, max_workers: int) -> None:
        """
        Runs the tasks in a thread pool, each as soon as its dependencies are done. A failed
        task is recorded in :attr:`failed` and its dependents are skipped.

        Args:
            max_workers (int): Number of concurrent tasks.
        """
        indegree = {k: len(d) for k, d in self.deps.items()}
        dependents = defaultdict(list)
        for k, deps in self.deps.items():
            for d in deps:
                dependents[d].append(k)
        ready = deque(k for k, n in indegree.items() if n == 0)
        running = {}

        log.info(f"[Engine] Running {self.ntasks} tasks in parallel (max_workers={max_workers})")

        def release(key):
            for k in dependents[key]:
                indegree[k] -= 1
                if indegree[k] == 0:
                    ready.append(k)

        def submit(executor):
            while ready and len(running) < max_workers:
                key = ready.popleft()
                if self._skip(key):
                    release(key)
                    continue
                log.debug(f"[Engine] Submit {self.tasks[key]}")
                running[executor.submit(self._run_task, self.tasks[key])] = key

        self.profiler.begin(mode=f"parallel (max_workers={max_workers})", ntasks=self.ntasks)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            try:
                submit(ex)
                while running:
                    fut = next(as_completed(list(running)))
                    key = running.pop(fut)
                    try:
                        fut.result()
                        log.debug(f"[Engine] Done {self.tasks[key]}")
                    except Exception as e:
                        self.failed[key] = e
                        log.error(f"[Engine] Fail {self.tasks[key]}: {e}")
                    release(key)
                    submit(ex)
            except KeyboardInterrupt:
                self._interrupt()
            finally:
                self.profiler.end()


class Profiler:
    """Collect per-task timings and emit one clean summary at session end."""

    def __init__(self):
        self._lock = threading.Lock()
        self._groups = {}
        self._t0 = 0.0
        self._mode = ""
        self._ntasks = 0

    def begin(self, mode: str, ntasks: int) -> None:
        self._mode = mode
        self._ntasks = ntasks
        self._groups.clear()
        self._t0 = perf_counter()

    def end(self) -> None:
        total_wall = perf_counter() - self._t0
        log.info(
            f"[Engine] Calculation in {self._mode} completed | Total time: {fmt_wall(total_wall)} | Tasks: {self._ntasks}"
        )

        if not self._groups or not log.isEnabledFor(logging.DEBUG):
            return

        items = sorted(self._groups.items(), key=lambda kv: kv[1]["ms"], reverse=True)
        total_ms = sum(v["ms"] for v in self._groups.values()) or 1.0

        def _fmt(ms: float) -> str:
            return f"{ms / 1000:.2f}s" if ms >= 1000 else f"{ms:.0f}ms"

        log.debug("[Engine] Breakdown by group:")
        log.debug("[Engine] Task: Share | N Tasks | Mean t | Max t | Total t")
        log.debug("[Engine] ------------------------------------------------")
        for name, stats in items:
            cnt = stats["count"]
            ms = stats["ms"]
            mx = stats.get("max_ms", 0.0)
            avg = (ms / cnt) if cnt else 0.0
            share = 100.0 * ms / total_ms
            log.debug(
                f"[Engine] {name}: {share:.0f}% | {cnt}x | {_fmt(avg)} | {_fmt(mx)} | {_fmt(ms)}"
            )

    def record(self, task, dt_ms: float) -> None:
        """Record a single task duration (in ms) under its group."""
        g = self.group_for(task)
        with self._lock:
            entry = self._groups.setdefault(g, {"count": 0, "ms": 0.0, "max_ms": 0.0})
            entry["count"] += 1
            entry["ms"] += dt_ms
            if dt_ms > entry["max_ms"]:
                entry["max_ms"] = dt_ms

    @staticmethod
    def group_for(task: Task) -> str:
        if task.kind == "forecast":
            return f"Forecasts / {task.model}"
        if task.kind == "evaluation":
            return "Evaluations"
        if task.kind.endswith("catalog"):
            return "Catalogs"
        return "Other"


def fmt_wall(s: float) -> str:
    mins, secs = divmod(s, 60)
    hrs, mins = divmod(int(mins), 60)
    if hrs:
        return f"{hrs}h {mins}m {secs:.2f}s"
    if mins:
        return f"{mins}m {secs:.2f}s"
    return f"{secs:.2f}s"
