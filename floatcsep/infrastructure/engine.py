import os
import threading
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable, Iterable, Optional
from concurrent.futures import Executor, ThreadPoolExecutor, as_completed
from floatcsep.infrastructure.environments import DockerManager
from floatcsep.infrastructure.ledger import now
import logging

try:
    import psutil
except ImportError:
    psutil = None

log = logging.getLogger("floatLogger")


@dataclass(eq=False)
class Task:
    """
    A unit of work of an experiment, held as plain data so it can be sent to another process
    or host. It is identified by its key ``(kind, model, window, test)`` and run by an
    ``execute(task)`` callable that resolves the key against the experiment (see
    :func:`floatcsep.experiment.execute`).

    Args:
        kind (str): ``test_catalog``, ``input_catalog``, ``forecast`` or ``evaluation``.
        model (str): Name of the model the task belongs to, if any.
        window (str): Time window string of the task, if any.
        test (str): Name of the evaluation, if any.
        kwargs (dict): Plain options of the run (e.g. ``force``, ``seed``).
        spec (dict): Configuration of the task, hashed by the run ledger as its inputs.
        outputs (list): Files the task writes.
        always (bool): Run the task even if the ledger has it as done (e.g. cheap catalog
            filters, or forecasts given as files).
        adopt (bool): Record existing outputs as done if the ledger has no row of the task.
        cpus (float): CPUs the task uses, for the parallel dispatch budget.
        memory (int): Memory the task uses, in bytes, for the parallel dispatch budget.
    """

    kind: str
    model: Optional[str] = None
    window: Optional[str] = None
    test: Optional[str] = None
    kwargs: dict = field(default_factory=dict)
    spec: Any = None
    outputs: list = field(default_factory=list)
    always: bool = False
    adopt: bool = False
    cpus: float = 1.0
    memory: int = 0

    @property
    def key(self) -> tuple:
        return self.kind, self.model, self.window, self.test

    def __str__(self) -> str:
        return " ".join(str(i) for i in self.key if i is not None)


def timed(execute: Callable, task: Task) -> tuple:
    """Runs ``execute(task)`` and returns ``(output, started, seconds, error)``."""
    started, t0 = now(), perf_counter()
    try:
        return execute(task), started, perf_counter() - t0, None
    except Exception as e:
        return None, started, perf_counter() - t0, e


def host_memory() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0


class TaskGraph:
    """
    Graph of the experiment tasks, keyed by :attr:`Task.key`. A task can only depend on tasks
    already in the graph, so the insertion order is a valid sequential order. With a
    :class:`~floatcsep.infrastructure.ledger.Ledger`, tasks that are done and unchanged are
    skipped and every task run is recorded. The ledger is only used from the calling process.

    Args:
        ledger: Run ledger, optional.
    """

    def __init__(self, ledger=None) -> None:
        self.ledger = ledger
        self.tasks = OrderedDict()
        self.deps = {}
        self.failed = OrderedDict()
        self.pending = []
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

    def _check(self, task: Task) -> tuple:
        if self.ledger is None:
            return True, None
        run, inputs = self.ledger.check(task, self.deps[task.key])
        if not run:
            log.debug(f"[Engine] Up to date {task}")
        return run, inputs

    def _done(self, task: Task, inputs, result: tuple) -> None:
        out, started, dt, error = result
        self.profiler.record(task, dt * 1000.0)
        if self.ledger is not None:
            self.ledger.record(task, inputs, started, dt, error, out)
        if error is not None:
            self.failed[task.key] = error
            log.error(f"[Engine] Fail {task}: {error}")
        else:
            log.debug(f"[Engine] Done {task}")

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

    def run(self, execute: Callable) -> None:
        """
        Runs the tasks sequentially, in insertion order. A failed task is recorded in
        :attr:`failed` and its dependents are skipped.

        Args:
            execute: Callable that runs one task.
        """
        log.info(f"[Engine] Running {self.ntasks} tasks.")
        self.profiler.begin(mode="sequential", ntasks=self.ntasks)
        try:
            for key, task in self.tasks.items():
                if self._skip(key):
                    continue
                run, inputs = self._check(task)
                if run:
                    log.debug(f"[Engine] Running {task}")
                    result = timed(execute, task)
                    if result[3] is not None and out_of_memory(result[3]):
                        log.warning(f"[Engine] {task} ran out of memory, retrying it once")
                        result = timed(execute, task)
                    self._done(task, inputs, result)
        except KeyboardInterrupt:
            self._interrupt()
        finally:
            self.profiler.end()

    def run_parallel(
        self,
        execute: Callable,
        max_workers: int,
        pool: Executor = None,
        cpus: float = None,
        memory: int = None,
        estimate: Callable = None,
    ) -> None:
        """
        Runs the tasks in a pool, each as soon as its dependencies are done and the machine
        has room for it:

        * CPUs: the CPUs of the running tasks plus its own fit in ``cpus``.
        * Memory: the memory of the running tasks plus its own fits in 90% of ``memory``, and
          the memory the machine has free right now (live) still holds it.

        A task's needs are :attr:`Task.cpus` and :attr:`Task.memory`, or what ``estimate``
        returns once its dependencies are done (e.g. from earlier runs of the same model). A
        task that needs more than the whole machine runs alone. A task killed for lack of
        memory is retried once, alone. A failed task is recorded in :attr:`failed` and its
        dependents are skipped. The ledger is checked and written here, in the calling
        process.

        Args:
            execute: Callable that runs one task. For a process pool it must be picklable (a
                module-level function).
            max_workers (int): Maximum number of concurrent tasks.
            pool: A :class:`concurrent.futures.Executor`. Defaults to a thread pool.
            cpus: CPU budget. Defaults to the host CPU count.
            memory: Memory budget in bytes. Defaults to the host memory (0 = unlimited).
            estimate: ``estimate(task) -> (cpus, memory)``, called when the task is ready. It
                returns None when it cannot tell yet (e.g. a model's first run): the task then
                runs with its own :attr:`Task.cpus` and :attr:`Task.memory`, alongside other
                tasks, but only one such task per model at a time, so that its next tasks are
                estimated from it.
        """
        cpus = cpus or os.cpu_count() or 1
        memory = host_memory() if memory is None else memory
        indegree = {k: len(d) for k, d in self.deps.items()}
        dependents = defaultdict(list)
        for k, deps in self.deps.items():
            for d in deps:
                dependents[d].append(k)
        ready = deque(k for k, n in indegree.items() if n == 0)
        running, checked, needs, retried, probing = {}, {}, {}, set(), set()
        used = [0.0, 0]

        log.info(f"[Engine] Running {self.ntasks} tasks in parallel (max_workers={max_workers})")

        def release(key):
            for k in dependents[key]:
                indegree[k] -= 1
                if indegree[k] == 0:
                    ready.append(k)

        def fits(c, mem):
            if not running:
                return True
            if used[0] + c > cpus:
                return False
            if not memory or not mem:
                return True
            return used[1] + mem <= 0.9 * memory and free_memory() - mem >= 0.05 * memory

        def submit(ex):
            progress = True
            while progress and ready and len(running) < max_workers:
                progress = False
                for _ in range(len(ready)):
                    if len(running) >= max_workers or used[0] >= cpus:
                        break
                    key = ready.popleft()
                    task = self.tasks[key]
                    if self._skip(key):
                        release(key)
                        progress = True
                        continue
                    if key not in checked:
                        checked[key] = self._check(task)
                    run, inputs = checked[key]
                    if not run:
                        release(key)
                        progress = True
                        continue
                    probe = None
                    if key not in needs and task.model in probing:
                        ready.append(key)
                        continue
                    if key in needs:
                        c, mem = needs[key]
                    else:
                        est = estimate(task) if estimate else (task.cpus, task.memory)
                        if est is None:
                            probe, (c, mem) = task.model, (task.cpus, task.memory)
                        else:
                            c, mem = needs[key] = est
                    if not fits(c, mem):
                        ready.append(key)
                        continue
                    if probe is not None:
                        probing.add(probe)
                    used[0] += c
                    used[1] += mem
                    log.debug(f"[Engine] Submit {task} ({c:g} cpus, {mem / 2**20:.0f} MB)")
                    running[ex.submit(timed, execute, task)] = (key, inputs, c, mem, probe)
                    progress = True

        own = pool is None
        pool = pool or ThreadPoolExecutor(max_workers=max_workers)
        self.profiler.begin(mode=f"parallel (max_workers={max_workers})", ntasks=self.ntasks)
        try:
            submit(pool)
            while running:
                fut = next(as_completed(list(running)))
                key, inputs, c, mem, probe = running.pop(fut)
                task = self.tasks[key]
                used[0] -= c
                used[1] -= mem
                probing.discard(probe)
                try:
                    result = fut.result()
                except Exception as e:
                    result = (None, now(), 0.0, e)
                if result[3] is not None and out_of_memory(result[3]) and key not in retried:
                    log.warning(f"[Engine] {task} ran out of memory, retrying it alone")
                    retried.add(key)
                    needs[key] = (cpus, max(mem * 2, int(0.5 * memory)))
                    ready.appendleft(key)
                else:
                    self._done(task, inputs, result)
                    release(key)
                submit(pool)
        except KeyboardInterrupt:
            self._interrupt()
        finally:
            self.profiler.end()
            if own:
                pool.shutdown()


def free_memory() -> int:
    """Memory the machine has available right now, in bytes (a large number if unknown)."""
    if psutil is None:
        return 1 << 62
    return psutil.virtual_memory().available


def out_of_memory(error: Exception) -> bool:
    """Whether a task failed because it ran out of memory (killed with code 137 or -9)."""
    text = f"{type(error).__name__} {error}"
    return isinstance(error, MemoryError) or any(
        s in text for s in ("exit code 137", "exit code -9", "code 137:", "OOMKilled")
    )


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
