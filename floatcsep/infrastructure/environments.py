import configparser
import hashlib
import json
import logging
import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import venv
from collections import deque
from functools import cached_property
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, List, Union
import re
import docker
import pandas
import requests
import yaml
from docker.errors import ImageNotFound, APIError

try:
    import psutil
except ImportError:
    psutil = None

from floatcsep.utils.helpers import dir_hash


log = logging.getLogger("floatLogger")


class Sampler(threading.Thread):
    """
    Samples the memory and CPU time of a running model every ``every`` seconds, for the run
    record. ``read`` returns ``(memory_bytes, cpu_seconds)`` or None once the model is gone.
    """

    def __init__(self, read: Callable, every: float = 1.0):
        super().__init__(daemon=True)
        self.read, self.every = read, every
        self.peak, self.cpu = 0, 0.0
        self.done = threading.Event()

    def run(self):
        while not self.done.wait(self.every):
            try:
                val = self.read()
            except Exception:
                val = None
            if val:
                self.peak = max(self.peak, int(val[0]))
                self.cpu = max(self.cpu, float(val[1]))

    def stop(self, seconds: float) -> dict:
        self.done.set()
        return {"peak_memory": self.peak, "cpu": self.cpu / seconds if seconds > 0 else 0.0}


def tree_usage(pid: int):
    """Memory (RSS) and CPU seconds of a process and all its children."""
    if psutil is None:
        return None
    try:
        root = psutil.Process(pid)
        procs = [root] + root.children(recursive=True)
    except psutil.Error:
        return None
    mem = cpu = 0.0
    for p in procs:
        try:
            mem += p.memory_info().rss
            t = p.cpu_times()
            cpu += t.user + t.system
        except psutil.Error:
            pass
    return mem, cpu


def parse_timeout(timeout) -> Union[float, None]:
    """Seconds of a timeout, given as seconds or as a string (e.g. ``2h``, ``30min``)."""
    if timeout is None:
        return None
    if isinstance(timeout, str):
        return pandas.Timedelta(timeout).total_seconds()
    return float(timeout)


def kill_tree(pid: int) -> None:
    """Kills a process and all its children."""
    if psutil is None:
        os.kill(pid, signal.SIGKILL)
        return
    try:
        root = psutil.Process(pid)
        procs = root.children(recursive=True) + [root]
    except psutil.Error:
        return
    for p in procs:
        try:
            p.kill()
        except psutil.Error:
            pass


def stream(
    process, name: str, command: str, log_file=None, env: str = None, timeout=None
) -> dict:
    """
    Streams the output of a model process to the debug log and to ``log_file``, and raises
    with the last lines of output if it fails, or if it runs longer than ``timeout``.

    Returns:
        The run record: environment, exit code, duration and log file.
    """
    t0 = time.perf_counter()
    tail = deque(maxlen=20)
    sampler = Sampler(lambda: tree_usage(process.pid))
    sampler.start()
    timeout = parse_timeout(timeout)
    timer = threading.Timer(timeout, kill_tree, (process.pid,)) if timeout else None
    if timer:
        timer.daemon = True
        timer.start()
    out = open(log_file, "w") if log_file else None
    try:
        for line in process.stdout:
            log.debug(f"[{name}] {line.rstrip()}")
            tail.append(line.rstrip())
            if out:
                out.write(line)
    finally:
        if out:
            out.close()
    rc = process.wait()
    dt = time.perf_counter() - t0
    usage = sampler.stop(dt)
    if timer:
        timer.cancel()
        if timer.finished.is_set() and dt >= timeout:
            raise TimeoutError(
                f"[{name}] Command killed after the {timeout:g} s timeout: {command}\n"
                + "\n".join(tail)
            )
    if rc != 0:
        raise RuntimeError(
            f"[{name}] Command failed with exit code {rc}: {command}\n" + "\n".join(tail)
        )
    return {
        "env": env,
        "exit_code": rc,
        "duration": dt,
        "log": str(log_file) if log_file else None,
        **usage,
    }


class EnvironmentManager(ABC):
    """
    Abstract base class for managing different types of environments. This class defines the
    interface for creating, checking existence, running commands, and installing dependencies in
    various environment types.
    """

    @abstractmethod
    def __init__(self, base_name: str, model_directory: str):
        """
        Initializes the environment manager with a base name and model directory.

        Args:
            base_name (str): The base name for the environment.
            model_directory (str): The directory containing the model files.
        """
        self.base_name = base_name
        self.model_directory = model_directory

    @abstractmethod
    def create_environment(self, force=False):
        """
        Creates the environment. If 'force' is True, it will remove any existing environment
        with the same name before creating a new one.

        Args:
            force (bool): Whether to forcefully remove an existing environment and create it
             again
        """
        pass

    @abstractmethod

    def env_exists(self):
        """
        Checks if the environment already exists.

        Returns:
            bool: True if the environment exists, False otherwise.
        """
        pass

    @abstractmethod
    def run_command(self, command, **kwargs):
        """
        Executes a command within the context of the environment.

        Args:
            command (str): The command to be executed.
        """
        pass

    @abstractmethod
    def install_dependencies(self):
        """
        Installs the necessary dependencies for the environment based on the specified
        configuration or requirements.
        """
        pass

    SKIP_DIRS = {"input", "forecasts"}
    BUILD_FILES = (
        "environment.yml",
        "environment.yaml",
        "requirements*.txt",
        "setup.py",
        "setup.cfg",
        "pyproject.toml",
    )

    @property
    def env_prefix(self) -> str:
        """Base name and model directory hash, shared by every env built for this model."""
        path_hash = hashlib.md5(self.model_directory.encode()).hexdigest()[:8]
        return f"{self.base_name}_{path_hash}"

    def generate_env_name(self) -> str:
        """
        Environment name ``{base_name}_{dir_hash}_{source_hash}``, so changed dependency
        specs get a new environment.

        Returns:
            str: A unique name for the environment.
        """
        return f"{self.env_prefix}_{self.build_hash[:12]}"

    @cached_property
    def env_name(self) -> str:
        return self.generate_env_name()

    @cached_property
    def build_hash(self) -> str:
        """Source hash computed once, so files written by a run do not change it."""
        return self.source_hash()

    def source_hash(self) -> str:
        """
        Hash of the files (paths and contents) the environment is built from. If
        ``BUILD_FILES`` is set, only those top-level files: conda and venv install the model in
        editable mode, so only its dependency specs need a new env. Otherwise the whole model
        folder, skipping the top-level ``input`` and ``forecasts`` folders, which floatCSEP
        writes at run time, and at any level hidden folders, ``__pycache__``, ``*.egg-info``
        and virtual environments, which are written by git, python or pip.
        """
        root = Path(self.model_directory)
        md5 = hashlib.md5()
        if self.BUILD_FILES:
            paths = sorted({p for g in self.BUILD_FILES for p in root.glob(g) if p.is_file()})
            for path in paths:
                md5.update(path.name.encode())
                md5.update(path.read_bytes())
            return md5.hexdigest()
        return dir_hash(root, self.SKIP_DIRS)

    def is_stale(self, name: str) -> bool:
        """True for envs of this model built from other specs, or named before hashing."""
        pattern = rf"{re.escape(self.env_prefix)}(_[0-9a-f]{{12}})?"
        return name != self.env_name and re.fullmatch(pattern, name) is not None


class CondaManager(EnvironmentManager):
    """
    Manages a conda (or mamba) environment, providing methods to create, check and manipulate
    conda environments specifically.
    """

    def __init__(self, base_name: str, model_directory: str):
        """
        Initializes the Conda environment manager with the specified base name and model
        directory. It also generates the environment name and detects the package manager (conda
        or mamba) to install dependencies.

        Args:
            base_name (str): The base name, i.e., model name, for the conda environment.
            model_directory (str): The directory containing the model files.
        """
        self.base_name = base_name.replace(" ", "_")
        self.model_directory = model_directory
        self.package_manager = self.detect_package_manager()

    @staticmethod
    def detect_package_manager():
        """
        Detects whether 'mamba' or 'conda' is available as the package manager.

        Returns:
            str: The name of the detected package manager ('mamba' or 'conda').
        """
        if shutil.which("mamba"):
            log.info("Mamba detected, using mamba as package manager.")
            return "mamba"
        log.info("Mamba not detected, using conda as package manager.")
        return "conda"

    @staticmethod
    def _conda_exe() -> str:
        exe = shutil.which("conda")
        if not exe:
            raise RuntimeError("conda not found on PATH")
        return exe

    def _build_exe(self) -> str:
        # Use mamba if available, otherwise conda
        return shutil.which("mamba") or self._conda_exe()

    def detect_python_version(self) -> str:
        """
        Determines the required Python version from setup files in the model directory. It
        checks 'setup.py', 'pyproject.toml', and 'setup.cfg' (in that order), for version
        specifications.

        Returns:
            version (str): The build python version.
        """

        def read_python_requires() -> Union[str, None]:
            # setup.cfg
            cfg = os.path.join(self.model_directory, "setup.cfg")
            if os.path.exists(cfg):
                cp = configparser.ConfigParser()
                cp.read(cfg)
                req = cp.get("options", "python_requires", fallback="").strip()
                if req:
                    return req

            # pyproject.toml
            ppt = os.path.join(self.model_directory, "pyproject.toml")
            if os.path.exists(ppt):
                try:
                    import tomllib  # py3.11+

                    with open(ppt, "rb") as f:
                        data = tomllib.load(f)
                    req = (data.get("project", {}) or {}).get("requires-python")
                    if req:
                        return str(req).strip()
                except Exception:
                    pass

            # setup.py
            spy = os.path.join(self.model_directory, "setup.py")
            if os.path.exists(spy):
                with open(spy, "r", encoding="utf-8") as f:
                    txt = f.read()
                m = re.search(r"python_requires\s*=\s*['\"]([^'\"]+)['\"]", txt)
                if m:
                    return m.group(1).strip()
            return None

        def mm_from_str(v: str) -> Union[tuple[int, int], None]:
            m = re.search(r"(\d+)\.(\d+)", v)
            return (int(m.group(1)), int(m.group(2))) if m else None

        req = read_python_requires()
        if not req:
            return f"{sys.version_info.major}.{sys.version_info.minor}"

        spec = req.replace(" ", "").replace("==", "=")
        parts = spec.split(",")

        upper_ver, upper_inclusive = None, False
        for p in parts:
            if p.startswith("<=") or p.startswith("<"):
                v = mm_from_str(p)
                if v:
                    if (upper_ver is None) or (v < upper_ver):
                        upper_ver = v
                        upper_inclusive = p.startswith("<=")
        if upper_ver:
            maj, minor = upper_ver
            if not upper_inclusive:
                minor = max(0, minor - 1)
            return f"{maj}.{minor}"

        for p in parts:
            if p.startswith("="):
                v = mm_from_str(p)
                if v:
                    maj, minor = v
                    return f"{maj}.{minor}"

        for p in parts:
            if p.startswith(">=") or p.startswith(">"):
                v = mm_from_str(p)
                if v:
                    maj, minor = v
                    return f"{maj}.{minor}"

        v = mm_from_str(spec)
        if v:
            maj, minor = v
            return f"{maj}.{minor}"

        return f"{sys.version_info.major}.{sys.version_info.minor}"

    def create_environment(self, force=False):
        """
        Creates a conda environment using either an environment.yml file or the specified
        Python version in setup.py/setup.cfg or project/toml. If 'force' is True, any existing
        environment with the same name will be removed first.

        Args:
            force (bool): Whether to forcefully remove an existing environment.
        """
        build = self._build_exe()

        if force and self.env_exists():
            log.info(f"Removing existing env: {self.env_name}")
            subprocess.run([build, "env", "remove", "-n", self.env_name, "-y", "-q"])

        if self.env_exists():
            return

        env_file = os.path.join(self.model_directory, "environment.yml")
        py_spec = self.detect_python_version()
        if os.path.exists(env_file):
            with open(env_file, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            deps = data.get("dependencies") or []

            has_python_key = any(
                isinstance(d, str) and d.strip().startswith("python") for d in deps
            )

            if has_python_key:
                log.info(f"Creating env {self.env_name} from environment.yml")
                p = subprocess.Popen(
                    [build, "env", "create", "-n", self.env_name, "-f", env_file, "-y"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    universal_newlines=True,
                )
            else:
                log.info(f"Creating env {self.env_name} with python={py_spec}")
                subprocess.run(
                    [build, "create", "-n", self.env_name, "-y", "-q", f"python={py_spec}"],
                )

                log.info(f"Updating env {self.env_name} from environment.yml")
                p = subprocess.Popen(
                    [build, "env", "update", "-n", self.env_name, "-f", env_file, "-y"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    universal_newlines=True,
                )
        else:
            log.info(f"Creating env {self.env_name} with python={py_spec}")
            p = subprocess.Popen(
                [build, "create", "-n", self.env_name, "-y", f"python={py_spec}"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
            )
        assert p.stdout is not None
        for line in p.stdout:
            log.debug(f"[{build.split('/')[-1]}] {line.rstrip()}")
        p.wait()

        if not self.env_exists():
            raise RuntimeError(f"Env {self.env_name} was not created successfully")

        self.install_dependencies()
        self.remove_stale()

    def remove_stale(self) -> None:
        """Removes the envs of this model built from previous specs."""
        res = subprocess.run(
            [self._conda_exe(), "env", "list", "--json"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if res.returncode != 0:
            return
        for path in json.loads(res.stdout).get("envs", []):
            name = os.path.basename(path)
            if self.is_stale(name):
                log.info(f"Removing superseded env: {name}")
                subprocess.run(
                    [self._build_exe(), "env", "remove", "-n", name, "-y", "-q"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )


    def env_exists(self) -> bool:
        """
        Checks if the conda environment exists by querying the list of existing conda
        environments.

        Returns:
            bool: True if the conda environment exists, False otherwise.
        """
        conda = self._conda_exe()
        res = subprocess.run(
            [conda, "env", "list", "--json"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            text=True,
        )
        envs = json.loads(res.stdout).get("envs", [])
        return any(p.endswith(os.path.sep + self.env_name) for p in envs)

    def install_dependencies(self) -> None:

        conda = self._conda_exe()
        conda_base = [conda, "run", "--live-stream", "-n", self.env_name]
        abs_model = os.path.abspath(self.model_directory)
        log.info(f"Installing pip dependencies in env: {self.env_name}")

        cmd = conda_base + ["python", "-m", "pip", "install", "-e", abs_model]

        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1, text=True
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.debug(f"[pip] {line.rstrip()}")
        rc = process.wait()
        if rc != 0:
            raise RuntimeError(
                f"[{self.base_name}] pip install failed with exit code {rc}: {cmd}"
            )

    def run_command(self, command, log_file=None, timeout=None, **kwargs) -> dict:
        """
        Runs a specified command within the conda environment.

        Args:
            command (str): The command to be executed in the conda environment.
            log_file (str): File where the command output is written.
            timeout (float, str): Seconds (or e.g. ``2h``) after which the run is killed.

        Returns:
            The run record (see :func:`stream`).
        """
        conda = self._conda_exe()
        cmd = [conda, "run", "--live-stream", "-n", self.env_name, *shlex.split(command)]

        process = subprocess.Popen(
            cmd,
            cwd=self.model_directory,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
        )
        return stream(
            process, self.base_name, command, log_file, env=self.env_name, timeout=timeout
        )


class VenvManager(EnvironmentManager):
    """
    Manages a virtual environment created using Python's venv module. Provides methods to
    create, check, and manipulate virtual environments.
    """

    def __init__(self, base_name: str, model_directory: str) -> None:
        """
        Initializes the virtual environment manager with the specified base name and model
        directory.

        Args:
            base_name (str): The base name (i.e., model name) for the virtual environment.
            model_directory (str): The directory containing the model files.
        """

        self.base_name = base_name.replace(" ", "_")
        self.model_directory = model_directory

    @property
    def env_path(self) -> str:
        return os.path.join(self.model_directory, self.env_name)

    def create_environment(self, force=False):
        """
        Creates a virtual environment in the specified model directory. If 'force' is True,
        any existing virtual environment will be removed before creation.

        Args:
            force (bool): Whether to forcefully remove an existing virtual environment.
        """
        if force and self.env_exists():
            log.info(f"Removing existing virtual environment: {self.env_name}")
            shutil.rmtree(self.env_path)

        if not self.env_exists():
            log.info(f"Creating virtual environment: {self.env_name}")
            venv.EnvBuilder(with_pip=True, clear=True, symlinks=True).create(self.env_path)
            log.info(f"\tVirtual environment created: {self.env_name}")
            self.install_dependencies()
            self.remove_stale()

    def remove_stale(self) -> None:
        """Removes the venvs of this model built from previous specs."""
        for d in Path(self.model_directory).iterdir():
            if self.is_stale(d.name) and (d / "pyvenv.cfg").exists():
                log.info(f"Removing superseded virtual environment: {d.name}")
                shutil.rmtree(d, ignore_errors=True)


    def env_exists(self) -> bool:
        """
        Checks if the virtual environment exists by verifying the presence of its directory.

        Returns:
            bool: True if the virtual environment exists, False otherwise.
        """
        return os.path.isdir(self.env_path)

    def install_dependencies(self) -> None:
        """
        Installs dependencies in the virtual environment using pip, based on the model
        directory's configuration.
        """
        log.info(f"Installing dependencies in virtual environment: {self.env_name}")
        pip_executable = os.path.join(self.env_path, "bin", "pip")
        cmd = f"{pip_executable} install -e {os.path.abspath(self.model_directory)}"
        self.run_command(cmd)

    def run_command(self, command, log_file=None, timeout=None, **kwargs) -> dict:
        """
        Executes a specified command in the virtual environment and logs the output.

        Args:
            command (str): The command to be executed in the virtual environment.
            log_file (str): File where the command output is written.
            timeout (float, str): Seconds (or e.g. ``2h``) after which the run is killed.

        Returns:
            The run record (see :func:`stream`).
        """

        activate_script = os.path.join(self.env_path, "bin", "activate")

        env = os.environ.copy()
        for var in (
            "PYTHONPATH",
            "PYTHONHOME",
            "CONDA_PREFIX",
            "CONDA_DEFAULT_ENV",
            "CONDA_SHLVL",
            "__PYVENV_LAUNCHER__",
        ):
            env.pop(var, None)
        env["VIRTUAL_ENV"] = self.env_path
        env["PATH"] = os.path.join(self.env_path, "bin") + os.pathsep + env.get("PATH", "")

        full_command = f"bash -lc 'source \"{activate_script}\"' && {command}"

        process = subprocess.Popen(
            full_command,
            shell=True,
            cwd=self.model_directory,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
        )
        return stream(
            process, self.base_name, command, log_file, env=self.env_name, timeout=timeout
        )


class DockerManager(EnvironmentManager):
    """
    Manages a Docker environment, providing methods to create, check and manipulate Docker
    containers for the environment.
    """

    HASH_LABEL = "floatcsep.source_hash"
    BUILD_FILES = None

    def __init__(self, base_name: str, model_directory: str) -> None:
        self.base_name = base_name.replace(" ", "_")
        self.model_directory = model_directory

        slug = re.sub(r"[^a-z0-9._-]", "_", self.base_name.lower()).strip("._-") or "model"
        self.slug = slug
        self.container_name = f"{slug}_container"

    @cached_property
    def client(self) -> docker.DockerClient:
        """Docker SDK client, connected on first use, so a model can be set up without a
        Docker daemon (e.g. to plot or export results)."""
        return docker.from_env()

    @property
    def image_tag(self) -> str:
        """
        Image reference ``{slug}:{hash}``, unique per model source. Models sharing a name but
        built from different sources get different images, and a changed source gets a new
        image.
        """
        return f"{self.slug}:{self.build_hash[:12]}"

    def create_environment(self, force: bool = False) -> None:
        """
        Build (or rebuild) the Docker image for this model.
        """

        # If forced, remove the existing image
        if force and self.env_exists():
            log.info(f"[{self.base_name}] Removing existing image '{self.image_tag}'")
            try:
                self.client.images.remove(self.image_tag, force=True)
            except APIError as e:
                log.warning(f"[{self.base_name}] Could not remove image: {e}")

        if force or not self.env_exists():
            build_path = os.path.abspath(self.model_directory)
            uid, gid = os.getuid(), os.getgid()
            build_args = {
                "USER_UID": str(uid),
                "USER_GID": str(gid),
            }
            log.info(f"[{self.base_name}] Building image '{self.image_tag}' from {build_path}")

            build_logs = self.client.api.build(
                path=build_path,
                tag=self.image_tag,
                rm=True,
                decode=True,
                buildargs=build_args,
                labels={self.HASH_LABEL: self.build_hash},
                nocache=False,  # todo: create model arg for --no-cache
            )

            # Stream each chunk
            for chunk in build_logs:
                if "stream" in chunk:
                    for line in chunk["stream"].splitlines():
                        log.debug(f"[{self.base_name}][build] {line}")
                elif "errorDetail" in chunk:
                    msg = chunk["errorDetail"].get("message", "").strip()
                    log.error(f"[{self.base_name}][build error] {msg}")
                    raise RuntimeError(f"Docker build error: {msg}")
            log.info(f"[{self.base_name}] Successfully built '{self.image_tag}'")


    def env_exists(self) -> bool:
        """
        Checks if the Docker image with the given tag already exists.

        Returns:
            bool: True if the Docker image exists, False otherwise.
        """
        """
        Returns True if an image with our tag already exists locally.
        """
        try:
            self.client.images.get(self.image_tag)
            return True
        except ImageNotFound:
            return False

    def run_command(
        self,
        command: str = None,
        run_label: str = None,
        input_volume: Union[Path, str] = None,
        forecast_volume: Union[Path, str] = None,
        mem_limit=None,
        cpus=None,
        log_file=None,
        timeout=None,
    ) -> dict:
        """
        Runs the model’s Docker container with input/ and forecasts/ mounted, executing
        ``command`` (``{func} {args_path}``) in place of the image entrypoint, if given.
        The container output is written to ``log_file`` and a non-zero exit code raises. A
        container running longer than ``timeout`` (seconds, or e.g. ``2h``) is killed.

        Returns:
            The run record: environment, image and digest, exit code, duration and log file.
        """
        model_root = Path(self.model_directory).resolve()
        host_volume_input = input_volume or model_root / "input"
        host_volume_forecasts = forecast_volume or model_root / "forecasts"
        mounts = {
            host_volume_input: {"bind": "/app/input", "mode": "rw"},
            host_volume_forecasts: {"bind": "/app/forecasts", "mode": "rw"},
        }

        uid, gid = os.getuid(), os.getgid()

        run_kwargs = {
            "image": self.image_tag,
            "remove": False,
            "volumes": mounts,
            "detach": True,
        }
        if platform.system() != "Windows":
            try:
                run_kwargs["user"] = f"{os.getuid()}:{os.getgid()}"
            except AttributeError:
                pass

        if command:
            run_kwargs["entrypoint"] = shlex.split(command)
        if run_label:
            run_kwargs["labels"] = {"model_timewindow": run_label}
        if mem_limit:
            run_kwargs["mem_limit"] = mem_limit
        if cpus:
            run_kwargs["nano_cpus"] = int(float(cpus) * 1e9)

        log.info(f"[{self.base_name}] Launching Docker container")

        try:
            container = self.client.containers.run(**run_kwargs)
        except docker.errors.APIError as e:
            log.error(f"[{self.base_name}] Failed to start container: {e}")
            raise RuntimeError(f"[{self.base_name}] Failed to start container: {e}")

        cid = container.id
        log.debug(f"[{self.base_name}] Using container {cid[:12]} for task {run_label}")
        t0 = time.perf_counter()

        def usage():
            st = container.stats(stream=False)
            mem = st.get("memory_stats", {}).get("usage", 0)
            cpu = st.get("cpu_stats", {}).get("cpu_usage", {}).get("total_usage", 0) / 1e9
            return mem, cpu

        sampler = Sampler(usage, every=2.0)
        sampler.start()
        timeout = parse_timeout(timeout)
        try:
            exit_code = container.wait(timeout=timeout).get("StatusCode", 1)
        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError):
            if timeout is None:
                raise
            container.kill()
            exit_code = None
        dt = time.perf_counter() - t0
        stats = sampler.stop(dt)
        logs = container.logs(stdout=True, stderr=True).decode(errors="ignore")
        container.remove(force=True)
        if log_file:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            Path(log_file).write_text(logs)
        tail = "\n".join(logs.splitlines()[-20:])
        if exit_code is None:
            raise TimeoutError(
                f"[{self.base_name}] Container {cid[:12]} for task {run_label} killed after the"
                f" {timeout:g} s timeout:\n{tail}"
            )
        if exit_code != 0:
            raise RuntimeError(
                f"[{self.base_name}] Container {cid[:12]} for task {run_label} exited with"
                f" code {exit_code}:\n{tail}"
            )
        log.info(f"[{self.base_name}] Finished successfully.")
        try:
            digest = self.client.images.get(self.image_tag).id
        except (ImageNotFound, APIError):
            digest = None
        return {
            "env": "docker",
            "image": self.image_tag,
            "digest": digest,
            "exit_code": exit_code,
            "duration": dt,
            "log": str(log_file) if log_file else None,
            **stats,
        }

    def install_dependencies(self) -> None:
        """
        Installs dependencies for Docker-based models. This is typically handled by the Dockerfile,
        so no additional action is needed here.
        """
        log.info("No additional dependency installation required for Docker environments.")

    @staticmethod
    def kill_containers(label_key: str, label_value_prefix: str = None):
        client = docker.from_env()
        filters = (
            {"label": label_key}
            if label_value_prefix is None
            else {"label": f"{label_key}={label_value_prefix}"}
        )

        containers = client.containers.list(all=True, filters=filters)
        for c in containers:
            labels = c.labels or {}
            if label_value_prefix and not (
                labels.get(label_key, "").startswith(label_value_prefix)
            ):
                continue
            try:
                c.kill()
            except Exception:
                pass
            try:
                c.remove(force=True)
            except Exception:
                pass
            log.warning(f"[Engine] killed {c.id[:12]} labels={labels}")


class EnvironmentFactory:
    """Factory class for creating instances of environment managers based on the specified
    type."""

    @staticmethod
    def get_env(
        build: str = None, model_name: str = "model", model_path: str = None
    ) -> EnvironmentManager:
        """
        Returns an instance of an environment manager based on the specified build type. It
        checks the current environment type and can return a conda, venv, or Docker environment
        manager.

        Args:
            build (str): The desired type of environment ('conda', 'venv', or 'docker').
            model_name (str): The name of the model for which the environment is being created.
            model_path (str): The path to the model directory.

        Returns:
            EnvironmentManager: An instance of the appropriate environment manager.

        Raises:
            Exception: If an invalid environment type is specified.
        """
        run_env = EnvironmentFactory.check_environment_type()
        if run_env != build and build and build != "docker":
            log.warning(
                f"Selected build environment ({build}) for this model is different than that of"
                f" the experiment run. Consider selecting the same environment."
            )
        if build in ["conda", "micromamba"] or (not build and run_env == "conda"):
            return CondaManager(
                base_name=f"{model_name}",
                model_directory=os.path.abspath(model_path),
            )
        elif build == "venv" or (not build and run_env == "venv"):
            return VenvManager(
                base_name=f"{model_name}",
                model_directory=os.path.abspath(model_path),
            )
        elif build == "docker":
            return DockerManager(
                base_name=f"{model_name}",
                model_directory=os.path.abspath(model_path),
            )
        else:
            raise Exception(
                "Wrong environment selection. Please choose between "
                '"conda", "venv" or "docker".'
            )

    @staticmethod
    def check_environment_type() -> Union[str, None]:
        """
        Detects the environment floatCSEP runs in from its interpreter, so it does not depend
        on an activated shell (e.g. cron or systemd runs).

        Returns:
            'conda' if the interpreter belongs to a conda/mamba environment, 'venv' if it
            belongs to a virtual environment, or None.
        """
        if os.path.isdir(os.path.join(sys.prefix, "conda-meta")):
            return "conda"
        if sys.prefix != sys.base_prefix or "VIRTUAL_ENV" in os.environ:
            return "venv"
        return None
