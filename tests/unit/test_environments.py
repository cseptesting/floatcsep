import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import venv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock, call, mock_open

from floatcsep.infrastructure.environments import (
    CondaManager,
    EnvironmentFactory,
    VenvManager,
    DockerManager,
)

try:
    import docker
    from docker.errors import ImageNotFound, APIError

    DOCKER_SDK_AVAILABLE = True
except ImportError:
    DOCKER_SDK_AVAILABLE = False


def _proc_ok():
    p = SimpleNamespace()
    p.stdout = iter([])
    p.wait = lambda: 0
    return p


def _proc_fail():
    p = SimpleNamespace()
    p.stdout = iter([])
    p.wait = lambda: 1
    return p


@unittest.skipUnless(
    os.environ.get("CONDA_EXE") or shutil.which("conda"),
    "Conda not available on PATH (and CONDA_EXE unset).",
)
class TestCondaEnvironmentManager(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not (os.environ.get("CONDA_EXE") or shutil.which("conda")):
            raise unittest.SkipTest("Conda not available on PATH (and CONDA_EXE unset).")

    def setUp(self):
        self.manager = CondaManager(base_name="test_env", model_directory="/tmp/test_model")
        os.makedirs("/tmp/test_model", exist_ok=True)
        with open("/tmp/test_model/environment.yml", "w") as f:
            f.write("name: test_env\ndependencies:\n  - python=3.8\n  - numpy")
        with open("/tmp/test_model/setup.py", "w") as f:
            f.write("from setuptools import setup\nsetup(name='test_model', version='0.1')")

    def tearDown(self):
        if self.manager.env_exists():
            subprocess.run(
                ["conda", "env", "remove", "--name", self.manager.env_name, "--yes"],
                check=True,
            )
        if os.path.exists("/tmp/test_model"):
            shutil.rmtree("/tmp/test_model")

    @patch("subprocess.run")
    @patch("shutil.which", return_value="conda")
    def test_generate_env_name(self, mock_which, mock_run):
        manager = CondaManager("test_base", "/path/to/model")
        dir_hash = hashlib.md5("/path/to/model".encode()).hexdigest()[:8]
        expected_name = f"test_base_{dir_hash}_{manager.source_hash()[:12]}"
        self.assertEqual(manager.generate_env_name(), expected_name)

    #
    @patch("subprocess.run")
    def test_env_exists(self, mock_run):
        manager = CondaManager("test_base", "/path/to/model")
        env_path = os.path.join("/some/prefix/envs", manager.env_name)

        mock_run.return_value = SimpleNamespace(
            stdout=json.dumps({"envs": [env_path]}),
            stderr="",
            returncode=0,
        )
        manager = CondaManager("test_base", "/path/to/model")
        self.assertTrue(manager.env_exists())

    @patch.object(CondaManager, "_build_exe", return_value="conda")
    @patch.object(CondaManager, "_conda_exe", return_value="conda")
    @patch.object(CondaManager, "remove_stale", return_value=None)
    @patch.object(CondaManager, "install_dependencies", return_value=None)
    @patch("subprocess.Popen")
    @patch("subprocess.run")
    def test_create_env_already_exists(self, mock_run, mock_popen, *_):
        m = CondaManager("test_base", "/path/to/model")
        env_path = f"/x/envs/{m.env_name}"

        mock_run.return_value = SimpleNamespace(
            stdout=json.dumps({"envs": [env_path]}), stderr="", returncode=0, text=True
        )

        m.create_environment(force=False)

        self.assertEqual(mock_run.call_count, 1)
        mock_popen.assert_not_called()

    @patch.object(CondaManager, "_build_exe", return_value="conda")
    @patch.object(CondaManager, "_conda_exe", return_value="conda")
    @patch.object(CondaManager, "remove_stale", return_value=None)
    @patch.object(CondaManager, "install_dependencies", return_value=None)
    @patch("yaml.safe_load", return_value={"dependencies": ["python=3.12", "numpy"]})
    @patch("builtins.open", new_callable=mock_open)
    @patch("os.path.exists", side_effect=lambda p: p.endswith("environment.yml"))
    @patch("subprocess.Popen")
    @patch("subprocess.run")
    def test_from_yaml(self, mock_run, mock_popen, *_patches):
        m = CondaManager("test_base", "/path/to/model")
        env_path = f"/x/envs/{m.env_name}"

        mock_run.side_effect = [
            SimpleNamespace(
                stdout=json.dumps({"envs": []}), stderr="", returncode=0, text=True
            ),
            SimpleNamespace(
                stdout=json.dumps({"envs": [env_path]}), stderr="", returncode=0, text=True
            ),
        ]
        mock_popen.return_value = _proc_ok()

        m.create_environment(force=False)

        args0 = mock_popen.call_args_list[0][0][0]
        self.assertEqual(args0[:3], ["conda", "env", "create"])
        self.assertIn("-f", args0)
        self.assertIn("/path/to/model/environment.yml", args0)

    @patch.object(CondaManager, "_build_exe", return_value="conda")
    @patch.object(CondaManager, "_conda_exe", return_value="conda")
    @patch.object(CondaManager, "detect_python_version", return_value="3.11")
    @patch.object(CondaManager, "remove_stale", return_value=None)
    @patch.object(CondaManager, "install_dependencies", return_value=None)
    @patch("os.path.exists", return_value=False)
    @patch("subprocess.Popen")
    @patch("subprocess.run")
    def test_no_yaml_create_with_python(self, mock_run, mock_popen, *_):
        m = CondaManager("test_base", "/path/to/model")
        env_path = f"/x/envs/{m.env_name}"

        mock_run.side_effect = [
            SimpleNamespace(
                stdout=json.dumps({"envs": []}), stderr="", returncode=0, text=True
            ),
            SimpleNamespace(
                stdout=json.dumps({"envs": [env_path]}), stderr="", returncode=0, text=True
            ),
        ]

        proc = SimpleNamespace()
        proc.stdout = iter([])
        proc.wait = lambda: 0
        mock_popen.return_value = proc

        m.create_environment(force=False)
        self.assertEqual(mock_run.call_count, 2)

        self.assertEqual(mock_popen.call_count, 1)
        create_args = mock_popen.call_args_list[0][0][0]
        self.assertEqual(create_args[:2], ["conda", "create"])
        self.assertIn("-n", create_args)
        self.assertIn(m.env_name, create_args)
        self.assertIn(f"python=3.11", create_args)

    @patch.object(CondaManager, "_build_exe", return_value="conda")
    @patch.object(CondaManager, "_conda_exe", return_value="conda")
    @patch.object(CondaManager, "detect_python_version", return_value="3.12")
    @patch.object(CondaManager, "remove_stale", return_value=None)
    @patch.object(CondaManager, "install_dependencies", return_value=None)
    @patch("yaml.safe_load", return_value={"dependencies": ["numpy"]})
    @patch("builtins.open", new_callable=mock_open)
    @patch("os.path.exists", side_effect=lambda p: p.endswith("environment.yml"))
    @patch("subprocess.Popen")
    @patch("subprocess.run")
    def test_from_yaml_no_python(self, mock_run, mock_popen, *_patches):
        m = CondaManager("test_base", "/path/to/model")
        env_path = f"/x/envs/{m.env_name}"

        mock_run.side_effect = [
            SimpleNamespace(
                stdout=json.dumps({"envs": []}), stderr="", returncode=0, text=True
            ),
            SimpleNamespace(stdout="", stderr="", returncode=0, text=True),
            SimpleNamespace(
                stdout=json.dumps({"envs": [env_path]}), stderr="", returncode=0, text=True
            ),
        ]
        mock_popen.return_value = _proc_ok()

        m.create_environment(force=False)

        create_call = mock_run.call_args_list[1][0][0]
        self.assertEqual(create_call[:2], ["conda", "create"])
        self.assertIn(f"python=3.12", create_call)

        args0 = mock_popen.call_args_list[0][0][0]
        self.assertEqual(args0[:3], ["conda", "env", "update"])
        self.assertIn("-f", args0)

    @patch.object(CondaManager, "_build_exe", return_value="conda")
    @patch.object(CondaManager, "_conda_exe", return_value="conda")
    @patch.object(CondaManager, "remove_stale", return_value=None)
    @patch.object(CondaManager, "install_dependencies", return_value=None)
    @patch("subprocess.Popen")
    @patch("subprocess.run")
    def test_force_removes_first(self, mock_run, mock_popen, *_):
        m = CondaManager("test_base", "/path/to/model")
        env_path = f"/x/envs/{m.env_name}"

        mock_run.side_effect = [
            SimpleNamespace(
                stdout=json.dumps({"envs": [env_path]}), stderr="", returncode=0, text=True
            ),
            SimpleNamespace(
                stdout=json.dumps({"envs": []}), stderr="", returncode=0, text=True
            ),
            SimpleNamespace(
                stdout=json.dumps({"envs": [env_path]}), stderr="", returncode=0, text=True
            ),
        ]
        mock_popen.return_value = _proc_ok()

        m.create_environment(force=True)

        self.assertGreaterEqual(mock_run.call_count, 2)

    @patch.object(CondaManager, "_conda_exe", return_value="conda")
    @patch("subprocess.Popen")
    def test_install_dependencies_ok(self, mock_popen, _conda_exe):
        m = CondaManager("test_base", "/path/to/model")
        abs_model = os.path.abspath(m.model_directory)
        proc = SimpleNamespace()
        proc.stdout = iter([])
        proc.wait = lambda: 0
        mock_popen.return_value = proc

        m.install_dependencies()

        called = mock_popen.call_args[0][0]
        assert called[:5] == ["conda", "run", "--live-stream", "-n", m.env_name]
        assert called[5:10] == ["python", "-m", "pip", "install", "-e"]
        assert called[10] == abs_model

    @patch.object(CondaManager, "_conda_exe", return_value="conda")
    @patch("subprocess.Popen")
    def test_install_dependencies_fail_raises(self, mock_popen, _conda_exe):
        m = CondaManager("test_base", "/path/to/model")

        proc = SimpleNamespace()
        proc.stdout = iter([])
        proc.wait = lambda: 1  # simulate pip failure
        mock_popen.return_value = proc

        with self.assertRaises(RuntimeError):
            m.install_dependencies()

    @patch.object(CondaManager, "_conda_exe", return_value="conda")
    @patch("subprocess.Popen")
    def test_run_command_splits_args(self, mock_popen, _conda_exe):
        m = CondaManager("test_base", "/path/to/model")
        mock_popen.return_value = SimpleNamespace(stdout=iter([]), wait=lambda: 0)

        m.run_command("pymock /tmp/run/input/args.txt")

        called = mock_popen.call_args[0][0]
        self.assertEqual(called[:5], ["conda", "run", "--live-stream", "-n", m.env_name])
        self.assertEqual(called[5:], ["pymock", "/tmp/run/input/args.txt"])

    @patch.object(CondaManager, "_conda_exe", return_value="conda")
    @patch("subprocess.Popen")
    def test_run_command_fail_raises(self, mock_popen, _conda_exe):
        m = CondaManager("test_base", "/path/to/model")
        mock_popen.return_value = SimpleNamespace(stdout=iter(["Traceback\n"]), wait=lambda: 1)

        with self.assertRaises(RuntimeError):
            m.run_command("pymock")

    @patch("shutil.which", return_value="conda")
    @patch("os.path.exists", side_effect=[False, False, True])
    @patch(
        "builtins.open",
        new_callable=mock_open,
        read_data="[metadata]\nname = test\n\n[options]\ninstall_requires =\n    "
        "numpy\npython_requires = >=3.9,<3.12\n",
    )
    def test_detect_python_version_setup_cfg(self, mock_open, mock_exists, mock_which):
        manager = CondaManager("test_base", "../artifacts/models/td_model")
        python_version = manager.detect_python_version()

        major_minor_version = ".".join(python_version.split(".")[:2])

        self.assertIn(major_minor_version, ["3.9", "3.10", "3.11", "3.12"])

    def test_integration_create_and_delete(self):
        try:
            self.manager.create_environment(force=True)
            res = subprocess.run(
                ["conda", "env", "list", "--json"],
                stdout=subprocess.PIPE,
                check=True,
                text=True,
            )
            envs = json.loads(res.stdout)["envs"]
            self.assertTrue(any(p.endswith(os.path.sep + self.manager.env_name) for p in envs))
            res = subprocess.run(
                ["conda", "run", "-n", self.manager.env_name, "python", "-c", "import numpy"],
                check=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0)
            res = subprocess.run(
                ["conda", "env", "list", "--json"],
                stdout=subprocess.PIPE,
                check=True,
                text=True,
            )
            envs = json.loads(res.stdout)["envs"]
            self.assertTrue(any(p.endswith(os.path.sep + self.manager.env_name) for p in envs))
        finally:
            subprocess.run(
                ["conda", "env", "remove", "-n", self.manager.env_name, "-y"], check=False
            )


class TestEnvironmentFactory(unittest.TestCase):

    @patch("os.path.abspath", return_value="/absolute/path/to/model")
    @patch.object(EnvironmentFactory, "check_environment_type", return_value="conda")
    def test_get_env_conda(self, mock_check_env, mock_abspath):
        env_manager = EnvironmentFactory.get_env(
            build="conda", model_name="test_model", model_path="/path/to/model"
        )
        self.assertIsInstance(env_manager, CondaManager)
        self.assertEqual(env_manager.base_name, "test_model")
        self.assertEqual(env_manager.model_directory, "/absolute/path/to/model")

    @patch("os.path.abspath", return_value="/absolute/path/to/model")
    @patch.object(EnvironmentFactory, "check_environment_type", return_value="venv")
    def test_get_env_venv(self, mock_check_env, mock_abspath):
        env_manager = EnvironmentFactory.get_env(
            build="venv", model_name="test_model", model_path="/path/to/model"
        )
        self.assertIsInstance(env_manager, VenvManager)
        self.assertEqual(env_manager.base_name, "test_model")
        self.assertEqual(env_manager.model_directory, "/absolute/path/to/model")

    @patch("os.path.abspath", return_value="/absolute/path/to/model")
    @patch.object(EnvironmentFactory, "check_environment_type", return_value="micromamba")
    def test_get_env_micromamba(self, mock_check_env, mock_abspath):
        env_manager = EnvironmentFactory.get_env(
            build="micromamba", model_name="test_model", model_path="/path/to/model"
        )
        self.assertIsInstance(
            env_manager, CondaManager
        )  # Assuming Micromamba uses CondaManager
        self.assertEqual(env_manager.base_name, "test_model")
        self.assertEqual(env_manager.model_directory, "/absolute/path/to/model")

    @patch("docker.from_env")
    @patch("os.path.abspath", return_value="/absolute/path/to/model")
    @patch.object(EnvironmentFactory, "check_environment_type", return_value=None)
    def test_get_env_docker(self, mock_check_env, mock_abspath, mock_from_env):
        env_manager = EnvironmentFactory.get_env(
            build="docker", model_name="test_model", model_path="/path/to/model"
        )
        self.assertIsInstance(env_manager, DockerManager)
        self.assertEqual(env_manager.base_name, "test_model")
        self.assertEqual(env_manager.model_directory, "/absolute/path/to/model")

    @patch("os.path.abspath", return_value="/absolute/path/to/model")
    @patch.object(EnvironmentFactory, "check_environment_type", return_value="conda")
    def test_get_env_default_conda(self, mock_check_env, mock_abspath):
        env_manager = EnvironmentFactory.get_env(
            build=None, model_name="test_model", model_path="/path/to/model"
        )
        self.assertIsInstance(env_manager, CondaManager)
        self.assertEqual(env_manager.base_name, "test_model")
        self.assertEqual(env_manager.model_directory, "/absolute/path/to/model")

    @patch("os.path.abspath", return_value="/absolute/path/to/model")
    @patch.object(EnvironmentFactory, "check_environment_type", return_value="venv")
    def test_get_env_default_venv(self, mock_check_env, mock_abspath):
        env_manager = EnvironmentFactory.get_env(
            build=None, model_name="test_model", model_path="/path/to/model"
        )
        self.assertIsInstance(env_manager, VenvManager)
        self.assertEqual(env_manager.base_name, "test_model")
        self.assertEqual(env_manager.model_directory, "/absolute/path/to/model")

    @patch("os.path.abspath", return_value="/absolute/path/to/model")
    @patch.object(EnvironmentFactory, "check_environment_type", return_value=None)
    def test_get_env_invalid(self, mock_check_env, mock_abspath):
        with self.assertRaises(Exception) as context:
            EnvironmentFactory.get_env(
                build="invalid", model_name="test_model", model_path="/path/to/model"
            )
        self.assertTrue("Wrong environment selection" in str(context.exception))

    @patch("os.path.abspath", return_value="/absolute/path/to/model")
    @patch.object(EnvironmentFactory, "check_environment_type", return_value="venv")
    @patch("logging.Logger.warning")
    def test_get_env_warning(self, mock_log_warning, mock_check_env, mock_abspath):
        EnvironmentFactory.get_env(
            build="conda", model_name="test_model", model_path="/path/to/model"
        )
        mock_log_warning.assert_called_once_with(
            f"Selected build environment (conda) for this model is different than that of"
            f" the experiment run. Consider selecting the same environment."
        )


class TestVenvEnvironmentManager(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not hasattr(venv, "create"):
            raise unittest.SkipTest("Venv is not available in the environment.")

    def setUp(self):
        self.model_directory = "/tmp/test_model"
        self.manager = VenvManager(base_name="test_env", model_directory=self.model_directory)
        os.makedirs(self.model_directory, exist_ok=True)
        with open(os.path.join(self.model_directory, "setup.py"), "w") as f:
            f.write("from setuptools import setup\nsetup(name='test_model', version='0.1')")
        logging.disable(logging.CRITICAL)

    def tearDown(self):
        if self.manager.env_exists():
            shutil.rmtree(self.manager.env_path)
        if os.path.exists(self.model_directory):
            shutil.rmtree(self.model_directory)

    def test_create_and_delete_environment(self):
        self.manager.create_environment(force=True)

        self.assertTrue(self.manager.env_exists())

        pip_executable = os.path.join(self.manager.env_path, "bin", "pip")
        result = subprocess.run(
            [pip_executable, "list"], stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        self.assertEqual(result.returncode, 0)

        self.manager.create_environment(force=True)

        self.assertTrue(self.manager.env_exists())

    def test_init(self):
        self.assertEqual(self.manager.base_name, "test_env")
        self.assertEqual(self.manager.model_directory, self.model_directory)
        self.assertTrue(self.manager.env_name.startswith("test_env_"))

    def test_env_exists(self):
        self.assertFalse(self.manager.env_exists())
        self.manager.create_environment(force=True)
        self.assertTrue(self.manager.env_exists())

    def test_create_environment(self):
        self.manager.create_environment(force=True)
        self.assertTrue(self.manager.env_exists())

    def test_create_environment_force(self):
        self.manager.create_environment(force=True)
        env_path_before = self.manager.env_path
        self.manager.create_environment(force=True)
        self.assertTrue(self.manager.env_exists())
        self.assertEqual(env_path_before, self.manager.env_path)

    def test_install_dependencies(self):
        self.manager.create_environment(force=True)
        pip_executable = os.path.join(self.manager.env_path, "bin", "pip")
        result = subprocess.run(
            [pip_executable, "install", "-e", self.model_directory],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.assertEqual(result.returncode, 0)

    @patch("subprocess.Popen")
    def test_run_command(self, mock_popen):
        mock_process = MagicMock()
        mock_process.stdout = iter(["Output line 1\n", "Output line 2\n"])
        mock_process.wait.return_value = 0
        mock_popen.return_value = mock_process

        command = "echo test_command"

        self.manager.run_command(command)

        output_cmd = f"bash -lc 'source \"{os.path.join(self.manager.env_path, 'bin', 'activate')}\"' && {command}"

        mock_popen.assert_called_once_with(
            output_cmd,
            shell=True,
            cwd=self.manager.model_directory,
            env=unittest.mock.ANY,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
        )


@unittest.skipUnless(DOCKER_SDK_AVAILABLE, "docker SDK is not installed")
class TestDockerManagerWithSDK(unittest.TestCase):
    def setUp(self):
        self.model_dir = "/tmp/test_model"
        os.makedirs(self.model_dir, exist_ok=True)
        with open(os.path.join(self.model_dir, "Dockerfile"), "w") as f:
            f.write("FROM scratch\n")

        self.patcher = patch("docker.from_env")
        self.mock_from_env = self.patcher.start()
        self.mock_client = MagicMock()
        self.mock_from_env.return_value = self.mock_client

        self.manager = DockerManager("My Model", self.model_dir)

    def tearDown(self):
        self.patcher.stop()
        shutil.rmtree(self.model_dir, ignore_errors=True)

    def test_init(self):
        self.assertEqual(self.manager.base_name, "My_Model")
        self.assertEqual(
            self.manager.image_tag, f"my_model:{self.manager.source_hash()[:12]}"
        )
        self.assertEqual(self.manager.container_name, "my_model_container")
        self.mock_from_env.assert_not_called()
        self.assertIs(self.manager.client, self.mock_client)

    def test_env_exists_true(self):
        self.mock_client.images.get.return_value = MagicMock()
        self.assertTrue(self.manager.env_exists())
        self.mock_client.images.get.assert_called_once_with(self.manager.image_tag)

    def test_env_exists_false(self):
        self.mock_client.images.get.side_effect = ImageNotFound("not found")
        self.assertFalse(self.manager.env_exists())
        self.mock_client.images.get.assert_called_once_with(self.manager.image_tag)

    def test_create_environment_builds_when_missing(self):
        self.manager.env_exists = MagicMock(return_value=False)
        fake_logs = [{"stream": "Step 1/2\n"}, {"stream": "Step 2/2\n"}]
        self.mock_client.api.build.return_value = fake_logs

        with patch("floatcsep.environments.log") as mock_log:
            self.manager.create_environment(force=False)

        self.mock_client.api.build.assert_called_once_with(
            path=self.manager.model_directory,
            tag=self.manager.image_tag,
            rm=True,
            decode=True,
            buildargs={
                "USER_UID": str(os.getuid()),
                "USER_GID": str(os.getgid()),
            },
            labels={DockerManager.HASH_LABEL: self.manager.source_hash()},
            nocache=False,
        )
        infos = [call_args[0][0] for call_args in mock_log.info.call_args_list]
        self.assertEqual(sum("Successfully built" in msg for msg in infos), 1)

    def test_create_environment_skips_when_exists_and_not_forced(self):
        self.manager.env_exists = MagicMock(return_value=True)
        self.manager.create_environment(force=False)
        self.mock_client.images.remove.assert_not_called()
        self.mock_client.api.build.assert_not_called()

    def test_image_tag_unique_per_source(self):
        other_dir = "/tmp/test_model_other"
        os.makedirs(other_dir, exist_ok=True)
        with open(os.path.join(other_dir, "Dockerfile"), "w") as f:
            f.write("FROM scratch\nCMD run\n")
        try:
            same = DockerManager("My Model", self.model_dir)
            other = DockerManager("My Model", other_dir)
            self.assertEqual(same.image_tag, self.manager.image_tag)
            self.assertNotEqual(other.image_tag, self.manager.image_tag)
        finally:
            shutil.rmtree(other_dir, ignore_errors=True)

    def test_image_tag_fixed_after_first_use(self):
        tag = self.manager.image_tag
        with open(os.path.join(self.model_dir, "run.log"), "w") as f:
            f.write("written at run time")
        self.assertEqual(self.manager.image_tag, tag)
        self.assertNotEqual(DockerManager("My Model", self.model_dir).image_tag, tag)

    def test_image_tag_sanitized(self):
        m = DockerManager("ETAS (v2)+", self.model_dir)
        self.assertRegex(m.image_tag, r"^etas__v2:[0-9a-f]{12}$")

    def test_source_hash(self):
        h = self.manager.source_hash()
        self.assertEqual(h, self.manager.source_hash())
        for d in ("input", "forecasts", ".git"):
            os.makedirs(os.path.join(self.model_dir, d), exist_ok=True)
            with open(os.path.join(self.model_dir, d, "a.txt"), "w") as f:
                f.write("runtime")
        self.assertEqual(h, self.manager.source_hash())
        os.makedirs(os.path.join(self.model_dir, "src", "input"), exist_ok=True)
        with open(os.path.join(self.model_dir, "src", "input", "a.py"), "w") as f:
            f.write("x = 1")
        h2 = self.manager.source_hash()
        self.assertNotEqual(h, h2)
        with open(os.path.join(self.model_dir, "Dockerfile"), "a") as f:
            f.write("CMD run\n")
        self.assertNotEqual(h2, self.manager.source_hash())

    def test_create_environment_force(self):
        self.manager.env_exists = MagicMock(return_value=True)
        fake_logs = [{"stream": ""}]
        self.mock_client.api.build.return_value = fake_logs

        with patch("floatcsep.environments.log") as mock_log:
            self.manager.create_environment(force=True)

        self.mock_client.images.remove.assert_called_once_with(
            self.manager.image_tag, force=True
        )
        self.mock_client.api.build.assert_called_once()
        infos = [call_args[0][0] for call_args in mock_log.info.call_args_list]
        self.assertEqual(sum("Successfully built" in msg for msg in infos), 1)

    def test_create_environment_build_error(self):
        self.manager.env_exists = MagicMock(return_value=False)
        self.mock_client.api.build.side_effect = APIError(
            "fail", response=None, explanation="err"
        )
        with self.assertRaises(APIError):
            self.manager.create_environment(force=False)

    def test_run_command_success(self):
        fake_container = MagicMock()
        fake_container.logs.return_value = b"out1\nout2\n"
        fake_container.wait.return_value = {"StatusCode": 0}
        self.mock_client.containers.run.return_value = fake_container
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp, "logs", "fc.log")
            record = self.manager.run_command(log_file=log_file, cpus=2, mem_limit="1g")
            self.assertEqual(log_file.read_text(), "out1\nout2\n")
        kwargs = self.mock_client.containers.run.call_args.kwargs
        self.assertEqual((kwargs["nano_cpus"], kwargs["mem_limit"]), (2 * 10**9, "1g"))
        self.assertEqual(record["exit_code"], 0)
        self.assertEqual(record["image"], self.manager.image_tag)
        fake_container.remove.assert_called_once()

    def test_run_command_failure(self):
        fake_container = MagicMock()
        fake_container.logs.return_value = b"error message"
        fake_container.wait.return_value = {"StatusCode": 5}
        self.mock_client.containers.run.return_value = fake_container

        with self.assertRaisesRegex(RuntimeError, "error message"):
            self.manager.run_command()

    def test_run_command_overrides_entrypoint(self):
        fake_container = MagicMock()
        fake_container.wait.return_value = {"StatusCode": 0}
        self.mock_client.containers.run.return_value = fake_container

        self.manager.run_command("etas-run /app/input/args.json")
        kwargs = self.mock_client.containers.run.call_args.kwargs
        self.assertEqual(kwargs["entrypoint"], ["etas-run", "/app/input/args.json"])

        self.mock_client.containers.run.reset_mock()
        self.manager.run_command()
        self.assertNotIn("entrypoint", self.mock_client.containers.run.call_args.kwargs)

    def test_run_command_timeout(self):
        import requests

        fake_container = MagicMock()
        fake_container.logs.return_value = b"still running"
        fake_container.wait.side_effect = requests.exceptions.ReadTimeout()
        self.mock_client.containers.run.return_value = fake_container
        with self.assertRaisesRegex(TimeoutError, "timeout"):
            self.manager.run_command(timeout="1min")
        fake_container.wait.assert_called_once_with(timeout=60.0)
        fake_container.kill.assert_called_once()
        fake_container.remove.assert_called_once()

    def test_install_dependencies_noop(self):
        self.manager.install_dependencies()


class TestEnvNameSourceHash(unittest.TestCase):

    def setUp(self):
        self.model_dir = tempfile.mkdtemp()
        logging.disable(logging.CRITICAL)

    def tearDown(self):
        shutil.rmtree(self.model_dir, ignore_errors=True)
        logging.disable(logging.NOTSET)

    def write(self, rel, text="x"):
        path = Path(self.model_dir, rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def name(self, cls=VenvManager, base="model"):
        return cls(base, self.model_dir).env_name

    def test_name_has_dir_and_source_hash(self):
        self.write("setup.cfg", "[options]")
        m = VenvManager("my model", self.model_dir)
        dir_hash = hashlib.md5(self.model_dir.encode()).hexdigest()[:8]
        self.assertEqual(m.env_name, f"my_model_{dir_hash}_{m.source_hash()[:12]}")
        self.assertEqual(m.env_path, os.path.join(self.model_dir, m.env_name))

    def test_conda_and_venv_names_match(self):
        self.write("setup.cfg", "[options]")
        with patch("shutil.which", return_value=None):
            self.assertEqual(self.name(CondaManager), self.name(VenvManager))

    def test_changed_specs_change_name(self):
        name = self.name()
        for f in (
            "environment.yml",
            "requirements.txt",
            "requirements_dev.txt",
            "setup.py",
            "setup.cfg",
            "pyproject.toml",
        ):
            self.write(f, "a")
            self.assertNotEqual(self.name(), name, f)
            name = self.name()
            self.write(f, "b")
            self.assertNotEqual(self.name(), name, f)
            name = self.name()

    def test_name_computed_after_source_is_fetched(self):
        m = VenvManager("model", self.model_dir)
        empty = VenvManager("model", self.model_dir).env_name
        self.write("pyproject.toml", "[project]")
        self.assertNotEqual(m.env_name, empty)
        self.write("pyproject.toml", "[project]\nname = 'x'")
        self.assertNotEqual(m.env_name, self.name())

    def test_code_and_run_files_keep_name(self):
        self.write("setup.cfg", "[options]")
        name = self.name()
        self.write("run.py", "print(1)")
        self.write("pkg/__init__.py")
        self.write("pkg/setup.cfg")
        self.write("input/args.txt")
        self.write("forecasts/f.csv")
        self.write("store/params.json")
        self.write("pkg.egg-info/PKG-INFO")
        self.write(f"{name}/pyvenv.cfg")
        self.assertEqual(self.name(), name)

    def test_docker_hashes_whole_folder(self):
        with patch("docker.from_env"):
            def h():
                return DockerManager("model", self.model_dir).source_hash()

            self.write("Dockerfile", "FROM scratch")
            self.write("pkg/__init__.py")
            ref = h()
            self.write("input/args.txt")
            self.write("forecasts/f.csv")
            self.write(".git/HEAD")
            self.write("pkg/__pycache__/a.pyc")
            self.write("pkg.egg-info/PKG-INFO")
            self.write("venv/pyvenv.cfg")
            self.write("venv/bin/python")
            self.assertEqual(h(), ref)
            self.write("run.py", "print(1)")
            self.assertNotEqual(h(), ref)
            ref = h()
            self.write("pkg/input/a.py")
            self.assertNotEqual(h(), ref)

    def test_is_stale(self):
        m = VenvManager("pymock", self.model_dir)
        other = VenvManager("pymock_slow", self.model_dir)
        self.assertFalse(m.is_stale(m.env_name))
        self.assertTrue(m.is_stale(m.env_prefix))
        self.assertTrue(m.is_stale(f"{m.env_prefix}_0123456789ab"))
        self.assertFalse(m.is_stale(f"{m.env_prefix}_0123456789ab_x"))
        self.assertFalse(m.is_stale(f"{m.env_prefix}_0123"))
        self.assertFalse(m.is_stale(other.env_prefix))
        self.assertFalse(m.is_stale(other.env_name))
        self.assertFalse(m.is_stale("pymock"))

    @patch("subprocess.run")
    def test_conda_remove_stale(self, mock_run):
        with patch("shutil.which", return_value="/bin/conda"):
            m = CondaManager("model", self.model_dir)
        keep = [m.env_name, "floatcsep", "other_" + m.env_prefix.split("_")[1]]
        stale = [m.env_prefix, f"{m.env_prefix}_0123456789ab"]
        envs = [f"/x/envs/{n}" for n in keep + stale]
        mock_run.return_value = SimpleNamespace(
            stdout=json.dumps({"envs": envs}), stderr="", returncode=0
        )
        with patch("shutil.which", return_value="/bin/conda"):
            m.remove_stale()
        removed = [c.args[0][4] for c in mock_run.call_args_list if "remove" in c.args[0]]
        self.assertEqual(removed, stale)

    @patch("subprocess.run")
    def test_conda_remove_stale_list_fails(self, mock_run):
        with patch("shutil.which", return_value="/bin/conda"):
            m = CondaManager("model", self.model_dir)
            mock_run.return_value = SimpleNamespace(stdout="", stderr="err", returncode=1)
            m.remove_stale()
        self.assertEqual(mock_run.call_count, 1)

    def test_venv_remove_stale(self):
        m = VenvManager("model", self.model_dir)
        self.write("run.py")
        self.write("setup.cfg", "[options]")
        name = m.env_name
        old = f"{m.env_prefix}_0123456789ab"
        for d in (name, m.env_prefix, old):
            self.write(f"{d}/pyvenv.cfg")
        self.write(f"{m.env_prefix}_fedcba987654/data.txt")
        m.remove_stale()
        left = sorted(p.name for p in Path(self.model_dir).iterdir())
        self.assertEqual(
            left, sorted([name, f"{m.env_prefix}_fedcba987654", "run.py", "setup.cfg"])
        )


class TestStream(unittest.TestCase):

    def proc(self, rc):
        p = MagicMock()
        p.stdout = iter(["a\n", "b\n"])
        p.wait.return_value = rc
        return p

    def test_log_and_record(self):
        from floatcsep.infrastructure.environments import stream

        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp, "m.log")
            rec = stream(self.proc(0), "m", "run", log_file, env="e")
            self.assertEqual(log_file.read_text(), "a\nb\n")
        self.assertEqual((rec["env"], rec["exit_code"]), ("e", 0))

    def test_failure_has_tail(self):
        from floatcsep.infrastructure.environments import stream

        with self.assertRaisesRegex(RuntimeError, "exit code 2: run\na\nb"):
            stream(self.proc(2), "m", "run")

    def test_timeout_kills_process(self):
        from floatcsep.infrastructure.environments import stream

        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; print('start', flush=True); time.sleep(30)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
        )
        with self.assertRaisesRegex(TimeoutError, "0.5 s timeout: run\nstart"):
            stream(proc, "m", "run", timeout=0.5)
        self.assertIsNotNone(proc.poll())


class TestDockerLazyClient(unittest.TestCase):

    @patch("docker.from_env")
    def test_no_daemon_needed_to_construct(self, mock_from_env):
        from floatcsep.infrastructure.environments import DockerManager

        m = DockerManager("model", "/tmp/nowhere")
        mock_from_env.assert_not_called()
        self.assertIs(m.client, mock_from_env.return_value)


class TestCheckEnvironmentType(unittest.TestCase):

    def test_venv_without_activation(self):
        with tempfile.TemporaryDirectory() as prefix, patch.dict(os.environ, clear=True), \
                patch("sys.prefix", prefix), patch("sys.base_prefix", "/usr"):
            self.assertEqual(EnvironmentFactory.check_environment_type(), "venv")

    def test_conda(self):
        with tempfile.TemporaryDirectory() as prefix, patch.dict(os.environ, clear=True), \
                patch("sys.prefix", prefix), patch("sys.base_prefix", prefix):
            os.makedirs(os.path.join(prefix, "conda-meta"))
            self.assertEqual(EnvironmentFactory.check_environment_type(), "conda")

    def test_system_python(self):
        with tempfile.TemporaryDirectory() as prefix, patch.dict(os.environ, clear=True), \
                patch("sys.prefix", prefix), patch("sys.base_prefix", prefix):
            self.assertIsNone(EnvironmentFactory.check_environment_type())


if __name__ == "__main__":
    unittest.main()
