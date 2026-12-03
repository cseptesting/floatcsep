import hashlib
import json
import os
import shutil
import socket
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests

from floatcsep.utils.accessors import from_zenodo, from_git, check_hash, TRIES


def has_git():
    """Skip if git executable isn't available."""
    from shutil import which

    return which("git") is not None


def has_internet(host="github.com", port=443, timeout=2):
    """Shallow check for outbound connectivity."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def make_local_git_repo() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="mock_src_repo_"))

    # Minimal content
    (tmp / "README.md").write_text("# mock\n", encoding="utf-8")
    (tmp / "src").mkdir(parents=True, exist_ok=True)
    (tmp / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")

    # Init repo with stable default branch
    try:
        subprocess.run(["git", "-C", str(tmp), "init", "-q", "-b", "main"], check=True)
    except subprocess.CalledProcessError:
        subprocess.run(["git", "-C", str(tmp), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(tmp), "checkout", "-q", "-b", "main"], check=True)

    # Per-repo config so commits work in CI/tox
    subprocess.run(["git", "-C", str(tmp), "config", "user.name", "CI Tester"], check=True)
    subprocess.run(
        ["git", "-C", str(tmp), "config", "user.email", "ci@example.com"], check=True
    )
    subprocess.run(["git", "-C", str(tmp), "config", "commit.gpgsign", "false"], check=True)

    # Stage & commit (explicitly disable signing)
    subprocess.run(["git", "-C", str(tmp), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(tmp), "commit", "-q", "--no-gpg-sign", "-m", "init"],
        check=True,
        env=dict(
            os.environ,  # make extra sure author/committer are set
            GIT_AUTHOR_NAME="CI Tester",
            GIT_AUTHOR_EMAIL="ci@example.com",
            GIT_COMMITTER_NAME="CI Tester",
            GIT_COMMITTER_EMAIL="ci@example.com",
        ),
    )

    return tmp


def online():
    return os.environ.get("FLOATCSEP_ONLINE") == "1"


def response(status=200, body=b"", data=None, headers=None):
    r = requests.Response()
    r.status_code = status
    r.url = "https://zenodo.org/mock"
    r.reason = "mock"
    r._content = json.dumps(data).encode() if data is not None else body
    r._content_consumed = True
    r.headers.update(headers or {})
    return r


def record(files):
    return {
        "files": [
            {
                "key": k,
                "size": len(v),
                "checksum": f"md5:{hashlib.md5(v).hexdigest()}",
                "links": {"self": f"https://zenodo.org/api/records/1/files/{k}/content"},
            }
            for k, v in files.items()
        ]
    }


@mock.patch("floatcsep.utils.accessors.time.sleep")
@mock.patch("floatcsep.utils.accessors.requests.get")
class TestZenodoGetter(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.files = {"a.csv": b"1,2,3\n", "b.txt": b"test"}
        self.meta = response(data=record(self.files))

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def content(self, key):
        return response(body=self.files[key])

    def assert_files(self, keys=None):
        for k in keys or self.files:
            with open(os.path.join(self.dir, k), "rb") as f:
                self.assertEqual(f.read(), self.files[k])
        self.assertFalse([f for f in os.listdir(self.dir) if f.endswith(".part")])

    def test_download(self, get, sleep):
        get.side_effect = [self.meta, self.content("a.csv"), self.content("b.txt")]
        from_zenodo(1, self.dir)
        self.assert_files()
        self.assertEqual(get.call_count, 3)
        sleep.assert_not_called()

    def test_keys(self, get, sleep):
        get.side_effect = [self.meta, self.content("b.txt")]
        from_zenodo(1, self.dir, keys=["b.txt"])
        self.assert_files(["b.txt"])
        self.assertFalse(os.path.exists(os.path.join(self.dir, "a.csv")))

    def test_missing_key(self, get, sleep):
        get.side_effect = [self.meta]
        with self.assertRaises(FileNotFoundError):
            from_zenodo(1, self.dir, keys=["c.csv"])

    def test_existing_files_skipped(self, get, sleep):
        for k, v in self.files.items():
            with open(os.path.join(self.dir, k), "wb") as f:
                f.write(v)
        get.side_effect = [self.meta]
        from_zenodo(1, self.dir)
        self.assertEqual(get.call_count, 1)

    def test_retry_timeout_and_status(self, get, sleep):
        get.side_effect = [
            requests.ReadTimeout(),
            response(503, headers={"Retry-After": "40"}),
            self.meta,
            requests.ConnectionError(),
            self.content("b.txt"),
        ]
        from_zenodo(1, self.dir, keys=["b.txt"])
        self.assert_files(["b.txt"])
        self.assertEqual(sleep.call_count, 3)
        self.assertGreaterEqual(sleep.call_args_list[1].args[0], 40)

    def test_retry_checksum(self, get, sleep):
        get.side_effect = [self.meta, response(body=b"corrupt"), self.content("b.txt")]
        from_zenodo(1, self.dir, keys=["b.txt"])
        self.assert_files(["b.txt"])

    def test_give_up(self, get, sleep):
        get.side_effect = [self.meta] + [requests.ReadTimeout()] * TRIES
        with self.assertRaises(RuntimeError):
            from_zenodo(1, self.dir, keys=["b.txt"])
        self.assertEqual(os.listdir(self.dir), [])

    def test_blocked(self, get, sleep):
        get.side_effect = [response(403, body=b"<html>unusual traffic</html>")]
        with self.assertRaises(RuntimeError):
            from_zenodo(1, self.dir)
        self.assertEqual(get.call_count, 1)

    def test_not_found(self, get, sleep):
        get.side_effect = [response(404)]
        with self.assertRaises(requests.HTTPError):
            from_zenodo(1, self.dir)

    def test_cache(self, get, sleep):
        cache = os.path.join(self.dir, "cache")
        dest = os.path.join(self.dir, "model")
        get.side_effect = [self.meta, self.content("a.csv"), self.content("b.txt")]
        with mock.patch.dict(os.environ, {"FLOATCSEP_ZENODO_CACHE": cache}):
            from_zenodo(1, dest)
            shutil.rmtree(dest)
            from_zenodo(1, dest)
        self.assertEqual(get.call_count, 3)
        self.assertEqual(sorted(os.listdir(dest)), sorted(self.files))
        self.assertTrue(os.path.isfile(os.path.join(cache, "1", "record.json")))


@unittest.skipUnless(online(), "Live Zenodo test: set FLOATCSEP_ONLINE=1")
class TestZenodoLive(unittest.TestCase):

    def test_zenodo_query(self):
        with tempfile.TemporaryDirectory() as d:
            from_zenodo(4739912, d, keys=["dummy.txt", "dummy.tar"])
            with open(os.path.join(d, "dummy.txt")) as f:
                self.assertEqual(f.readline(), "test")
            exp, got = check_hash(
                os.path.join(d, "dummy.tar"), "md5:17f80d606ff085751998ac4050cc614c"
            )
            self.assertEqual(exp, got)


@unittest.skipUnless(has_git(), "git executable not available")
class TestFromGitLocal(unittest.TestCase):
    def setUp(self):
        self.src_repo = make_local_git_repo()
        self.tmp_root = Path(tempfile.mkdtemp(prefix="probe_from_git_")).resolve()
        self.target = (self.tmp_root / "models" / "asd").resolve()

    def tearDown(self):
        shutil.rmtree(self.src_repo, ignore_errors=True)
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def test_clone_into_empty_target_places_contents_directly(self):
        # target does not exist yet
        self.assertFalse(self.target.exists())

        from_git(url=str(self.src_repo), path=str(self.target), branch=None, force=False)

        # target now exists
        self.assertTrue(self.target.exists() and self.target.is_dir())
        # contents are directly under target (no extra nesting like target/repo-name/*)
        self.assertTrue((self.target / "README.md").is_file())
        self.assertTrue((self.target / "src").is_dir())
        # .git must be removed
        self.assertFalse((self.target / ".git").exists())

        # Heuristic: ensure not exactly one subdir and no files at top-level (nesting symptom)
        top_dirs = [p for p in self.target.iterdir() if p.is_dir()]
        top_files = [p for p in self.target.iterdir() if p.is_file()]
        self.assertFalse(len(top_dirs) == 1 and len(top_files) == 0)

    def test_clone_into_existing_non_empty_without_force_raises(self):
        self.target.mkdir(parents=True, exist_ok=True)
        (self.target / "keep.txt").write_text("hello")

        with self.assertRaises(ValueError):
            from_git(url=str(self.src_repo), path=str(self.target), branch=None, force=False)

        # untouched
        self.assertTrue((self.target / "keep.txt").is_file())

    def test_clone_into_existing_non_empty_with_force_overwrites(self):
        self.target.mkdir(parents=True, exist_ok=True)
        (self.target / "keep.txt").write_text("hello")

        from_git(url=str(self.src_repo), path=str(self.target), branch=None, force=True)

        # old file removed; new repo contents present
        self.assertFalse((self.target / "keep.txt").exists())
        self.assertTrue((self.target / "README.md").is_file())
        self.assertTrue((self.target / "src").is_dir())
        self.assertFalse((self.target / ".git").exists())

    def test_creates_target_if_missing(self):
        # parent exists, but leaf does not
        self.target.parent.mkdir(parents=True, exist_ok=True)
        self.assertFalse(self.target.exists())

        from_git(url=str(self.src_repo), path=str(self.target), branch=None, force=False)
        self.assertTrue(self.target.exists() and self.target.is_dir())

    def test_clone_commit_hash(self):
        src = str(self.src_repo)
        sha = subprocess.run(
            ["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        (self.src_repo / "src" / "mod.py").write_text("x = 2\n", encoding="utf-8")
        subprocess.run(
            ["git", "-C", src, "commit", "-q", "--no-gpg-sign", "-am", "second"], check=True
        )

        from_git(url=f"file://{src}", path=str(self.target), branch=sha[:7], force=False)
        self.assertEqual((self.target / "src" / "mod.py").read_text(), "x = 1\n")
        self.assertFalse((self.target / ".git").exists())

    def test_clone_unknown_ref_raises(self):
        import git

        with self.assertRaises(git.GitCommandError):
            from_git(url=str(self.src_repo), path=str(self.target), branch="nope", force=False)


class TestFromGitArgs(unittest.TestCase):
    @mock.patch("floatcsep.utils.accessors.git.Repo.clone_from")
    @mock.patch("floatcsep.utils.accessors.git.refresh")
    def test_depth_and_branch_forwarded(self, mock_refresh, mock_clone):
        with tempfile.TemporaryDirectory(prefix="from_git_args_") as tmpd:
            target = Path(tmpd) / "dest"
            url = "file:///some/local/repo"
            depth = 5
            branch = "main"

            from_git(url=url, path=str(target), branch=branch, depth=depth, force=False)
            called_args, called_kwargs = mock_clone.call_args
            self.assertEqual(called_args[0], url)
            self.assertEqual(Path(called_args[1]), target)
            self.assertEqual(called_kwargs.get("branch"), branch)
            self.assertEqual(called_kwargs.get("depth"), depth)

    @mock.patch("floatcsep.utils.accessors.git.Repo.clone_from")
    @mock.patch("floatcsep.utils.accessors.git.refresh")
    def test_removes_git_dir_after_clone(self, mock_refresh, mock_clone):
        with tempfile.TemporaryDirectory(prefix="from_git_gitdir_") as tmpd:
            target = Path(tmpd) / "dest"
            url = "file:///some/repo"
            from_git(url=url, path=str(target), branch=None, depth=1, force=False)
            # should not raise; target should exist
            self.assertTrue(target.exists() and target.is_dir())


@unittest.skipUnless(has_git() and has_internet(), "requires git and internet")
class TestFromGitRemoteOptional(unittest.TestCase):
    def setUp(self):
        self.tmp_root = Path(tempfile.mkdtemp(prefix="probe_from_git_remote_")).resolve()
        self.target = (self.tmp_root / "models" / "asd").resolve()

    def tearDown(self):
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def test_remote_repo_into_target(self):
        url = "https://github.com/pabloitu/model_template.git"
        from_git(url=url, path=str(self.target), branch=None, force=True)
        self.assertTrue(self.target.exists() and self.target.is_dir())
        # At least one file at the top level is expected in this demo repo
        top_files = [p for p in self.target.iterdir() if p.is_file()]
        self.assertTrue(len(top_files) >= 1)
        self.assertFalse((self.target / ".git").exists())
