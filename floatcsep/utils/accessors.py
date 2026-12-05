import json
import random
import time
import git
import requests
import hashlib
import os
import shutil

ZENODO_API = "https://zenodo.org/api/records"
TIMEOUT = (10, 120)
TRIES = 6
RETRY_STATUS = (429, 500, 502, 503, 504)
HEADERS = {"User-Agent": "floatcsep"}


def zenodo_get(url, dest=None, checksum=None, tries=TRIES):
    """
    GET a Zenodo url, retrying on timeouts, dropped connections, 429/5xx responses and
    checksum mismatches, with exponential backoff and ``Retry-After``.

    Parameters
    ----------
    url : str
        Url to request.
    dest : str, optional
        If given, the body is streamed to ``dest + '.part'`` and moved to ``dest`` once
        complete (and matching ``checksum``, if given).
    checksum : str, optional
        Zenodo checksum as ``'algorithm:value'``.
    tries : int
        Maximum number of attempts.

    Returns
    -------
    requests.Response
        The successful response (its body already consumed if ``dest`` is given).
    """
    err = None
    for attempt in range(tries):
        wait = None
        try:
            r = requests.get(url, timeout=TIMEOUT, headers=HEADERS, stream=dest is not None)
            if r.status_code == 403 and "unusual traffic" in (r.text or "").lower():
                raise RuntimeError(
                    f"Zenodo is blocking this network/IP due to unusual traffic: {url}"
                )
            if r.status_code in RETRY_STATUS:
                err = requests.HTTPError(f"HTTP {r.status_code} for {url}", response=r)
                if r.headers.get("Retry-After", "").isdigit():
                    wait = int(r.headers["Retry-After"])
                r.close()
            else:
                r.raise_for_status()
                if dest is None:
                    return r
                part = dest + ".part"
                with open(part, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        f.write(chunk)
                if checksum:
                    value, digest = check_hash(part, checksum)
                    if value != digest:
                        os.remove(part)
                        raise ValueError(f"Checksum mismatch for {url}")
                os.replace(part, dest)
                return r
        except (
            requests.ConnectionError,
            requests.Timeout,
            requests.exceptions.ChunkedEncodingError,
            ValueError,
        ) as e:
            err = e
        if attempt < tries - 1:
            backoff = min(2**attempt, 60) * random.uniform(0.5, 1.5)
            wait = max(wait or 0, backoff)
            print(f"Zenodo request failed ({err!r}), retrying in {wait:.0f} s")
            time.sleep(wait)
    if dest and os.path.exists(dest + ".part"):
        os.remove(dest + ".part")
    raise RuntimeError(f"Zenodo request failed after {tries} attempts: {url}") from err


def from_zenodo(record_id, folder, force=False, keys=None):
    """
    Download the files of a Zenodo record into ``folder``, verifying their checksums.

    If the environment variable ``FLOATCSEP_ZENODO_CACHE`` points to a directory, record
    metadata and files are kept there and reused (records are immutable), so repeated
    runs do not hit Zenodo.
    """
    os.makedirs(folder, exist_ok=True)
    cache = os.environ.get("FLOATCSEP_ZENODO_CACHE")
    cache_dir = os.path.join(os.path.expanduser(cache), str(record_id)) if cache else None
    meta_path = os.path.join(cache_dir, "record.json") if cache_dir else None

    if meta_path and os.path.isfile(meta_path) and not force:
        with open(meta_path) as f:
            data = json.load(f)
    else:
        record_url = f"{ZENODO_API}/{record_id}"
        r = zenodo_get(record_url)
        try:
            data = r.json()
        except ValueError as e:
            raise RuntimeError(f"Zenodo API did not return valid JSON: {record_url}") from e
        if meta_path:
            os.makedirs(cache_dir, exist_ok=True)
            with open(meta_path, "w") as f:
                json.dump(data, f)

    files = data.get("files", [])
    if not isinstance(files, list):
        raise RuntimeError(f"Zenodo record {record_id} JSON has no 'files' list")

    if keys is not None:
        wanted = set(keys)
        files = [f for f in files if f.get("key") in wanted]
        missing = wanted - {f.get("key") for f in files}
        if missing:
            raise FileNotFoundError(
                f"Zenodo record {record_id} lacks required file(s): {sorted(missing)}"
            )

    for file in files:
        fname, checksum = file["key"], file["checksum"]
        url = (
            file.get("links", {}).get("self")
            or f"{ZENODO_API}/{record_id}/files/{fname}/content"
        )
        path = os.path.join(folder, fname)
        cached = os.path.join(cache_dir, fname) if cache_dir else None

        if not force and os.path.exists(path):
            value, digest = check_hash(path, checksum)
            if value == digest:
                print(f"Found {fname}. Checksum OK.")
                continue
            print(f"Checksum differs, re-downloading {fname} ...")

        if not force and cached and os.path.exists(cached):
            value, digest = check_hash(cached, checksum)
            if value == digest:
                print(f"Copying {fname} from cache {cache_dir}")
                shutil.copyfile(cached, path)
                continue

        size = file.get("size")
        size = f" ({size / 1024 ** 2:.2f} MB)" if size else ""
        print(f"Downloading {fname}{size} ...")
        zenodo_get(url, dest=path, checksum=checksum)
        if cached:
            os.makedirs(cache_dir, exist_ok=True)
            shutil.copyfile(path, cached)


def from_git(url, path, branch=None, depth=1, force=False, **kwargs):
    kwargs = dict(kwargs, depth=depth)
    git.refresh()

    if os.path.exists(path):
        if force:
            shutil.rmtree(path)
        elif os.listdir(path):
            raise ValueError(f"Cannot clone into non-empty directory: {path}")

    os.makedirs(path, exist_ok=True)

    try:
        repo = git.Repo.clone_from(url, path, branch=branch, **kwargs)
    except git.GitCommandError:
        if not branch:
            raise
        shutil.rmtree(path, ignore_errors=True)
        os.makedirs(path, exist_ok=True)
        kwargs.pop("depth", None)
        repo = git.Repo.clone_from(url, path, **kwargs)
        repo.git.checkout(branch)
    git_dir = os.path.join(path, ".git")
    if os.path.isdir(git_dir):
        shutil.rmtree(git_dir)

    return repo


def check_hash(filename, checksum):
    algorithm, value = checksum.split(":")
    if not os.path.exists(filename):
        return value, "invalid"
    h = hashlib.new(algorithm)
    with open(filename, "rb") as f:
        while True:
            data = f.read(4096)
            if not data:
                break
            h.update(data)
    digest = h.hexdigest()
    return value, digest
