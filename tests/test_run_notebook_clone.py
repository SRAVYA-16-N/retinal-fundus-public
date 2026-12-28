"""CPU regression tests for clone_private_repo() in kaggle/run.ipynb.

The function is extracted from the notebook and run against a fake `git` and a fake
Kaggle secret; no network. Checks: the token never appears in argv, raised errors,
retained objects or traceback locals, and the cloned files are scanned for leaks.
"""

from __future__ import annotations

import ast
import base64
import gc
import json
import os
import secrets
import shutil
import subprocess
import types
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "kaggle" / "run.ipynb"
REPO, BRANCH = "owner/repo", "development"


def _function_source(notebook: Path = NOTEBOOK) -> str:
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    for cell in cells:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and "def clone_private_repo" in src:
            tree = ast.parse(src)
            fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "clone_private_repo")
            return ast.get_source_segment(src, fn)
    raise AssertionError(f"clone_private_repo not found in {notebook.name}")


class _Secret:
    """Hands out the token once and keeps only its reversed form (not a match for scans)."""

    def __init__(self) -> None:
        self._pending = [secrets.token_hex(20)]
        self.reversed = self._pending[0][::-1]

    def client(self):
        pending = self._pending

        class UserSecretsClient:
            def get_secret(self, label: str) -> str:
                assert label == "GITHUB_TOKEN"
                return pending.pop()

        return UserSecretsClient


def _fake_git(mode: str, argv_log: list):
    def run(args, capture_output=False, text=False, env=None, check=False):
        argv_log.append(list(args))
        if args[:2] == ["git", "clone"]:
            dest = Path(args[-1])
            header = (env or {}).get("GIT_CONFIG_VALUE_0", "")
            if mode == "fail":
                # Worst case: git echoes the header it was given.
                return subprocess.CompletedProcess(args, 128, "", f"fatal: auth rejected ({header})\n")
            (dest / ".git").mkdir(parents=True)
            (dest / ".git" / "config").write_text(f'[remote "origin"]\n\turl = {args[-2]}\n')
            (dest / "README.md").write_text("hello")
            if mode == "leak":
                (dest / ".git" / "FETCH_HEAD").write_text(header)
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[:2] == ["git", "-C"]:
            sub = args[3:]
            out = {
                ("rev-parse", "--abbrev-ref", "HEAD"): BRANCH,
                ("remote", "get-url", "origin"): f"https://github.com/{REPO}.git",
                ("rev-parse", "HEAD"): "0123456789abcdef0123456789abcdef01234567",
            }[tuple(sub)]
            return subprocess.CompletedProcess(args, 0, out + "\n", "")
        raise AssertionError(f"unexpected command {args}")

    return run


def _load(secret: _Secret, mode: str, argv_log: list):
    ns = {
        "os": os,
        "shutil": shutil,
        "base64": base64,
        "Path": Path,
        "UserSecretsClient": secret.client(),
        "subprocess": types.SimpleNamespace(run=_fake_git(mode, argv_log)),
    }
    exec(compile(_function_source(), str(NOTEBOOK), "exec"), ns)
    return ns["clone_private_repo"]


def _leaked_objects(secret: _Secret) -> list[str]:
    """Containers (other than frames) still referencing a string with the token or its header."""
    # Kept as frame locals only (frames are skipped), never in a container the scan would see.
    token = secret.reversed[::-1]
    header = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    gc.collect()
    found = []
    for obj in gc.get_objects():
        if isinstance(obj, types.FrameType):
            continue
        for ref in gc.get_referents(obj):
            if isinstance(ref, str) and (token in ref or header in ref):
                found.append(type(obj).__name__)
            elif isinstance(ref, (bytes, bytearray)) and (token.encode() in ref or header.encode() in ref):
                found.append(type(obj).__name__)
    return found


def _contains_secret(secret: _Secret, value) -> bool:
    token = secret.reversed[::-1]
    header = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    if isinstance(value, str):
        return token in value or header in value
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        return token.encode() in raw or header.encode() in raw
    return False


def _secret_paths(secret: _Secret, value, path: str, seen: set[int], depth: int = 0) -> list[str]:
    """Paths to every str/bytes holding the secret inside nested containers/objects."""
    if depth > 6 or id(value) in seen:
        return []
    if _contains_secret(secret, value):
        return [path]
    seen.add(id(value))
    children: list[tuple[str, object]] = []
    if isinstance(value, dict):
        for k, v in value.items():
            children += [(f"{path}.key({k!r:.20})", k), (f"{path}[{k!r:.20}]", v)]
    elif isinstance(value, (list, tuple, set, frozenset)):
        children += [(f"{path}[{i}]", v) for i, v in enumerate(value)]
    elif isinstance(value, subprocess.CompletedProcess):
        children += [(f"{path}.{a}", getattr(value, a)) for a in ("args", "stdout", "stderr")]
    elif isinstance(value, BaseException):
        children += [(f"{path}.args", value.args)]
    elif type(value).__name__ in ("tuple_iterator", "list_iterator"):
        children += [(f"{path}.<iterated>", value.__reduce__()[1])]
    found = []
    for child_path, child in children:
        found += _secret_paths(secret, child, child_path, seen, depth + 1)
    return found


def _assert_traceback_clean(secret: _Secret, exc: BaseException) -> None:
    """No frame in the traceback (incl. comprehension/generator frames) holds the secret."""
    assert not _contains_secret(secret, str(exc)), "secret in exception message"
    tb, hits = exc.__traceback__, []
    while tb is not None:
        frame = tb.tb_frame
        for name, value in frame.f_locals.items():
            hits += _secret_paths(secret, value, f"{frame.f_code.co_name}:{name}", set())
        tb = tb.tb_next
    assert not hits, f"secret reachable from traceback locals: {hits}"


def test_success_returns_commit_and_retains_no_secret(tmp_path: Path) -> None:
    secret, argv = _Secret(), []
    clone = _load(secret, "ok", argv)
    commit = clone(REPO, BRANCH, tmp_path / "repo")
    assert commit == "0123456789abcdef0123456789abcdef01234567"
    assert not any(_contains_secret(secret, " ".join(a)) for a in argv), "token in a command line"
    assert not _leaked_objects(secret)


def test_clone_failure_is_scrubbed_and_traceback_holds_no_secret(tmp_path: Path) -> None:
    secret, argv = _Secret(), []
    clone = _load(secret, "fail", argv)
    with pytest.raises(RuntimeError) as excinfo:
        clone(REPO, BRANCH, tmp_path / "repo")
    assert "***" in str(excinfo.value)
    _assert_traceback_clean(secret, excinfo.value)
    excinfo = None
    assert not _leaked_objects(secret)


def test_token_written_into_clone_is_detected_and_traceback_clean(tmp_path: Path) -> None:
    secret, argv = _Secret(), []
    clone = _load(secret, "leak", argv)
    with pytest.raises(RuntimeError, match="token found in 1 cloned file") as excinfo:
        clone(REPO, BRANCH, tmp_path / "repo")
    _assert_traceback_clean(secret, excinfo.value)
    excinfo = None
    assert not _leaked_objects(secret)


class _UnreadablePath(type(Path())):
    """Path whose read_bytes fails, to simulate an error in the middle of the leak scan."""

    def read_bytes(self) -> bytes:
        raise PermissionError(f"simulated read failure: {self.name}")


def test_exception_during_file_scan_leaves_no_secret_in_traceback(tmp_path: Path) -> None:
    secret, argv = _Secret(), []
    clone = _load(secret, "ok", argv)
    with pytest.raises(PermissionError, match="simulated read failure") as excinfo:
        clone(REPO, BRANCH, _UnreadablePath(tmp_path / "repo"))
    _assert_traceback_clean(secret, excinfo.value)
    excinfo = None
    assert not _leaked_objects(secret)


def test_production_notebooks_read_the_secret_only_inside_the_clone_function() -> None:
    for name in ("run.ipynb", "validate_data.ipynb"):
        nb = NOTEBOOK.parent / name
        code = "".join("".join(c["source"]) for c in json.loads(nb.read_text(encoding="utf-8"))["cells"]
                       if c["cell_type"] == "code")
        assert code.count("get_secret") == 1, name
        assert _function_source(nb) == _function_source(), f"{name} clone function differs from run.ipynb"
