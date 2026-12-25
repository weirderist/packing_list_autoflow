"""No test may write outside a temporary folder: not to the owner's real program data, not into the repo, not to the desktop."""
from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path

import pytest

ALLOWED = [os.path.realpath(tempfile.gettempdir())]
CHANGES = {"os.mkdir": [0], "os.remove": [0], "os.rmdir": [0], "os.rename": [0, 1], "os.link": [1], "os.symlink": [1], "os.truncate": [0],
           "shutil.rmtree": [0], "sqlite3.connect": [0]}
refused = []


def is_allowed(path) -> bool:
    if isinstance(path, int):
        return True
    text = os.path.abspath(re.sub(r"^\\\\\?\\", "", os.fsdecode(path)))         # Python 3.8 deletes folders by their long names
    if text.startswith("\\\\.\\") or "__pycache__" in text or ".pytest_cache" in text:
        return True
    real = os.path.normcase(re.sub(r"^\\\\\?\\(?!UNC)", "", os.path.realpath(text)))          # the long name also comes when the file is renamed in this moment
    return any(real == (root := os.path.normcase(a)) or real.startswith(root + os.sep) for a in ALLOWED)


def watch(event, args) -> None:
    if event == "open":
        path, mode, flags = args
        writes = isinstance(mode, str) and re.search("[wax+]", mode) or (flags or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)
        targets = [path] if writes else []
    else:
        targets = [args[i] for i in CHANGES.get(event, [])]
    for path in targets:
        if path is not None and path != ":memory:" and not is_allowed(path):
            refused.append(f"{event} {path}")
            raise PermissionError(f"A test tried to change {path}")


def pytest_configure(config):
    config.addinivalue_line("markers", "expects_refusal: this test tries to write outside on purpose")
    base = config.getoption("basetemp", None)
    if base:
        ALLOWED.append(os.path.realpath(base))
    # A test that forgets PACKFLOW_HOME gets an empty one, never the real one. Programs started by tests inherit it.
    os.environ["PACKFLOW_HOME"] = str(Path(tempfile.mkdtemp(prefix="packflow-tests-")))
    sys.addaudithook(watch)
    from packflow import settings
    settings.WITHOUT_A_LOOK = True              # most tests are about what the program does alone; test_server.py checks the lock


@pytest.fixture(autouse=True)
def nothing_outside(request):
    before = len(refused)
    yield
    if "expects_refusal" not in request.keywords:
        assert refused[before:] == []
