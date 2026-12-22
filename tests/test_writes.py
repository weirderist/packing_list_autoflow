"""Nothing is written outside PACKFLOW_HOME or a temporary folder. tests/conftest.py watches every test; here the watching itself is tried."""
import os
import re
import sqlite3
from pathlib import Path

import pytest

from packflow import paths

ROOT = Path(__file__).resolve().parent.parent
WRITES = re.compile(r"\.write_(?:text|bytes)\(|\.mkdir\(|\.unlink\(|\.rename\(|imwrite\(|rmtree\(|savez?\(|makedirs\(|open\([^)\n]*[\"'][wax]b?\+?[\"']")


@pytest.mark.expects_refusal
def test_a_write_outside_is_stopped(tmp_path):
    real = Path(os.environ["LOCALAPPDATA"]) / "PackingListAutoflow"
    for attempt in (lambda: (ROOT / "x.txt").write_text("x"), lambda: (ROOT / "x").mkdir(), lambda: open(ROOT / "README.md", "r+b"),
                    lambda: os.rename(ROOT / "README.md", tmp_path / "x"), lambda: sqlite3.connect(ROOT / "x.db"),
                    lambda: (real / "x.txt").write_text("x")):
        with pytest.raises(PermissionError):
            attempt()
    assert not (ROOT / "x.txt").exists() and not (ROOT / "x").exists() and not (ROOT / "x.db").exists() and (ROOT / "README.md").exists()
    (tmp_path / "x.txt").write_text("x")
    assert (ROOT / "README.md").read_bytes()


def test_program_data_of_a_test_is_temporary():
    assert "packflow-tests-" in str(paths.home())


def test_tools_write_only_to_the_data_folder():
    """data/ is never in git; recordings and work files belong there. No tool knows the folder of the real program."""
    for tool in (ROOT / "tools").glob("*.py"):
        text = tool.read_text("utf-8")
        assert not re.search(r"LOCALAPPDATA|expanduser|Path\.home|PackingListAutoflow", text), tool.name
        if WRITES.search(text):
            assert re.search(r"""ROOT / ["']data["'/]|["']data/""", text), f"{tool.name} writes, but not to data/"
