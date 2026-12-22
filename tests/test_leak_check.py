"""The guard that keeps private data out of the public repo, tried in a throwaway repo with made-up values."""
import subprocess

import pytest

from tools import leak_check


@pytest.fixture
def repo(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "data/samples").mkdir(parents=True)
    (tmp_path / "data/samples/truth.txt").write_text("= s00 | T10-DEMO-100 | 999888777 | 555444 | BLUE | | 10 | GN\n", encoding="utf-8")
    return tmp_path


def stage(repo, name, text):
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    subprocess.run(["git", "add", "-f", name], cwd=repo, check=True)


def test_clean_file_passes(repo):
    stage(repo, "app.py", "print('hello')")
    assert leak_check.main(repo) == 0


@pytest.mark.parametrize("name, text", [
    ("app.py", "order = 999888777"), ("app.py", "style t10-demo-100"), ("app.py", "http://" + ".".join(["192", "168", "7", "7"]) + ":8080"),
    ("CLAUDE.md", "x"), ("notes/a.md", "x"), ("data/a.txt", "x"), ("photo.jpg", "x"), (".env", "x"),
])
def test_private_things_are_refused(repo, name, text):
    stage(repo, name, text)
    assert leak_check.main(repo) == 1


def test_without_a_word_list_nothing_is_allowed(repo):
    (repo / "data/samples/truth.txt").unlink()
    stage(repo, "app.py", "x")
    assert leak_check.main(repo) == 1
