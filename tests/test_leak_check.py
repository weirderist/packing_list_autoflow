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


def test_every_address_of_an_office_network_is_found_and_a_version_number_is_none():
    parts = [0, 1, 9, 10, 99, 100, 199, 200, 249, 250, 255]
    for start in ("10.0", "10.255", "192.168", "172.16", "172.31"):
        for a in parts:
            for b in parts:
                assert leak_check.PRIVATE_IP.search(f"x http://{start}.{a}.{b}/y"), (start, a, b)
    assert not leak_check.PRIVATE_IP.search("runtime-10.0." + "20348.0-x")


def test_without_a_word_list_nothing_is_allowed(repo):
    (repo / "data/samples/truth.txt").unlink()
    stage(repo, "app.py", "x")
    assert leak_check.main(repo) == 1
