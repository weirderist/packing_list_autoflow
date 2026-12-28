"""The same program runs on Windows 7 with Python 3.8 and a browser of its own."""
from __future__ import annotations

import ast
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from fake_release import KEY, ROOT

import build
from packflow import older, server, update

TOO_NEW = {"removeprefix", "removesuffix", "file_digest", "is_relative_to", "with_stem", "pairwise", "batched", "randbytes", "bit_count", "UTC"}
ARGUMENTS = {"strict", "slots", "kw_only", "ignore_cleanup_errors", "delete_on_close"}
FILES = [*(ROOT / "packflow").rglob("*.py"), *(ROOT / "packaging").glob("*.py")]


@pytest.mark.parametrize("file", FILES, ids=lambda f: f.relative_to(ROOT).as_posix())
def test_nothing_in_the_program_needs_a_python_newer_than_3_8(file):
    text = file.read_text("utf-8")
    tree = ast.parse(text, feature_version=(3, 8))
    notes = {id(y) for n in ast.walk(tree) for x in ([n.annotation] if isinstance(n, (ast.AnnAssign, ast.arg)) else [n.returns] if isinstance(n, ast.FunctionDef) else [])
             if x is not None for y in ast.walk(x)}
    for n in ast.walk(tree):
        assert not isinstance(n, getattr(ast, "Match", ())), f"line {n.lineno}: match"
        if isinstance(n, ast.Attribute):
            assert n.attr not in TOO_NEW, f"line {n.lineno}: {n.attr}"
        if isinstance(n, ast.keyword):
            assert n.arg not in ARGUMENTS, f"line {n.value.lineno}: {n.arg}="
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr) and id(n) not in notes:
            assert not {type(n.left), type(n.right)} & {ast.Dict, ast.DictComp}, f"line {n.lineno}: joins dictionaries with |"
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and id(n) not in notes:
            assert n.value.id not in ("list", "dict", "tuple", "set", "Mapping", "Sequence", "Callable", "Iterator", "Iterable"), f"line {n.lineno}: put this type into quotes"
    if any(isinstance(n, ast.FunctionDef) for n in ast.walk(tree)):
        assert "from __future__ import annotations" in text


def test_the_little_helpers():
    assert list(older.together([1, 2], "ab")) == [(1, "a"), (2, "b")]
    with pytest.raises(ValueError):
        older.together([1, 2], "abc")                       # never leaves one out in silence
    assert older.without_start("phone-12", "phone-") == "12" and older.without_start("12", "phone-") == "12"
    assert older.without_end("a.b", ".b") == "a" and older.without_end("a.b", "") == "a.b"
    assert older.sha256(io.BytesIO(b"abc")).startswith("ba7816bf")


@pytest.fixture
def windows_7(tmp_path, monkeypatch):
    """The program as it lies in the package for Windows 7."""
    here = tmp_path / "versions/1.2.3"
    (here / "app/packflow").mkdir(parents=True)
    (here / "browser").mkdir()
    (here / "browser/chrome.exe").write_bytes(b"")
    (here / "browser/certificates.pem").write_text("certificates")
    monkeypatch.setattr(older, "__file__", str(here / "app/packflow/older.py"))
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setenv("NODE_SKIP_PLATFORM_CHECK", "")
    return here


def test_the_package_for_windows_7_uses_its_own_browser_and_certificates(windows_7, monkeypatch):
    import os
    assert older.own_browser() == str(windows_7 / "browser/chrome.exe") and older.edition() == "-Windows-7"
    monkeypatch.setattr(sys, "getwindowsversion", lambda: (6, 1, 7601))
    names = ("GOOGLE_API_KEY", "GOOGLE_DEFAULT_CLIENT_ID", "GOOGLE_DEFAULT_CLIENT_SECRET")
    for name in names:
        monkeypatch.setenv(name, "")                         # so that they are put back after the test
        del os.environ[name]
    older.prepare()
    assert [os.environ[name] for name in names] == ["no"] * 3
    assert os.environ["NODE_SKIP_PLATFORM_CHECK"] == "1" and os.environ["SSL_CERT_FILE"] == str(windows_7 / "browser/certificates.pem")


def test_the_bar_about_the_old_windows_is_switched_off_and_the_rest_of_the_file_stays(windows_7, tmp_path):
    profile = tmp_path / "Window"
    file = profile / "Local State"
    read = lambda: json.loads(file.read_text("utf-8"))
    older.no_old_windows_bar(profile)                       # the first start: there is no folder yet
    assert read() == {"browser": {"suppress_unsupported_os_warning": True}}
    before = {"os_crypt": {"encrypted_key": "made-up"}, "browser": {"enabled_labs": [], "suppress_unsupported_os_warning": False}, "name": "\u00e9"}
    file.write_text(json.dumps(before, ensure_ascii=False), "utf-8")
    older.no_old_windows_bar(profile)
    assert read() == {**before, "browser": {"enabled_labs": [], "suppress_unsupported_os_warning": True}}
    text = file.read_bytes() + b"\n"
    file.write_bytes(text)
    older.no_old_windows_bar(profile)
    assert file.read_bytes() == text                        # nothing left to do: the file of an open window is not touched
    for broken in ("", "{", "[]", '{"browser": 1}'):
        file.write_text(broken, "utf-8")
        older.no_old_windows_bar(profile)
        assert read()["browser"]["suppress_unsupported_os_warning"] is True
    assert [f.name for f in profile.iterdir()] == ["Local State"]


def test_the_window_of_the_program_starts_without_that_bar(windows_7, tmp_path, monkeypatch):
    monkeypatch.setenv("PACKFLOW_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    started = []
    monkeypatch.setattr(server.subprocess, "Popen", lambda command, **k: started.append((command, json.loads((tmp_path / "home/Window/Local State").read_text("utf-8")))))
    server.open_window("http://127.0.0.1:1/")
    (command, state), = started
    assert command[0] == older.own_browser() and f"--user-data-dir={tmp_path / 'home' / 'Window'}" in command and state["browser"]["suppress_unsupported_os_warning"]


def test_a_new_browser_folder_does_not_try_a_windows_password(tmp_path, monkeypatch):
    """Chrome signs in to Windows with an empty password when its folder does not say that it knows already: ten new folders locked the owner's account."""
    file = tmp_path / "Window/Local State"
    assert older.no_login_try(file.parent) == file.parent
    knows = json.loads(file.read_text("utf-8"))["password_manager"]
    assert knows["os_password_blank"] is False and 13_000_000_000_000_000 < int(knows["os_password_last_changed"]) < 2 ** 63
    file.write_text("in use", "utf-8")
    older.no_login_try(file.parent)
    assert file.read_text("utf-8") == "in use"
    monkeypatch.setenv("PACKFLOW_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(server, "find_browser", lambda name: "C:/made-up/" + name)
    started = []
    monkeypatch.setattr(server.subprocess, "Popen", lambda command, **k: started.append(json.loads((tmp_path / "home/Window/Local State").read_text("utf-8"))))
    server.open_window("http://127.0.0.1:1/")
    assert started == [{"password_manager": knows}]


def test_nothing_of_ours_starts_a_browser_in_an_unprepared_folder():
    """chromium.launch() makes a new folder each time, and each new folder is one wrong Windows password."""
    starts = re.compile(r"\.launch\(")
    found = [f"{path.relative_to(ROOT).as_posix()}" for part in ("packflow", "tests", "tools", "packaging", "control", "practice_erp") for path in sorted((ROOT / part).rglob("*.py"))
             for line in path.read_text("utf-8").splitlines() if starts.search(line) and "Never" not in line and path.name != "test_older.py"]
    assert not found
    for path in ("packflow/erp/driver.py", "packflow/server.py", "control/server.py", "tools/record_erp.py", "packaging/build.py", "packflow/update.py", "tests/fakes.py"):
        assert "no_login_try(" in (ROOT / path).read_text("utf-8"), path


def test_no_name_of_a_module_is_set_twice():
    """29 Dec 2026: a second NEAR, in grams, took the place of the first one, in nats, and an order number could have been anything."""
    for path in FILES:
        seen = set()
        for node in ast.parse(path.read_text("utf-8")).body:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
            names = [t.id for target in targets for t in ast.walk(target) if isinstance(t, ast.Name)] + ([node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else [])
            assert not seen & {*names}, (path.name, seen & {*names})
            seen |= {*names}


def test_the_browser_of_the_pc_is_left_alone(tmp_path):
    older.no_old_windows_bar(tmp_path / "Window")
    assert not (tmp_path / "Window").exists()


RUBBISH = """
import ctypes, os, subprocess, sys
put = ctypes.windll.kernel32.SetStdHandle
put.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
out = os.dup(1)
for number in (-10, -11, -12):
    put(number & 0xFFFFFFFF, 0x7A31)
sys.stdin = sys.stdout = sys.stderr = None              # as without a black window
if sys.argv[1] == "yes":
    import packflow
try:
    subprocess.Popen([sys.executable, "-c", ""], stdin=subprocess.PIPE, stdout=subprocess.PIPE).communicate(timeout=30)
    os.write(out, b"started")
except OSError as e:
    os.write(out, str(e.winerror).encode())
"""


@pytest.mark.parametrize("program, end", [("no", "6"), ("yes", "started")])
def test_other_programs_start_although_windows_left_rubbish_as_handles(program, end):
    """On an office PC with Windows 7 the ERP could not be opened after the update: "[WinError 6] The handle is invalid"."""
    got = subprocess.run([sys.executable, "-c", RUBBISH, program], cwd=str(ROOT), stdout=subprocess.PIPE, timeout=60)
    assert got.stdout.decode() == end


def test_everywhere_else_the_browser_of_the_pc_is_used():
    assert older.own_browser() == "" and older.edition() == ""


def test_an_update_of_the_other_kind_is_refused(tmp_path, monkeypatch, request):
    for kind in (build.NEW, build.WINDOWS_7):
        file = tmp_path / f"PackingListAutoflow{kind.edition}-1.2.3.zip"
        file.write_bytes(b"zip")
        build.describe(file, "1.2.3", 5, KEY, kind)
    key, new, old = build.sign.public_key(KEY).hex(), (tmp_path / "update.json").read_bytes(), (tmp_path / "update-windows-7.json").read_bytes()
    assert update.read_offer(new, key).file == "PackingListAutoflow-1.2.3.zip"
    with pytest.raises(update.Failed):
        update.read_offer(old, key)
    request.getfixturevalue("windows_7")
    assert update.read_offer(old, key).file == "PackingListAutoflow-Windows-7-1.2.3.zip"
    with pytest.raises(update.Failed):
        update.read_offer(new, key)


def test_both_packages_have_the_same_photo_library():
    """Another version straightens a photo a little differently, and then other values are read."""
    of = lambda name: re.search(r"^opencv-python-headless==(\S+)", (ROOT / "packaging" / name).read_text("utf-8"), re.M)[1]
    assert of("lock.txt") == of("lock-windows-7.txt")


def test_what_a_person_extracts_on_windows_7_is_complete(tmp_path):
    folder, file = tmp_path / "package", tmp_path / "PackingListAutoflow-Windows-7-1.2.3.zip"
    (folder / "python").mkdir(parents=True)
    for name in ("python.exe", "python38.dll", "python38._pth"):
        (folder / "python" / name).write_bytes(b"x")
    file.write_bytes(b"zip")
    with zipfile.ZipFile(build.first_installation(folder, file, "1.2.3")) as made:
        names = {n.partition("/")[2] for n in made.namelist()}
        cmd = made.read("Packing List Autoflow for Windows 7/Install.cmd")
        assert made.read("Packing List Autoflow for Windows 7/files/python/python38._pth") == b"python38.zip\n.\n"
    text = cmd.decode("ascii")
    assert not re.search(r"@[A-Z0-9]+@", text) and cmd.count(b"\n") == cmd.count(b"\r\n")
    for name in re.findall(r"%HERE%(files[^\"]+)\"", text):
        assert name.replace("\\", "/") in names, name


def test_a_slow_pc_gets_time_to_start_the_browser(monkeypatch, tmp_path):
    """28 December 2026, an office PC with Windows 7 right after an update: the browser needed 49 seconds, and after 30 the batch stood still."""
    from types import SimpleNamespace

    from packflow.erp import driver
    given = {}

    def launch(folder, **options):
        given.update(options)
        raise driver.BrowserError("made up")
    play = SimpleNamespace(chromium=SimpleNamespace(launch_persistent_context=launch), stop=lambda: None)
    monkeypatch.setattr(driver, "sync_playwright", lambda: SimpleNamespace(start=lambda: play))
    session = driver.Session.__new__(driver.Session)
    session.s, session.headless = SimpleNamespace(profile_dir=tmp_path, browser="chrome"), True
    with pytest.raises(driver.StopBatch):
        session.__enter__()
    assert given["timeout"] >= 120_000


def test_what_the_self_test_left_open_is_ended_and_nothing_else(tmp_path):
    """Parts of the test browser stayed open, and the update failed: Windows does not rename a folder with a running program in it."""
    import os
    import shutil
    import subprocess
    import time
    from packflow.older import end_left_open
    source = Path(os.environ["SystemRoot"]) / "System32/PING.EXE"
    ours, other = tmp_path / "new/browser.exe", tmp_path / "old/browser.exe"
    for file in (ours, other):
        file.parent.mkdir()
        shutil.copyfile(source, file)
    start = lambda file: subprocess.Popen([str(file), "-n", "60", "127.0.0.1"], stdout=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
    running = [start(ours), start(other), start(ours)]
    try:
        assert end_left_open(str(ours), time.time() + 60) == 0                              # it ran before: not ours to end
        assert end_left_open(str(ours), time.time() - 30) == 2
        assert [p.poll() is None for p in running] == [False, True, False]
        os.rename(ours.parent, tmp_path / "ready")
    finally:
        for p in running:
            p.kill()
            p.wait()


def test_a_lost_connection_to_the_page_is_written_down_on_python_3_8_too(monkeypatch, caplog):
    """sys.exception() is new in Python 3.11."""
    from packflow import server
    monkeypatch.delattr(sys, "exception", raising=False)
    for error, lines in ((ConnectionResetError(), 0), (ValueError("x"), 1)):
        caplog.clear()
        try:
            raise error
        except Exception:
            server.Server.handle_error(None, None, None)
        assert len(caplog.records) == lines
