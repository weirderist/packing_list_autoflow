"""What build.py puts together, the installer file a person double-clicks, and uninstalling. Nothing is written outside the test's folder."""
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import time
import winreg
from pathlib import Path

import pytest
from fake_release import KEY, ROOT, ReleaseServer, launcher, make_version, pack

import build
import install
from packflow import update

EMBEDDED = ROOT / "data/work/build/downloads" / build.PYTHON.rpartition("/")[2]
LOCK = (ROOT / "packaging/lock.txt").read_text("utf-8")


def test_lock_has_every_package_that_the_program_needs():
    lines = [line for line in LOCK.splitlines() if line and line[0] != "#"]
    assert all(re.fullmatch(r"[\w.-]+==[\w.]+ --hash=sha256:[0-9a-f]{64}", line) for line in lines)
    locked = {line.split()[0] for line in lines}
    wanted = {line.split("#")[0].strip() for line in (ROOT / "requirements.txt").read_text("utf-8").splitlines()} - {""}
    assert wanted <= locked
    names = {"cv2": "opencv-python-headless", "PIL": "pillow"}
    used = set()
    for file in (ROOT / "packflow").rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text("utf-8"))):
            if isinstance(node, ast.Import):
                used |= {alias.name.partition(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and not node.level:
                used.add(node.module.partition(".")[0])
    outside = {names.get(name, name) for name in used - set(sys.stdlib_module_names) - {"packflow"}}
    assert outside <= {line.partition("==")[0] for line in locked}


def test_packaging_folder_does_not_hide_the_package_of_that_name():
    assert not (ROOT / "packaging/__init__.py").exists()


def test_what_is_left_out():
    for name in ("numpy/_core/tests/test_x.py", "numpy/_core/lib/npymath.lib", "cv2/opencv_videoio_ffmpeg510_64.dll", "cv2/__init__.pyi",
                 "playwright/driver/package/lib/vite/recorder/index.html", "onnxruntime/tools/x.py"):
        assert build.LEFT_OUT.search(name), name
    for name in ("numpy/testing/__init__.py", "cv2/cv2.pyd", "playwright/driver/node.exe", "playwright/driver/package/lib/coreBundle.js",
                 "onnxruntime/capi/onnxruntime.dll", "numpy.libs/x.dll"):
        assert not build.LEFT_OUT.search(name), name


def test_installer_file_is_complete(tmp_path):
    zip_file = tmp_path / "PackingListAutoflow-1.2.3.zip"
    zip_file.write_bytes(b"zip")
    build.describe(zip_file, "1.2.3", 5, KEY)
    raw = (tmp_path / "Install-Packing-List-Autoflow.cmd").read_bytes()
    text = raw.decode("ascii")
    assert not re.search(r"@[A-Z0-9]+@", text) and raw.count(b"\n") == raw.count(b"\r\n")
    assert "https://github.com/" in text and "/releases/download/v1.2.3/PackingListAutoflow-1.2.3.zip" in text
    offer = update.read_offer((tmp_path / "update.json").read_bytes(), build.sign.public_key(KEY).hex())
    assert (offer.version, offer.size, offer.unpacked) == ("1.2.3", 3, 5)


def test_shortcut_and_entry_in_installed_apps(tmp_path, monkeypatch):
    root = tmp_path / "Zoë देवी"
    here = root / "versions/1.2.3"
    here.mkdir(parents=True)
    (here / "file").write_bytes(b"x" * 5000)
    monkeypatch.setattr(install, "ROOT", root)
    monkeypatch.setattr(install, "HERE", here)
    monkeypatch.setattr(launcher, "ROOT", root)
    install.shortcut(root / "a देवी.lnk", here / "file", '"x y"', None, "About")
    data = (root / "a देवी.lnk").read_bytes()
    assert "Zoë देवी".encode("utf-16-le") in data and '"x y"'.encode("utf-16-le") in data
    with install.test_registry(tmp_path / "registry") as registry:
        install.register(registry, "1.2.3")
        launcher.show_version(registry, "1.2.4")
        with winreg.OpenKey(registry, launcher.KEY) as key:
            assert winreg.QueryValueEx(key, "DisplayVersion")[0] == "1.2.4"
            assert winreg.QueryValueEx(key, "EstimatedSize")[0] == 4
            assert winreg.QueryValueEx(key, "UninstallString")[0].endswith('launcher.py" --uninstall')
        monkeypatch.setattr(launcher, "ROOT", tmp_path)
        launcher.forget(registry)          # an entry about another folder stays
        monkeypatch.setattr(launcher, "ROOT", root)
        winreg.CloseKey(winreg.OpenKey(registry, launcher.KEY))
        launcher.forget(registry)
        with pytest.raises(FileNotFoundError):
            winreg.OpenKey(registry, launcher.KEY)


def test_uninstall_does_nothing_in_a_folder_that_is_not_the_program(tmp_path, monkeypatch):
    monkeypatch.setenv("PACKFLOW_NO_MESSAGES", "1")
    (tmp_path / "versions").mkdir()
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    assert launcher.uninstall() == 1
    assert (tmp_path / "versions").is_dir()


@pytest.fixture
def release(tmp_path, monkeypatch):
    """The installer of a tiny version 1.2.3, and a folder in place of the user's own."""
    if not EMBEDDED.exists():
        pytest.skip("needs the Python of a build: run packaging/build.py once")
    server = ReleaseServer()
    monkeypatch.setattr(update, "REPOSITORY", server.address)
    source = make_version(tmp_path / "source/1.2.3", "1.2.3")
    shutil.rmtree(source / "python")
    (tmp_path / "loaded").mkdir()
    shutil.copy(EMBEDDED, tmp_path / "loaded")
    build.add_python(source, tmp_path / "loaded")
    for name in ("launcher.py", "install.py"):
        shutil.copyfile(ROOT / "packaging" / name, source / name)
    (source / "icon.ico").write_bytes(b"icon")
    made = tmp_path / "Down loads"
    made.mkdir()
    data = pack(source, made / "PackingListAutoflow-1.2.3.zip")
    build.describe(made / "PackingListAutoflow-1.2.3.zip", "1.2.3", len(data), KEY)
    (made / "PackingListAutoflow-1.2.3.zip").unlink()
    server.files["/releases/download/v1.2.3/PackingListAutoflow-1.2.3.zip"] = data
    home, desk = tmp_path / "Zoë देवी O'x (1) & co", tmp_path / "desk"
    home.mkdir()
    desk.mkdir()
    env = {**os.environ, "LOCALAPPDATA": str(home), "PACKFLOW_SETUP_TEST": str(desk), "PACKFLOW_NO_MESSAGES": "1"}
    env.pop("PACKFLOW_HOME", None)

    def run():
        done = subprocess.run(["cmd", "/d", "/c", str(made / "Install-Packing-List-Autoflow.cmd")], env=env, capture_output=True,
                              stdin=subprocess.DEVNULL, timeout=60)
        return done.returncode, done.stdout.decode("utf-8", "replace")
    yield server, run, home / "Programs/PackingListAutoflow", desk, env
    server.close()


def test_install_start_and_uninstall(release):
    server, run, root, desk, env = release
    server.cut = [100_000]                 # the connection breaks once
    code, said = run()
    assert code == 0, said
    end = time.monotonic() + 20
    while not (root / "verdicts/1.2.3.txt").exists() and time.monotonic() < end:
        time.sleep(0.1)
    assert (root / "started.txt").read_text() == "1.2.3\n"
    assert sorted(p.name for p in desk.glob("*.lnk")) == ["Inbox.lnk", "Packing List Autoflow.lnk"]
    time.sleep(2)                          # until program and launcher have ended
    (root.parent.parent / "PackingListAutoflow/packflow.db").write_text("the user's data")
    code = subprocess.run([str(root / "launcher/pythonw.exe"), str(root / "launcher/launcher.py"), "--uninstall"], env=env, timeout=30).returncode
    assert code == 0
    end = time.monotonic() + 20
    while (root / "launcher").exists() and time.monotonic() < end:
        time.sleep(0.2)
    assert [p.name for p in root.rglob("*")] == ["started.txt"]      # made by this test, so it is not the uninstaller's to delete
    assert [p.name for p in desk.glob("*.lnk")] == ["Inbox.lnk"]
    assert (root.parent.parent / "PackingListAutoflow/packflow.db").read_text() == "the user's data"


def test_installer_refuses_a_damaged_file(release):
    server, run, root, desk, _ = release
    name = next(iter(server.files))
    server.files[name] = server.files[name][:-1] + b"x"
    code, said = run()
    assert code == 1 and "The program could not be loaded" in said
    assert not list((root / "versions").iterdir()) and not list(desk.iterdir())
