"""Makes the files of one release:  .venv\\Scripts\\python packaging\\build.py [--windows-7] [--release]

PackingListAutoflow-1.2.3.zip (Python, the packages, the program), update.json (signed, for the Update button) and
Install-Packing-List-Autoflow.cmd (what a person double-clicks). --windows-7, after the other one, adds the same for Windows 7: a zip for the Update
button, its update-windows-7.json, and Packing-List-Autoflow-for-Windows-7.zip, which a person extracts to install it. --release refuses files that are not committed and a missing signing key.
This folder must never get an __init__.py: it would hide the package "packaging" from PyPI.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import sign
from packflow import update
from packflow.older import no_login_try, sha256

HERE = Path(__file__).absolute().parent
ROOT = HERE.parent
OUT = ROOT / "data/work/build"
PYTHON = "https://www.python.org/ftp/python/3.14.10/python-3.14.10-embed-amd64.zip"
PYTHON_HASH = "90905e64a840557d8c1bc4f5b74db3d7ee85e3ffb217611cac1c7813acea4159"      # as published on python.org


@dataclass(frozen=True)
class Kind:
    """A package for one kind of PC. The program in it is the same."""
    edition: str = ""                   # part of the file names, as packflow.older.edition() says it
    python: str = PYTHON
    python_hash: str = PYTHON_HASH
    tag: str = "314"
    lock: str = "lock.txt"


NEW = Kind()
WINDOWS_7 = Kind("-Windows-7", "https://www.python.org/ftp/python/3.8.10/python-3.8.10-embed-amd64.zip", "abbe314e9b41603dde0a823b76f5bbbe17b3de3e5ac4ef06b759da5466711271", "38", "lock-windows-7.txt")
# Microsoft's C runtime, which Windows 7 has only with an update. Every file is signed by Microsoft.
UCRT = "https://conda.anaconda.org/conda-forge/win-64/ucrt-10.0.20348.0-h57928b3_0.tar.bz2"
UCRT_HASH = "e5a8634df6ee84745dfe27f40ace7b6e45646a4b7bc7dbeb1efe1bb6128e44b9"
CERTIFICATES = "https://curl.se/ca/cacert-2026-12-03.pem"
CERTIFICATES_HASH = "e356a5219f234da64b8589947e3a6f1ed9fc0906358c8d354d804bf3c0ff2f12"
BROWSER_HASH = "ad5d675f6e3c43bcb0f1ed2ca685c9f72ec92227661688460547e2857867dff6"       # of all files of Chromium 109, the last one for Windows 7
BROWSER_LANGUAGES = ("en-US.pak", "en-GB.pak", "hi.pak")
COMPILE = "import compileall, py_compile, sys; compileall.compile_dir(sys.argv[1], quiet=2, invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)"
LONGEST = 150        # characters of a path inside the package, so that it fits under a long user name (Windows allows 260)
MODELS, READERS = ROOT / "packflow/reader/models", ("reader_a.onnx", "reader_a_heading.onnx", "reader_b.onnx", "reader_b_heading.onnx", "reader_a2.onnx", "reader_b2.onnx")      # trained here, not in git
FOR_TABLE = ("reader_a_table.onnx", "reader_b_table.onnx")              # only when our own printed table has passed its safety test: without them a person compares it, see forms.py
RUNTIME_DLLS = ("msvcp140.dll", "msvcp140_1.dll")
# Not needed at run time. The browsers are not in the package at all: the program uses the Chrome or Edge of the PC.
LEFT_OUT = re.compile(r"""
    /tests?/ | \.pyi$ | \.lib$ | /py\.typed$ | ^bin/ | ^share/ | \.data/(scripts|headers)/
    | ^cv2/opencv_videoio_ffmpeg | ^cv2/data/.*\.xml$
    | ^numpy/(f2py|_?core/include|doc|distutils)/
    | ^onnxruntime/(tools|transformers|quantization|datasets|backend)/
    | ^playwright/driver/package/(types|bin)/ | ^playwright/driver/package/lib/(vite|webpack)/ | ^playwright/driver/package/.*\.(md|d\.ts|map)$
    """, re.VERBOSE)


def main(release: bool, version: str = "", out: Path = OUT, kind: Kind = NEW) -> Path:
    version = version or update.__version__
    changed = subprocess.run(["git", "status", "--porcelain", "packflow", "packaging", "requirements.txt"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    if release and changed:
        sys.exit(f"Commit these first:\n{changed}")
    if release and not re.search(r"\bstarted_well\(", (ROOT / "packflow/server.py").read_text("utf-8")):
        sys.exit("packflow/server.py must call update.started_well(), or the launcher gives up on every version")
    if missing := [name for name in READERS if not (MODELS / name).is_file()]:
        if release:
            sys.exit(f"These reader files are missing in {MODELS}: {', '.join(missing)}")
        print(f"WITHOUT {', '.join(missing)}: this package cannot read photos and fails its self-test")
    there = [name for name in FOR_TABLE if (MODELS / name).is_file()]
    if len(there) == 1:
        sys.exit(f"Only {there[0]} is there: both readers of the printed table are needed, or none")
    print("WITH the readers of the printed table: it goes in by itself" if there else "Without the readers of the printed table: a person compares it")
    folder = out / f"package{kind.edition}"
    shutil.rmtree(folder, ignore_errors=True)
    add_python(folder, out / "downloads", kind)
    add_packages(folder, out / f"downloads/wheels{kind.edition}", kind)
    if kind is WINDOWS_7:
        add_browser(folder, out / "downloads")
    add_program(folder, version)
    for part in ("app", "packages"):       # ready-made bytecode: the first start is much faster, and nothing is written later
        # With the Python of the package itself: another version could not use the result.
        subprocess.run([str(folder / "python/python.exe"), "-c", COMPILE, str(folder / part)], check=True)
    longest = max((f.relative_to(folder).as_posix() for f in folder.rglob("*")), key=len)
    if len(longest) > LONGEST:
        sys.exit(f"This path is too long for some PCs: {longest}")
    made = out / f"release-{version}"
    if kind is NEW:
        shutil.rmtree(made, ignore_errors=True)         # the one for Windows 7 is put beside it
    made.mkdir(parents=True, exist_ok=True)
    file = pack(folder, made / f"PackingListAutoflow{kind.edition}-{version}.zip")
    unpacked = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    describe(file, version, unpacked, sign.read_key(), kind)
    if kind is WINDOWS_7:
        first_installation(folder, file, version)
    print(f"{file.name}: {file.stat().st_size / 1e6:.1f} MB, unpacked {unpacked / 1e6:.1f} MB, {sum(1 for _ in folder.rglob('*'))} files, longest path {len(longest)}")
    print(f"Files for the release v{version} are in {made}")
    return made


def fetch(address: str, expected: str, downloads: Path) -> Path:
    downloads.mkdir(parents=True, exist_ok=True)
    file = downloads / address.rpartition("/")[2]
    if not file.exists() or _hash(file) != expected:
        with urllib.request.urlopen(urllib.request.Request(address, headers=update.AGENT), timeout=60) as answer:
            file.write_bytes(answer.read())
    if _hash(file) != expected:
        sys.exit(f"This file does not have the expected hash: {address}")
    return file


def add_python(folder: Path, downloads: Path, kind: Kind = NEW) -> None:
    with zipfile.ZipFile(fetch(kind.python, kind.python_hash, downloads)) as archive:
        archive.extractall(folder / "python")
    # Only these folders are searched: no other Python, registry entry or PYTHONPATH of the PC can get in between.
    (folder / f"python/python{kind.tag}._pth").write_text(f"python{kind.tag}.zip\n.\n..\\app\n..\\packages\n", "ascii")
    if kind is WINDOWS_7:
        with tarfile.open(fetch(UCRT, UCRT_HASH, downloads)) as archive:
            for item in archive.getmembers():
                if "/" not in item.name and item.name.endswith(".dll"):
                    (folder / "python" / item.name).write_bytes(archive.extractfile(item).read())


def add_browser(folder: Path, downloads: Path) -> None:
    """Chromium 109, exactly the one that this version of the browser control was made for."""
    kept = downloads / "browser"
    source = kept / "chromium-1041/chrome-win"
    if not source.is_dir():
        subprocess.run([str(folder / "python/python.exe"), "-m", "playwright", "install", "chromium"], env={**os.environ, "PLAYWRIGHT_BROWSERS_PATH": str(kept)}, check=True)
    files, total = sorted(p for p in source.rglob("*") if p.is_file() and p.name != "debug.log"), hashlib.sha256()
    for path in files:
        total.update(f"{path.relative_to(source).as_posix()} {_hash(path)}\n".encode())
    if total.hexdigest() != BROWSER_HASH:
        sys.exit(f"The browser in {source} is not the expected one")
    for path in files:
        if path.parent.name != "locales" or path.name in BROWSER_LANGUAGES:
            target = folder / "browser" / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    shutil.copyfile(fetch(CERTIFICATES, CERTIFICATES_HASH, downloads), folder / "browser/certificates.pem")


def first_installation(folder: Path, file: Path, version: str) -> Path:
    """What a person downloads for Windows 7: one zip to extract, with Install and everything else in it. Windows 7 cannot load the program by itself."""
    top, made = "Packing List Autoflow for Windows 7", file.with_name("Packing-List-Autoflow-for-Windows-7.zip")
    cmd = (HERE / "install_windows_7.cmd").read_text("ascii")
    for mark, value in {"@VERSION@": version, "@SHA256@": _hash(file), "@FILE@": file.name}.items():
        cmd = cmd.replace(mark, value)
    with zipfile.ZipFile(made, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr(f"{top}/Install.cmd", cmd.replace("\r\n", "\n").replace("\n", "\r\n"))
        archive.write(HERE / "setup_windows_7.py", f"{top}/files/setup.py")
        for path in sorted((folder / "python").iterdir()):
            if path.suffix != "._pth" and not path.name.endswith("._pth"):
                archive.write(path, f"{top}/files/python/{path.name}")
        archive.writestr(f"{top}/files/python/python{WINDOWS_7.tag}._pth", f"python{WINDOWS_7.tag}.zip\n.\n")
        archive.write(file, f"{top}/files/{file.name}", compress_type=zipfile.ZIP_STORED)
    print(f"{made.name}: {made.stat().st_size / 1e6:.1f} MB")
    return made


def add_packages(folder: Path, wheels: Path, kind: Kind = NEW) -> None:
    wanted = {line.split("#")[0].strip() for line in (ROOT / "requirements.txt").read_text("utf-8").splitlines()} - {""}
    locked = {line.split()[0] for line in (HERE / kind.lock).read_text("utf-8").splitlines() if line and line[0] != "#"}
    if kind is WINDOWS_7:                # the same packages, but older ones, except for the one that must be the same
        wanted, locked = ({x if x.startswith("opencv") else x.partition("==")[0] for x in names} for names in (wanted, locked))
    if missing := wanted - locked:
        sys.exit(f"packaging/{kind.lock} does not have {', '.join(sorted(missing))}")
    shutil.rmtree(wheels, ignore_errors=True)
    subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--disable-pip-version-check", "--no-deps", "--only-binary", ":all:", "--platform",
                    "win_amd64", "--python-version", kind.tag, "--implementation", "cp", "--require-hashes", "-r", str(HERE / kind.lock), "-d", str(wheels)], check=True)
    for wheel in wheels.glob("*.whl"):
        with zipfile.ZipFile(wheel) as archive:
            if wheel.name.startswith("msvc_runtime"):
                for name in RUNTIME_DLLS:
                    source = next(n for n in archive.namelist() if n.endswith(f"/data/{name}"))
                    (folder / "python" / name).write_bytes(archive.read(source))
                continue
            for item in archive.infolist():
                name = re.sub(r"^[^/]+\.data/(purelib|platlib)/", "", item.filename)
                if item.is_dir() or LEFT_OUT.search(name):
                    continue
                target = folder / "packages" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(item))


def add_program(folder: Path, version: str) -> None:
    """The files git knows or would add: never private or scratch files."""
    names = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "packflow"], cwd=ROOT, capture_output=True, check=True).stdout
    for name in names.decode().split("\0"):
        if name and (ROOT / name).is_file():
            target = folder / "app" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
    for name in READERS + FOR_TABLE:
        if (MODELS / name).is_file():
            target = folder / "app/packflow/reader/models" / name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(MODELS / name, target)
    first = folder / "app/packflow/__init__.py"
    first.write_text(re.sub(r'__version__ = ".*"', f'__version__ = "{version}"', first.read_text("utf-8")), "utf-8")
    for name in ("launcher.py", "install.py"):
        shutil.copyfile(HERE / name, folder / name)
    (folder / "icon.ico").write_bytes(icon((ROOT / "packflow/ui/icon.svg").read_text("utf-8")))


def icon(svg: str) -> bytes:
    """Drawn by the installed browser, in every size Windows asks for."""
    from PIL import Image
    from playwright.sync_api import sync_playwright

    from packflow.server import find_browser
    pictures, folder = [], tempfile.mkdtemp()
    with sync_playwright() as play:
        browser = play.chromium.launch_persistent_context(str(no_login_try(Path(folder) / "browser")), channel="chrome" if find_browser("chrome.exe") else "msedge")
        for size in (256, 64, 48, 32, 24, 16):
            page = browser.new_page()
            page.set_viewport_size({"width": size, "height": size})
            page.set_content(f"<style>*{{margin:0}} svg{{display:block;width:{size}px;height:{size}px}}</style>{svg}")
            pictures.append(Image.open(io.BytesIO(page.screenshot(omit_background=True))).convert("RGBA"))
            page.close()
        browser.close()
    shutil.rmtree(folder, ignore_errors=True)
    out = io.BytesIO()
    pictures[0].save(out, "ICO", sizes=[p.size for p in pictures], append_images=pictures[1:])
    return out.getvalue()


def pack(folder: Path, file: Path) -> Path:
    with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            item = zipfile.ZipInfo(path.relative_to(folder).as_posix(), (2020, 1, 1, 0, 0, 0))      # the same input gives the same zip
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, path.read_bytes())
    return file


def describe(file: Path, version: str, unpacked: int, key: bytes, kind: Kind = NEW) -> None:
    """update.json and the installer, beside the zip."""
    text = json.dumps({"version": version, "file": file.name, "size": file.stat().st_size, "sha256": _hash(file), "unpacked": unpacked})
    (file.parent / f"update{kind.edition.lower()}.json").write_text(json.dumps({"release": text, "signature": sign.sign(key, text.encode()).hex()}, indent=1), "utf-8")
    if kind is not NEW:
        return
    cmd = (HERE / "install.cmd").read_text("ascii")
    link = f"{update.REPOSITORY}/releases/download/v{version}/{file.name}"
    for mark, value in {"@VERSION@": version, "@SHA256@": _hash(file), "@LINK@": link, "@MB@": str(round(file.stat().st_size / 1e6))}.items():
        cmd = cmd.replace(mark, value)
    (file.parent / "Install-Packing-List-Autoflow.cmd").write_bytes(cmd.replace("\r\n", "\n").replace("\n", "\r\n").encode("ascii"))


def _hash(file: Path) -> str:
    with open(file, "rb") as data:
        return sha256(data)


if __name__ == "__main__":
    main("--release" in sys.argv, kind=WINDOWS_7 if "--windows-7" in sys.argv else NEW)
