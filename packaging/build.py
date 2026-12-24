"""Makes the files of one release:  .venv\\Scripts\\python packaging\\build.py [--release]

PackingListAutoflow-1.2.3.zip (Python, the packages, the program), update.json (signed, for the Update button) and
Install-Packing-List-Autoflow.cmd (what a person double-clicks). --release refuses files that are not committed and a missing signing key.
This folder must never get an __init__.py: it would hide the package "packaging" from PyPI.
"""
from __future__ import annotations

import compileall
import hashlib
import io
import json
import py_compile
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import sign
from packflow import update

HERE = Path(__file__).absolute().parent
ROOT = HERE.parent
OUT = ROOT / "data/work/build"
PYTHON = "https://www.python.org/ftp/python/3.14.10/python-3.14.10-embed-amd64.zip"
PYTHON_HASH = "90905e64a840557d8c1bc4f5b74db3d7ee85e3ffb217611cac1c7813acea4159"      # as published on python.org
LONGEST = 150        # characters of a path inside the package, so that it fits under a long user name (Windows allows 260)
MODELS, READERS = ROOT / "packflow/reader/models", ("reader_a.onnx", "reader_a_heading.onnx", "reader_b.onnx", "reader_b_heading.onnx", "reader_a2.onnx", "reader_b2.onnx")      # trained here, not in git
RUNTIME_DLLS = ("msvcp140.dll", "msvcp140_1.dll")
# Not needed at run time. The browsers are not in the package at all: the program uses the Chrome or Edge of the PC.
LEFT_OUT = re.compile(r"""
    /tests?/ | \.pyi$ | \.lib$ | /py\.typed$ | ^bin/ | ^share/ | \.data/scripts/
    | ^cv2/opencv_videoio_ffmpeg | ^cv2/data/.*\.xml$
    | ^numpy/(f2py|_core/include|doc|distutils)/
    | ^onnxruntime/(tools|transformers|quantization|datasets|backend)/
    | ^playwright/driver/package/(types|bin)/ | ^playwright/driver/package/lib/vite/ | ^playwright/driver/package/.*\.(md|d\.ts|map)$
    """, re.VERBOSE)


def main(release: bool, version: str = "", out: Path = OUT) -> Path:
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
    folder = out / "package"
    shutil.rmtree(folder, ignore_errors=True)
    add_python(folder, out / "downloads")
    add_packages(folder, out / "downloads/wheels")
    add_program(folder, version)
    for part in ("app", "packages"):       # ready-made bytecode: the first start is much faster, and nothing is written later
        compileall.compile_dir(folder / part, quiet=2, workers=0, stripdir=str(folder), invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    longest = max((f.relative_to(folder).as_posix() for f in folder.rglob("*")), key=len)
    if len(longest) > LONGEST:
        sys.exit(f"This path is too long for some PCs: {longest}")
    made = out / f"release-{version}"
    shutil.rmtree(made, ignore_errors=True)
    made.mkdir(parents=True)
    file = pack(folder, made / f"PackingListAutoflow-{version}.zip")
    unpacked = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    describe(file, version, unpacked, sign.read_key())
    print(f"{file.name}: {file.stat().st_size / 1e6:.1f} MB, unpacked {unpacked / 1e6:.1f} MB, {sum(1 for _ in folder.rglob('*'))} files, longest path {len(longest)}")
    print(f"Files for the release v{version} are in {made}")
    return made


def add_python(folder: Path, downloads: Path) -> None:
    downloads.mkdir(parents=True, exist_ok=True)
    file = downloads / PYTHON.rpartition("/")[2]
    if not file.exists() or _hash(file) != PYTHON_HASH:
        with urllib.request.urlopen(PYTHON, timeout=60) as answer:
            file.write_bytes(answer.read())
    if _hash(file) != PYTHON_HASH:
        sys.exit("The file from python.org does not have the expected hash")
    with zipfile.ZipFile(file) as archive:
        archive.extractall(folder / "python")
    # Only these folders are searched: no other Python, registry entry or PYTHONPATH of the PC can get in between.
    (folder / "python/python314._pth").write_text("python314.zip\n.\n..\\app\n..\\packages\n", "ascii")


def add_packages(folder: Path, wheels: Path) -> None:
    wanted = {line.split("#")[0].strip() for line in (ROOT / "requirements.txt").read_text("utf-8").splitlines()} - {""}
    locked = {line.split()[0] for line in (HERE / "lock.txt").read_text("utf-8").splitlines() if line and line[0] != "#"}
    if missing := wanted - locked:
        sys.exit(f"packaging/lock.txt does not have {', '.join(sorted(missing))}")
    shutil.rmtree(wheels, ignore_errors=True)
    subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--disable-pip-version-check", "--no-deps", "--only-binary", ":all:", "--platform",
                    "win_amd64", "--python-version", "314", "--require-hashes", "-r", str(HERE / "lock.txt"), "-d", str(wheels)], check=True)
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
    for name in READERS:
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
    pictures = []
    with sync_playwright() as play:
        browser = play.chromium.launch(channel="chrome" if find_browser("chrome.exe") else "msedge")
        for size in (256, 64, 48, 32, 24, 16):
            page = browser.new_page(viewport={"width": size, "height": size})
            page.set_content(f"<style>*{{margin:0}} svg{{display:block;width:{size}px;height:{size}px}}</style>{svg}")
            pictures.append(Image.open(io.BytesIO(page.screenshot(omit_background=True))).convert("RGBA"))
            page.close()
        browser.close()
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


def describe(file: Path, version: str, unpacked: int, key: bytes) -> None:
    """update.json and the installer, beside the zip."""
    text = json.dumps({"version": version, "file": file.name, "size": file.stat().st_size, "sha256": _hash(file), "unpacked": unpacked})
    (file.parent / "update.json").write_text(json.dumps({"release": text, "signature": sign.sign(key, text.encode()).hex()}, indent=1), "utf-8")
    cmd = (HERE / "install.cmd").read_text("ascii")
    link = f"{update.REPOSITORY}/releases/download/v{version}/{file.name}"
    for mark, value in {"@VERSION@": version, "@SHA256@": _hash(file), "@LINK@": link, "@MB@": str(round(file.stat().st_size / 1e6))}.items():
        cmd = cmd.replace(mark, value)
    (file.parent / "Install-Packing-List-Autoflow.cmd").write_text(cmd, "ascii", newline="\r\n")


def _hash(file: Path) -> str:
    with open(file, "rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


if __name__ == "__main__":
    main("--release" in sys.argv)
