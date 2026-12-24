"""The installation on Windows 7: what install.cmd does with curl.exe and tar.exe, which Windows 7 does not have. Started by install_windows_7.cmd as

    files\\python\\python.exe files\\setup.py ZIP SHA256 VERSION

Uses only the standard library of the small Python beside it."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path


class Stop(Exception):
    """The text is shown to the person."""


def main(package: Path, expected: str, version: str) -> None:
    root = Path(os.environ["LOCALAPPDATA"]) / "Programs/PackingListAutoflow"
    versions, fresh = root / "versions", root / "versions" / f"{version}.new"
    say("1 of 3  Checking the files")
    if sha256(package) != expected:
        raise Stop("The downloaded file is damaged. Download it again.")
    say("2 of 3  Unpacking and testing. This can take some minutes.")
    try:
        (root / "downloads").mkdir(parents=True, exist_ok=True)
        versions.mkdir(exist_ok=True)
        remove(fresh)
        with zipfile.ZipFile(package) as archive:
            items = archive.infolist()
            needed, free = sum(i.file_size for i in items) + 100_000_000, shutil.disk_usage(root).free
            if free < needed:
                raise Stop(f"There is not enough free space on this PC. {(needed - free) // 1_000_000 + 1} MB more are needed.")
            for item in items:
                archive.extract(item, fresh)
    except OSError as error:
        raise Stop(f"The program could not be unpacked. {error.strerror or error}") from None
    test = subprocess.run([str(fresh / "python/python.exe"), "-m", "packflow.update", "--self-test"], cwd=str(fresh), stdin=subprocess.DEVNULL)
    if test.returncode:
        raise Stop("The program does not run on this PC. The reason is in the lines above. Please take a photo of this window.")
    target, old = versions / version, versions / f"{version}.old"
    remove(old)
    if target.exists():
        patiently(target, old, "The program is open. Close its window, wait one minute, and start this file again.")
    patiently(fresh, target, "Another program holds the new files. Restart the PC and start this file again.")
    remove(old)
    say("3 of 3  Making the icons on the desktop")
    if subprocess.run([str(target / "python/python.exe"), str(target / "install.py")], cwd=os.environ["SystemRoot"], stdin=subprocess.DEVNULL).returncode:
        raise Stop("The last step did not work. Restart the PC and start this file again.")


def say(text: str) -> None:
    print(f"  {text}", flush=True)


def sha256(file: Path) -> str:
    total = hashlib.sha256()
    with open(file, "rb") as data:
        while part := data.read(1 << 20):
            total.update(part)
    return total.hexdigest()


def remove(folder: Path) -> None:
    if folder.exists():
        shutil.rmtree(folder, ignore_errors=True)


def patiently(source: Path, target: Path, why: str) -> None:
    """A virus scanner may hold new files for some seconds."""
    for _ in range(20):
        try:
            return os.rename(source, target)
        except OSError:
            time.sleep(1)
    raise Stop(why)


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
    except Stop as why:
        print(f"\n  Not installed.\n  {why}", flush=True)
        sys.exit(1)
