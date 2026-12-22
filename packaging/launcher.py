"""Starts the version named in current.txt. Copied to <program folder>\\launcher together with a small signed Python of its own.

A version that never ran on this PC is on trial: it must call packflow.update.started_well() in time, or this goes back to the version before and marks the
new one "bad", so that it is not offered again. Uses only the standard library, because it must work when a version is broken.
"""
from __future__ import annotations

import ctypes
import json
import msvcrt
import os
import re
import shutil
import subprocess
import sys
import time
import winreg
from pathlib import Path

ROOT = Path(__file__).absolute().parent.parent
NAME = "Packing List Autoflow"
KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\PackingListAutoflow"
TRIAL = 120          # seconds a new version has to start; a slow PC with a virus scanner needs some
CRASH = 10           # seconds in which a known version is watched
TICK = 0.2
VERSION = re.compile(r"\d{1,4}\.\d{1,4}\.\d{1,4}")


def start(args: list[str]) -> int:
    tried: set[str] = set()
    version = _read("current.txt")
    while version := version if _is_there(version) else _other(tried):
        tried.add(version)
        known = _verdict(version)
        if known != "bad":
            if _read("current.txt") != version:
                _write(ROOT / "current.txt", version)
            result = _try(version, args, trial=known != "good")
            if result == "runs":
                if known != "good":
                    show_version(winreg.HKEY_CURRENT_USER, version)
                return 0
            if result == "crashed":
                tell("The program stopped while it was starting. Restart the PC and try again. If it happens again, install the program again.")
                return 1
        note(f"version {version} did not start, going back")
        version = ""
    for old in tried:                      # nothing else to go back to, so the next click may try again
        _verdict_file(old).unlink(missing_ok=True)
    tell("The program cannot start. Install it again; your lists and photos are kept.")
    return 1


def _try(version: str, args: list[str], trial: bool) -> str:
    """runs, crashed (a version that worked before), or bad."""
    try:
        process = subprocess.Popen([str(ROOT / "versions" / version / "python/pythonw.exe"), "-m", "packflow", *args], close_fds=True,
                                   cwd=os.environ.get("SystemRoot", "C:/"))      # a program's own folder as cwd could never be deleted
    except OSError as error:               # for example taken away by a virus scanner
        note(f"version {version}: {error}")
        return "bad"
    for _ in range(int((TRIAL if trial else CRASH) / TICK)):      # counted, so that sleep of the PC does not use up the time
        time.sleep(TICK)
        if trial and _verdict(version) == "good":
            return "runs"
        code = process.poll()
        if code is not None:
            if code == 0 and (not trial or _is_open()):
                return "runs"              # it only showed the window of the program that is already open
            note(f"version {version} ended with code {code}")
            return "bad" if trial and _give_up(version) else "runs" if trial else "crashed"
    if not trial:
        return "runs"
    if not _give_up(version):
        return "runs"                      # it reported in the last moment
    note(f"version {version} did not report in {TRIAL} seconds")
    subprocess.run([_system("taskkill.exe"), "/F", "/T", "/PID", str(process.pid)], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    process.wait(20)
    return "bad"


def _give_up(version: str) -> bool:
    """Mark it bad, unless it was quicker and is good. A rename that must not overwrite decides, so a running batch is never killed."""
    file = _verdict_file(version)
    file.parent.mkdir(exist_ok=True)
    fresh = file.with_suffix(".launcher")
    _write(fresh, "bad")
    try:
        os.rename(fresh, file)
        return True
    except FileExistsError:
        fresh.unlink()
        return _verdict(version) != "good"


def _other(tried: set[str]) -> str:
    """The version before, or else the newest one that has worked."""
    there = [p.name for p in (ROOT / "versions").glob("*") if p.name not in tried and _is_there(p.name) and _verdict(p.name) != "bad"]
    before = _read("previous.txt")
    if before in there:
        return before
    return max((v for v in there if _verdict(v) == "good"), key=lambda v: [int(n) for n in v.split(".")], default="")


def _is_there(version: str) -> bool:
    return bool(VERSION.fullmatch(version)) and (ROOT / "versions" / version / "python/pythonw.exe").is_file()


def _is_open() -> bool:
    """The program holds this lock while it runs (packflow/server.py)."""
    home = Path(os.environ.get("PACKFLOW_HOME") or Path(os.environ["LOCALAPPDATA"]) / "PackingListAutoflow")
    try:
        with open(home / "running.lock", "r+b") as file:
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
            return False
    except FileNotFoundError:
        return False
    except OSError:
        return True


# --- uninstall ----------------------------------------------------------------------------------------------------------------

def uninstall() -> int:
    """Removes the program. The lists, photos and settings in %LOCALAPPDATA%\\PackingListAutoflow stay."""
    try:
        made = json.loads((ROOT / "installed.json").read_text("utf-8"))      # its presence proves that ROOT is an installed program
    except (OSError, ValueError):
        tell("The program is not installed here.")
        return 1
    if _is_open():
        tell("The program is open. Close its window, wait one minute, and uninstall again.")
        return 1
    if not tell(f"Remove {NAME} from this PC?\n\nYour lists, photos and settings are kept.", question=True):
        return 0
    for name in ("versions", "verdicts", "downloads"):
        shutil.rmtree(ROOT / name, ignore_errors=True)
    if (ROOT / "versions").exists():
        tell("Some files are still in use. Restart the PC and uninstall again.")
        return 1
    for link in made["shortcuts"]:
        Path(link).unlink(missing_ok=True)
    forget(winreg.HKEY_CURRENT_USER)
    for name in ("current.txt", "previous.txt", "icon.ico", "installed.json"):
        (ROOT / name).unlink(missing_ok=True)
    tell(f"{NAME} was removed. Your lists, photos and settings were kept.")
    (ROOT / "launcher.log").unlink(missing_ok=True)
    # This program cannot delete its own folder while it runs, so Windows does it a moment later.
    work = 'for /l %i in (1,1,30) do @(rmdir /s /q launcher & if not exist launcher (cd .. & rmdir PackingListAutoflow & exit) & ping -n 2 127.0.0.1 >nul)'
    subprocess.Popen(f'"{_system("cmd.exe")}" /d /c {work}', cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW, close_fds=True)
    return 0


def forget(registry) -> None:
    """Take the program out of Windows' list of installed apps."""
    if _is_listed(registry):
        winreg.DeleteKey(registry, KEY)


def show_version(registry, version: str) -> None:
    if _is_listed(registry):
        with winreg.OpenKey(registry, KEY, access=winreg.KEY_SET_VALUE) as key:
            winreg.SetValueEx(key, "DisplayVersion", 0, winreg.REG_SZ, version)


def _is_listed(registry) -> bool:
    """True when Windows' list has an entry and it is about this folder."""
    try:
        with winreg.OpenKey(registry, KEY) as key:
            return winreg.QueryValueEx(key, "InstallLocation")[0] == str(ROOT)
    except FileNotFoundError:
        return False


# --- small things -------------------------------------------------------------------------------------------------------------

def tell(text: str, question: bool = False) -> bool:
    note(text.replace("\n", " "))
    if os.environ.get("PACKFLOW_NO_MESSAGES"):      # tests
        return True
    yes_no, information, in_front, yes = 0x4, 0x40, 0x10000, 6
    return ctypes.windll.user32.MessageBoxW(None, text, NAME, in_front | (yes_no if question else information)) == yes


def note(text: str) -> None:
    file = ROOT / "launcher.log"
    try:
        if file.exists() and file.stat().st_size > 100_000:
            file.unlink()
        with open(file, "a", encoding="utf-8") as out:
            out.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
    except OSError:
        pass


def _verdict_file(version: str) -> Path:
    return ROOT / "verdicts" / f"{version}.txt"


def _verdict(version: str) -> str:
    return _read(f"verdicts/{version}.txt")


def _read(name: str) -> str:
    try:
        return (ROOT / name).read_text("ascii").strip()
    except (OSError, ValueError):
        return ""


def _write(file: Path, text: str) -> None:
    fresh = file.with_name(file.name + ".tmp")
    with open(fresh, "w", encoding="ascii") as out:
        out.write(text)
        out.flush()
        os.fsync(out.fileno())
    os.replace(fresh, file)


def _system(name: str) -> str:
    return str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / name)


if __name__ == "__main__":
    sys.exit(uninstall() if "--uninstall" in sys.argv else start(sys.argv[1:]))
