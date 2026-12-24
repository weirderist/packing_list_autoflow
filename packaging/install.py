"""The last part of the installation. install.cmd has put the version into <program folder>\\versions\\1.2.3 and runs this with its Python.

It writes only for the Windows user who runs it, so no administrator is needed. PACKFLOW_SETUP_TEST=folder is for tests: shortcuts and the
registry entry go into that folder instead of the real places.
"""
from __future__ import annotations

import contextlib
import ctypes
import filecmp
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
import winreg
from datetime import date
from pathlib import Path

HERE = Path(__file__).absolute().parent           # versions\1.2.3
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import launcher  # noqa: E402

PYTHON = f"python{sys.version_info[0]}{sys.version_info[1]}"          # the version's own Python runs this: python314, or python38 on Windows 7
RUNTIME = ("pythonw.exe", f"{PYTHON}.dll", f"{PYTHON}.zip", "vcruntime140.dll", "vcruntime140_1.dll", "_ctypes.pyd", "libffi-*.dll", "LICENSE.txt", "ucrtbase.dll", "api-ms-win-*.dll")
DESKTOP, START_MENU = "B4BFCC3A-DB2C-424C-B029-7FE99A87C641", "A77F5D77-2E2B-44C3-A6A2-ABA601054A51"
NAME = launcher.NAME


def main() -> int:
    version, test = HERE.name, os.environ.get("PACKFLOW_SETUP_TEST", "")
    if launcher._is_open():
        print("  The program is open. Close its window. The installation goes on by itself after about one minute.", flush=True)
        while launcher._is_open():
            time.sleep(1)
    launcher.ROOT = ROOT
    old = launcher._read("current.txt")
    if launcher._is_there(old) and _numbers(old) > _numbers(version):
        print(f"  Version {old} is already installed and is newer. Nothing was changed.")
        return _start()
    put_launcher()
    shutil.copyfile(HERE / "icon.ico", ROOT / "icon.ico")
    desktop, menu = (Path(test), Path(test)) if test else (known_folder(DESKTOP), known_folder(START_MENU))
    links = [desktop / f"{NAME}.lnk", menu / f"{NAME}.lnk"]
    launcher._write(ROOT / "installed.json", json.dumps({"shortcuts": [str(link) for link in links]}))
    launcher._verdict_file(version).unlink(missing_ok=True)
    if old != version and launcher._is_there(old):
        launcher._write(ROOT / "previous.txt", old)
    launcher._write(ROOT / "current.txt", version)
    with test_registry(Path(test) / "registry") if test else contextlib.nullcontext(winreg.HKEY_CURRENT_USER) as registry:
        register(registry, version)
    for link in links:
        shortcut(link, ROOT / "launcher/pythonw.exe", f'"{ROOT / "launcher/launcher.py"}"', ROOT / "icon.ico", "Types packing lists into the ERP")
    inbox = desktop / "Inbox.lnk"
    if not inbox.exists():
        target = Path(os.environ.get("PACKFLOW_HOME") or Path(os.environ["LOCALAPPDATA"]) / "PackingListAutoflow") / "Inbox"
        target.mkdir(parents=True, exist_ok=True)
        shortcut(inbox, target, "", None, "Photos of packing lists")
    return _start()


def _start() -> int:
    print("  Done. The program starts now.", flush=True)
    subprocess.Popen([str(ROOT / "launcher/pythonw.exe"), str(ROOT / "launcher/launcher.py")], close_fds=True, cwd=os.environ["SystemRoot"])
    return 0


def put_launcher() -> None:
    """The launcher has its own small Python, so it works when a version is broken. Files that are the same are left alone."""
    folder = ROOT / "launcher"
    folder.mkdir(exist_ok=True)
    (HERE / "launcher._pth").write_text(f"{PYTHON}.zip\n.\n", "ascii")
    pairs = [(file, folder / file.name) for name in RUNTIME for file in sorted((HERE / "python").glob(name))]
    pairs += [(HERE / "launcher.py", folder / "launcher.py"), (HERE / "launcher._pth", folder / f"{PYTHON}._pth")]
    for source, target in pairs:
        if target.exists() and filecmp.cmp(source, target, shallow=False):
            continue
        fresh = target.with_name(target.name + ".new")
        shutil.copyfile(source, fresh)
        for left in range(launcher.TRIAL, -1, -1):      # an earlier launcher may still be watching a start
            try:
                os.replace(fresh, target)
                break
            except PermissionError:
                if not left:
                    raise
                time.sleep(1)


def register(registry, version: str) -> None:
    """The entry in Windows' list of installed apps."""
    size = sum(f.stat().st_size for f in HERE.rglob("*") if f.is_file())
    values = {"DisplayName": NAME, "DisplayVersion": version, "DisplayIcon": str(ROOT / "icon.ico"), "Publisher": NAME,
              "InstallLocation": str(ROOT), "InstallDate": date.today().strftime("%Y%m%d"),
              "UninstallString": f'"{ROOT / "launcher/pythonw.exe"}" "{ROOT / "launcher/launcher.py"}" --uninstall'}
    with winreg.CreateKey(registry, launcher.KEY) as key:
        for name, value in values.items():
            winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)
        for name, number in (("EstimatedSize", size // 1024), ("NoModify", 1), ("NoRepair", 1)):
            winreg.SetValueEx(key, name, 0, winreg.REG_DWORD, number)


@contextlib.contextmanager
def test_registry(file: Path):
    """A registry in a file of its own, for tests."""
    handle, all_access = ctypes.c_void_p(), 0xF003F
    if error := ctypes.windll.advapi32.RegLoadAppKeyW(str(file), ctypes.byref(handle), all_access, 0, 0):
        raise ctypes.WinError(error)
    try:
        yield handle.value
    finally:
        winreg.CloseKey(handle.value)


# --- Windows shortcuts. Not through WScript.Shell: it loses letters that are not in the PC's code page, such as a Hindi user name -

def shortcut(file: Path, target: Path, arguments: str, icon: Path | None, about: str) -> None:
    ole = ctypes.OleDLL("ole32")
    ole.CoInitialize(None)
    link, disk = ctypes.c_void_p(), ctypes.c_void_p()
    in_process = 1
    ole.CoCreateInstance(_id("00021401-0000-0000-C000-000000000046"), None, in_process, _id("000214F9-0000-0000-C000-000000000046"), ctypes.byref(link))
    try:
        text, number = ctypes.c_wchar_p, ctypes.c_int
        _call(link, 20, (text,), str(target))                    # SetPath
        _call(link, 11, (text,), arguments)                      # SetArguments
        _call(link, 7, (text,), about)                           # SetDescription
        if icon:
            _call(link, 17, (text, number), str(icon), 0)        # SetIconLocation
        _call(link, 0, (ctypes.c_void_p, ctypes.c_void_p), _id("0000010B-0000-0000-C000-000000000046"), ctypes.byref(disk))      # to IPersistFile
        try:
            _call(disk, 6, (text, number), str(file), 1)         # Save
        finally:
            _call(disk, 2, ())
    finally:
        _call(link, 2, ())                                       # Release


def _call(thing: ctypes.c_void_p, number: int, types: tuple, *values) -> None:
    table = ctypes.cast(thing, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    release = number == 2
    ctypes.WINFUNCTYPE(ctypes.c_ulong if release else ctypes.HRESULT, ctypes.c_void_p, *types)(table[number])(thing, *values)


def _id(text: str):
    return ctypes.create_string_buffer(uuid.UUID(text).bytes_le, 16)


def known_folder(name: str) -> Path:
    """Windows is asked, because OneDrive may have moved the desktop."""
    out = ctypes.c_wchar_p()
    ctypes.OleDLL("shell32").SHGetKnownFolderPath(_id(name), 0, None, ctypes.byref(out))
    try:
        return Path(out.value)
    finally:
        ctypes.windll.ole32.CoTaskMemFree(out)


def _numbers(version: str) -> list[int]:
    return [int(n) for n in version.split(".")]


if __name__ == "__main__":
    sys.exit(main())
