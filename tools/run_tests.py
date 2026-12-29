"""All tests, in parts that run at the same time:  python -m tools.run_tests

The slow ones drive a real browser. Every test runs in exactly one part: the first part takes whatever the others do not name.
"""
from __future__ import annotations

import ctypes
import getpass
import os
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes

ERP = {"colour": "colour or another_size or box_size", "save": "pressed_once and embed", "save2": "pressed_once and not embed", "enter": "entered_exactly or practice_never or slow_or_long",
       "fit": "do_not_fit or person_can_confirm or another_order", "looks": "looked_up or looked_at", "window": "somebody_closes or says_what_it_is", "login": "taken_over or about_passwords or signs_in or signs_out or wrong_password or unreachable"}
LINE = ["before_save", "at_save or signing_in", "goes_on or hold_up or found_later or serves_the_next or waits_for"]                  # the line to the ERP breaks: these wait a lot
PAGE = "asked or answered or skipped or clear or cut_off or queue or without_lines"
SLOW = [["whole_batch"], ["engine", "server", "correct"], ["reader_prepare", "reader_habits"], ["update_page"], ["update", "packaging"], ["record_erp"],
        ["reader_decode", "reader_join", "reader_parse"]]
# The longest first, so that no long one is left alone at the end.
of_erp = lambda key: ["tests/test_erp.py", "-k", ERP[key]]
of_files = lambda names: [f"tests/test_{name}.py" for name in names]
PARTS = [
    of_erp("colour"),
    ["tests/test_erp.py", "-k", "not (" + " or ".join(f"({names})" for names in ERP.values()) + ")"],
    of_files(SLOW[0]), of_erp("fit"), of_erp("login"),
    *(["tests/test_network.py", "-k", names] for names in LINE),
    ["tests/test_network.py", "-k", "not (" + " or ".join(LINE) + ")"],
    ["tests", *(f"--ignore=tests/test_{name}.py" for part in [["erp", "network", "page", "phones"], *SLOW] for name in part)],
    ["tests/test_page.py", "-k", PAGE],
    ["tests/test_page.py", "tests/test_phones.py", "-k", f"not (test_page and ({PAGE}))"],
    *(of_erp(key) for key in ERP if key not in ("colour", "fit", "login")),
    *map(of_files, SLOW[1:]),
]
AT_ONCE = max(2, min(4, (os.cpu_count() or 4) // 2))      # with 6 the owner's laptop gets hot and short of memory (26 Dec), with 7 tests with a time limit fail

TOO_MANY = 3              # wrong Windows passwords, see failed_logins


def failed_logins() -> int:
    """How often somebody or something just gave Windows a wrong password for this account. After ten the account is locked: so our tests did it 99 times until 27 December 2026."""
    class Account(ctypes.Structure):
        _fields_ = [(f"text{i}", ctypes.c_void_p) for i in range(2)] + [("age", wintypes.DWORD), ("kind", wintypes.DWORD)] + [(f"more{i}", ctypes.c_void_p) for i in range(2)] \
            + [("flags", wintypes.DWORD), ("script", ctypes.c_void_p), ("rights", wintypes.DWORD)] + [(f"other{i}", ctypes.c_void_p) for i in range(4)] \
            + [(f"number{i}", wintypes.DWORD) for i in range(5)] + [("hours", ctypes.c_void_p), ("failed", wintypes.DWORD)]
    windows, found = ctypes.WinDLL("netapi32"), ctypes.c_void_p()
    if windows.NetUserGetInfo(None, ctypes.c_wchar_p(getpass.getuser()), 3, ctypes.byref(found)):
        return 0                                          # an account of a company network: Windows does not say
    try:
        return Account.from_address(found.value).failed
    finally:
        windows.NetApiBufferFree(found)


def main() -> int:
    sys.stdout.reconfigure(errors="replace")              # a sign that this console does not know must not end the run and hide why a part failed
    start, waiting, running, failed = time.monotonic(), list(PARTS), [], 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        while waiting or running:
            while waiting and len(running) < AT_ONCE:
                part, log = waiting.pop(0), tempfile.TemporaryFile(dir=folder)
                command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={folder}/{len(waiting)}", *part]
                running.append((part, log, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)))
            for item in [r for r in running if r[2].poll() is not None]:
                running.remove(item)
                part, log, done = item
                log.seek(0)
                text = log.read().decode("utf-8", "replace").strip()
                failed += done.returncode != 0
                print(" ".join(part)[:90], "->", text if done.returncode else text.splitlines()[-1], flush=True)
                log.close()
            if failed_logins() >= TOO_MANY:
                for _, _, process in running:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
                print(f"STOPPED: Windows counts {failed_logins()} wrong passwords for this account and locks it after ten. Look for what gives them, do not start again before.")
                return 1
            time.sleep(0.2)
    print(f"{'FAILED' if failed else 'All passed'} in {time.monotonic() - start:.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
