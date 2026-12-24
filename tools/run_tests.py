"""All tests, in parts that run at the same time:  python -m tools.run_tests

The slow ones drive a real browser. Every test runs in exactly one part: the first part takes whatever the others do not name.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time

ERP = {"colour": "colour or another_size or box_size", "save": "pressed_once and embed", "save2": "pressed_once and not embed", "enter": "entered_exactly or practice_never or slow_or_long",
       "fit": "do_not_fit or person_can_confirm or another_order", "looks": "looked_up or looked_at", "window": "somebody_closes or says_what_it_is", "login": "taken_over or about_passwords or signs_in or signs_out or wrong_password or unreachable"}
SLOW = [["record_erp"], ["whole_batch"], ["update_page"], ["page", "phones"], ["update", "packaging"], ["reader_prepare", "reader_habits"], ["reader_decode", "reader_join", "reader_parse"]]
PARTS = [
    ["tests", *(f"--ignore=tests/test_{name}.py" for part in [["erp"], *SLOW] for name in part)],
    *(["tests/test_erp.py", "-k", names] for names in ERP.values()),
    ["tests/test_erp.py", "-k", "not (" + " or ".join(f"({names})" for names in ERP.values()) + ")"],
    *([f"tests/test_{name}.py" for name in part] for part in SLOW),
]
AT_ONCE = max(2, min(5, (os.cpu_count() or 4) // 2))


def main() -> int:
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
            time.sleep(0.2)
    print(f"{'FAILED' if failed else 'All passed'} in {time.monotonic() - start:.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
