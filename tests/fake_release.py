"""For the tests of updating and installing: tiny versions of the program that really run, and a release server on this PC."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).absolute().parent.parent
sys.path.append(str(ROOT / "packaging"))
import launcher  # noqa: E402, F401
import sign  # noqa: E402

KEY = b"a key only for tests, 32 bytes.."
PUBLIC = sign.public_key(KEY).hex()
STARTS = {"good": "from . import real_update\nreal_update.started_well()\ntime.sleep(0.5)", "crash": "sys.exit(3)", "hang": "time.sleep(60)"}


def make_version(folder: Path, version: str, start: str = "good", self_test: str = "") -> Path:
    """A folder like versions\\1.2.3. Its program writes how it was started into started.txt of the program folder."""
    base, python, app = Path(sys.base_prefix), folder / "python", folder / "app/packflow"
    python.mkdir(parents=True)
    app.mkdir(parents=True)
    for name in ("python.exe", "pythonw.exe", "python314.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
        shutil.copyfile(base / name, python / name)
    (python / "python314._pth").write_text(f"{base / 'Lib'}\n{base / 'DLLs'}\n..\\app\n", "utf-8")
    (app / "__init__.py").write_text(f'__version__ = "{version}"\n')
    (app / "update.py").write_text(f"import sys\nprint({self_test!r})\nsys.exit({int(bool(self_test))})\n")
    shutil.copyfile(ROOT / "packflow/update.py", app / "real_update.py")
    shutil.copyfile(ROOT / "packflow/older.py", app / "older.py")
    (app / "__main__.py").write_text(
        "import os, sys, time\nfrom pathlib import Path\nfrom . import __version__\n"
        "with open(Path(__file__).parents[4] / 'started.txt', 'a') as out:\n"
        f"    out.write(' '.join([__version__, *sys.argv[1:], os.environ.get('PACKFLOW_KEY', '')]).strip() + '\\n')\n{STARTS[start]}\n")
    return folder


def pack(folder: Path, file: Path) -> bytes:
    with zipfile.ZipFile(file, "w") as archive:
        for path in folder.rglob("*"):
            archive.write(path, path.relative_to(folder))
    return file.read_bytes()


class ReleaseServer:
    """Answers like GitHub. `cut` ends the first answers after so many bytes; `resume` False ignores Range."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.asked: list[tuple[str, str]] = []
        self.cut: list[int] = []
        self.resume = True
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def do_GET(self) -> None:
                outer.asked.append((self.path, self.headers.get("Range", "")))
                data = outer.files.get(self.path)
                if data is None:
                    return self.send_error(404)
                start = int(self.headers["Range"][6:-1]) if outer.resume and "Range" in self.headers else 0
                self.send_response(206 if start else 200)
                if start:
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                self.send_header("Content-Length", str(len(data) - start))
                self.end_headers()
                end = start + outer.cut.pop(0) if outer.cut and self.path.endswith(".zip") else len(data)
                try:
                    self.wfile.write(data[start:end])
                except OSError:
                    pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, args=(0.05,), daemon=True).start()

    def publish(self, version: str, data: bytes, key: bytes = KEY, **changes) -> None:
        name = f"PackingListAutoflow-{version}.zip"
        offer = {"version": version, "file": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "unpacked": len(data), **changes}
        text = json.dumps(offer)
        self.files["/releases/latest/download/update.json"] = json.dumps({"release": text, "signature": sign.sign(key, text.encode()).hex()}).encode()
        self.files[f"/releases/download/v{version}/{name}"] = data

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
