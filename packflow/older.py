"""Windows 7. The same program runs there with Python 3.8 and a browser of its own (packaging/build.py --windows-7), and with a new Python everywhere else.
Here is what newer Pythons have and 3.8 has not, and what an old Windows needs before the program starts."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import BinaryIO, Iterator, Sequence


def together(a: Sequence, b: Sequence) -> Iterator[tuple]:
    """zip(a, b, strict=True): a value too many or too few is an error, never left out in silence."""
    if len(a) != len(b):
        raise ValueError(f"{len(a)} and {len(b)} values do not belong together")
    return zip(a, b)


def without_start(text: str, start: str) -> str:
    return text[len(start):] if start and text.startswith(start) else text


def without_end(text: str, end: str) -> str:
    return text[:-len(end)] if end and text.endswith(end) else text


def sha256(file: BinaryIO) -> str:
    """Of a file that is open for reading, without taking all of it into memory."""
    sum_ = hashlib.sha256()
    while part := file.read(1 << 20):
        sum_.update(part)
    return sum_.hexdigest()


def edition() -> str:
    """"-Windows-7" in the package for Windows 7, otherwise nothing. An update must be of the same kind."""
    return "-Windows-7" if own_browser() else ""


def own_browser() -> str:
    """The browser inside the package for Windows 7: new versions of Chrome and Edge do not run there. Otherwise nothing: the PC's own is used."""
    app = Path(__file__).absolute().parent.parent            # versions/1.2.3/app
    browser = app.parent / "browser/chrome.exe"
    return str(browser) if app.name == "app" and browser.is_file() else ""


def prepare() -> None:
    """Before anything else runs."""
    if not own_browser():
        return
    if sys.getwindowsversion()[:2] < (6, 3):
        os.environ["NODE_SKIP_PLATFORM_CHECK"] = "1"         # the browser control runs on Windows 7, but asks for a newer one
    certificates = Path(own_browser()).with_name("certificates.pem")
    if certificates.is_file():                               # an old Windows does not know who signs the web sites of today
        os.environ.setdefault("SSL_CERT_FILE", str(certificates))
