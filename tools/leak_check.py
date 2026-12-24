"""Refuses a commit that contains private data. The words come from files that are themselves never committed."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BANNED_FILES = re.compile(r"(^|/)(data|notes|inbox)/|(^|/)CLAUDE(\.local)?\.md$|\.(jpe?g|heic|mp4|db|env)$|(^|/)\.env", re.I)
PART = r"(?:25[0-5]|2[0-4]\d|[01]?\d?\d)"         # 0 to 255: a version number like 10.0.99999.0 is no address
PRIVATE_IP = re.compile(rf"\b(?:192\.168|10\.{PART}|172\.(?:1[6-9]|2\d|3[01]))\.{PART}\.{PART}\b")


def private_words(root: Path = ROOT) -> set[str]:
    words: set[str] = set()
    key = root / "data/samples/truth.txt"
    if key.exists():
        for line in key.read_text(encoding="utf-8").splitlines():
            if line.startswith("="):
                words.update(p.strip() for p in line[1:].split("|")[1:4])
    extra = root / "data/private_words.txt"
    if extra.exists():
        words.update(w.strip() for w in extra.read_text(encoding="utf-8").splitlines())
    return {w.lower() for w in words if len(w) >= 4}


def git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout


def main(root: Path = ROOT) -> int:
    words, bad = private_words(root), []
    if not words:
        bad.append("the private word list is missing (data/samples/truth.txt), so nothing can be checked")
    for name in git(root, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").decode().split("\0"):
        if not name:
            continue
        if BANNED_FILES.search(name):
            bad.append(f"{name}: this kind of file is private")
            continue
        text = git(root, "show", f":{name}").decode("utf-8", "ignore").lower()
        bad += [f"{name}: contains a private value ({w[:3]}...)" for w in words if w in text]
        if PRIVATE_IP.search(text):
            bad.append(f"{name}: contains an office network address")
    for line in bad:
        print("leak check:", line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
