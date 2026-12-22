"""Shows what the reader makes of a photo, next to the answer key if the photo has one.
`python -m tools.read_photo data/samples/photos/s23.jpg [--one]`     --one: allow a single recogniser (development only)
`python -m tools.read_photo --labels`                                parser alone, on the hand-made labels of all samples (numbers only)
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

os.environ.setdefault("PACKFLOW_HOME", "data/work/app")

from packflow.checks import cartons_of, check, kg
from packflow.reader.parse import FIELDS, Written, parse
from packflow.sheet import Row, Sheet
from tools.truth import KEY, load

HEADS = ("style", "order", "article", "colour", "ship", "total")


def values(row: Row) -> tuple:
    """Gross is the larger weight, so that a line the writer turned round compares equal."""
    v = [getattr(row, f) for f in FIELDS]
    return *v[:6], max(v[6:]), min(v[6:])


def shown(row: Row) -> str:
    return f"{cartons_of(row):17} {row.size:6} {row.cartons:3} x {row.pieces:<3} = {row.total:<5} {kg(row.gross):>7} {kg(row.net):>7}"


def differences(sheet: Sheet, key: Sheet) -> list[str]:
    """What differs in the numbers that go into the ERP. Style and colour are only words to compare by eye."""
    out = [name for name in ("order", "article", "total") if getattr(sheet, name) != getattr(key, name)]
    if sheet.ship and sheet.ship != key.ship:
        out.append("ship")
    if len(sheet.rows) != len(key.rows):
        out.append(f"{len(sheet.rows)} lines, not {len(key.rows)}")
    return out + [f"line {i + 1}" for i, (a, b) in enumerate(zip(sheet.rows, key.rows)) if values(a) != values(b)]


def doubts(sheet: Sheet) -> list[str]:
    return sheet.doubts + [f"line {i + 1}: {name}" for i, r in enumerate(sheet.rows) for name in r.doubts]


def show(path: Path, one: bool) -> None:
    from packflow.reader import read_photo
    reading = read_photo(path, development=one)
    if reading.retake or not reading.sheet:
        print("New photo needed:", reading.retake)
        return
    sheet, key = reading.sheet, load().get(path.stem) if KEY.exists() else None
    for name in HEADS:
        right = f"   key: {getattr(key, name)}" if key and getattr(key, name) != getattr(sheet, name) else ""
        print(f"{name:8} {getattr(sheet, name)}{right}")
    for i, row in enumerate(sheet.rows):
        other = key.rows[i] if key and i < len(key.rows) else None
        print(shown(row), f"  key: {shown(other)}" if other and values(other) != values(row) else "", *row.doubts and ["  unclear:", ", ".join(row.doubts)])
    print("page:", reading.page)
    for problem in check(sheet):
        print("-", problem.text)


def labels() -> None:
    lines: dict[str, list[Written]] = {}
    for line in (KEY.parent / "lines.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            name, _, kind, text = line.split("|", 3)
            lines.setdefault(name, []).append(Written(kind, text, (1.0,) * len(text)))
    keys, exact, wrong, passed = load(), 0, 0, 0
    word = lambda s: re.sub(r"[^A-Z0-9]", "", s.upper()).replace("5", "S")
    for name, written in lines.items():
        sheet, key = parse(written).sheet, keys[name]
        differ, unsure = differences(sheet, key), doubts(sheet)
        exact += not differ and not unsure
        wrong += bool(differ) and not unsure
        passed += not check(sheet)
        notes = [x for x in ("style", "colour") if word(getattr(sheet, x)) != word(getattr(key, x))]
        print(name, "exact" if not differ and not unsure else "WRONG" if not unsure else "doubt", "| differs:", ", ".join(differ) or "-",
              "| doubts:", ", ".join(unsure) or "-", "| other words:", ", ".join(notes) or "-")
    print(f"{exact} of {len(lines)} exact, {wrong} wrong without a doubt, {passed} pass all checks")


if __name__ == "__main__":
    if "--labels" in sys.argv:
        labels()
    else:
        for arg in sys.argv[1:]:
            if not arg.startswith("--"):
                show(Path(arg), "--one" in sys.argv)
