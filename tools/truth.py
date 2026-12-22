"""Loads the private answer key (data/samples/truth.txt). `python -m tools.truth` checks it against the rules."""
from __future__ import annotations

import re
from pathlib import Path

from packflow.checks import check
from packflow.sheet import Row, Sheet

KEY = Path("data/samples/truth.txt")
LINE = re.compile(r'(\d+)(?:-(\d+))? (\S+) (\d+)x(\d+) (\d+) ([\d.]+) ([\d.]+)( \?)?$')


def load(path: Path = KEY) -> dict[str, Sheet]:
    sheets: dict[str, Sheet] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("="):
            name, style, order, article, colour, ship, total, weights = [p.strip() for p in line[1:].split("|")]
            sheet = sheets[name] = Sheet(style, order, article, colour, ship, int(total))
        elif line and not line.startswith("#"):
            m = LINE.match(line)
            assert m, line
            a, b, size, n, p, t, w1, w2, hard = m.groups()
            size = sheet.rows[-1].size if size == '"' else size
            g, k = round(float(w1) * 1000), round(float(w2) * 1000)
            if weights == "NG":
                g, k = k, g
            sheet.rows.append(Row(int(a), int(b or a), size, int(n), int(p), int(t), g, k))
    return sheets


if __name__ == "__main__":
    sheets = load()
    rows = sum(len(s.rows) for s in sheets.values())
    print(len(sheets), "sheets,", rows, "lines,", sum(s.total for s in sheets.values()), "pieces")
    for name, s in sheets.items():
        for p in check(s):
            print(name, p.code, "|", p.text)
