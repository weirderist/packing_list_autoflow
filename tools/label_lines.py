"""Literal labels of the sample lines, for training: data/samples/lines.txt (private), `sheet|index|kind|text`.
`python -m tools.label_lines draft` builds the plausible spellings of every carton line from the answer key, lets the ready-made
recogniser choose, and writes a draft. `python -m tools.label_lines sheets` draws crop + label contact sheets to check by eye.
Alphabet: 0-9 A-Z - / x = . , " ( ) : space. Every arrow or dash is "-", a ditto mark is one ", a space only where no sign stands."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from packflow.reader.lines import Line, find_lines
from packflow.reader.prepare import load, straighten
from tools.truth import KEY, LINE

LABELS = KEY.parent / "lines.txt"
OUT = Path("data/work/labels")
ARROWS = {f"s{i:02}" for i in (0, *range(4, 16), 19, 21, 22, 24, 25, 26, 27)}      # sheets written with arrows between the values


def load_labels() -> dict[str, list[tuple[str, str]]]:
    """Per sheet the (kind, text) of every line, in the order of find_lines()."""
    out: dict[str, list[tuple[str, str]]] = {}
    for row in LABELS.read_text(encoding="utf-8").splitlines():
        if row and not row.startswith("#"):
            sheet, index, kind, text = row.split("|")
            assert int(index) == len(out.setdefault(sheet, [])), row
            out[sheet].append((kind, text))
    return out


def sheet_lines(name: str) -> list[Line]:
    return find_lines(straighten(load(KEY.parent / "photos" / f"{name}.jpg")))


def ctc_score(logp: np.ndarray, text: list[int]) -> float:
    """Log probability of a text under CTC. logp: time x characters, 0 = blank."""
    s = np.zeros(2 * len(text) + 1, int)
    s[1::2] = text
    a = np.full(len(s), -1e9)
    a[0], a[1] = logp[0, 0], logp[0, s[1]]
    skip = np.r_[False, False, (s[2:] != 0) & (s[2:] != s[:-2])]
    for t in range(1, len(logp)):
        b = np.logaddexp(a, np.r_[-1e9, a[:-1]])
        b = np.where(skip, np.logaddexp(b, np.r_[-1e9, -1e9, a[:-2]]), b)
        a = b + logp[t, s]
    return float(np.logaddexp(a[-1], a[-2]))


def spellings(row: tuple, above: str, arrows: bool) -> list[list[str]]:
    """The choices for each part of a line, in order; the first choice of each is the most likely."""
    a, b, size, n, p, t, w1, w2, _ = row
    sep = ["-"] if arrows else ["=", "-"]
    real = above if size == '"' else size
    def weight(w: str) -> list[str]:
        whole, part = w.split(".")
        return [f"{whole}{dot}{x}" for x in dict.fromkeys((part, part[:2], part[0])) for dot in (".", "")]
    cartons = [a] if not b else [f"{a} TO {b}", f"{a}T{b}", f"{a}-{b}", f"{a},{b}", f"{a} {b}"] if arrows else [f"{a}-{b}", f"{a},{b}", f"{a} {b}"]
    return [cartons, ["-", " "], ['"', real] if size == '"' else [real, real.replace("/", "")], ["-", " "], [f"{n}x"], [p, p.zfill(2)],
            sep, [t, t.zfill(2)], sep + [" "], weight(w1), [" "] if arrows else ["-", " "], weight(w2)]


def choose(parts: list[list[str]], score) -> str:
    """Tries every choice of one part while the others stay."""
    pick = [p[0] for p in parts]
    for i, options in enumerate(parts):
        if len(options) > 1:
            pick[i] = max(options, key=lambda o: score("".join(pick[:i] + [o] + pick[i + 1:])) - 0.5 * options.index(o))
    return "".join(pick)


def draft() -> None:
    from tools.measure_reader import MODELS, Recogniser
    model = Recogniser(MODELS / "en_PP-OCRv5_mobile_rec_onnx")
    code = {c: i for i, c in enumerate(model.chars)}
    rows: dict[str, list[tuple]] = {}
    heads: dict[str, list[str]] = {}
    for line in KEY.read_text(encoding="utf-8").splitlines():
        if line.startswith("="):
            parts = [p.strip() for p in line[1:].split("|")]
            rows[parts[0]], heads[parts[0]] = [], parts
        elif m := LINE.match(line):
            rows[list(rows)[-1]].append(m.groups())
    out = ["# sheet|index|kind|text, as written; see tools/label_lines.py"]
    for name in rows:
        above = ""
        lines = sheet_lines(name)
        cartons = [x for x in lines if x.kind == "carton"]
        logs = [model.log_probs(x.crop) for x in cartons]
        texts = []
        for row, logp in zip(rows[name], logs):
            texts.append(choose(spellings(row, above, name in ARROWS), lambda text: ctc_score(logp, [code[c] for c in text])))
            above = above if row[2] == '"' else row[2]
        texts = iter(texts)
        for i, x in enumerate(lines):
            text = next(texts) if x.kind == "carton" else heads[name][6] if x.kind == "total" else model.read(x.crop).upper()
            out.append(f"{name}|{i}|{x.kind}|{text}")
        print(name, len(lines), flush=True)
    LABELS.write_text("\n".join(out) + "\n", encoding="utf-8")


def contact_sheets(names: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    for name in names or labels:
        strips = []
        for i, (x, (kind, text)) in enumerate(zip(sheet_lines(name), labels[name], strict=True)):
            assert x.kind == kind
            s = min(1, 50 / x.crop.shape[0], 1200 / x.crop.shape[1])
            crop = cv2.resize(x.crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            strip = np.full((78, 1210), 255, np.uint8)
            strip[:crop.shape[0], :crop.shape[1]] = crop
            cv2.putText(strip, f"{i}  {text}", (4, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 0, 2)
            strip[-1] = 0
            strips.append(strip)
        cv2.imwrite(str(OUT / f"{name}.png"), np.vstack(strips))


if __name__ == "__main__":
    draft() if sys.argv[1] == "draft" else contact_sheets(sys.argv[2:])
