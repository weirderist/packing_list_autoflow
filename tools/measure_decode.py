"""Measures packflow/reader/decode.py against the present way (best text, parse, join). Prints numbers only, no values from the sheets.
`python -m tools.measure_decode real [sheets|writer|public]`      real sheets, each read by models that never saw it (data/work/folds, folds_b)
Instead of sheets|writer|public: a folder with one NAME.pkl per sheet, a list of (kind, A, B), A and B = (table, text, confidence), read by models
that never saw these sheets. Their labels are in data/samples/lines2.txt and lines3.txt.
`python -m tools.measure_decode stages SECONDS SEED FOLDER`       made-up pages for so long, read in stages as the program does it; the results are
                                                                  added to data/work/decode. The lists hold (kind, {way: table}), way = look and
                                                                  reader: 1A 1B 2A .. 7B, and the bigger pair 1N 1M .. 7M
`python -m tools.measure_decode summary FOLDER`                   what came of all pages that were read in stages
A made-up page is put together from pieces of the tables of held-out lines. The same written sign gives A's piece and B's piece, so a mistake that
both readers make on a sign stays shared. A page takes its signs from one sheet, and often only a few pictures of each digit, so that one
misread shape comes back all over the page, as with a real hand. In half of the pages signs that a reader got wrong are taken more often."""
from __future__ import annotations

import ctypes
import os
import pickle
import random
import re
import sys
import time
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from packflow.checks import check
from packflow.correct import ABOUT_LINES
from packflow.reader import decode as D
from packflow.reader import recognise, recognise_b
from packflow.reader.join import join, row_sources
from packflow.reader.over import doubt
from packflow.reader.parse import FIELDS, Written, parse
from packflow.reader.stages import each_stage
from packflow.reader.recognise import ALPHABET
from packflow.sheet import Row, Sheet
from tools.label_lines import load_labels, sheet_lines
from tools.read_photo import values
from tools.truth import load as load_truth

KEEP = Path("data/work/decode")
READERS = {"A": (Path("data/work/folds"), recognise.Recogniser, recognise.decode),
           "B": (Path("data/work/folds_b"), recognise_b.RecogniserB, recognise_b.decode)}
CODE = {c: i + 1 for i, c in enumerate(ALPHABET)}


# --- tables of the held-out sheets

def held_out(fold: str) -> list[str]:
    """As the training itself wrote it down. The public model has seen no sheet at all."""
    if fold == "public":
        return sorted(load_labels())
    log = (READERS["A"][0] / f"{fold}.txt").read_text(encoding="utf-8")
    return re.findall(r"s\d\d", re.findall(r"held out:(.*?)\|", log)[-1])


def folds(scheme: str) -> list[str]:
    names = ["public"] if scheme == "public" else [f"sheets{k}" for k in range(5)] if scheme == "sheets" else [f"writer{w}" for w in "ABC"]
    return [f for f in names if all((folder / f"{f}.onnx").exists() for folder, _, _ in READERS.values())]


def crops(sheet: str) -> list[tuple[str, np.ndarray]]:
    code = [Path("packflow/reader", n).read_text(encoding="utf-8") for n in ("lines.py", "prepare.py")]
    file = KEEP / f"crops_{sheet}.pkl"
    if file.exists():
        old, found = pickle.loads(file.read_bytes())
        if old == code:
            return found
    found = [(x.kind, x.crop) for x in sheet_lines(sheet)]
    file.write_bytes(pickle.dumps((code, found)))
    return found


def tables(who: str, fold: str) -> dict[str, list[np.ndarray]]:
    """Sheet -> the table of every line, from the model of that fold."""
    folder, Model, _ = READERS[who]
    model, file = folder / f"{fold}.onnx", KEEP / f"tables_{who}_{fold}.pkl"
    stamp = model.stat().st_mtime_ns, model.stat().st_size
    if file.exists():
        old, found = pickle.loads(file.read_bytes())
        if old == stamp:
            return found
    reader = Model(model)
    found = {s: [reader.probabilities(crop).astype(np.float32) for _, crop in crops(s)] for s in held_out(fold)}
    file.write_bytes(pickle.dumps((stamp, found)))
    return found


# --- real sheets

def same(got: Sheet, truth: Sheet) -> bool:
    """Everything that goes into the ERP is as written."""
    return (got.order, got.article, got.total) == (truth.order, truth.article, truth.total) and (not got.ship or got.ship == truth.ship) and (
        [values(r) for r in got.rows] == [values(r) for r in truth.rows])


def typed(sheet: Sheet) -> list[tuple]:
    """What is typed into the ERP for each line. It works out the pieces of a line itself, so a line total that the writer got wrong does no harm."""
    return [(r.first, r.last, r.size, r.cartons, r.pieces, r.gross, r.net) for r in sheet.rows]


def real(scheme: str) -> None:
    labels, truth = load_labels(), load_truth()
    sums = {"now": Counter(), "decoder": Counter()}
    alone = defaultdict(Counter)
    seconds = []
    for fold in folds(scheme):
        both = {who: tables(who, fold) for who in READERS}
        for sheet in held_out(fold):
            kinds = [k for k, _ in labels[sheet]]
            slip = bool(check(truth[sheet]))
            old, new = [], []
            for who, (_, _, best) in READERS.items():
                lines = [Written(k, t.text, tuple(t.confidence)) for k, p in zip(kinds, both[who][sheet], strict=True) for t in [best(p)]]
                old.append(parse(lines))
                start = time.perf_counter()
                new.append(D.decode_page(lines, both[who][sheet]))
                seconds.append(time.perf_counter() - start)
                for way, page in (("now", old[-1]), ("decoder", new[-1])):
                    good = not check(page.sheet)
                    alone[way, who]["complete"] += good
                    alone[way, who]["WRONG"] += good and not same(page.sheet, truth[sheet])
            word = {}
            for way, pages in (("now", old), ("decoder", new)):
                sheet_ = join(pages)
                problems = check(sheet_)
                n = sums[way]
                n["sheets"] += 1
                n["accepted"] += not problems
                n["WRONG"] += not problems and not same(sheet_, truth[sheet])
                n["slips accepted"] += slip and not problems
                rows = {p.row for p in problems if p.row is not None}
                word[way] = "accepted" if not problems else f"{len(rows)} of {len(sheet_.rows)} lines, {sum(p.row is None for p in problems)} other"
                for r, t in zip(sheet_.rows, truth[sheet].rows):
                    n["lines"] += 1
                    n["clean lines"] += not r.doubts and values(r) == values(t)
                    n["clean lines WRONG"] += not r.doubts and values(r) != values(t)
            print(f"  {fold:8} {sheet} {'slip' if slip else '    '} now: {word['now']:28} decoder: {word['decoder']}")
    for way, n in sums.items():
        print(f"{way:8}", dict(n), "| one reader alone:", {who: dict(alone[way, who]) for who in READERS})
    if seconds:
        print(f"decoder: {np.mean(seconds):.2f} s for one reader's page, slowest {max(seconds):.2f} s")


# --- pieces of real tables

@dataclass(eq=False)
class Sign:
    char: str
    where: str                      # "left", "right" of the x, or "weight"
    sheet: str
    parts: dict[str, np.ndarray]    # reader -> steps x classes
    bad: bool                       # one of the readers would read it wrong


@dataclass
class Pattern:
    """How a real line was laid out: its text and the signs of it."""
    sheet: str
    text: str
    signs: list[Sign]
    spans: dict[str, tuple[int, int]]


def places(prob: np.ndarray, text: str) -> list[tuple[int, int]] | None:
    """First and last step of each sign on the best path that spells the text."""
    s = np.zeros(2 * len(text) + 1, int)
    s[1::2] = [CODE[c] for c in text]
    if len(prob) < len(text) + 1:
        return None
    logp = np.log(prob + 1e-9)[:, s]
    skip = np.r_[False, False, (s[2:] != 0) & (s[2:] != s[:-2])]
    a = np.full(len(s), -1e9)
    a[:2] = logp[0, :2]
    back = np.zeros((len(prob), len(s)), int)
    for t in range(1, len(prob)):
        came = np.stack([a, np.r_[-1e9, a[:-1]], np.where(skip, np.r_[-1e9, -1e9, a[:-2]], -1e9)])
        back[t] = came.argmax(0)
        a = came.max(0) + logp[t]
    k = len(s) - 1 if a[-1] > a[-2] else len(s) - 2
    if a[k] < -1e8:
        return None
    path = [k]
    for t in range(len(prob) - 1, 0, -1):
        k -= back[t, k]
        path.append(k)
    path = np.array(path[::-1])
    return [(int(np.flatnonzero(path == i)[0]), int(np.flatnonzero(path == i)[-1])) for i in range(1, len(s), 2)]


LAYOUT = re.compile(r'(?P<first>\d+)(?:(?P<to>[ \-,]| TO |TO|T)(?P<last>\d+))?[ \-]+(?P<size>"|\d\d/?\d\d|\d\d)[ \-]+(?P<cartons>\d+)x(?P<pieces>\d+)'
                    r'(?:[ \-=]+(?P<total>\d+))?[ \-=]+(?P<one>\d+(?:\.\d+)?)[ \-=]+(?P<two>\d+(?:\.\d+)?)$')


def held_out_lines(scheme: str):
    """Sheet, its labels, and the tables of both readers."""
    if not Path(scheme).is_dir():
        labels = load_labels()
        for fold in folds(scheme):
            both = {who: tables(who, fold) for who in READERS}
            for sheet in held_out(fold):
                yield sheet, labels[sheet], {who: both[who][sheet] for who in READERS}
        return
    labels = defaultdict(list)
    for name in ("lines2.txt", "lines3.txt"):
        for row in Path("data/samples", name).read_text(encoding="utf-8").splitlines():
            if row and not row.startswith("#"):
                sheet, _, kind, text = row.split("|")
                labels[sheet].append((kind, text))
    more = Path(scheme) / "lines.txt"                                       # the texts of lines that nobody could read exactly, from their true values
    for sheet, i, kind, text in (r.split("|") for r in more.read_text(encoding="utf-8").splitlines()) if more.exists() else ():
        at = int(i) + sum(k not in ("carton", "total") for k, _ in labels[sheet])
        assert labels[sheet][at] == (kind, ""), (sheet, i)
        labels[sheet][at] = kind, text
    for file in sorted(Path(scheme).glob("*.pkl")):
        rows = [r for r in pickle.loads(file.read_bytes()) if r[0] in ("carton", "total")]
        known = [(k, t) for k, t in labels[file.stem] if k in ("carton", "total")]
        if [r[0] for r in rows] == [k for k, _ in known]:                   # otherwise the lines were cut differently when they were labelled
            yield file.stem, known, {way: [r[1][way] for r in rows] for way in rows[0][1]} if isinstance(rows[0][1], dict) else {
                "A": [r[1][0] for r in rows], "B": [r[2][0] for r in rows]}


def kept_bank(folder: str):
    """bank() of a folder with tables, kept until one of its files changes."""
    if not Path(folder).is_dir():
        return bank(folder)
    stamp = sorted((f.name, f.stat().st_mtime_ns) for f in Path(folder).glob("*.pkl"))
    file = KEEP / f"bank_{Path(folder).name}.pkl"
    if file.exists():
        old, found = pickle.loads(file.read_bytes())
        if old == stamp:
            return found
    patterns, signs = bank(folder)
    found = patterns, {sheet: defaultdict(list, chars) for sheet, chars in signs.items()}
    file.write_bytes(pickle.dumps((stamp, found)))
    return found


def bank(scheme: str) -> tuple[list[Pattern], dict[str, dict[str, list[Sign]]]]:
    """All held-out carton lines cut into signs; page totals as signs of their sheet."""
    patterns, signs = [], defaultdict(lambda: defaultdict(list))
    for sheet, labels, both in held_out_lines(scheme):
        for i, (kind, text) in enumerate(labels):
            m = LAYOUT.match(text) if kind == "carton" else None
            if kind == "header" or kind == "carton" and not m or not text.strip("0123456789") == "" and kind == "total" or not text:
                continue
            cut = {}
            for who in both:
                prob = both[who][i]
                at = places(prob, text)
                if at is None:
                    break
                edges = [0] + [(a[1] + b[0] + 1) // 2 for a, b in zip(at, at[1:])] + [len(prob)]
                cut[who] = [prob[a:b] for a, b in zip(edges, edges[1:])]
            if len(cut) < len(both):
                continue
            line = []
            for k, char in enumerate(text):
                parts = {who: cut[who][k] for who in both}
                bad = any(_reads(p) != char for who, p in parts.items() if who[0] in "1AB")             # in the first look
                where = "total" if kind == "total" else "weight" if k >= m.start("one") else "right" if k > text.index("x") else "left"
                line.append(Sign(char, where, sheet, parts, bad))
                signs[sheet][char].append(line[-1])
            if m:
                patterns.append(Pattern(sheet, text, line, {n: m.span(n) for n in m.groupdict() if m[n] is not None}))
    return patterns, signs


def _reads(part: np.ndarray) -> str:
    best = part.argmax(1)
    return "".join(ALPHABET[c - 1] for t, c in enumerate(best) if c and (t == 0 or c != best[t - 1]))


# --- made-up pages

def made_up(rng: random.Random) -> list[Row]:
    """A sheet as the makers pack: full cartons of a size, then the rest of it; heavier pieces in larger sizes."""
    pair = rng.random() < 0.4
    step = 4 if pair else rng.choice([2, 2, 2, 4])
    start, sizes = rng.choice([34, 36, 36, 38, 40, 44]), rng.randint(3, 9 if not pair else 7)
    piece, grow = rng.uniform(130, 560), rng.uniform(0.01, 0.035) * step / 2
    most = rng.choice([9500, 10000, 10500, 11000])
    rows, carton = [], 1
    for k in range(sizes):
        size = f"{start + step * k}/{start + step * k + 2}" if pair else str(start + step * k)
        each = piece * (1 + grow * k)
        full = max(3, int(most * rng.uniform(0.85, 1) / each))
        for part in (True, False):
            if not part and rng.random() < 0.3:
                continue
            count = rng.choice([1, 1, 1, 2, 2, 3, 4, 5, 7, 11]) if part else 1
            pieces = full if part else rng.randint(2, max(3, full - 1))
            net = max(500, round(pieces * each * (1 + rng.gauss(0, 0.012)) / 100 + rng.uniform(0, 1.5)) * 100)
            rows.append(Row(carton, carton + count - 1, size, count, pieces, count * pieces, net + (700 if net < 5000 else 1000), net))
            carton += count
    return rows


def slip(rng: random.Random, rows: list[Row], total: int) -> tuple[list[Row], int, str]:
    """The writer, or the page, breaks a rule. What stands on the paper then does not fit, and only a refusal is right."""
    rows = deepcopy(rows)
    r = rng.choice(rows)
    other = lambda n: int((s := str(n))[:(k := rng.randrange(len(s)))] + rng.choice([d for d in "0123456789" if d != s[k]]) + s[k + 1:])
    kind = rng.choice(["total", "pieces", "cartons", "page total", "gross", "net", "carton number", "order of cartons", "forgotten line"])
    if kind in ("total", "pieces", "cartons"):
        setattr(r, kind, other(getattr(r, kind)))
    elif kind == "page total":
        total = other(total) if rng.random() < 0.5 else total + rng.choice([-10, 10, 1, -1, r.pieces, -r.pieces])
    elif kind in ("gross", "net"):
        new = [grams for _ in range(20) if 0 < (grams := other(getattr(r, kind) // 100) * 100) <= D.MOST]              # nobody writes 70.8 kg
        setattr(r, kind, (new or [getattr(r, kind) + 100])[0])
    elif kind == "carton number":
        r.first = other(r.first)
        r.last = r.first if r.cartons == 1 else r.last
    elif kind == "order of cartons":
        for q in rows[rows.index(r):]:
            q.first, q.last = q.first + 1, q.last + 1
    elif len(rows) > 3:
        rows.remove(r)
    return rows, max(1, total), kind


class Writer:
    """Writes made-up rows with the signs of one real sheet."""

    def __init__(self, rng: random.Random, patterns: list[Pattern], signs: dict, hard: float):
        self.rng, self.signs = rng, signs
        self.sheet = rng.choice(sorted({p.sheet for p in patterns}))
        self.patterns = [p for p in patterns if p.sheet == self.sheet]
        self.all, self.hard = patterns, hard
        self.few = rng.choice([1, 2, 4, 1000])                              # pictures of each digit on this page
        self.kept: dict[tuple, list[Sign]] = {}

    def sign(self, char: str, where: str) -> Sign:
        key = char, where
        if key not in self.kept:
            pool = [s for s in self.signs[self.sheet][char] if s.where == where] or self.signs[self.sheet][char]
            if len(pool) < 3:                                               # not enough of this hand: borrow
                pool = pool + [s for sheet in self.signs for s in self.signs[sheet][char] if s.where == where]
            weights = [self.hard if s.bad else 1.0 for s in pool]
            self.kept[key] = self.rng.choices(pool, weights, k=min(self.few, 40))
        return self.rng.choice(self.kept[key])

    def line(self, r: Row, above: str, net_first: bool, struck: bool = False, bare: bool = False) -> list[Sign]:
        """`bare`: a single carton without its line total."""
        one = r.first == r.last
        fits = lambda pool: [p for p in pool if ("last" not in p.spans) == one and ("total" in p.spans or bare and one)]
        p = self.rng.choice(fits(self.patterns) or fits(self.all))
        w = (r.net, r.gross) if net_first else (r.gross, r.net)
        text = {"first": str(r.first), "last": str(r.last), "cartons": str(r.cartons), "pieces": str(r.pieces), "total": str(r.total),
                "size": '"' if r.size == above and self.rng.random() < 0.9 else r.size}
        for name, grams in zip(("one", "two"), w):
            old = p.text[slice(*p.spans[name])]
            whole, _, part = old.partition(".")
            part = part or old[len(old) - 3 if len(old) > 3 else 1:]        # written without a dot
            new = f"{grams / 1000:.3f}"
            new = new[:new.index(".") + 1 + len(part)]
            text[name] = new if "." in old else new.replace(".", "")
        out, k = [], 0
        while k < len(p.text):
            if bare and one and k == p.spans["pieces"][1] and "total" in p.spans:
                k = p.spans["total"][1]
            name = next((n for n, (a, _) in p.spans.items() if a == k and n != "to"), None)
            if name:
                where = "left" if name in ("first", "last", "size", "cartons") else "right" if name in ("pieces", "total") else "weight"
                out += [self.sign(c, where) for c in text[name]]
                k = p.spans[name][1]
            else:
                out.append(p.signs[k])                                      # arrows, dashes, x: as this line had them
                k += 1
        if struck:                                                          # a stroke through the line: half of the signs become another
            out = [self.sign(self.rng.choice("0123456789-"), "left") if self.rng.random() < 0.4 else s for s in out]
        return out

    def table(self, signs: list[Sign], who: str) -> np.ndarray:
        return np.concatenate([s.parts[who] for s in signs]).astype(np.float32)


def page(rng: random.Random, patterns, signs) -> tuple[dict[str, list[np.ndarray]], list[str], Sheet, str]:
    """Tables of a page for both readers, the kind of each line, what stands on the paper, and what is wrong with it."""
    writer = Writer(rng, patterns, signs, rng.choice([1.0, 1.0, 3.0, 8.0]))
    rows = made_up(rng)
    total, kind = sum(r.total for r in rows), "clean"
    if rng.random() < 0.35:
        rows, total, kind = slip(rng, rows, total)
    net_first = rng.random() < 0.5
    lines, above = [], ""
    bare = rng.random() < 0.15                                              # a hand that leaves out the total of single cartons
    fixed = rng.randrange(len(rows)) if rng.random() < 0.15 else None       # a wrong line in the table, and the right one below the word CORRECTIONS
    drop = rng.randrange(len(rows)) if rng.random() < 0.06 else None        # the line finder misses a line
    double = rng.randrange(len(rows)) if rng.random() < 0.04 else None      # a line struck out and written again below
    for i, r in enumerate(rows):
        if i == double:
            old = deepcopy(r)
            old.pieces, old.total = old.pieces + 1, old.total + old.cartons
            lines.append(("carton", writer.line(old, above, net_first, struck=True, bare=bare)))
        if i == drop:
            kind = "lost line"
        else:
            old = deepcopy(r)
            if i == fixed and rng.random() < 0.5:
                old.gross, old.net = old.gross + 300, old.net + 300
            elif i == fixed:
                old.pieces, old.total = old.pieces + 1, old.total + old.cartons
            lines.append(("carton", writer.line(old, above, net_first, struck=i == fixed and rng.random() < 0.3, bare=bare)))
        above = r.size
    lines.append(("total", [writer.sign(c, "total") for c in str(total)]))
    if fixed is not None:
        lines += [("note", None), ("carton", writer.line(rows[fixed], "", net_first, bare=bare))]
        kind = "corrected" if kind == "clean" else kind
    kind = "without line totals" if bare and kind == "clean" else kind
    kind = "struck line" if double is not None and kind == "clean" else kind
    ways = list(patterns[0].signs[0].parts)
    tables = {who: [writer.table(s, who) if s else WORD for _, s in lines] for who in ways}
    tables["over"] = [written_over(s) if s else [] for _, s in lines]
    return tables, [k for k, _ in lines], Sheet(total=total, rows=rows), kind


def written_over(signs: list[Sign]) -> list[float]:
    """Where in the line signs stand that were written over on the real sheet: the program finds them by their ink, see packflow/reader/over.py."""
    ends = np.cumsum([len(s.parts["1A"]) for s in signs])
    return [float(end - len(s.parts["1A"]) / 2) / float(ends[-1]) for s, end in zip(signs, ends) if getattr(s, "over", False)] if signs and "1A" in signs[0].parts else []


HEAD = [Written("header", t, (1.0,) * len(t)) for t in ("STYLE NO:T10S10-ABC-DEMO-100", "ORDER NO:990000001", "AR.NO:100200")]


def plain_table(text: str) -> np.ndarray:
    """A header line both readers read without any doubt: the header is not what is measured here."""
    p = np.zeros((2 * len(text) + 1, len(ALPHABET) + 1), np.float32)
    p[::2, 0] = 1
    for i, c in enumerate(text):
        p[2 * i + 1, CODE[c]] = 1
    return p


HEAD_TABLES = [plain_table(w.text) for w in HEAD]
WORD = plain_table("CORRECTIONS")


def stages(seconds: float, seed: int, scheme: str) -> None:
    """Pages read as the program does it, with the small pair of readers only and with both pairs."""
    patterns, signs = kept_bank(scheme)
    ways = patterns[0].signs[0].parts
    pairs = 1 + ("1N" in ways)
    rng, out, end = random.Random(seed), [], time.time() + seconds
    print(len(patterns), "lines,", sum(len(v) for s in signs.values() for v in s.values()), "signs,",
          f"{np.mean([s.bad for h in signs.values() for v in h.values() for s in v]):.1%} read wrong in the first look")
    kinds_ = ["header"] * len(HEAD)
    while time.time() < end:
        both, kinds, truth, kind = page(rng, patterns, signs)
        truth.order, truth.article = "990000001", "100200"
        asked = Counter()

        def see(look: int, pair: int, which: dict[int, str]) -> dict:
            asked[look, pair] += len(which)
            return {i: tuple((t, recognise.Text(HEAD[i].text, HEAD[i].confidence) if i < len(HEAD) else recognise.Text(_reads(t), ()))
                             for t in ([HEAD_TABLES[i]] * 2 if i < len(HEAD) else [both[f"{look + 1}{who}"][i - len(HEAD)] for who in ("AB", "NM")[pair]])) for i in which}

        note = dict(kind=kind, fits=not check(truth), rows=len(truth.rows), asked=asked)
        last = {pair: (sheet, readings) for pair, sheet, readings in each_stage(kinds_ + kinds, see, pairs)}
        first = {i + len(HEAD): tuple((both[f"1{who}"][i], recognise.Text(_reads(both[f"1{who}"][i]), ())) for who in "AB") for i, k in enumerate(kinds) if k == "carton"}
        places = {i + len(HEAD): some for i, some in enumerate(both["over"]) if some}
        for pair in range(pairs):
            sheet, readings = last.get(pair, last[0])                       # the bigger pair is not asked when nothing is left
            doubt(sheet, row_sources(readings), first, places)
            note[pair] = _judged(sheet, truth)
            note["why", pair] = _evidence(sheet, readings, truth, len(out) % 20 == 0)
        out.append(note)
    KEEP.mkdir(exist_ok=True)
    (KEEP / f"run_{Path(scheme).name}_{seed}.pkl").write_bytes(pickle.dumps(out))
    print(len(out), "pages,", f"{seconds / max(1, len(out)):.2f} s a page")


def _evidence(sheet: Sheet, readings: list, truth: Sheet, all_lines: bool) -> list[tuple]:
    """What each reader saw in the clear lines that are wrong, and now and then in the right ones too: to judge a stricter rule afterwards."""
    bad, paper, out = {p.row for p in check(sheet)}, set(typed(truth)), []
    if set(sheet.doubts) & set(ABOUT_LINES):                                # then a person is asked about every line
        return out
    for i, line in enumerate(typed(sheet)):
        right = line in paper
        if i in bad or right and not all_lines:
            continue
        saw = []
        for family in (readings[::2], readings[1::2]):
            looks = []
            for p in family:
                if len(p.ink) != len(sheet.rows) or p.ink[i].unknown:
                    continue
                k = p.ink[i]
                one = (typed(p.sheet)[i], tuple(round(v, 1) for v in k.margins.values()), round(k.twin, 1), round(k.one, 1), round(k.cost, 1), tuple(sorted(k.mended)), k.bare)
                if one not in looks:
                    looks.append(one)
            saw.append(looks)
        out.append((right, line, saw))
    return out


def _judged(sheet: Sheet, truth: Sheet) -> tuple:
    """Accepted; everything as on the paper; the same in the ERP; the lines the same in the ERP; how many lines are clear; the clear ones that are wrong."""
    problems = check(sheet)
    bad = {p.row for p in problems} if not set(sheet.doubts) & set(ABOUT_LINES) else set(range(len(sheet.rows)))
    true, paper = {line[0]: line for line in typed(truth)}, set(typed(truth))
    clear = [line for i, line in enumerate(typed(sheet)) if i not in bad]
    return (not problems, same(sheet, truth), typed(sheet) == typed(truth) and sheet.total == truth.total, typed(sheet) == typed(truth), len(clear),
            [(line, true.get(line[0])) for line in clear if line not in paper])


def summary(scheme: str) -> None:
    runs = [r for f in sorted(KEEP.glob(f"run_{Path(scheme).name}_*.pkl")) for r in pickle.loads(f.read_bytes())]
    good = [r for r in runs if r["fits"]]
    print(len(runs), "pages,", len(good), "of them without a slip,", sum(r["rows"] for r in runs), "lines")
    for pair, name in ((0, "small pair"), (1, "both pairs")):
        done = [(r, r[pair]) for r in runs if pair in r]
        if not done:
            continue
        taken = [(r, j) for r, j in done if j[0]]
        wrong = [(r["kind"], j[5][:2]) for r, j in taken if not j[3]]
        lines = [(r["kind"], *w) for r, j in done for w in j[5]]
        print(f"{name}: accepted {len(taken)} ({sum(r['fits'] for r, _ in taken) / max(1, len(good)):.1%} of the good pages), REAL ERRORS {len(wrong)} | "
              f"clear lines {sum(j[4] for _, j in done) / max(1, sum(r['rows'] for r, _ in done)):.1%}, wrong ones among them {len(lines)}")
        print("   accepted and wrong:", wrong[:12])
        print("   which value is wrong in a clear line:", dict(Counter("+".join(n for n, x, y in zip(("first", "last", "size", "cartons", "pieces", "gross", "net"), got, want or (None,) * 7) if x != y) for _, got, want in lines)))


def main() -> None:
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)    # below normal: other work goes first
    KEEP.mkdir(exist_ok=True)
    what, args = sys.argv[1], sys.argv[2:]
    if what == "real":
        real(args[0] if args else "sheets")
    elif what == "stages":
        stages(float(args[0]), int(args[1]), args[2])
    elif what == "summary":
        summary(args[0])


if __name__ == "__main__":
    main()
