"""Made-up packing lists in every way people write them, read sign by sign without a mistake: does the program understand the page, ask, or get it wrong?
The makers were given one format (docs/packing-list-format.html) and will mix it with their old habits. They are not to be bothered, so each habit here
must be understood, or caught. WRONG must be 0, always.
`python -m tools.measure_formats [PAGES] [SEED]`   each habit alone, then up to four of them mixed; prints what is asked about"""
from __future__ import annotations

import random
import re
import sys
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

from packflow.checks import ERP_DECIDES, box_sizes, check
from packflow.reader import decode as D
from packflow.reader.join import join
from packflow.reader.parse import Written
from packflow.reader.recognise import ALPHABET
from packflow.sheet import Row, Sheet, colour_key

CODE = {c: i + 1 for i, c in enumerate(ALPHABET)}


def table(text: str) -> np.ndarray:
    """The probabilities of a reader that is sure of every sign."""
    p = np.full((2 * len(text) + 1, len(ALPHABET) + 1), 1e-7)
    p[::2, 0] = 1
    for i, sign in enumerate(text):
        p[2 * i + 1, CODE[sign]] = 1
    return p / p.sum(1, keepdims=True)


@dataclass
class Paper:
    """What is written: the lines at the top, the table, and what stands below it (kind, text)."""
    top: list[str] = field(default_factory=list)
    table: list[str] = field(default_factory=list)
    below: list[tuple[str, str]] = field(default_factory=list)

    def lines(self) -> list[tuple[str, str]]:
        return [("header", t) for t in self.top] + [("carton", t) for t in self.table] + self.below


@dataclass
class Style:
    """How this maker writes. The default is the format they were given."""
    top: dict[str, str] = field(default_factory=lambda: {"style": "STYLE NO : ", "order": "ORDER NO : ", "colour": "COLOUR : ", "article": "AR NO : ", "ship": "SHIP : ", "box": "BOX : "})
    line: str = "{range} - {size} - {n}x{p} = {t} = {one} - {two}"
    to: str = "-"
    ditto: bool = False
    net_first: bool = False
    weight: str = "{:.3f}"
    total: str = "TOTAL = {}"
    box: str = "{} , {}"
    order: list[str] = field(default_factory=lambda: ["style", "order", "colour", "article", "ship", "box"])
    leave: set[str] = field(default_factory=set)
    changes: list = field(default_factory=list)         # what is done to the finished paper


def write(sheet: Sheet, s: Style, rng: random.Random) -> Paper:
    paper, above = Paper(), ""
    values = {"style": sheet.style, "order": sheet.order, "colour": sheet.colour, "article": sheet.article, "ship": sheet.ship, "box": ""}
    boxes = sheet.box.split(", ")
    values["box"] = s.box.format(*boxes) if len(boxes) == 2 else boxes[0]
    paper.top = [s.top[k] + values[k] for k in s.order if k not in s.leave]
    for r in sheet.rows:
        one, two = (r.net, r.gross) if s.net_first else (r.gross, r.net)
        w = lambda g: s.weight.format(g / 1000)
        paper.table.append(s.line.format(range=str(r.first) if r.first == r.last else f"{r.first}{s.to}{r.last}", size='"' if s.ditto and r.size == above else r.size,
                                         n=r.cartons, p=r.pieces, t=r.total, one=w(one), two=w(two)))
        above = r.size
    paper.below = [("total", s.total.format(sheet.total))] if "total" not in s.leave else []
    for change in s.changes:
        change(paper, sheet, s, rng)
    return paper


# --- the habits. Each takes the Style and changes it.

def _top(**words):
    return lambda s, rng: s.top.update(words)


def _set(**values):
    return lambda s, rng: [setattr(s, k, v) for k, v in values.items()]


def _then(change):
    return lambda s, rng: s.changes.append(change)


def _two_in_one(first, second):
    def change(paper, sheet, s, rng):
        a, b = (next((t for t in paper.top if s.top[k].strip() and t.startswith(s.top[k])), None) for k in (first, second))
        if a and b:
            paper.top[paper.top.index(a)] = a + "  " + b
            paper.top.remove(b)
    return change


def _ship_below(kind, text):
    def change(paper, sheet, s, rng):
        paper.below.append((kind, text.format(sheet.ship)))
    return lambda s, rng: (s.leave.add("ship"), s.changes.append(change))


def _correction(word, wrong="weight"):
    """One line of the table is wrong and written again below."""
    def change(paper, sheet, s, rng):
        k = rng.randrange(len(sheet.rows))
        r = sheet.rows[k]
        old = deepcopy(r)
        old.gross, old.net = old.gross + 300, old.net + 300
        bad = write(Sheet(rows=[old]), Style(line=s.line, to=s.to, net_first=s.net_first, weight=s.weight, leave={"total", "box", *s.top}), rng).table[0]
        good = write(Sheet(rows=[r]), Style(line=s.line, to=s.to, net_first=s.net_first, weight=s.weight, leave={"total", "box", *s.top}), rng).table[0]
        paper.table[k] = bad
        paper.below += ([(rng.choice(["note", "total"]), word)] if word else []) + [("carton", good)]            # as lines.py names them
    return change


def _correction_beside(paper, sheet, s, rng):
    _correction("CORRECTIONS")(paper, sheet, s, rng)
    line = paper.below.pop()[1]
    paper.below[-1] = "carton", f"CORRECTION : {line}"


def _correct_two(paper, sheet, s, rng):
    if len(sheet.rows) > 1:
        a, b = sorted(rng.sample(range(len(sheet.rows)), 2))
        new = list(paper.table)
        paper.table[a], paper.table[b] = re.sub(r"(\d)(?=\D*$)", "9", new[a]), re.sub(r"(\d)(?=\D*$)", "9", new[b])
        paper.below += [("note", "CORRECTIONS"), ("carton", new[a]), ("carton", new[b])]


def _wrong_carton(paper, sheet, s, rng):
    """The correction is written with the wrong carton number, so it lands on another line. Only the sums can show it."""
    if len(sheet.rows) > 1:
        k = rng.randrange(1, len(sheet.rows))
        a, b = sheet.rows[k - 1], sheet.rows[k]
        text = paper.table[k].replace(str(b.first) if b.first == b.last else f"{b.first}{s.to}{b.last}", str(a.first) if a.first == a.last else f"{a.first}{s.to}{a.last}", 1)
        paper.below += [("note", "CORRECTIONS"), ("carton", text)]


def _count_first(paper, sheet, s, rng):
    paper.below.append(("total", f"TOTAL CARTONS = {sheet.rows[-1].last}"))


def _add_top(text, where=0):
    return _then(lambda paper, sheet, s, rng: paper.top.insert(where if where >= 0 else len(paper.top), text))


HABITS = {
    "as the format asks": lambda s, rng: None,
    # the top
    "top lines in any order": lambda s, rng: rng.shuffle(s.order),
    "short labels": _top(style="STYLE:", order="ORD NO:", colour="COL:", article="ART:", ship="SHIP:", box="BOX:"),
    "other labels": _top(style="STYLE ", order="ORDER NUMBER ", colour="CLR - ", article="ARTICLE NO ", ship="SHIP MODE ", box="BOX SIZE "),
    "no signs after the labels": _top(style="STYLE NO ", order="ORDER NO ", colour="COLOUR ", article="AR NO ", ship="SHIP ", box="BOX "),
    "labels run into the value": _top(order="ORDER NO", article="AR NO", ship="SHIP", box="BOX"),
    "colour without its label": _top(colour=""),
    "style without its label": _top(style=""),
    "order number without its label": _top(order=""),
    "article without its label": _top(article=""),
    "ship without its label": _top(ship=""),
    "box without its label": _top(box=""),
    "no label at all": _top(style="", order="", colour="", article="", ship="", box=""),
    "by sea": _top(ship="SHIP : BY "),
    "ship by sea": _top(ship="SHIP BY "),
    "no article number": lambda s, rng: s.leave.add("article"),
    "no box size": lambda s, rng: s.leave.add("box"),
    "no colour": lambda s, rng: s.leave.add("colour"),
    "boxes with a slash": _set(box="{} / {}"),
    "boxes with a gap": _set(box="{} {}"),
    "boxes with cm": _set(box="{} CM , {} CM"),
    "small box first": _set(box="{1} , {0}"),
    "boxes with words": _set(box="FULL {} SMALL {}"),
    "two boxes on two lines": _then(lambda paper, sheet, s, rng: _split_box(paper)),
    "style and order in one line": _then(_two_in_one("style", "order")),
    "colour and article in one line": _then(_two_in_one("colour", "article")),
    "ship and box in one line": _then(_two_in_one("ship", "box")),
    "a date": _add_top("DATE : 22-12-2026"),
    "a date without a word": _add_top("22.12.2026"),
    "the words packing list": _add_top("PACKING LIST"),
    "names of the columns": _add_top("CARTON SIZE PCS TOTAL GROSS NET", -1),
    # the table
    "ditto marks": _set(ditto=True),
    "arrows read as dashes, 1 TO 4": _set(line="{range}-{size}-{n}x{p}-{t}-{one} {two}", to=" TO "),
    "1TO4": _set(to="TO"),
    "1,4": _set(to=","),
    "equal signs": _set(line="{range}={size}={n}x{p}={t}={one}={two}"),
    "gaps only": _set(line="{range} {size} {n}x{p} {t} {one} {two}"),
    "gaps in the count": _set(line="{range} - {size} - {n} x {p} = {t} = {one} - {two}"),
    "net first": _set(net_first=True),
    "one figure after the point": _set(weight="{:.1f}"),
    "kg after the weights": _set(line="{range} - {size} - {n}x{p} = {t} = {one} KG - {two} KG"),
    "size first": _set(line="{size} - {range} - {n}x{p} = {t} = {one} - {two}"),
    "no line totals": _set(line="{range} - {size} - {n}x{p} = {one} - {two}"),
    "no count for one carton": _then(lambda paper, sheet, s, rng: _no_count(paper, sheet)),
    # below the table
    "only the number of the total": _set(total="{}"),
    "total with pcs": _set(total="TOTAL = {} PCS"),
    "total pcs": _set(total="TOTAL PCS = {}"),
    "total pieces": _set(total="TOTAL PIECES : {}"),
    "ttl": _set(total="TTL {}"),
    "grand total": _set(total="GRAND TOTAL = {}"),
    "no page total": lambda s, rng: s.leave.add("total"),
    "total of the cartons too": _then(_count_first),
    "sea below the table": _ship_below("note", "{}"),
    "sea beside the total": _ship_below("total", "{}"),
    "ship : sea below the table": _ship_below("note", "SHIP : {}"),
    "corrections": _then(_correction("CORRECTIONS")),
    "correction :": _then(_correction("CORRECTION :")),
    "corrected": _then(_correction("CORRECTED")),
    "correction in the same line": _then(_correction_beside),
    "two corrections": _then(_correct_two),
    "a line again without a word": _then(_correction("")),
    "correction for the wrong carton": _then(_wrong_carton),
}
# Something is really missing, or nobody can know what counts. The two layouts are on none of the 81 real sheets.
MAY_ASK = {"no page total", "a line again without a word", "correction for the wrong carton", "size first", "no count for one carton"}


def _split_box(paper: Paper) -> None:
    k = next((i for i, t in enumerate(paper.top) if " , " in t), None)
    if k is not None:
        one, two = paper.top[k].split(" , ", 1)
        paper.top[k:k + 1] = [one, two]


def _no_count(paper: Paper, sheet: Sheet) -> None:
    paper.table = [t.replace(f"1x{r.pieces} ", f"{r.pieces} ", 1) if r.cartons == 1 else t for t, r in zip(paper.table, sheet.rows)]


# --- one page

def made_up(rng: random.Random) -> Sheet:
    from tools.measure_decode import made_up as rows_of
    word = lambda n: "".join(rng.choice("ABCDEFGHKLMNPRSTUVWZ") for _ in range(n))
    number = lambda n: "".join(rng.choice("0123456789") for _ in range(n))
    while True:
        rows = rows_of(rng)
        sheet = Sheet(style=f"{word(1)}{number(2)}S{number(2)}-{word(3)}-{word(rng.randint(4, 6))}-{number(3)}", order=rng.choice(["99", "98"]) + number(7), article=number(6),
                      colour=rng.choice(["BLUE", "NAVY", "LIGHT PINK", "OFF WHITE", "GREEN-ECRU", "RED STRIPE", "SEA GREEN", "SKY"]), ship=rng.choice(["SEA", "AIR"]),
                      total=sum(r.total for r in rows), rows=rows, box="40x30x40, 40x30x20")
        if not check(sheet) and not D.uneven(rows)["size"] and not D.uneven(rows)["net"]:
            return sheet


def slip(rng: random.Random, sheet: Sheet) -> Sheet:
    """The writer makes a mistake: one digit of the table is another."""
    out = deepcopy(sheet)
    r, name = rng.choice(out.rows), rng.choice(["first", "cartons", "pieces", "total", "gross", "net"])
    n = getattr(r, name) // (100 if name in ("gross", "net") else 1)
    text = str(n)
    k = rng.randrange(len(text))
    new = int(text[:k] + rng.choice([d for d in "0123456789" if d != text[k]]) + text[k + 1:])
    setattr(r, name, new * (100 if name in ("gross", "net") else 1))
    if r.cartons == 1 and name == "first":
        r.last = r.first
    return out


def read(paper: Paper) -> Sheet:
    lines = paper.lines()
    tables = [table(t) for _, t in lines]
    page = D.decode_page([Written(k, t, (1.0,) * len(t)) for k, t in lines], tables)
    return join([page, page])


def judge(got: Sheet, want: Sheet, left: set[str]) -> tuple[str, list[str]]:
    """"right", "WRONG" or "asks" with the reasons. `left`: what the maker did not write."""
    problems = [p.text for p in check(got)]
    if not got.ship:
        problems.append("SEA or AIR is missing")
    row = lambda r: (r.first, r.last, r.size, r.cartons, r.pieces, r.total, r.gross, r.net)
    wrong = [name for name in ("order", "ship", "total") if getattr(got, name) != getattr(want, name)]
    wrong += ["rows"] * ([row(r) for r in got.rows] != [row(r) for r in want.rows])
    wrong += ["box"] * (bool(got.box) and sorted(box_sizes(got.box) or []) != sorted(box_sizes(want.box) or []))
    wrong += ["box is lost"] * (not got.box and "box" not in left)
    wrong += ["colour"] * ("colour" not in got.doubts and "colour" not in left and colour_key(got.colour) != colour_key(want.colour))
    wrong += ["style"] * ("style" not in got.doubts and colour_key(got.style) != colour_key(want.style))
    if problems:
        return "asks", problems
    return ("WRONG " + ", ".join(wrong), []) if wrong else ("right", [d for d in got.doubts if d in ERP_DECIDES])


def run(names: tuple[str, ...], rng: random.Random, slips: bool = False) -> tuple[str, list[str], Paper]:
    sheet, s = made_up(rng), Style()
    for name in names:
        HABITS[name](s, rng)
    paper = write(slip(rng, sheet) if slips else sheet, s, rng)
    got, why = judge(read(paper), sheet, s.leave)
    return got, why, paper


def main() -> None:
    pages, seed = int(sys.argv[1]) if len(sys.argv) > 1 else 6, int(sys.argv[2]) if len(sys.argv) > 2 else 1
    rng = random.Random(seed)
    wrong: list[tuple[tuple, str, Paper]] = []
    for name in HABITS:
        found, reasons = Counter(), Counter()
        for _ in range(pages):
            got, why, paper = run((name,), rng)
            found[got] += 1
            reasons.update(why)
            if got.startswith("WRONG"):
                wrong.append(((name,), got, paper))
        if found["right"] < pages:
            print(f"{name:34} {dict(found)}  {'(may ask)' if name in MAY_ASK else ''} {[r for r, _ in reasons.most_common(2)]}")
    for slips in (False, True):
        found = Counter()
        for _ in range(pages * 20):
            names = tuple(rng.sample([h for h in HABITS], rng.randint(1, 4)))
            got, why, paper = run(names, rng, slips)
            found[got.split()[0]] += 1
            if got.startswith("WRONG"):
                wrong.append((names, got, paper))
        print("one to four habits mixed" + (", and a slip of the writer" if slips else ""), dict(found))
    print("WRONG:", len(wrong))
    for names, got, paper in wrong[:int(sys.argv[3]) if len(sys.argv) > 3 else 6]:
        print("  ", names, got)
        for kind, text in paper.lines():
            print("      ", kind, "|", text)


if __name__ == "__main__":
    main()
