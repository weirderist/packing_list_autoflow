"""Rules a sheet must pass before anything is typed into the ERP. A sheet with any problem is never entered."""
from __future__ import annotations

from collections.abc import Iterable
from statistics import median

from .sheet import Problem, Row, Sheet

# Gross minus net tells which box was used (seen in the ERP recording and on the sample sheets).
BOXES = {1000: (40, 30, 40), 700: (40, 30, 20)}
HEAVIEST = 12000       # grams per carton; the ERP refuses more and sets the weight to 0
# Unusual, but it can be true: a person who has looked into the carton may say so. "paper": the paper contradicts itself on this line.
# "colour": what only a look into the ERP can tell.
CONFIRM = ("piece_weight", "quantity", "paper", "colour")


def kg(grams: int) -> str:
    return f"{grams / 1000:.3f}"


def cartons_of(row: Row) -> str:
    return f"Carton {row.first}" if row.first == row.last else f"Cartons {row.first} to {row.last}"


def box_of(row: Row) -> tuple[int, int, int] | None:
    """Length, width, height of the carton, or None when the weights fit no known box."""
    return BOXES.get(row.gross - row.net)


def unanswered(problems: list[Problem], confirmed: Iterable[str]) -> list[Problem]:
    """Without those that a person has confirmed. The exact text counts, so with any other number the question comes back."""
    said = set(confirmed)
    return [p for p in problems if p.code not in CONFIRM or p.text not in said]


def size_numbers(size: str) -> list[int]:
    return [int(p) for p in size.split("/") if p.isdigit()]


def check(sheet: Sheet) -> list[Problem]:
    out: list[Problem] = []
    add = lambda code, text, row=None: out.append(Problem(code, text, row))

    for what in sheet.doubts:
        add("unclear", f"The {what} could not be read clearly")
    if not (sheet.order.isdigit() and len(sheet.order) == 9):
        add("order", "The order number must have 9 digits")
    if not sheet.rows:
        add("empty", "No carton lines were found")
        return out

    expected: int | None = 1
    above: Row | None = None
    for i, r in enumerate(sheet.rows):
        name = cartons_of(r)
        if r.doubts:           # one message; the other rules would only repeat it, and the sheet is refused already
            add("unclear", f"{name}: the {' and the '.join(r.doubts)} could not be read clearly", i)
            expected = None if {"line", "carton numbers"} & {*r.doubts} else r.last + 1
            above = None
            continue
        if expected and r.first != expected:
            add("carton_order", f"{name}: the next carton number should be {expected}", i)
        if r.last - r.first + 1 != r.cartons:
            add("carton_count", f"{name}: the page says {r.cartons} cartons", i)
        expected = r.last + 1
        if min(r.cartons, r.pieces) < 1 or r.cartons * r.pieces != r.total:
            add("product", f"{name}: {r.cartons} x {r.pieces} is {r.cartons * r.pieces}, the page says {r.total}", i)
        if not size_numbers(r.size):
            add("size", f"{name}: the size is missing", i)
        elif above and size_numbers(above.size) > size_numbers(r.size):
            add("size_order", f"{name}: size {r.size} comes after a larger size", i)
        above = r
        if box_of(r) is None:
            add("weights", f"{name}: gross {kg(r.gross)} and net {kg(r.net)} do not fit a known box", i)

    if any(r.doubts for r in sheet.rows):
        return out             # sums over values that were not read say nothing
    pieces = sum(r.total for r in sheet.rows)
    if sheet.total is None:
        add("total", f"The page total is missing (the lines add up to {pieces})")
    elif sheet.total != pieces:
        add("total", f"The lines add up to {pieces}, the page total says {sheet.total}")
    out += _piece_weights(sheet.rows)
    return out


def too_heavy(sheet: Sheet) -> list[Problem]:
    return [Problem("heavy", f"{cartons_of(r)}: gross {kg(r.gross)}. The ERP accepts at most {kg(HEAVIEST)}", i)
            for i, r in enumerate(sheet.rows) if r.gross > HEAVIEST]


def _piece_weights(rows: list[Row]) -> list[Problem]:
    """Garments of one size weigh the same, whatever the box. Weights are written to 100 g, so a small box may differ more."""
    odd: dict[int, tuple[int, float]] = {}                 # line -> the line it was compared with, and the weight that would fit
    for i, r in enumerate(rows):
        same = [k for k, o in enumerate(rows) if k != i and o.size == r.size and o.pieces > 0]
        if not same or r.pieces < 1:
            continue
        ref = max(same, key=lambda k: rows[k].net)
        want = rows[ref].net / rows[ref].pieces * r.pieces
        if abs(r.net - want) > 0.10 * want + 150:
            odd[i] = ref, want
    out = []
    for i, (ref, want) in odd.items():
        r, other = rows[i], rows[ref]
        if ref in odd and odd[ref][0] == i and r.cartons > other.cartons:
            continue                                       # the two only contradict each other: the line with fewer cartons is named
        name = cartons_of(other)
        out.append(_unusual(r, i, want, name[0].lower() + name[1:]))
    return out + [_unusual(rows[i], i, want, "the other sizes") for i, want in _out_of_line(rows).items() if i not in odd]


def _unusual(r: Row, i: int, want: float, others: str) -> Problem:
    return Problem("piece_weight", f"{cartons_of(r)}: net {kg(r.net)} is not usual for {r.pieces} pieces of size {r.size}. "
                                   f"About {kg(int(round(want, -2)))} would fit {others}", i)


def _out_of_line(rows: list[Row]) -> dict[int, float]:
    """The weight of one piece grows evenly from size to size. A size far from the line through all the others is named, with the weight that would fit.
    On 81 real sheets this names only slips of the writer (and one light size)."""
    best: dict[float, int] = {}                            # middle of the size -> its heaviest line, where rounding matters least
    for i, r in enumerate(rows):
        if (numbers := size_numbers(r.size)) and r.pieces > 0:
            middle = sum(numbers) / len(numbers)
            if middle not in best or r.net > rows[best[middle]].net:
                best[middle] = i
    if len(best) < 4:
        return {}
    each = {x: rows[i].net / rows[i].pieces for x, i in best.items()}
    out = {}
    for x, i in best.items():
        rest = [o for o in each if o != x]
        slope = median((each[b] - each[a]) / (b - a) for n, a in enumerate(rest) for b in rest[n + 1:])
        want = (median(each[o] - slope * o for o in rest) + slope * x) * rows[i].pieces
        if abs(rows[i].net - want) > 0.12 * want + 100:
            out[i] = want
    return out
