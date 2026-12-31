"""One whole sheet, solved at once (the owner, 29 December 2026: stop asking about values that were read correctly). The same for notebook pages and printed tables, no matter where the values stood.

Every look of every reader votes for the numbers it saw in a line: cartons, pieces, total, carton numbers. A number costs little when both kinds of reader saw it, and much when nobody did. Then the
cheapest sheet is looked for in which everything goes together: cartons x pieces is the total of the line, the cartons count themselves from 1, all lines make the page total, and the boxes that the paper
counts are all cartons. For each line the next best sheet in which that line is different says how sure the line is (`gap`).

- A big gap, and everything stands on the paper: the numbers of the line are no question.
- A big gap, but one number of the line stands on the paper in another way: a slip of the writer. The number that fits is filled in, and that one is asked.
- A small gap, or nothing fits: nothing changes, the line stays as the readers left it.
Weights are not touched here: nothing on the page proves them. Sizes neither: the order in the ERP proves them."""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from ..sheet import Row, Sheet
from .parse import LINE, NAMES, TOTAL

NOBODY = 4.0                    # what a number costs for each kind of reader that did not see it
SILENT = 1.5                    # and when that kind of reader read nothing there, or nothing that is a number
GAP = 5.0                       # so much dearer every sheet with another line has to be
DEEP = 14.0                     # sheets that cost this much more than the best are not followed
LOST = 9.0                      # the sum is another one than the page total, or the cartons are not as many as the boxes on the paper
WAYS = 14                       # ways of one line that are followed
OPEN = (NAMES["first"], NAMES["cartons"], NAMES["pieces"], NAMES["total"])


@dataclass
class Cell:
    """What the readers saw in one place: for each of the two kinds of reader how often it saw which value."""
    votes: tuple[Counter, Counter] = field(default_factory=lambda: (Counter(), Counter()))

    def cost(self, value) -> float:
        out = 0.0
        for seen in self.votes:
            all_ = sum(seen.values())
            out += NOBODY * (1 - seen[value] / all_) if all_ else SILENT
        return out

    def values(self) -> set:
        return {v for seen in self.votes for v in seen}

    def says(self):
        """The value that most looks of both kinds of reader together saw, or None."""
        both = self.votes[0] + self.votes[1]
        value, times = both.most_common(1)[0] if both else (None, 0)
        return value if 2 * times > sum(both.values()) else None

    def alike(self, value, cut: bool = False) -> bool:
        """Did nearly every look see this one? `cut`: 10 is a 109 too, whose last digit was taken for a bracket, and 1121 is 112 and a bracket, when nobody saw anything else."""
        both, text = self.votes[0] + self.votes[1], str(value)
        return 4 * both[value] >= 3 * sum(both.values()) or cut and 2 * both[value] >= sum(both.values()) and all(text.startswith(str(v)) or str(v) in (text + "1", text + "7") for v in both)

    def never(self, value: int) -> bool:
        """Did both kinds of reader see numbers there, and none of them this one, not even with a stroke behind it (204 for 20) or without one of its digits (8 for 18)?"""
        near = lambda v: str(v).startswith(str(value)) or len(str(v)) < len(str(value)) and (str(value).startswith(str(v)) or str(value).endswith(str(v)))
        return all(self.votes) and not any(near(v) for v in self.values())

    def plainly_not(self, value: int) -> bool:
        """Does one kind of reader see the same other number in every look? A stroke behind this one, or one of its digits lost, makes no other number: 8 for 18 is none, but 18 for 8 is. One digit for
        another one is too little, beside a bracket."""
        near = lambda v: str(v).startswith(str(value)) or str(value).startswith(str(v)) or str(value).endswith(str(v))
        def same(seen: Counter) -> int:                                 # 58 and 581 are one number with a stroke behind it (3 x 16 = 58, a made-up page, 30 December 2026)
            least = min(seen)
            return least if sum(seen.values()) > 1 and all(str(v) in (str(least), f"{least}1", f"{least}7") for v in seen) else 0
        return all(self.votes) and any(same(seen) > 9 and not near(same(seen)) for seen in self.votes)

    def otherwise(self, value):
        """What stands there plainly in place of `value`: both kinds of reader saw it, and nobody saw `value` itself, or nearly every look saw the other. None: nothing."""
        both = self.votes[0] + self.votes[1]
        others = [(n, v) for v, n in both.items() if v != value and self.votes[0][v] and self.votes[1][v]]
        # 6 and 10, both seen as often, in place of 16: the 6 may be all that was left of it, the 10 is none (a made-up page, 30 December 2026)
        times, other = max(others, default=(0, None), key=lambda o: (o[0], len(str(o[1])) == len(str(value))))
        return other if other is not None and (4 * times >= 3 * sum(both.values()) or value not in both and 3 * times >= sum(both.values())) else None


@dataclass
class Line:
    cartons: Cell = field(default_factory=Cell)
    pieces: Cell = field(default_factory=Cell)
    total: Cell = field(default_factory=Cell)
    numbers: Cell = field(default_factory=Cell)          # (first, last)


@dataclass(frozen=True)
class Way:
    cartons: int
    pieces: int
    total: int
    cost: float


def _ways(line: Line) -> list[Way]:
    """Every cartons x pieces = total of which at least two stand there."""
    counts, pieces, totals = ({v for v in cell.values() if isinstance(v, int) and v > 0} for cell in (line.cartons, line.pieces, line.total))
    counts |= {b - a + 1 for a, b in line.numbers.values() if 0 < a <= b < a + 400}
    found = {(a, b, a * b) for a in counts for b in pieces} | {(a, t // a, t) for a in counts for t in totals if t % a == 0} | {(t // b, b, t) for b in pieces for t in totals if t % b == 0}
    ways = [Way(a, b, t, line.cartons.cost(a) + line.pieces.cost(b) + line.total.cost(t)) for a, b, t in found if 0 < a <= 400 and 0 < b <= 999]
    return sorted(ways, key=lambda w: (w.cost, w.cartons, w.pieces))[:WAYS]


def _numbers(cell: Cell, first: int, last: int) -> float:
    """The cost of these carton numbers. A line that says something else plainly costs as much as a number that nobody saw; one that is only hard to read costs little."""
    says = cell.says()
    if says is None or says == (first, last) or says[0] == says[1] and str(says[0]) == f"{first}{last}":           # 13 for 1-3 without its dash
        return min(cell.cost((first, last)), 2 * SILENT)
    return 2 * NOBODY


def _forward(lines: Sequence[Line], ways: Sequence[Sequence[Way]], start: tuple[int, int]) -> list[dict[tuple[int, int], float]]:
    """After each line: (cartons so far, pieces so far) -> the cheapest cost."""
    steps = [{start: 0.0}]
    for line, some in zip(lines, ways):
        new: dict[tuple[int, int], float] = {}
        for (end, pieces), cost in steps[-1].items():
            for w in some:
                at, all_ = (end + w.cartons, pieces + w.total), cost + w.cost + _numbers(line.numbers, end + 1, end + w.cartons)
                if all_ < new.get(at, 1e9):
                    new[at] = all_
        least = min(new.values(), default=0.0)
        steps.append({at: c for at, c in new.items() if c <= least + DEEP})
    return steps


def _backward(lines: Sequence[Line], ways: Sequence[Sequence[Way]], steps: list[dict], ends: Mapping[tuple[int, int], float]) -> list[dict[tuple[int, int], float]]:
    """Before each line: what the rest of the page costs from there on."""
    out = [dict(ends)]
    for k in range(len(lines) - 1, -1, -1):
        rest, here = out[0], {}
        for end, pieces in steps[k]:
            costs = [w.cost + _numbers(lines[k].numbers, end + 1, end + w.cartons) + rest[at] for w in ways[k] if (at := (end + w.cartons, pieces + w.total)) in rest]
            if costs:
                here[end, pieces] = min(costs)
        out.insert(0, here)
    return out


@dataclass
class Solved:
    way: Way
    first: int
    last: int
    gap: float
    slip: str = ""              # the name of the value that stands on the paper in another way
    unread: bool = False        # the carton numbers follow from the counts, but the readers did not see them, and the paper does not count its boxes


def solve(lines: Sequence[Line], totals: Mapping[int, float], boxes: int = 0) -> tuple[list[Solved], int, float] | None:
    """The best sheet, its page total, and what it costs. `totals`: page total -> cost, together for both kinds of reader. `boxes`: how many cartons the paper counts, 0 when it does not say."""
    ways = [_ways(line) for line in lines]
    if not lines or not all(ways) or not totals:
        return None
    steps = _forward(lines, ways, (0, 0))
    ends = {at: totals.get(at[1], LOST) + (LOST if boxes and at[0] != boxes else 0.0) for at in steps[-1]}
    back = _backward(lines, ways, steps, ends)
    if not (best := back[0].get((0, 0))):
        if best is None:
            return None
    out, at = [], (0, 0)
    for k, line in enumerate(lines):
        def whole(w: Way, frm: tuple[int, int]) -> float:
            to = frm[0] + w.cartons, frm[1] + w.total
            return steps[k][frm] + w.cost + _numbers(line.numbers, frm[0] + 1, to[0]) + back[k + 1].get(to, 1e9)
        way = min(ways[k], key=lambda w: whole(w, at) if at in steps[k] else 1e9)
        here = way.cartons, way.pieces, at[0]
        other = min((whole(w, frm) for frm in steps[k] for w in ways[k] if (w.cartons, w.pieces, frm[0]) != here), default=best + DEEP)
        out.append(Solved(way, at[0] + 1, at[0] + way.cartons, min(DEEP, other - best), _slip(line, way, at[0] + 1, at[0] + way.cartons)))
        at = at[0] + way.cartons, at[1] + way.total
    return out, at[1], best


def _slip(line: Line, way: Way, first: int, last: int) -> str:
    """Which value does the paper plainly have in another way? A number with a stroke behind it (254 for 25 and a bracket) is none, nor "8" for 4-8. A line total is
    typed nowhere, but a slip is asked there too: 10 x 9 = 190 (the owner, 29 December 2026); 125, 12 and 127 for 1350 is a spoilt number."""
    for name, cell, value in (("pieces", line.pieces, way.pieces), ("cartons", line.cartons, way.cartons), ("total", line.total, way.total)):
        other = cell.otherwise(value)
        if other is not None and not str(other).startswith(str(value)) and (name != "total" or len(str(other)) == len(str(value)) or cell.alike(other, cut=True) or len(str(other)) > len(str(value)) and cell.never(value)):
            return name
    for name, cell, value in (("pieces", line.pieces, way.pieces), ("cartons", line.cartons, way.cartons)):
        if cell.never(value):
            return name                                                 # 9 x 16 = 153 is 17 pieces by the sums, but no look saw a 17: 16 and 6 (a made-up page, 29 December 2026)
    both = line.total.votes[0] + line.total.votes[1]
    if way.total < 10 and sum(both.values()) > 2 and all(v >= 10 and not str(v).startswith(str(way.total)) for v in both):
        return "total"                                                  # 1 x 5 = 15 was seen as 15, 115 and 415: nobody agrees on what it is, but nobody sees a 5 (a made-up page, 29 December 2026)
    if line.total.never(way.total) and 4 * sum(n for v, n in both.items() if len(str(v)) == len(str(way.total))) >= 3 * sum(both.values()):
        return "total"                                                  # 13 x 14 = 192 was seen as 192, 122, 172 and 17, by nobody as 182 (a made-up page, 30 December 2026); 125, 12, 127 for 1350 is spoilt
    if all(line.total.votes) and line.total.never(way.total) and _with_a_dot(both, way.total):
        return "total"                                                  # 8 x 13 = "1·05": 105 for one kind of reader, 1005 for the other (a made-up page, 31 December 2026)
    if line.total.plainly_not(way.total) or way.cartons == 1 and line.total.never(way.total):
        return "total"                                                  # one kind of reader always sees 180, the other always 1801, the same with its bracket: that is no 80
    other = line.numbers.otherwise((first, last))
    return "first" if other is not None and other != (last, last) and not (other[0] == other[1] and str(other[0]) == f"{first}{last}") else ""


def _with_a_dot(seen: Mapping[int, int], right: int) -> bool:
    """Do all looks see one other number, some of them with a dot in it that they take for a 0 or a 1?"""
    least = str(min(seen))
    if len(least) != len(str(right)) or len(least) < 3:
        return False
    dotted = {least, *(least[:k] + d + least[k:] for k in range(1, len(least)) for d in "01")}
    return len(seen) > 1 and all(str(v) in dotted for v in seen) and str(right) not in dotted


def _of_more_lines(other: int | None, totals: Sequence[int], k: int, lines: Sequence[Line]) -> bool:
    """Is it the total of this line and the ones beside it together? Then a bracket holds them: 25 + 11 = 36 stands beside both lines. A line that has its own total beside it is in no bracket:
    118 for 18 between 80 and 20 is a slip (a made-up page, 29 December 2026)."""
    own = [any(seen[total] for seen in line.total.votes) for line, total in zip(lines, totals)]
    return any(sum(totals[a:b]) == other and not any(own[j] for j in range(a, b) if j != k) for a in range(max(0, k - 3), k + 1) for b in range(max(k + 1, a + 2), min(len(totals), a + 4) + 1))


def contradicted(lines: Sequence[Line], rows: Sequence[Row]) -> list[str]:
    """For each line the name of the value that the paper plainly has in another way than the row, "" for none: also on a sheet that does not go together as a whole, where certain() says nothing
    (4 x 7 = 128 became 28 without a word, on a made-up page of 29 December 2026)."""
    out = []
    for k, (line, row) in enumerate(zip(lines, rows)):
        name = _slip(line, Way(row.cartons, row.pieces, row.total, 0.0), row.first, row.last) if row.cartons * row.pieces == row.total > 0 else ""
        out.append("" if name == "total" and _of_more_lines(line.total.otherwise(row.total), [r.total for r in rows], k, lines) else name)
    return out


def certain(lines: Sequence[Line], totals: Mapping[int, float], by_box: Mapping[str, int]) -> list[Solved | None]:
    """What the whole sheet proves, line by line; None for a line that it does not prove. Empty when the sheet does not go together."""
    if len(lines) < 3:
        return []
    boxes = sum(by_box.values()) if len(by_box) == 2 else 0
    found = solve(lines, totals, boxes)
    if not found or boxes and found[0][-1].last != boxes or totals.get(found[1], LOST) > NOBODY:
        return []
    totals_of = [s.way.total for s in found[0]]
    for k, (line, s) in enumerate(zip(lines, found[0])):
        if s.slip == "total" and _of_more_lines(line.total.otherwise(s.way.total), totals_of, k, lines):
            s.slip = ""
    slips = [s for s in found[0] if s.slip]
    if len(slips) > max(2, len(lines) // 4) or any(s.gap < GAP for s in slips):             # too much is wrong, or there are two ways to mend it: a person looks at the whole
        return []
    for line, s in zip(lines, found[0]):
        votes = line.numbers.votes[0] + line.numbers.votes[1]
        s.unread = not boxes and 2 * votes[s.first, s.last] <= sum(votes.values())
    return [s if s.gap >= GAP else None for s in found[0]]


def apply(row: Row, s: Solved) -> None:
    row.first, row.last, row.cartons, row.pieces, row.total = s.first, s.last, s.way.cartons, s.way.pieces, s.way.total
    row.doubts = [d for d in row.doubts if d not in OPEN]
    if LINE in row.doubts:                                              # what the page does not prove stays open
        row.doubts = [d for d in row.doubts if d != LINE] + [d for d in (NAMES["size"], NAMES["gross"], NAMES["net"]) if d not in row.doubts]
    for name in {s.slip, "first" if s.unread else ""} - {""}:
        row.doubts.append(NAMES[name])


def settle(sheet: Sheet, lines: Sequence[Line], totals: Mapping[int, float], seen: Callable[[int, Solved], bool] = lambda k, s: False) -> None:
    """Puts what the whole sheet proves into its rows, see above. `seen`: whether line k shows these carton numbers in a way that is only read there, like 36 for 3-6."""
    if len(lines) != len(sheet.rows) or any(d.startswith("lines below") for d in sheet.doubts):
        return
    found = certain(lines, totals, sheet.by_box)
    for k, (row, s) in enumerate(zip(sheet.rows, found)):
        if s:
            s.unread = s.unread and not seen(k, s)
            apply(row, s)
    if found and all(found) and not any(s.slip for s in found) and totals.get(total := sum(s.way.total for s in found), LOST) <= 1.0:
        sheet.total, sheet.doubts = total, [d for d in sheet.doubts if d != TOTAL]


SAME = {'"', "''", "11", "0", "00", '1"', '"1', "1", "II", "I1", "1I", "N", "U", "4", "/"}      # how readers of numbers see two small strokes


def size_in(looks: Sequence[str], above: str) -> str:
    """The size in a box of a form when both kinds of reader see the same one, and nobody another: 36/38 is two numbers that prove each other (18/19, 36/38, 104/110), also when its stroke was read as a 1. Ditto marks are
    the size above, or a ditto mark when that one is not plain. "" when it is not plain; then the line is read as always. `looks`: the two kinds of reader in turn."""
    votes: dict[str, set[int]] = {}
    ditto, empty = set(), 0
    for i, text in enumerate(looks):
        t = text.upper().replace("O", "0").replace(" ", "")
        if not t:
            empty += 1
        elif t in SAME:
            ditto.add(i)
        elif (m := re.fullmatch(r"(1\d\d)(1\d\d)", t) or re.fullmatch(r"(\d{2,3})[/1|I\-](\d{2,3})", t)) and int(m[2]) - int(m[1]) == (6 if int(m[1]) >= 98 else 1 if int(m[1]) < 30 else 2):
            votes.setdefault(f"{int(m[1])}/{int(m[2])}", set()).add(i)
        elif re.fullmatch(r"[1-9]\d?", t):
            votes.setdefault(t, set()).add(i)
    if not votes and len(ditto) + empty == len(looks) and len({i % 2 for i in ditto}) == 2 and 2 * len(ditto) > len(looks):
        return above or '"'
    if len(votes) == 1 and not ditto and "/" in (size := next(iter(votes))) and len({i % 2 for i in votes[size]}) == 2 and (not above or int(size.split("/")[0]) >= int(above.split("/")[0])):
        return size
    return ""


def out_of_order(sizes: Sequence[str]) -> list[int]:
    """The lines whose size breaks the row. Sizes go up from line to line: a 62/64 that both readers took for 42/44 stood between 58/60 and 66/68 (a made-up page, 29 December 2026). The most sizes that go
    up together are right; a line that is not among them, or could be left out for another, is asked."""
    first = [int(m[0]) if (m := re.match(r"\d+", size)) else 0 for size in sizes]
    def longest(some: Sequence[int]) -> int:
        best: list[int] = []
        for k, value in enumerate(some):
            best.append(1 + max((b for b, v in zip(best, some[:k]) if v <= value), default=0))
        return max(best, default=0)
    known = [k for k, value in enumerate(first) if value]
    if (most := longest([first[k] for k in known])) == len(known):
        return []
    return [k for k in known if longest([first[i] for i in known if i != k]) == most]


# --- what the two ways of reading give

def from_looks(first: Sequence, second: Sequence) -> list[Line]:
    """Notebook pages: the lines of every look (parse.Parsed). Where the rules of a page bent a value, what its text said counts, not the bent one."""
    lines = [Line() for _ in first[0].sheet.rows]
    for kind, family in enumerate((first, second)):
        for p in family:
            for line, row, ink in zip(lines, p.sheet.rows, p.ink):
                if ink.unknown and not row.pieces:
                    continue
                said = {f: v for f, v in ink.said}
                for name in ("cartons", "pieces", "total"):
                    if name in said:
                        getattr(line, name).votes[kind][said[name]] += 1
                    elif name not in ink.mended and getattr(row, name) > 0 and NAMES[name] not in ink.assumed:
                        getattr(line, name).votes[kind][getattr(row, name)] += 1
                if not {"first", "last"} & ink.mended and not {"first", "last", NAMES["first"]} & {*ink.assumed} and row.first > 0:
                    line.numbers.votes[kind][said.get("first", row.first), said.get("last", row.last)] += 1
    return lines


def total_costs(first: Sequence, second: Sequence) -> dict[int, float]:
    """What each page total costs in the ink of both kinds of reader."""
    kinds = [[p.totals for p in family if p.totals] for family in (first, second)]
    out: dict[int, float] = {}
    for value in {v for family in kinds for t in family for v in t}:
        out[value] = sum(min(sum(min(NOBODY, t.get(value, NOBODY)) for t in family) / len(family), NOBODY) if family else SILENT for family in kinds)
    return out


def numbers_in(text: str) -> tuple[int, int] | None:
    """(8, 28) for "8-28", "08 - 28" or "8 TO 28", (7, 7) for "7" and "07-07"; None for what may be two numbers without their dash."""
    found = [int(n) for n in re.findall(r"\d+", re.sub(r"T[O0]", "-", text.upper()).replace("O", "0"))]
    if len(found) == 2 and 0 < found[0] <= found[1]:
        return found[0], found[1]
    return (found[0], found[0]) if len(found) == 1 and 0 < found[0] <= 400 else None


def from_boxes(boxes: Sequence[Mapping[str, Sequence[set[int]]]], numbers: Sequence[Sequence[tuple[int, int] | None]]) -> list[Line]:
    """A form: for each line and name what every look saw in that box, the two kinds of reader in turn. A box that says two things, or none, does not vote."""
    lines = []
    for named, pairs in zip(boxes, numbers):
        line = Line()
        for name, looks in named.items():
            for i, seen in enumerate(looks):
                if len(seen) == 1:
                    getattr(line, name).votes[i % 2].update(seen)
        for i, pair in enumerate(pairs):
            if pair:
                line.numbers.votes[i % 2][pair] += 1
        lines.append(line)
    return lines


def costs_of(looks: Sequence[set[int]]) -> dict[int, float]:
    """The page total of a form, as total_costs()."""
    cell = Cell()
    for i, seen in enumerate(looks):
        if len(seen) == 1:
            cell.votes[i % 2].update(seen)
    return {v: cell.cost(v) for v in cell.values()}
