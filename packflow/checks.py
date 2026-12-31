"""Rules a sheet must pass before anything is typed into the ERP. A sheet with any problem is never entered."""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import replace
from statistics import median

from .sheet import BLANK, MISSED, PRINTED, TURNED, Problem, Row, Sheet

# Gross minus net tells which box was used (seen in the ERP recording and on the sample sheets).
BOXES = {1000: (40, 30, 40), 700: (40, 30, 20)}
# Full carton and small carton. One kind of garment uses one pair, so a sheet never mixes them. The sizes of the second pair are only known from the sheet.
PAIRS = ((1000, 700), (1200, 900), (1100, 900))
SEEN = {(1200, (60, 30, 40)), (1100, (60, 30, 40)), (900, (60, 30, 20))}      # other boxes that the owner has seen on real sheets: they are no question any more
# Unclear letters here do not stop a sheet: the ERP step compares the style with the order's own style, asks for the colour when
# the order has more than one, and the article number is typed nowhere.
FROM_LIST = "style from the ERP's list"          # the order number was clear and the style was not: the ERP step takes it only when the sizes prove the order, see driver._fill
ORDER_DOUBT = "order number"
SHIP_DOUBT = "ship mode"
ONE_ORDER = "the only order of the ERP that is near"      # beside that doubt: both readers have this order among the numbers that the ink allows, and no other order of the ERP. Its pieces may prove it
ORDER_OPEN = f"The {ORDER_DOUBT} could not be read clearly"
SHIP_OPEN = f"The {SHIP_DOUBT} could not be read clearly"
ERP_DECIDES = ("style", "colour", "article number", FROM_LIST, ONE_ORDER)
WHOLE = {BLANK: "The paper has no ruled lines. Compare every line with the photo", PRINTED: "This is a printed form. Compare the whole sheet with the photo once",
         TURNED: "This page has the pieces before the cartons, like 20x3. Compare the whole sheet with the photo once"}
HEAVIEST = 12000       # grams per carton; the ERP refuses more and sets the weight to 0
# Unusual, but it can be true: a person who has looked into the carton may say so. "paper": the paper contradicts itself on this line.
# "colour": what only a look into the ERP can tell.
CONFIRM = ("piece_weight", "quantity", "paper", "colour", "same_colour", "new_box", "box_count", "order_twin")
# Against a rule of this program, but the ERP can take it. A person may enter it anyway after comparing the whole sheet ("Enter anyway"). Everything else is
# something without which nothing can be typed: the order number, sea or air, a box size, a number that is none, a carton that is too heavy for the ERP.
ANYWAY = ("weights", "carton_order", "size_order", "total")
FORCED = "Entered anyway: "      # stands before the text of a problem that a person has overruled
NEW_LIST = "A new packing list, besides "           # and the ERP's number of an older one of the same order: a person said that this sheet is another delivery (owner, 26 Dec 2026)
NO_QUESTIONS = FORCED + "the values as they stand in the table"      # among the answers of a sheet: a person pressed "Enter anyway", so the ERP part asks nothing either (owner, 26 Dec 2026)
IN_ERP = " is already in the ERP: "                  # the one question that stays: the same packing list could be entered twice
BOXED = " | Boxes: "              # and behind a weight, with the box of every line


ORDER = re.compile(r"\d+", re.ASCII)      # most have 9 digits, some 6 or 10. The ERP's list decides what an order is. The reader takes only 9 as clear, a person compares every other
TWIN = re.compile(r"Order (\d+)(?:: the ERP has the same style in .+ too| has several styles in the ERP: .+)\. Does the paper say .+\?")
SAME_COLOUR = re.compile(r"The sheet says (.+)\. The ERP has (.+) for order (\d+)\. Is this the same colour\?")


def same_colour(sheet: Sheet, name: str) -> str:
    """LAVENDER on the paper, LAVANDER in the ERP. With a person's yes the ERP's spelling counts; the program never chooses by itself."""
    return f"The sheet says {sheet.colour}. The ERP has {name} for order {sheet.order}. Is this the same colour?"


def kg(grams: int) -> str:
    return f"{grams / 1000:.3f}"


def cartons_of(row: Row) -> str:
    return f"Carton {row.first}" if row.first == row.last else f"Cartons {row.first} to {row.last}"


_SIZE = re.compile(r"(\d{2,3}) ?X ?(\d{2,3}) ?X ?(\d{2,3})(?!\d)")


def box_sizes(text: str) -> list[tuple[int, int, int]] | None:
    """"40x30x40, 40x30x20" as numbers: one or two boxes. None when the text says anything else."""
    text = re.sub("[×*]", "X", text.upper())
    found = [tuple(int(n) for n in m) for m in _SIZE.findall(text)]
    rest = re.sub(r"CM|[ ,;:/&+.=\-]", "", _SIZE.sub("", text))
    return found if 1 <= len(found) <= 2 and not rest and all(10 <= n <= 150 for box in found for n in box) else None


def box_text(boxes: Iterable[tuple[int, int, int]]) -> str:
    return ", ".join("x".join(map(str, box)) for box in boxes)


def _pair(rows: list[Row]) -> tuple[int, int]:
    """The pair of boxes that most lines use."""
    lines = Counter(pair for r in rows for pair in PAIRS if r.gross - r.net in pair)
    return max(PAIRS, key=lambda pair: lines[pair])


def boxes_of(sheet: Sheet) -> dict[int, tuple[int, int, int]]:
    """Gross minus net -> length, width, height, for this sheet. What the page says counts; a box of unknown size is missing here."""
    pair = _pair(sheet.rows)
    if not sheet.box:
        return {weight: BOXES[weight] for weight in pair if weight in BOXES}
    written = box_sizes(sheet.box) or []
    volume = lambda box: box[0] * box[1] * box[2]
    if len(written) == 2 and volume(written[0]) != volume(written[1]):
        return dict(zip(pair, sorted(written, key=volume, reverse=True)))
    used = {r.gross - r.net for r in sheet.rows} & set(pair)
    return {weight: written[0] for weight in used} if len(written) == len(used) == 1 else {}


def box_for(sheet: Sheet, row: Row) -> tuple[int, int, int] | None:
    """The box that goes into the ERP with this line; None when it is not known. A weight that fits no known box gets here only when a person enters the sheet
    anyway: then the nearer of the page's two weights says which of its two boxes it is, and the person has seen which one."""
    boxes, bare = boxes_of(sheet), row.gross - row.net
    if bare in boxes:
        return boxes[bare]
    if bare <= 0:
        return None
    pair = _pair(sheet.rows)
    if 2 * sum(r.gross - r.net in pair for r in sheet.rows) >= len(sheet.rows):             # a slip in one line
        return boxes[min(boxes, key=lambda weight: (abs(weight - bare), -weight))] if boxes else None
    written = sorted(box_sizes(sheet.box) or [], key=lambda box: box[0] * box[1] * box[2], reverse=True)
    often = [weight for weight, _ in Counter(r.gross - r.net for r in sheet.rows).most_common(2)]
    if len(written) < 2 or len(often) < 2:                                                  # a kind of box that this program does not know: the page must say its size
        return written[0] if len(written) == 1 else None
    return written[abs(bare - min(often)) < abs(bare - max(often))]


def box_by_weight(sheet: Sheet) -> str:
    """For "Enter anyway", when the box size was misread and the person left it as it was: 40x30x90 on a page whose cartons weigh 1.000 and 0.700. The usual boxes of these weights, as for a
    page that names no box; "" when the written size fits, or these weights say nothing. A size that a person typed always stays (28 December 2026: nobody could get past it).
    With "40x30x40, 40x30x90" the wrong size would even push 40x30x40 to the small cartons: a usual box at another weight than its own.
    With "40x30x90, 40x30x20" every size has a weight, but the first is the usual box of its weight with one side read as 70 to 90: no carton of 1 kg is that long."""
    known = {r.gross - r.net for r in sheet.rows} & {weight for pair in PAIRS for weight in pair}
    given, written = boxes_of(sheet), box_sizes(sheet.box) or []
    if {*written} & {size for _, size in SEEN}:                         # 60x30x40 is a real box of other sheets: a person has to say it
        return ""
    pushed = len(written) == 2 and any(box in BOXES.values() and BOXES.get(weight) != box for weight, box in given.items())
    misread = any(weight in BOXES and [a % 10 == b % 10 and 70 <= a < 100 for a, b in zip(box, BOXES[weight]) if a != b] == [True] for weight, box in given.items())
    return box_text(BOXES[weight] for weight in sorted(known, reverse=True)) if known and known <= {*BOXES} and (pushed or misread or known - {*given}) else ""


def boxes_as_text(sheet: Sheet) -> str:
    """"60x30x40 for cartons 1 to 10, 12 to 35; 60x30x20 for carton 11": what goes into the ERP."""
    of: dict[str, list[list[int]]] = {}
    for r in sheet.rows:
        box = box_for(sheet, r)
        runs = of.setdefault(box_text([box]) if box else "not known", [])
        if runs and runs[-1][1] + 1 == r.first:
            runs[-1][1] = r.last
        else:
            runs.append([r.first, r.last])
    said = lambda runs: ", ".join(str(a) if a == b else f"{a} to {b}" for a, b in runs)
    return "; ".join(f"{box} for {'carton' if said(runs).isdigit() else 'cartons'} {said(runs)}" for box, runs in of.items())


def _by_box(sheet: Sheet) -> list[Problem]:
    """"40x30x40 = 15, 40x30x20 = 5" on the page proves the weights: 6.400 read as 6.100 makes a small carton of a full one."""
    have: Counter = Counter()
    for r in sheet.rows:
        if not (box := box_for(sheet, r)):
            return []                                                   # that has a message of its own
        have[box_text([box])] += r.cartons
    if all(have[size] == n for size, n in sheet.by_box.items()):
        return []
    said = " and ".join(f"{n} {'carton' if n == 1 else 'cartons'} of {size}" for size, n in sheet.by_box.items())
    lost = "Is a line missing? If not, compare" if sum(sheet.by_box.values()) > sum(have[size] for size in sheet.by_box) else "Compare"
    return [Problem("box_count", f"The paper says {said}, but by the weights there are {' and '.join(str(have[size]) for size in sheet.by_box)}. {lost} gross and net of every line")]


def _boxes(sheet: Sheet) -> list[Problem]:
    boxes, pair = boxes_of(sheet), _pair(sheet.rows)
    used = sorted({r.gross - r.net for r in sheet.rows} & set(pair), reverse=True)
    if any(weight not in boxes for weight in used):
        weigh = " and ".join(kg(weight) for weight in used)
        if sheet.box:
            return [Problem("box", f"The cartons weigh {weigh} kg without the clothes, but the box size says {sheet.box}. Write the full carton, then the small carton")]
        return [Problem("box", f"The size of the box is missing. It weighs {weigh} kg. Write length x width x height, for example 40x30x40")]
    return [Problem("new_box", f"The {'full' if weight == pair[0] else 'small'} carton is {box_text([boxes[weight]])}. "
                               + (f"Usually it is {box_text([BOXES[weight]])}" if weight in BOXES else "This size is not known yet"))
            for weight in used if boxes[weight] != BOXES.get(weight) and (weight, boxes[weight]) not in SEEN]


def answer_to(p: Problem, sheet: Sheet | None = None) -> str:
    """What stands in the list of answers when a person has settled this problem; "" when nobody can. Who overrules a weight has seen the box of every line,
    so with any other box the question comes back."""
    if p.code in CONFIRM:
        return p.text
    if p.code not in ANYWAY or p.code == "weights" and sheet is None:
        return ""
    return FORCED + p.text + (BOXED + boxes_as_text(sheet) if p.code == "weights" else "")


def unanswered(problems: list[Problem], confirmed: Iterable[str], sheet: Sheet | None = None) -> list[Problem]:
    """Without those that a person has confirmed or overruled. The exact text counts, so with any other number the question comes back."""
    said = set(confirmed) - {""}
    return [p for p in problems if answer_to(p, sheet) not in said]


MANY = 3                        # open lines on a short sheet; on a long one a third of its lines


def too_many(open_lines: int, lines: int) -> bool:
    return open_lines > max(MANY, lines // 3)


def only_sizes(sheet: Sheet, problems: Iterable, confirmed: Iterable[str] = ()) -> bool:
    """Nothing is open but the size of some lines: the order in the ERP may prove them (plan.sizes_proven). check() stops at the first doubt, before the
    page total, the weights and the boxes, so all rules are asked once more as if every size were clear: nobody looks at this sheet afterwards.
    With many open lines the clear ones are worth less too: then a person compares the whole sheet, see correct.whole()."""
    rows = [p["row"] if isinstance(p, dict) else p.row for p in problems]
    codes = {p["code"] if isinstance(p, dict) else p.code for p in problems}
    if not rows or codes != {"unclear"} or too_many(len({*rows}), len(sheet.rows)) or any(i is None or sheet.rows[i].doubts != ["size"] or not size_numbers(sheet.rows[i].size) for i in rows):
        return False
    clear = replace(sheet, rows=[replace(r, doubts=[]) for r in sheet.rows])
    return not unanswered(check(clear), confirmed, clear)


def only_order(sheet: Sheet, problems: Iterable, confirmed: Iterable[str] = ()) -> bool:
    """Nothing is open but the order number, and only one order of the ERP comes near it: the pieces of that order may prove it (plan.order_proven). The style has to be clear, it is a part
    of the proof. The owner's yes: 27 December 2026."""
    found = [(p["row"], p["code"], p["text"]) if isinstance(p, dict) else (p.row, p.code, p.text) for p in problems]
    if not {ORDER_DOUBT, ONE_ORDER} <= {*sheet.doubts} or {"style", FROM_LIST} & {*sheet.doubts} or not sheet.style or found != [(None, "unclear", ORDER_OPEN)]:
        return False
    clear = replace(sheet, doubts=[d for d in sheet.doubts if d not in (ORDER_DOUBT, ONE_ORDER)])
    return not unanswered(check(clear), confirmed, clear)


def ship_of(sheet: Sheet) -> str:
    """How the goods go. When the page does not say it, by sea (the owner, 29 December 2026); "" when something is there that nobody could read: a person says it."""
    return sheet.ship or ("" if SHIP_DOUBT in sheet.doubts else "SEA")


def size_numbers(size: str) -> list[int]:
    return [int(p) for p in size.split("/") if p.isdigit()]


def check(sheet: Sheet) -> list[Problem]:
    out: list[Problem] = []
    add = lambda code, text, row=None: out.append(Problem(code, text, row))

    for what in sheet.doubts:
        if what in ERP_DECIDES and (what != "style" or sheet.style):
            continue
        lost = what.startswith(MISSED) and f"There may be another line below carton {what[len(MISSED):]}. Compare the end of the page with the photo"
        add("unclear", WHOLE.get(what) or lost or f"The {what} could not be read clearly")
    if not ORDER.fullmatch(sheet.order):
        add("order", "The order number is missing or is not a number")
    if not sheet.rows:
        add("empty", "No carton lines were found")
        return out

    pair = _pair(sheet.rows)
    expected: int | None = 1
    above: Row | None = None
    alone = False               # the numbers of the line before have nothing before them to prove them
    for i, r in enumerate(sheet.rows):
        name = cartons_of(r)
        if r.doubts:           # one message; the other rules would only repeat it, and the sheet is refused already
            add("unclear", f"{name}: the {' and the '.join(r.doubts)} could not be read clearly", i)
            expected = None if {"line", "carton numbers"} & {*r.doubts} else r.last + 1
            above, alone = None, False
            continue
        if expected and r.first != expected:
            if alone:           # either of the two may be the wrong one
                before = cartons_of(sheet.rows[i - 1])
                add("carton_order", f"{before}: this number and the next line ({name}) do not follow each other", i - 1)
                add("carton_order", f"{name}: this number and the line before ({before}) do not follow each other", i)
            else:
                add("carton_order", f"{name}: the next carton number should be {expected}", i)
        alone = expected is None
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
        if not any(r.gross - r.net in p for p in PAIRS):
            add("weights", f"{name}: gross {kg(r.gross)} and net {kg(r.net)} do not fit a known box", i)
        elif r.gross - r.net not in pair:
            add("weights", f"{name}: gross {kg(r.gross)} and net {kg(r.net)} do not fit the boxes of the other lines", i)

    if any(r.doubts for r in sheet.rows):
        return out             # sums over values that were not read say nothing
    pieces = sum(r.total for r in sheet.rows)
    if sheet.total is None:
        add("total", f"The page total is missing (the lines add up to {pieces})")
    elif sheet.total != pieces:
        add("total", f"The lines add up to {pieces}, the page total says {sheet.total}")
    out += _far_off(sheet.rows, _piece_weights(sheet.rows))
    return out + _boxes(sheet) + _by_box(sheet)


def adds_up(sheet: Sheet) -> bool:
    """Every line multiplies out, and all lines together make the page total: then the table was found and read, whatever single values are still asked."""
    return bool(sheet.rows and sheet.total) and all(r.pieces > 0 and r.cartons * r.pieces == r.total for r in sheet.rows) and sum(r.total for r in sheet.rows) == sheet.total


def too_heavy(sheet: Sheet) -> list[Problem]:
    return [Problem("heavy", f"{cartons_of(r)}: gross {kg(r.gross)}. The ERP accepts at most {kg(HEAVIEST)}", i)
            for i, r in enumerate(sheet.rows) if r.gross > HEAVIEST]


def impossible(sheet: Sheet) -> list[Problem]:
    """Lines that nobody can enter, not even anyway: the ERP wants the length, width and height of every carton, and a carton stands in one line only."""
    out = [Problem("box", f"{cartons_of(r)}: gross must be more than net" if r.gross <= r.net
                   else f"{cartons_of(r)}: the size of this box is not known. Under Box size write the boxes that are used, for example 60x30x40, 60x30x20", i)
           for i, r in enumerate(sheet.rows) if box_for(sheet, r) is None]
    order = sorted(range(len(sheet.rows)), key=lambda i: sheet.rows[i].first)
    return out + [Problem("twice", f"{cartons_of(sheet.rows[b])}: these carton numbers are in another line too ({cartons_of(sheet.rows[a])})", b)
                  for a, b in zip(order, order[1:]) if sheet.rows[b].first <= sheet.rows[a].last]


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
    return out + [_unusual(rows[i], i, want, "the other sizes") for i, want in _out_of_line(rows).items() if i not in odd] + _swapped_boxes(rows)


OFF, HEAVIER, SPARE = 0.12, 0.20, 500       # how far a weight may be below or above what the other lines say, and grams on top


def _far_off(rows: list[Row], odd: list[Problem]) -> list[Problem]:
    """A carton with few pieces weighs more than its share: on 156 of the 276 packing lists that people had typed into the ERP until 29 December 2026 the rule above asked about a weight
    that was right. So where the weights are plainly written (`firm`), only one that is far from all other lines together is asked: 50 of the 276. A misread 2 or 3 kilos
    is found at least as often as before; a single kilo less often, therefore every other line keeps the strict rule."""
    if not any(p.row is not None and rows[p.row].firm for p in odd):
        return odd
    wants = _wanted(rows)
    def far(i: int) -> bool:
        net, want = rows[i].net, wants[i]
        return not -OFF * want - SPARE <= net - want <= HEAVIER * want + SPARE
    return [p for p in odd if p.row is None or not rows[p.row].firm or "of size" not in p.text or far(p.row)]


def _wanted(rows: list[Row]) -> list[float]:
    """What each line should weigh by all the others: pieces x the weight of one, which grows evenly from size to size, and a little for every carton. Lines that stand out count less."""
    import numpy as np                      # not at the start of the program: it is slow on an old PC
    middle = [sum(n) / len(n) if (n := size_numbers(r.size)) else 0.0 for r in rows]
    mean, wide = sum(middle) / len(rows), (max(middle) - min(middle)) or 1.0
    each = np.array([[r.pieces, r.pieces * (m - mean) / wide, 1000.0] for r, m in zip(rows, middle)])
    net, hold = np.array([float(r.net) for r in rows]), np.diag([1e-3, 1e3, 6e5])
    out = []
    for i in range(len(rows)):
        others = np.arange(len(rows)) != i
        weight = others.astype(float)
        for _ in range(6):
            part = each * weight[:, None]
            fit = np.linalg.solve(part.T @ each + hold, part.T @ net)
            miss = np.abs(net - each @ fit)
            near = max(150.0, 1.5 * float(np.median(miss[others]))) if others.any() else 150.0
            weight = others * np.minimum(1.0, near / np.maximum(miss, 1.0))
        out.append(float(each[i] @ fit))
    return out


def _swapped_boxes(rows: list[Row]) -> list[Problem]:
    """A slip of 300 g in one weight turns the small carton into the full one, and every sum still fits. But a full carton is never lighter than a
    small one: true on all 78 real sheets that use both."""
    full, small = _pair(rows)
    full, small = ([i for i, r in enumerate(rows) if r.gross - r.net == box] for box in (full, small))
    if not full or not small:
        return []
    light = [i for i in full if rows[i].net < max(rows[k].net for k in small)]
    heavy = [i for i in small if rows[i].net > min(rows[k].net for k in full)]
    name = lambda i, box, other: Problem("piece_weight", f"{cartons_of(rows[i])}: gross {kg(rows[i].gross)} and net {kg(rows[i].net)} mean the {box} carton, but a {other[0]} "
                                                         f"carton on this page is {other[1]}", i)
    if len(light) <= len(heavy):
        return [name(i, "full", ("small", "heavier")) for i in light]
    return [name(i, "small", ("full", "lighter")) for i in heavy]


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
