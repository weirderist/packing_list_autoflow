"""Independent readings of one page -> one Sheet. What two readers do not agree on, or are not sure of together, is a doubt.

The page may be looked at more than once: every look cuts the strokes out of the photo in another way, and gives one reading of each reader. A line
counts when both readers saw the same values in it, in whatever look, and never saw anything else together."""
from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy

from ..checks import BOXES, _pair, box_text
from ..sheet import Row, Sheet, same_style
from . import decode as D
from .parse import FIELDS, HEAD, HEADER, LINE, LINES, NAMES, TOTAL, Ink, Parsed, _doubt, distance

USUAL = {box_text([size]) for size in BOXES.values()}                   # 40x30x40, 40x30x20
LIMIT = 0.80        # below this a sign counts as not read, where only the text of a reader is known
HALF = 0.5          # one reader may be less sure when the other one is surer, but never below this share of what a value needs
NO_SECOND = "second reading"
NEAR, CLEARER = 6.0, 3.0    # nats: how badly an order of the ERP may fit the ink, and how much worse every other order has to fit
Orders = "Mapping[str, Sequence[str]]"      # what the ERP knows: order number -> its styles


def listed_order(readings: Sequence[Parsed], orders: Orders) -> str:
    """The one order of the ERP that each reader finds on its own in the ink, and whose style is on the sheet too; or "".
    Half of the ERP's orders have a neighbour that differs by one digit, so neither the list nor the style is enough alone. On 50 real sheets this
    settled 14 of 22 unclear numbers and none wrongly, also when the true order was taken out of the list. Where the neighbour has a style like the one on the
    sheet, nothing else tells the two apart, so the ink has to be twice as clear."""
    found = set()
    for r in readings:
        known = sorted((cost, number) for number, cost in r.orders.items() if number in orders)
        if not known or known[0][0] > NEAR:
            return ""
        alike = any(len(no) == len(known[0][1]) and sum(a != b for a, b in zip(no, known[0][1])) == 1 and any(same_style(r.sheet.style, s) for s in styles) for no, styles in orders.items())
        if min([r.orders_end] + [cost for cost, _ in known[1:]]) - known[0][0] < CLEARER * (1 + alike):
            return ""
        found.add(known[0][1])
    number = found.pop() if len(found) == 1 and len(readings) > 1 else ""
    return number if number and any(same_style(r.sheet.style, style) for r in readings for style in orders[number]) else ""


def join(readings: Sequence[Parsed], limit: float = LIMIT, development: bool = False, orders: Orders | None = None) -> Sheet:
    """`readings`: the first reader's and the second reader's page of the first look, then of the next one, and so on. A single reading is good for nothing but development: every value becomes a doubt.
    `orders`: with them an order number that is not clear by itself may still be settled."""
    if not readings:
        raise ValueError("no reading")
    if len(readings) == 1:
        readings = [readings[0], readings[0]]
        single = not development
    else:
        single = False
    one, two = readings[0].sheet, readings[1].sheet
    out = Sheet(total=one.total)
    for name in one.doubts + two.doubts:
        if name not in (TOTAL, HEADER, *HEAD.values()):
            _doubt(out.doubts, name)
    if single:
        _doubt(out.doubts, NO_SECOND)
    _join_heading(out, readings[::2], readings[1::2], limit, orders)

    looks = _same_lines(readings)
    if not looks:
        _doubt(out.doubts, LINES)
        out.rows = deepcopy(one.rows)
    elif all(len(p.ink) == len(p.sheet.rows) for p in looks) and not single:
        out.rows, near, weak = _rows(looks[::2], looks[1::2], limit)
        clear, lines = not any(r.doubts for r in out.rows), sum(r.total for r in out.rows)
        _join_total(out, readings[::2], readings[1::2], limit, lines if clear else None)
        if not clear or TOTAL in out.doubts or out.total != lines or not _proves(readings[::2], readings[1::2], lines):
            for k in weak:                                              # the page total does not stand behind the pieces
                _doubt(out.rows[k].doubts, NAMES["pieces"])
        if clear and not near:                                          # every line is clear, but too many signs had to be bent for it
            _doubt(out.doubts, TOTAL)
        return out
    else:
        out.rows = [_row(*pair, limit, single) for pair in zip(looks[0].sheet.rows, looks[1].sheet.rows, looks[0].sure, looks[1].sure)]
    _join_total(out, readings[::2], readings[1::2], limit)
    return out


def _join_heading(out: Sheet, first: Sequence[Parsed], second: Sequence[Parsed], limit: float, orders: Orders | None) -> None:
    """Each entry of the heading as both readers saw it clearly, in whatever look, and never two different things. When no look shows it clearly to both,
    it stays as the first look has it, with a doubt."""
    a, b = first[0], second[0]
    if any(all(HEADER in p.sheet.doubts for p in family) for family in (first, second)):
        _doubt(out.doubts, HEADER)                                      # a line of the heading that one of them never understood
    sure = lambda p, name: p.head.get(name, 0.0)
    clear = lambda family, name: [p for p in family if getattr(p.sheet, name) and HEAD[name] not in p.sheet.doubts]
    for name in HEAD:
        x, y = getattr(a.sheet, name), getattr(b.sheet, name)
        if name in ("style", "colour"):                                 # words: a wrong letter does no harm, the ERP knows the style
            pairs = [(p, q) for p in clear(first, name) for q in clear(second, name) if _alike(getattr(p.sheet, name), getattr(q.sheet, name))]
            p, q = max(pairs, key=lambda pq: sure(pq[0], name) + sure(pq[1], name), default=(a, b))
            setattr(out, name, getattr((p if sure(p, name) >= sure(q, name) else q).sheet, name))
            doubt = not pairs and (HEAD[name] in a.sheet.doubts + b.sheet.doubts or not _alike(x, y))
        else:
            seen = [{getattr(p.sheet, name) for p in clear(family, name) if sure(p, name) >= limit} for family in (first, second)]
            both = seen[0] & seen[1]
            if name == "order" and len(seen[0] | seen[1]) > 1:           # one clear look at another number is enough for a doubt
                both = seen[0] | seen[1]
            doubt = len(both) != 1 and (len(both) > 1 or x != y or HEAD[name] in a.sheet.doubts + b.sheet.doubts or bool(x) and min(sure(a, name), sure(b, name)) < limit)
            seen_ = Counter(v for p in (*first, *second) if (v := getattr(p.sheet, name))) if doubt else {}
            # What is not clear is filled in as most looks have it, for the person who compares it.
            most = max(seen_, key=seen_.get) if seen_ else x
            if name == "box" and most:                                  # some looks see only one of the two boxes of the page
                most = max((v for v in seen_ if {*most.split(", ")} <= {*v.split(", ")} <= USUAL), key=len, default=most)
            setattr(out, name, next(iter(both)) if len(both) == 1 else most)
            if name == "ship" and doubt and (mode := _mode_by_letters(first, second, limit)):
                out.ship, doubt = mode, False
        if doubt:
            _doubt(out.doubts, HEAD[name])
    for size in out.box.split(", "):                                    # so many cartons of that size, when both readers saw the same number most of the time
        one, two = (Counter(p.sheet.by_box[size] for p in family if size in p.sheet.by_box) for family in (first, second))
        n, times = max((one + two).items(), key=lambda v: v[1], default=(0, 0))
        if one[n] and two[n] and 2 * times > sum((one + two).values()):     # also when the page seems to have fewer cartons: a line may be missing
            out.by_box[size] = n
    if orders and HEAD["order"] in out.doubts:
        found = {number for pair in zip(first, second) if (number := listed_order(pair, orders))}
        if len(found) == 1:
            out.order = found.pop()
            out.doubts.remove(HEAD["order"])


def _mode_by_letters(first: Sequence[Parsed], second: Sequence[Parsed], limit: float) -> str:
    """SEA or AIR when both readers saw the three letters clearly behind the label, each in two looks, and nobody in any look saw anything that is as near
    to the other word. The label itself and the colon may be unclear: the two words have no letter in the same place. "" when it has to be asked."""
    seen = [m for p in (*first, *second) for m in p.modes]
    for word, other in (("SEA", "AIR"), ("AIR", "SEA")):
        if all(distance(m.word, word) < distance(m.word, other) for m in seen) and all(p.sheet.ship in ("", word) for p in (*first, *second)) and all(
                len({m.ink for p in family for m in p.modes if m.word == word and m.sure >= limit}) >= 2 for family in (first, second)):
            return word
    return ""


def _alike(x: str, y: str) -> bool:
    return distance(x, y) <= max(len(x), len(y)) // 4


def _join_total(out: Sheet, first: Sequence[Parsed], second: Sequence[Parsed], limit: float, lines: int | None = None) -> None:
    """The page total that both readers saw clearly, and no other one. `lines`: what the lines add up to, when every one of them is clear. Then the
    total only has to look like it for both readers, and for one of them it has to be the most probable text: otherwise the paper says something else."""
    if all(p.sheet.total is None for p in (*first, *second)):
        return                                                          # none is written: check() says so
    if lines is not None:
        costs = [min((p.totals.get(lines, math.inf) for p in family), default=math.inf) for family in (first, second)]
        if max(costs) <= D.LIMITS.line and min(costs) <= D.MENDED:
            out.total = lines
            return
    clear = [{p.sheet.total for p in family if TOTAL not in p.sheet.doubts and p.head.get("total", 0.0) >= limit} - {None} for family in (first, second)]
    both = clear[0] & clear[1]
    if len(both) == 1:
        out.total = both.pop()
    # Both had to mend it to make the page fit: then it is wrong on the paper.
    if len(clear[0] & clear[1]) != 1 or all(all(p.mended_total for p in family if p.sheet.total == out.total) for family in (first, second)):
        _doubt(out.doubts, TOTAL)


def _proves(first: Sequence[Parsed], second: Sequence[Parsed], total: int) -> bool:
    """No other page total is nearly as likely for the readers: 258 that could be 308 says nothing about 28 pieces that could be 78."""
    clear = [max((min([c for n, c in p.totals.items() if n != total], default=D.DEPTH) - p.totals.get(total, math.inf) for p in family), default=0.0) for family in (first, second)]
    return _both(*clear, D.LIMITS.margin)


def _same_lines(readings: Sequence[Parsed]) -> list[Parsed]:
    """The looks in which both readers took the same lines of the page for the table. Corrections below it may be understood in two ways: then none."""
    kinds = []
    for a, b in zip(readings[::2], readings[1::2]):
        if a.sources == b.sources and a.sources not in kinds:
            kinds.append(a.sources)
    if len(kinds) != 1:
        return []
    return [p for a, b in zip(readings[::2], readings[1::2]) if a.sources == b.sources == kinds[0] for p in (a, b)]


def row_sources(readings: Sequence[Parsed]) -> list[int]:
    """Which line of the page each row of join(readings) comes from."""
    return ((_same_lines(readings) if len(readings) > 1 else []) or readings)[0].sources


# --- the carton lines

def _both(x: float, y: float, need: float) -> bool:
    """Two readers that do not know of each other saw the same: what they are sure of adds up."""
    return min(x, y) >= HALF * need and x + y >= 2 * need


def _values(row: Row) -> tuple:
    return tuple(getattr(row, f) for f in FIELDS)


def _seen(family: Sequence[Parsed], k: int) -> dict[tuple, list[tuple[Ink, dict[str, float]]]]:
    """What one reader saw in a line: the values, and the ink of every look that shows them."""
    found: dict[tuple, list] = {}
    for p in family:
        if not p.ink[k].unknown:
            found.setdefault(_values(p.sheet.rows[k]), []).append((p.ink[k], p.sure[k]))
    return found


def _agreed(one: dict[tuple, list], two: dict[tuple, list]) -> list[tuple]:
    """The values that both readers saw. What breaks a rule of the page counts only when they saw nothing together that fits: it may be a misreading,
    and when it is a slip of the writer, both have to mend it, and that is asked about."""
    both = [v for v in one if v in two]
    return [v for v in both if any(ink.margins for ink, _ in one[v]) and any(ink.margins for ink, _ in two[v])] or both


def _in_order(ways: list[list[tuple]]) -> list[list[tuple]]:
    """A line that was read in two ways: the carton numbers of the lines beside it may leave only one."""
    out = list(ways)
    for _ in ways:
        old = list(out)
        for k, found in enumerate(out):
            if len(found) > 1:
                above, below = out[k - 1] if k else [(0, 0)], out[k + 1] if k + 1 < len(out) else []
                fits = [v for v in found if (len(above) != 1 or above[0][1] + 1 == v[0]) and (len(below) != 1 or v[1] + 1 == below[0][0])]
                out[k] = fits if len(fits) == 1 else found
        if out == old:
            break
    return out


SUMS = 5.0                      # nats: how clear the pieces have to be in each reader when the page total does not prove them
STEADY = 6.0                    # nats: a digit that stands in both weights has to be this clear in the middle look too. A 7 that one look of many takes for a sure 9
                                # was wrong in both weights: this finds 257 of 282 such lines in 46,489 made-up pages, and asks about 4 of 100 right ones


def _clearest(seen: dict[tuple, list], value: tuple) -> tuple[Ink, dict[str, float]]:
    """All looks that show the same values: each value is as clear as in its clearest look. What the same reader saw instead in another look counts
    against it."""
    looks = seen[value]
    inks = [ink for ink, _ in looks if ink.margins]
    sure = {f: max(known.get(f, 0.0) for _, known in looks) for f in FIELDS}
    if not inks:
        return Ink({}), sure                                            # breaks a rule: only parse.py could read it
    margins, twin, one = {f: max(i.margins[f] for i in inks) for f in FIELDS}, max(i.twin for i in inks), max(i.one for i in inks)
    for other, looks_ in seen.items():
        rivals = [ink for ink, _ in looks_ if ink.margins]
        if other == value or not rivals:
            continue
        for k, f in enumerate(FIELDS):
            if other[k] != value[k]:
                margins[f] -= max(i.margins[f] for i in rivals)
        if other[-2:] != value[-2:]:
            twin -= max(min(i.twin, D.DEPTH) for i in rivals)
    steady = statistics.median(i.twin for k, i in enumerate(inks) if i not in inks[:k])
    return Ink(margins, twin, one, any(i.bare for i in inks), min(i.cost for i in inks), set.intersection(*(i.mended for i in inks)), steady=steady), sure


HEAVY, LIKE = 5000, (0, 1, 5)   # grams, and the tenths of the gross weight that may be a 3, 4 or 8: a small carton with so much in it is asked then. 5 of 13 weights that all
                                # four readers took for others on made-up pages were a full carton that became a small one like this
OFTEN = 0.5                     # share of the looks of each reader. Costs 3 of 455 clear lines on 40 real sheets, and 1 of 90 made-up sheets that were right
NUMBERS = 0.25                  # the same for the carton numbers: 3 of 11 wrong sheets among 10,528 made-up ones had 14 to 22 = 11 on the paper. Costs 5 of 527 right ones,
                                # and 3 of 522 real lines

SAID = 2.0                      # nats: from here on a size is asked when even one look read another one and the page made it fit. A 44 that looked like 55 became 42


def _written(seen: dict[tuple, list], value: tuple) -> set[tuple]:
    """What the ink said in many looks of one reader where the rules of the page want another value: (field, what stands there). When the other reader
    saw the very same there, it stands on the paper: a slip of the writer (gross 3.9 with net 7.9). One look of many that reads what fits proves
    nothing: that is how all 5 wrong sheets among 4,648 made-up ones came through."""
    said = Counter(pair for ink, _ in seen[value] for pair in ink.said)
    for other, looks in seen.items():
        if not any(ink.margins for ink, _ in looks):                    # breaks a rule of the page
            said.update({(f, v): len(looks) for f, v, w in zip(FIELDS, other, value) if v and v != w})
    looks = sum(map(len, seen.values()))
    stroke = lambda v, w: v > w and str(v).endswith(str(w))              # 17 for 7: a stroke in front of the number, no other number
    return {(f, v) for (f, v), n in said.items() if (n >= OFTEN * looks if f not in ("first", "last") else n >= NUMBERS * looks and not stroke(v, value[FIELDS.index(f)]))}


def _elsewhere(one: dict[tuple, list], two: dict[tuple, list], value: tuple) -> set[str]:
    """The fields in which some look of either reader, one that fits the rules of the page, shows something else than the values of the line."""
    return {f for seen in (one, two) for other, looks in seen.items() if any(ink.margins for ink, _ in looks) for f, a, b in zip(FIELDS, other, value) if a != b}


def _rows(first: Sequence[Parsed], second: Sequence[Parsed], limit: float, limits: D.Limits = D.LIMITS) -> tuple[list[Row], bool, list[int]]:
    """The rows as both readers have them, whether they are near enough to the ink all together, and those whose pieces are only good enough when the
    page total proves them. How strange a weight or a size is, is measured against the rows that both agree on: a line that one of them misread
    proves nothing."""
    rows, agreed, others = [], {}, {}
    seen = [(_seen(first, k), _seen(second, k)) for k in range(len(first[0].sheet.rows))]
    ways = _in_order([_agreed(one, two) for one, two in seen])
    for k, (x, y) in enumerate(zip(first[0].sheet.rows, second[0].sheet.rows)):
        one, two = seen[k]
        both = ways[k]
        asks = {name for p in (*first, *second) for name in p.ink[k].asks}
        if len(both) != 1:
            rows.append(_open(x, y, one, two, both, first[0].ink[k].unknown, second[0].ink[k].unknown))
            continue
        row = Row(*both[0], sorted(asks))
        rows.append(row)
        for f in {f for f, _ in _written(one, both[0]) & _written(two, both[0])}:
            _doubt(row.doubts, NAMES[f])
        (ink, sure), (ink2, sure2) = _clearest(one, both[0]), _clearest(two, both[0])
        if ink.margins and ink2.margins:
            agreed[k] = ink, ink2
            others[k] = _elsewhere(one, two, both[0])
            for f in {"first", "last", "size"} & others[k]:             # nothing else on the page proves these; for the pieces see `weak`
                _doubt(row.doubts, NAMES[f])
            if any(name == "size" and ink.cost >= SAID for looks in (one, two) for ink, _ in looks[both[0]] for name, _ in ink.said):
                _doubt(row.doubts, NAMES["size"])
        else:
            for f in FIELDS:
                if min(sure[f], sure2[f]) < limit:
                    _doubt(row.doubts, NAMES[f])

    kept = [rows[k] for k in agreed]
    sound = [i for i, (x, y) in enumerate(agreed.values()) if all(_both(x.margins[f], y.margins[f], D._need(f, limits, x.bare or y.bare)) for f in FIELDS)]
    strange, box = D.against_the_others(kept, sound), D.against_its_box(kept)
    odd = D.uneven(kept, strange)
    for i, (k, (x, y)) in enumerate(agreed.items()):
        row, least = rows[k], min(limits.weight + strange[i] ** 2 / 2 + box[i], D.TWIN)
        if min(x.twin, y.twin) < least or min(x.steady, y.steady) < STEADY or min(x.one, y.one) < max(D.ONE, least) or i in odd["net"]:
            D._weights_doubt(row)
        for f in FIELDS:
            need = D._need(f, limits, x.bare or y.bare, strange[i], box[i])
            if f == "size" and i in odd["size"]:
                need = max(need, D.STEP)
            # Both readers had to mend the same value to make it fit: then it is wrong on the paper, and no misreading.
            if not _both(x.margins[f], y.margins[f], need) or f in x.mended & y.mended:
                _doubt(row.doubts, NAMES[f])
    full, small = _pair(rows)
    for row in rows:                                                    # one digit, 6.1 for 6.4, turns a full carton into a small one, and every rule still fits
        if full - small == 300 and row.gross - row.net == small and row.net >= HEAVY and row.gross // 100 % 10 in LIKE:
            D._weights_doubt(row)
    D._same_size_same_doubt(rows)
    # A weight that does not fit the other lines may just as well be right, and the pieces misread: 51 was read as 59 by both.
    weak = [k for i, (k, (x, y)) in enumerate(agreed.items()) if "pieces" in others[k] or strange[i] > D.ODD or not all(_both(x.margins[f], y.margins[f], SUMS) for f in ("cartons", "pieces", "total"))]
    return rows, all(sum(pair[i].cost for pair in agreed.values()) <= limits.page for i in (0, 1)), weak


def _open(x: Row, y: Row, one: dict[tuple, list], two: dict[tuple, list], both: list[tuple], unknown: list[str], unknown2: list[str]) -> Row:
    """A line that the readers saw differently, as a person gets it to correct: what adds up and was seen in most looks, with a doubt wherever another
    reading differs."""
    fits = {v: sum(len(seen.get(v, ())) for seen in (one, two)) for seen in (one, two) for v in seen if any(ink.margins for ink, _ in seen[v])}
    if fits and not both and (one or LINE in unknown) and (two or LINE in unknown2):
        best = max(fits, key=fits.get)
        row = Row(*best, [LINE] if not one or not two else [])
        for name in [NAMES[f] for k, f in enumerate(FIELDS) if any(v[k] != best[k] for v in (*one, *two))] if one and two else ():
            _doubt(row.doubts, name)
        return row
    row = Row(*_values(y if LINE in unknown and LINE not in unknown2 else x), [*unknown])
    others = [_values(x), _values(y)] if not both else both
    for name in [*unknown2, *([] if LINE in row.doubts + unknown2 else [NAMES[f] for f, *v in zip(FIELDS, *others) if len(set(v)) > 1])]:
        _doubt(row.doubts, name)
    if not row.doubts:
        _doubt(row.doubts, LINE)
    return row


def _row(x: Row, y: Row, sure_x: dict[str, float], sure_y: dict[str, float], limit: float, single: bool) -> Row:
    """A line of two readings of which only the texts are known."""
    keep = y if LINE in x.doubts and LINE not in y.doubts else x
    row = Row(*_values(keep), [*x.doubts])
    for name in y.doubts:
        _doubt(row.doubts, name)
    if LINE in row.doubts:
        return row
    for f in FIELDS:
        if single or getattr(x, f) != getattr(y, f) or min(sure_x.get(f, 0.0), sure_y.get(f, 0.0)) < limit:
            _doubt(row.doubts, NAMES[f])
    return row
