"""Independent readings of one page -> one Sheet. What two readers do not agree on, or are not sure of together, is a doubt.

The page may be looked at more than once: every look cuts the strokes out of the photo in another way, and gives one reading of each reader. A line
counts when both readers saw the same values in it, in whatever look, and never saw anything else together."""
from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace

from ..checks import BOXES, FROM_LIST, _pair, box_text
from ..known import style_of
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
        _by_the_numbers_around(out.rows, looks)
        alone = Sheet()
        _join_total(alone, readings[::2], readings[1::2], limit)
        if TOTAL not in alone.doubts and alone.total:
            _by_the_page_total(out.rows, alone.total, looks)
        clear, lines = not any(r.doubts for r in out.rows), sum(r.total for r in out.rows)
        counted = not any(COUNTS & {*r.doubts} for r in out.rows)       # an unclear weight says nothing about the pieces
        _join_total(out, readings[::2], readings[1::2], limit, lines if counted else None)
        if not counted or TOTAL in out.doubts or out.total != lines or not _proves(readings[::2], readings[1::2], lines):
            for k in weak:                                              # the page total does not stand behind the pieces
                _doubt(out.rows[k].doubts, NAMES["pieces"])
        else:                                                           # the total stands behind the pieces, and every look of both readers behind the weight: it is unusual on the paper
            for r in out.rows:
                if getattr(r, "odd", False) and {*r.doubts} <= {NAMES["gross"], NAMES["net"]}:
                    r.doubts = []
        if clear and not near:                                          # every line is clear, but too many signs had to be bent for it
            _doubt(out.doubts, TOTAL)
        return out
    else:
        out.rows = [_row(*pair, limit, single) for pair in zip(looks[0].sheet.rows, looks[1].sheet.rows, looks[0].sure, looks[1].sure)]
        _not_turned(out.rows, looks)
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
            if name == "colour":                                        # the doubt stays: with several colours in the ERP a person says yes
                out.colour = _by_words((*first, *second)) or out.colour
    if not out.box or HEAD["box"] in out.doubts:                        # each reader sees the digits of the usual boxes, one of its looks has them all right, and nobody saw any other box
        seen = [[b for p in family for b in p.boxes] for family in (first, second)]
        texts = {text for some in seen for text, _ in some}
        usual = all({*p.sheet.box.split(", ")} - {""} <= USUAL for p in (*first, *second))
        most = Counter(p.sheet.box for p in (*first, *second) if p.sheet.box).most_common(1)
        if len(texts) == 1 and all(any(cost == 0 for _, cost in some) for some in seen) and usual:
            out.box = texts.pop()
            out.doubts = [d for d in out.doubts if d != HEAD["box"]]
        elif usual and most and all(sum(p.sheet.box == most[0][0] for p in family) >= 4 for family in (first, second)) and all({*p.sheet.box.split(", ")} - {""} <= {*most[0][0].split(", ")} for p in (*first, *second)):
            out.box = most[0][0]                                        # the same in four looks of each reader, and no look has anything else
            out.doubts = [d for d in out.doubts if d != HEAD["box"]]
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
        elif _listed_with_its_style(out.order, first, second, orders, limit):
            out.doubts.remove(HEAD["order"])
    if orders and out.order in orders and HEAD["order"] not in out.doubts:
        listed = orders[out.order]
        if len(listed) == 1 and (same := [s for s in (style_of(listed[0]), listed[0]) if same_style(out.style, s)]):
            out.style = min(same, key=lambda s: distance(s, out.style))                                         # the same style, as the ERP spells it
        elif len(listed) == 1 and {HEAD["style"], HEADER} & {*out.doubts}:
            out.style = style_of(listed[0])
            _doubt(out.doubts, FROM_LIST)
        if HEADER in out.doubts and out.box:                            # order and box are known. The only thing left that such a line could say is the ship mode, and that is asked when it is not clear
            out.doubts.remove(HEADER)


WORDS = ("BLACK WHITE BLUE NAVY RED GREEN GREY GRAY YELLOW ORANGE PINK PURPLE BROWN BEIGE CREAM IVORY OLIVE KHAKI MAROON WINE LAVENDER LILAC MINT AQUA TURQUOISE TEAL ROYAL SKY LIGHT DARK MELANGE "
         "DENIM INDIGO STONE SAND CAMEL TAUPE MOCHA COFFEE CHOCOLATE RUST CORAL PEACH MUSTARD GOLD SILVER CHARCOAL ANTHRACITE PETROL BORDEAUX BURGUNDY FUCHSIA MAGENTA VIOLET ROSE LIME NATURAL ECRU "
         "OFF MULTI PRINT PRINTED STRIPE STRIPED CHECK FLORAL").split()


def _colour_words(text: str) -> tuple[str, int, int]:
    """An unclear colour with each word put right to the nearest word that colours are made of: LOLUE to BLUE. Gives also how many words are known now, and how many are not."""
    known = unknown = 0
    def right(m: re.Match) -> str:
        nonlocal known, unknown
        word = m[0].translate(str.maketrans("01586", "OISBG"))
        near = sorted((distance(word, w) - (len(w) > 5) / 2, w) for w in WORDS) if len(word) > 2 else []
        if near and near[0][0] <= max(1, len(word) // 3 + (len(word) > 4)) and near[1][0] > near[0][0]:
            known += 1
            return near[0][1]
        unknown += 1
        return m[0]
    return re.sub(r"[A-Z0-9]+", right, text.upper()), known, unknown


def _by_words(looks: Iterable[Parsed]) -> str:
    """The colour that the looks of all readers come to when their words are put right: the one with the most words known, and then the most frequent. "" when no two looks see the same word."""
    seen, words = Counter(), Counter()
    for p in looks:
        text, known, unknown = _colour_words(p.sheet.colour)
        if known and not (known == 1 and text.split()[0] in ("OFF", "LIGHT", "DARK") and not unknown):
            seen[known - unknown, text] += 1
            words.update({w for w in re.findall("[A-Z]+", text) if w in WORDS})
    best = max(seen, key=lambda k: (k[0], seen[k]), default=None)
    return best[1] if best and any(words[w] >= 2 for w in re.findall("[A-Z]+", best[1])) else ""


def _listed_with_its_style(number: str, first: Sequence[Parsed], second: Sequence[Parsed], orders: Orders, limit: float) -> bool:
    """A number without 9 digits is never clear by itself, because its neighbours are real orders too. But when each reader sees it clearly in two looks, and no other order of the list in any,
    and each sees exactly the style that this order has in the ERP, then both say the same."""
    if number not in orders:
        return False
    seen = [[re.sub(r"\D", "", p.sheet.order) for p in family] for family in (first, second)]
    if any(n != number and n in orders for some in seen for n in some):
        return False
    return all(sum(n == number and p.head.get("order", 0.0) >= limit for n, p in zip(some, family)) >= 2 and any(same_style(p.sheet.style, name, True) for p in family for s in orders[number] for name in (style_of(s), s))
               for some, family in zip(seen, (first, second)))


def _mode_by_letters(first: Sequence[Parsed], second: Sequence[Parsed], limit: float) -> str:
    """SEA or AIR when both readers saw the three letters clearly behind the label, each in two looks, or less clearly in three or four, and nobody in any look saw anything that is as near
    to the other word. The label itself and the colon may be unclear: the two words have no letter in the same place. "" when it has to be asked."""
    seen = [m for p in (*first, *second) for m in p.modes]
    for word, other in (("SEA", "AIR"), ("AIR", "SEA")):
        if any(distance(m.word, word) >= distance(m.word, other) < 3 for m in seen) or any(p.sheet.ship not in ("", word) for p in (*first, *second)):
            continue                                                    # "ODE" has no letter of either in its place and says nothing
        looks = [{m.ink: m.sure for p in family for m in p.modes if m.word == word} for family in (first, second)]
        clear = [sum(sure >= limit for sure in some.values()) >= 2 for some in looks]
        half = [sum(sure >= 0.5 for sure in some.values()) for some in looks]
        if all(ok or n >= 4 or n >= 3 and max(some.values()) >= limit for ok, n, some in zip(clear, half, looks)):          # clear twice, or the same three letters in four looks, or in three of which one is clear
            return word
        if any(clear) and all(len(some) >= 4 for some in looks):        # clear for one reader, and the other sees the same word in four looks, but cannot read the small print before it
            return word
    return ""


def _alike(x: str, y: str) -> bool:
    return distance(x, y) <= max(len(x), len(y)) // 4


COUNTS = {LINE, NAMES["first"], NAMES["cartons"], NAMES["pieces"], NAMES["total"]}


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


def _both_saw(looks: Sequence[Parsed], k: int, **values) -> bool:
    """Some look of each of the two readers shows these values: what follows from the rest of the page never takes the place of the second reading. What a look does not know and
    has only worked out, a line total that is not written, it has not seen."""
    names = {NAMES[f] for f in values}
    return all(any(not names & {*p.ink[k].unknown} and all(getattr(p.sheet.rows[k], f) == v for f, v in values.items()) for p in family) for family in (looks[::2], looks[1::2]))


def _by_the_numbers_around(rows: list[Row], looks: Sequence[Parsed]) -> None:
    """The line above ends with 19, the line below begins with 24, and there are 4 cartons between them: 20 to 23, whatever 33 looks like. A line that was not found shows here:
    then the numbers around leave more room than the line has cartons. Below the last line nothing proves that, so there some reader must have seen the number."""
    asked, count = NAMES["first"], NAMES["cartons"]
    for k, row in enumerate(rows):
        above, below = rows[k - 1] if k else None, rows[k + 1] if k + 1 < len(rows) else None
        first = above.last + 1 if above else 1
        last = first + row.cartons - 1
        if LINE in row.doubts or row.cartons < 1 or above and (asked in above.doubts or LINE in above.doubts) or row.cartons * row.pieces != row.total:
            continue
        if (row.first, row.last) == (first, last) and asked not in row.doubts:
            continue
        if below:
            proved = below.first == last + 1 and asked not in below.doubts and LINE not in below.doubts
        else:
            proved = (row.first, row.last) == (first, last) or any((p.sheet.rows[k].first, p.sheet.rows[k].last) == (first, last) for p in looks) or (
                row.cartons == 1 and str(row.first) == f"1{first}")              # 118 for 18: a stroke in front of it
        if proved and _both_saw(looks, k, first=first, last=last):
            row.first, row.last, row.doubts = first, last, [d for d in row.doubts if d not in (asked, count) or d in getattr(row, "firm", ())]


def _by_the_page_total(rows: list[Row], total: int, looks: Sequence[Parsed]) -> None:
    """A page total that is clear by itself proves the pieces of every line when they add up to it. When one line is open, it says what stands there, and some reader must have
    seen it. Two lines that are open may both be wrong by the same number, so they count only when nothing else was seen there."""
    names = {NAMES["pieces"], NAMES["total"]}
    if any(LINE in r.doubts or r.cartons < 1 for r in rows):
        return
    open_ = [k for k, r in enumerate(rows) if names & {*r.doubts}]
    if open_ and any({*r.doubts} - names for r in rows):                # something else is unclear too: then a person sees these lines all the same, and with them a wrong weight that
        return                                                          # nobody would look at any more (2 of 22 wrong pages in a test of 17,311)
    if len(open_) == 1:
        row = rows[open_[0]]
        left = total - sum(r.total for r in rows) + row.total
        if left > 0 and left % row.cartons == 0 and (left == row.total or any(p.sheet.rows[open_[0]].total == left for p in looks)):
            row.pieces, row.total = left // row.cartons, left
    if sum(r.total for r in rows) == total and all(r.cartons * r.pieces == r.total for r in rows) and (len(open_) == 1 or len(open_) == 2 and all(
            p.ink[k].unknown or p.sheet.rows[k].total == rows[k].total for k in open_ for p in looks)) and all(_both_saw(looks, k, pieces=rows[k].pieces, total=rows[k].total) for k in open_):
        strange = D.against_the_others(rows, [k for k, r in enumerate(rows) if not r.doubts])
        for k in open_:
            if strange[k] > D.ODD:                                      # 32 pieces were struck out for 29, and the total was left as it was: only the weight tells
                D._weights_doubt(rows[k])
                continue
            rows[k].doubts = [d for d in rows[k].doubts if d not in names or d in getattr(rows[k], "firm", ())]
    if sum(r.total for r in rows) == total and rows[0].first == 1 and not any(names & {*r.doubts} or r.cartons * r.pieces != r.total for r in rows):
        ends = [0]                                                      # no line is missing, so the cartons count themselves
        for r in rows:
            ends.append(ends[-1] + r.cartons)
        if 3 * sum(r.last == end for r, end in zip(rows, ends[1:])) >= 2 * len(rows):
            for k, (r, before, end) in enumerate(zip(rows, ends, ends[1:])):
                if not _both_saw(looks, k, first=before + 1, last=end):
                    continue
                r.first, r.last, r.doubts = before + 1, end, [d for d in r.doubts if d not in (NAMES["first"], NAMES["cartons"]) or d in getattr(r, "firm", ())]
        _by_the_chain(rows, looks)


def _by_the_chain(rows: list[Row], looks: Sequence[Parsed]) -> None:
    """The pieces of all lines are proven, so no line is missing and each has as many cartons as stand there. Then the carton numbers of a line are proven when they are as many,
    and go on from the line above to the line below: one look of many that saw another number says nothing. A line whose own numbers do not fit its cartons ("03-06" with 6 x 38) is
    a slip of the writer. It is asked by itself, and the lines below it go on from what stands there."""
    asked, count = NAMES["first"], NAMES["cartons"]
    for k, r in enumerate(rows):
        goes_on = r.first == (rows[k - 1].last + 1 if k else 1) and (k + 1 == len(rows) or rows[k + 1].first == r.last + 1)
        if goes_on and r.last - r.first + 1 == r.cartons and _both_saw(looks, k, first=r.first, last=r.last, cartons=r.cartons):
            r.doubts = [d for d in r.doubts if d not in (asked, count) or d in getattr(r, "firm", ())]
            if NAMES["size"] in r.doubts and NAMES["size"] not in getattr(r, "firm", ()) and _same_size_in(rows, looks, k):
                r.doubts.remove(NAMES["size"])


def _same_size_in(rows: list[Row], looks: Sequence[Parsed], k: int) -> bool:
    """The carton numbers of this line are proven. A look that saw other ones divided the digits in front of the line in another way ("12-127" for 12-12 and size 7), so its size says
    nothing. Do all looks with the right numbers show one size, and clearly for both readers?"""
    row = lambda p: p.sheet.rows[k]
    numbers = max((n := Counter((row(p).first, row(p).last) for p in looks)), key=n.get)
    right = [[p for p in family if p.ink[k].margins and NAMES["size"] not in (*p.ink[k].unknown, *p.ink[k].assumed) and (row(p).first, row(p).last) == numbers] for family in (looks[::2], looks[1::2])]
    if any(len(some) < 3 or 2 * len(some) < len(looks) // 2 for some in right) or _may_be_size(rows, k, {row(p).size for some in right for p in some}):
        return False
    right = [[p for p in some if row(p).size == rows[k].size] for some in right]
    if any(len(some) < 3 for some in right):
        return False
    return min(max(p.ink[k].margins["size"] for p in some) for some in right) >= D.STEP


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
    margins, twin, one, less = {f: max(i.margins[f] for i in inks) for f in FIELDS}, max(i.twin for i in inks), max(i.one for i in inks), 0.0
    for other, looks_ in seen.items():
        rivals = [ink for ink, _ in looks_ if ink.margins]
        if other == value or not rivals:
            continue
        for k, f in enumerate(FIELDS):
            if other[k] != value[k]:
                margins[f] -= max(i.margins[f] for i in rivals)
        if other[-2:] != value[-2:]:
            less += max(min(i.twin, D.DEPTH) for i in rivals)
    each = [i for k, i in enumerate(inks) if i not in inks[:k]]
    others = None
    if all(i.others is not None for i in each):                         # as `twin` and `steady`, for each other pair of weights by itself: (best look, middle look, thin)
        others = {v: (max(some) - less, statistics.median(some), any(i.others[v][1] for i in each if v in i.others)) for v in {v for i in each for v in i.others}
                  for some in [[i.others[v][0] for i in each if v in i.others]]}
    twin -= less
    steady = statistics.median(i.twin for k, i in enumerate(inks) if i not in inks[:k])
    return Ink(margins, twin, one, any(i.bare for i in inks), min(i.cost for i in inks), set.intersection(*(i.mended for i in inks)), steady=steady, short=all(i.short for i in inks),
               others=others), sure


HEAVY, LIKE = 5000, (0, 1, 5)   # grams, and the tenths of the gross weight that may be a 3, 4 or 8: a small carton with so much in it is asked then. 5 of 13 weights that all
                                # four readers took for others on made-up pages were a full carton that became a small one like this
OFTEN = 0.5                     # share of the looks of each reader. Costs 3 of 455 clear lines on 40 real sheets, and 1 of 90 made-up sheets that were right
NUMBERS = 0.25                  # the same for the carton numbers: 3 of 11 wrong sheets among 10,528 made-up ones had 14 to 22 = 11 on the paper. Costs 5 of 527 right ones,
                                # and 3 of 522 real lines

SAID = 2.0                      # nats: from here on a size is asked when even one look read another one and the page made it fit. A 44 that looked like 55 became 42

# nats: from here on, all readers of three pairs together prove a value that two of them alone leave open. See _votes(). A size has more to prove: the order in the ERP settles
# what is left there, and where 46 was made into 48 on the paper, all six readers saw the 48 with 26.
VOTES = {"first": 27.0, "last": 27.0, "size": 36.0, "cartons": 20.0, "pieces": 20.0, "total": 20.0, "gross": 20.0, "net": 20.0}
MANY = 8                        # looks, half of them of each reader: an unusual weight is never believed after the first ones
CERTAIN = 8.0                   # nats: from here on an unusual weight is what stands on the paper, see _no_look_differs()
PRIOR = 12.0                    # nats: how much the weight of the other lines can add


def _votes(first: Sequence[Parsed], second: Sequence[Parsed], k: int, value: tuple) -> dict[str, float]:
    """What the six readers know together about each value of a line. Each has one vote, up to 9 nats: how clearly it saw this value in its best look, less how clearly it saw
    another one, or what its text said before the rules of the page bent it. Empty when they are not six."""
    if max(p.pair for p in first) < 2:
        return {}
    votes: dict[str, float] = dict.fromkeys((*FIELDS, "twin", "one"), 0.0)
    for family in (first, second):
        for pair in range(3):
            looks = [(_values(p.sheet.rows[k]), p.ink[k]) for p in family if p.pair == pair and not p.ink[k].unknown]
            for name in votes:
                own, other = 0.0, 0.0
                for seen, ink in looks:
                    if name in ("twin", "one"):
                        same, clear = seen[-2:] == value[-2:], getattr(ink, name)
                    else:
                        same, clear = seen[FIELDS.index(name)] == value[FIELDS.index(name)], ink.margins.get(name, SLIP)
                    if not same:
                        other = max(other, min(clear, D.DEPTH))
                    elif ink.margins:
                        own = max(own, min(clear, D.DEPTH) - (ink.cost if any(f == name for f, _ in ink.said) else 0.0))
                votes[name] += own - other
    twins = min(votes.pop("twin"), votes.pop("one"))                    # a digit that stands in both weights is one digit
    votes["gross"], votes["net"] = min(votes["gross"], twins), min(votes["net"], twins)
    return votes


def _heavier(rows: list[Row], k: int, looks: Sequence[Parsed]) -> float:
    """How much the pieces speak for the weights of a line against every other pair of weights that some look saw there, in nats: 6 pieces with 1.6 kg, and not with 0.6."""
    row = rows[k]
    others = {(p.sheet.rows[k].gross, p.sheet.rows[k].net) for p in looks if p.ink[k].margins} - {(row.gross, row.net)}
    if not others:
        return 0.0
    sound = [i for i, r in enumerate(rows) if i != k and not r.doubts]

    def odd(gross: int, net: int) -> float:
        tried = [*rows[:k], replace(row, gross=gross, net=net), *rows[k + 1:]]
        return D.against_the_others(tried, sound)[k] ** 2 / 2 + D.against_its_box(tried)[k]
    here = odd(row.gross, row.net)
    return max(-PRIOR, min(PRIOR, min(odd(*other) for other in others) - here))


SLIP = 4.0                      # nats: how much a look counts whose values break a rule of the page: its own margins are not known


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


def _may_be_size(rows: list[Row], k: int, sizes: set[str]) -> bool:
    """Some look showed one of these sizes on this line. That is a question only when it can be one: 53/54 and 28/38 are no sizes, and between 42 and 44 nobody writes 38 when the
    sizes of the page never go down. The ERP compares every size with the order all the same."""
    number = lambda size: [int(n) for n in re.findall(r"\d+", size)]
    page = [number(r.size) for r in rows]
    rising = all(page) and all(a <= b for a, b in zip(page, page[1:]))
    low = next((n for n in page[:k][::-1] if n != page[k]), [0])         # not a line of the same size: a mark for "as above" takes the size of this one, whatever it is
    high = next((n for n in page[k + 1:] if n != page[k]), [99])
    small = any(len(n) == 1 and n[0] < 10 for n in page)
    return any(size != rows[k].size and (not number(size) or (small or D._usual(size)) and (not rising or low <= number(size) <= high)) for size in sizes)          # a look that does not know it counts


def _no_look_differs(looks: Sequence[Parsed], k: int, x: Ink, y: Ink) -> bool:
    """Many looks of both readers, small and big, and every one shows the same line, nothing was bent to make it fit, and no digit of its weights could easily be another one."""
    inks = [p.ink[k] for p in looks]
    return len(looks) >= MANY and len({p.pair for p in looks}) > 1 and len({_values(p.sheet.rows[k]) for p in looks}) == 1 and all(i.margins and not i.said and not i.mended and not i.unknown and not i.assumed for i in inks) and all(
        min(i.margins["gross"], i.margins["net"], i.margins["pieces"]) >= CERTAIN and min(i.twin, i.one, i.steady) >= CERTAIN + 1 for i in (x, y))


def _by_its_box(rows: list[Row], looks: Sequence[Parsed]) -> None:
    """One of the two weights is clear and the other is not. Between them lies one of the two boxes of the page. When it is one, and no look of either reader saw the other one there,
    the clear weight proves the other: 10.300 in one look says nothing about 11.300 and 10.300."""
    boxes, names = {*_pair(rows)}, {NAMES["gross"], NAMES["net"]}
    for k, r in enumerate(rows):
        open_ = names & {*r.doubts}
        if len(open_) != 1 or open_ & {*getattr(r, "firm", ())} or r.gross - r.net not in boxes or not D.fits_its_box(r):
            continue
        clear, other = ("gross", "net") if open_ == {NAMES["net"]} else ("net", "gross")
        away = {boxes_ for boxes_ in boxes if boxes_ != r.gross - r.net}
        sees = lambda p, box: getattr(p.sheet.rows[k], other) == (r.gross - box if other == "net" else r.net + box)
        if any(sees(p, box) for p in looks for box in away) or any(f == other for p in looks for f, _ in p.ink[k].said):
            continue
        if _both_saw(looks, k, gross=r.gross, net=r.net):
            r.doubts = [d for d in r.doubts if d not in open_]


def _elsewhere(one: dict[tuple, list], two: dict[tuple, list], value: tuple) -> set[str]:
    """The fields in which some look of either reader, one that fits the rules of the page, shows something else than the values of the line."""
    return {f for seen in (one, two) for other, looks in seen.items() if any(ink.margins for ink, _ in looks) for f, a, b in zip(FIELDS, other, value) if a != b}


def _suggested(rows: list[Row]) -> None:
    """Better carton numbers to show a person where the program asks anyway: a dash that touches the 8 made carton 85 of it, between 7 and 9. No doubt is taken away, and no line without a doubt is touched."""
    clear = lambda k: NAMES["first"] not in rows[k].doubts and LINE not in rows[k].doubts
    follows = lambda k: LINE not in rows[k].doubts and rows[k].first == (rows[k - 1].last + 1 if k else 1) and rows[k].last == rows[k].first + rows[k].cartons - 1
    for k, row in enumerate(rows):
        if LINE in row.doubts and 0 < k < len(rows) - 1 and (clear(k - 1) or follows(k - 1)) and clear(k + 1) and row.pieces:       # "36-60" between 55 and 61, with 5 x 13 = 65: it is 56-60
            first, end = rows[k - 1].last + 1, rows[k + 1].first - 1
            if end >= first and (end - first + 1) * row.pieces == row.total:
                row.first, row.last, row.cartons = first, end, end - first + 1
        if NAMES["first"] in row.doubts and row.cartons and (not k or clear(k - 1)):
            first = rows[k - 1].last + 1 if k else 1
            end = first + row.cartons - 1
            if (first, end) != (row.first, row.last) and (rows[k + 1].first == end + 1 and clear(k + 1) if k + 1 < len(rows) else row.last < first):
                row.first, row.last = first, end


def _not_turned(rows: list[Row], looks: Sequence[Parsed]) -> None:
    """A line whose net stands above its gross, on a page that writes gross first: "8.400 9.400", where the 9 is a 7, or the writer's slip. Turned round it is 9.400 and 8.400, looks right, and a person
    said "This is right" to it: carton 48 of a real entry got 8.200 and 7.200 instead of 7.200 and 6.200 (26 Dec). So the net is left out, and a person has to type it from the paper."""
    for k, row in enumerate(rows):
        same = [r for r in (p.sheet.rows[k] for p in looks) if (r.gross, r.net) == (row.gross, row.net)]
        if row.net and 2 * sum(getattr(r, "turned", False) for r in same) > len(same):
            row.gross, row.net = row.net, 0
            D._weights_doubt(row)
            vars(row).pop("votes", None)


OTHER_BOX = 5.0                 # nats: a carton that is so unlikely does not exist: 9.3 kg in the small box


def _may_be_short(rows: list[Row], i: int, sound: Sequence[int]) -> bool:
    """A weight without one of its zeros, 9.00 beside 10.000, may be 9.300, and then it is the other box. The weight itself and the other lines say whether that can be."""
    row, (full, small) = rows[i], _pair(rows)
    other = small if row.gross - row.net == full else full

    def odd(gross: int, net: int) -> float:
        tried = [*rows[:i], replace(row, gross=gross, net=net), *rows[i + 1:]]
        return D.against_the_others(tried, sound)[i] ** 2 / 2 + D.against_its_box(tried)[i]
    return min(odd(row.gross, row.gross - other), odd(row.net + other, row.net)) - odd(row.gross, row.net) < OTHER_BOX


FAR, SOME = 0.0, 2.5             # nats: how much the other lines can say against another weight, and what the ink has to say in any case. FAR was 4.0 for a day: 7 of 22 wrong
                                # pages of a test of 17,311 came from it (weights that do not go with their pieces are real), so the other lines say nothing here now. On 92 real sheets 2 of 100 weights lie 3.5 to 7
                                # deviations away from what the other lines foretell: so "it does not fit" is worth 3.9 to 4.7 nats, however far away it is


def _may_be_another(x: Ink, y: Ink, rows: list[Row], i: int, sound: Sequence[int], least: float) -> bool:
    """A digit of both weights is not quite clear for a reader: 8.200 and 7.200, or 8.800 and 7.800. What the other lines foretell counts too: 7.8 kg do not go with these pieces."""
    if x.others is None or y.others is None:
        return True
    row = rows[i]

    def odd(gross: int, net: int) -> float:
        tried = [*rows[:i], replace(row, gross=gross, net=net), *rows[i + 1:]]
        return min(FAR, D.against_the_others(tried, sound)[i] ** 2 / 2) + D.against_its_box(tried)[i]
    here = odd(row.gross, row.net)
    for weights in {**x.others, **y.others}:
        more = None
        for ink in (x, y):
            best, middle, thin = ink.others.get(weights, (math.inf, math.inf, False))
            need, steady = max(D.ONE, least) if thin else least, 0.0 if thin else STEADY
            if best < need or middle < steady:
                more = min(FAR, max(0.0, odd(*weights) - here)) if more is None else more
                if best < max(SOME, need - more) or middle < max(min(SOME, steady), steady - more):
                    return True
    return False


def _rows(first: Sequence[Parsed], second: Sequence[Parsed], limit: float, limits: D.Limits = D.LIMITS) -> tuple[list[Row], bool, list[int]]:
    """The rows as both readers have them, whether they are near enough to the ink all together, and those whose pieces are only good enough when the
    page total proves them. How strange a weight or a size is, is measured against the rows that both agree on: a line that one of them misread
    proves nothing."""
    rows, agreed, others, open_ = [], {}, {}, {}
    seen = [(_seen(first, k), _seen(second, k)) for k in range(len(first[0].sheet.rows))]
    ways = _in_order([_agreed(one, two) for one, two in seen])
    for k, (x, y) in enumerate(zip(first[0].sheet.rows, second[0].sheet.rows)):
        one, two = seen[k]
        both = ways[k]
        asks = {name for p in (*first, *second) for name in p.ink[k].asks}
        asks |= {name for name in (NAMES["first"], NAMES["size"]) if not all(any(p.ink[k].margins and name not in p.ink[k].assumed for p in family) for family in (first, second))
                 and any(name in p.ink[k].assumed for p in (*first, *second))}
        if len(both) != 1:
            rows.append(_open(x, y, one, two, both, first[0].ink[k].unknown, second[0].ink[k].unknown))
            continue
        row = Row(*both[0], sorted(asks))
        rows.append(row)
        open_[k] = [*row.doubts]                                        # what the paper itself leaves open, whatever the readers say
        for f in {f for f, _ in _written(one, both[0]) & _written(two, both[0])}:
            _doubt(row.doubts, NAMES[f])
        row.firm = {*row.doubts}                                        # what stands on the paper otherwise, or was only counted on: no other line answers that
        (ink, sure), (ink2, sure2) = _clearest(one, both[0]), _clearest(two, both[0])
        if ink.margins and ink2.margins:
            agreed[k] = ink, ink2
            others[k] = _elsewhere(one, two, both[0])
            for f in {"first", "last"} & others[k]:                     # nothing else on the page proves these; for the pieces see `weak`, for the sizes below
                _doubt(row.doubts, NAMES[f])
            if any(name == "size" and ink.cost >= SAID for looks in (one, two) for ink, _ in looks[both[0]] for name, _ in ink.said):
                _doubt(row.doubts, NAMES["size"])
        else:
            for f in FIELDS:
                if min(sure[f], sure2[f]) < limit:
                    _doubt(row.doubts, NAMES[f])

    for k in agreed:
        if "size" in others[k] and _may_be_size(rows, k, {v[2] for some in seen[k] for v, looks in some.items() if any(ink.margins for ink, _ in looks)}):
            _doubt(rows[k].doubts, NAMES["size"])

    kept = [rows[k] for k in agreed]
    sound = [i for i, (x, y) in enumerate(agreed.values()) if all(_both(x.margins[f], y.margins[f], D._need(f, limits, x.bare or y.bare)) for f in FIELDS)]
    strange, box = D.against_the_others(kept, sound), D.against_its_box(kept)
    odd = D.uneven(kept, strange)
    for i, (k, (x, y)) in enumerate(agreed.items()):
        row, least = rows[k], min(limits.weight + strange[i] ** 2 / 2 + box[i], D.TWIN)
        if (x.short or y.short) and _may_be_short(kept, i, sound) or (
                min(x.twin, y.twin) < least or min(x.steady, y.steady) < STEADY or min(x.one, y.one) < max(D.ONE, least)) and _may_be_another(x, y, kept, i, sound, least):
            D._weights_doubt(row)
        elif i in odd["net"]:                                           # asked however clear it is, and although the page total fits: 32 pieces were struck out for 29 and the total
            row.odd = not row.doubts and _no_look_differs((*first, *second), k, x, y)              # was left as it was (a real sheet): some looks saw the 29 there. See join()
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
    votes = {k: _votes(first, second, k, _values(rows[k])) for k in open_}
    for k, found in votes.items():
        if found and set(rows[k].doubts) - set(open_[k]):
            if {NAMES["gross"], NAMES["net"]} & {*rows[k].doubts}:
                more = _heavier(rows, k, (*first, *second))
                found["gross"], found["net"] = found["gross"] + more, found["net"] + more
            rows[k].doubts = [d for d in rows[k].doubts if d in open_[k] or any(NAMES[f] == d and found[f] < VOTES[f] for f in FIELDS)]
    voted = {k for k, found in votes.items() if found and min(found[f] - VOTES[f] for f in ("cartons", "pieces", "total")) >= 0}
    D._same_size_same_doubt(rows)
    # A weight that does not fit the other lines may just as well be right, and the pieces misread: 51 was read as 59 by both.
    weak = [k for i, (k, (x, y)) in enumerate(agreed.items()) if k not in voted and ("pieces" in others[k] or strange[i] > D.ODD or not all(_both(x.margins[f], y.margins[f], SUMS) for f in ("cartons", "pieces", "total")))]
    for k, found in votes.items():
        if found: rows[k].votes = found                                           # for over.py: a number that was written over needs more of them
    _by_its_box(rows, [p for pair in zip(first, second) for p in pair])
    _suggested(rows)
    _not_turned(rows, (*first, *second))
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
    if both:                                                            # what they agree on in most looks. The first look may show something else, and nobody would be asked about that
        most = max(both, key=lambda v: sum(len(seen.get(v, ())) for seen in (one, two)))
        x, y = Row(*most), Row(*most)
        unknown, unknown2 = [], []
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
