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

from ..checks import BOXES, FROM_LIST, ONE_ORDER, _pair, box_text
from ..known import style_of
from ..sheet import Row, Sheet, same_style
from . import decode as D
from .parse import FIELDS, HEAD, HEADER, LINE, LINES, NAMES, NEARLY, TOTAL, Ink, Parsed, _doubt, distance

USUAL = {box_text([size]) for size in BOXES.values()}                   # 40x30x40, 40x30x20
LIMIT = 0.80        # below this a sign counts as not read, where only the text of a reader is known
HALF = 0.5          # one reader may be less sure when the other one is surer, but never below this share of what a value needs
NO_SECOND = "second reading"
LEANS, AGAINST, SURELY = 6.0, 3.0, 15.0      # nats: so clearly the end of a line has to look like one of SEA and AIR in three looks, and so little like the other word in every look, when a reader cannot read it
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


def only_near(first: Sequence[Parsed], second: Sequence[Parsed], orders: Orders, style: str) -> str:
    """The one order of the ERP that comes near what both readers saw, and whose style is on the sheet too; or "". Near is every number that the ink allows, in any look of either reader."""
    one, two = ({n for p in family for n in (*p.orders, re.sub(r"\D", "", p.sheet.order)) if n in orders} for family in (first, second))
    if len(one | two) != 1 or one != two:
        return ""
    number = min(one)
    return number if len(orders[number]) == 1 and any(same_style(style, name) for name in (style_of(orders[number][0]), orders[number][0])) else ""


def join(readings: Sequence[Parsed], limit: float = LIMIT, development: bool = False, orders: Orders | None = None, table: bool = False, last: bool = False) -> Sheet:
    """`readings`: the first reader's and the second reader's page of the first look, then of the next one, and so on. A single reading is good for nothing but development: every value becomes a doubt.
    `orders`: with them an order number that is not clear by itself may still be settled. `table`: our own printed table, whose first two readers know it: see _of_the_table().
    `last`: there will be no other look, so a weight that is still open may be settled by all clues together: see _weighed()."""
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
    if orders and not single and (table or HEAD["order"] in out.doubts) and (number := only_near(readings[::2], readings[1::2], orders, out.style)):
        if HEAD["order"] in out.doubts:
            out.order = number
        if out.order == number:                                         # it says something only beside the doubt; forms.read_form() may still add that one
            _doubt(out.doubts, ONE_ORDER)

    looks = _same_lines(readings)
    if not looks:
        _doubt(out.doubts, LINES)
        out.rows = deepcopy(one.rows)
    elif all(len(p.ink) == len(p.sheet.rows) for p in looks) and not single:
        out.rows, near, weak = _rows(looks[::2], looks[1::2], limit, table=table)
        if max(p.pair for p in looks) >= 2:                             # only where six readers looked at what is open
            _by_the_numbers_around(out.rows, looks)
        elif last and not table:
            _by_the_numbers_around(out.rows, looks, between=True)
        if max(p.pair for p in looks) >= 2:
            alone = Sheet()
            _join_total(alone, readings[::2], readings[1::2], limit, table=table)
            if TOTAL not in alone.doubts and alone.total:
                _by_the_page_total(out.rows, alone.total, looks)
        if not table:
            alone = Sheet()
            _join_total(alone, readings[::2], readings[1::2], limit)
            if TOTAL not in alone.doubts and alone.total:
                if last and _proves(readings[::2], readings[1::2], alone.total):         # a 258 that could be 308 says nothing about 28 or 78 pieces
                    proven = _summed(out.rows, alone.total, looks[::2], looks[1::2], weak)
                    weak = [k for k in weak if k not in proven]
                _counted(out.rows, alone.total, looks[::2], looks[1::2], limits_of=D.LIMITS)
            if last:
                _weighed(out.rows, looks[::2], looks[1::2])
        clear, lines = not any(r.doubts for r in out.rows), sum(r.total for r in out.rows)
        _join_total(out, readings[::2], readings[1::2], limit, lines if clear else None, table)
        if not clear or TOTAL in out.doubts or out.total != lines or not _proves(readings[::2], readings[1::2], lines):
            for k in weak:                                              # the page total does not stand behind the pieces
                _doubt(out.rows[k].doubts, NAMES["pieces"])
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
    lost = any(all(HEADER in p.sheet.doubts for p in family) for family in (first, second))
    if lost:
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
        if HEADER in out.doubts and out.box:                            # order and box are known. The only thing left that such a line could say is the ship mode, see below
            out.doubts.remove(HEADER)
    # A page that says nothing goes by sea (checks.ship_of). It says nothing when nobody saw a word in any look that could be another one.
    seen = [*first, *second]
    other = lost or any(p.air or p.sheet.ship == "AIR" for p in seen) or any(distance(m.word, "SEA") > 1 for p in seen for m in p.modes)
    if not out.ship and other:
        _doubt(out.doubts, HEAD["ship"])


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
        # Clear for one reader in every look, and the other is at most one letter off in each of three looks or more: SEO, SE0. Both read the label right each time, and no letter of AIR stands in the same place (28 December 2026).
        for sure, off in ((first, second), (second, first)):
            one, two = ([m for p in family for m in p.modes] for family in (sure, off))
            if (len({m.ink for m in one if m.sure >= limit}) >= 2 and all(m.named and m.word == word for m in one)
                    and len({m.ink for m in two}) >= 3 and all(m.named and distance(m.word, word) <= 2 < distance(m.word, other) for m in two)
                    and len({m.ink for m in two if distance(m.word, word) == 2}) <= 1):        # 8ED, SED, 8EA: one look may be two letters off
                return word
        # One reader sees the word itself behind the label in three looks, the other makes "NOR" of the small print. But both, asked which of the two words the end of that line is, say the same
        # clearly in at least three looks each, and in no look the other one (29 December 2026: on every sheet of one maker this was asked).
        for at in {m.line for m in seen if m.word == word and m.line >= 0}:
            side = 1 if word == "SEA" else -1
            lean = [{side * p.leaning[at] for p in family if at in p.leaning} for family in (first, second)]
            if not all(some and min(some) > -AGAINST for some in lean):
                continue
            if len({m.ink for m in seen if m.word == word and m.line == at}) >= 3 and all(sum(v >= LEANS for v in some) >= 3 for some in lean):
                return word
            # Or both read the label and the word clearly once, and the ink says so a million to one: where no line is asked, there are only two looks at the heading.
            if all(any(m.word == word and m.line == at and m.named and m.sure >= limit and side * p.leaning.get(at, 0.0) >= SURELY for p in family for m in p.modes) for family in (first, second)):
                return word
    return ""


def _alike(x: str, y: str) -> bool:
    return distance(x, y) <= max(len(x), len(y)) // 4


def _join_total(out: Sheet, first: Sequence[Parsed], second: Sequence[Parsed], limit: float, lines: int | None = None, table: bool = False) -> None:
    """The page total that both readers saw clearly, and no other one. `lines`: what the lines add up to, when every one of them is clear. Then the
    total only has to look like it for both readers, and for one of them it has to be the most probable text: otherwise the paper says something else.
    `table`: on our own printed table each of them has to see it in some look without the help of the lines: a 181 that somebody wrote under lines of 191 went in as 191."""
    if all(p.sheet.total is None for p in (*first, *second)):
        return                                                          # none is written: check() says so
    if lines is not None:
        costs = [min((p.totals.get(lines, math.inf) for p in family), default=math.inf) for family in (first, second)]
        if max(costs) <= (D.MENDED if table else D.LIMITS.line) and min(costs) <= D.MENDED:
            out.total = lines
            return
    clear = [{p.sheet.total for p in family if TOTAL not in p.sheet.doubts and p.head.get("total", 0.0) >= limit} - {None} for family in (first, second)]
    both = clear[0] & clear[1]
    if len(both) == 1:
        out.total = both.pop()
    # Both had to mend it to make the page fit: then it is wrong on the paper.
    mended = [all(p.mended_total for p in family if p.sheet.total == out.total) for family in (first, second)]
    if len(clear[0] & clear[1]) != 1 or all(mended) or table and any(mended):
        _doubt(out.doubts, TOTAL)


def _by_the_numbers_around(rows: list[Row], looks: Sequence[Parsed], between: bool = False) -> None:
    """The line above ends with 19, the line below begins with 24, and there are 4 cartons between them: 20 to 23, whatever 33 looks like. A line that was not found shows here:
    then the numbers around leave more room than the line has cartons. Below the last line nothing proves that, so there some reader must have seen the number.
    `between`: only lines that have a clear line above and a clear line below. That is all that four readers may do (29 December 2026: a 40 read as 49 between 39 and 41 made three questions).
    On 10,769 made-up pages it settled 419 lines, none of them wrong."""
    asked, count = NAMES["first"], NAMES["cartons"]
    for k, row in enumerate(rows):
        above, below = rows[k - 1] if k else None, rows[k + 1] if k + 1 < len(rows) else None
        first = above.last + 1 if above else 1
        last = first + row.cartons - 1
        if LINE in row.doubts or row.cartons < 1 or above and (asked in above.doubts or LINE in above.doubts) or row.cartons * row.pieces != row.total:
            continue
        if (row.first, row.last) == (first, last) and asked not in row.doubts:
            continue
        if between and not (above and below):
            continue
        if below:
            proved = below.first == last + 1 and asked not in below.doubts and LINE not in below.doubts
        else:
            proved = (row.first, row.last) == (first, last) or any((p.sheet.rows[k].first, p.sheet.rows[k].last) == (first, last) for p in looks) or (
                row.cartons == 1 and str(row.first) == f"1{first}")              # 118 for 18: a stroke in front of it
        if proved:
            row.first, row.last, row.doubts = first, last, [d for d in row.doubts if d not in (asked, count)]


CLOSE = 300                     # grams: so far may gross and net both be off when the box is right (the owner, 28 December 2026)
RARE, MOST = 0.02, 6.0          # how often a weight is strange for no reason, and the most nats that the other lines may add
SETTLED = 5.25                  # so much the clues must make together. On 12,000 pages, learned on two thirds and tried on the rest: 439 more go in, 2 more of them wrong; at 4.5 it was 15
STRANGE, UNUSUAL = 1.5, 2.0     # standard deviations from what the other lines foretell, and nats for the box: beyond these a person looks, whatever the ink says
ENOUGH, TO_COMPARE = 6, 3       # looks of each kind of reader, and clear lines on the page to compare with
PLAINLY = 12.0                  # every look of all four readers sees the same weight, that far before any other: then the clues need not make SETTLED
APART_BY_INK = 8.0              # nats by the ink alone before every other kilo and box: where the ink cannot tell them the other lines do not decide by themselves
                                # The safety test of 29 December 2026: with 2.5, one clear line and 4.0, and one kind of reader allowed to see another weight, 18 lines went in wrong, four of them on sheets
                                # that nobody was asked about (5.5 read as 5.8 is another box). None of the 18 passes these limits; two thirds of the lines that were settled still do
CLUES = (1.656, -0.437, 0.477, -0.853, 1.383, 1.510, -0.485, -0.006, -1.747, 1.668, 0.274, 0.496, 0.298, 0.841, -0.104, -0.493)          # learned on 21,800 made-up lines, data/work/near/fit.py


def _all_of(costs: Iterable[float]) -> float:
    """What several possibilities cost together, in nats: two that are equally likely are 0.7 cheaper than one."""
    costs = [*costs]
    if not costs:
        return 99.0
    least = min(costs)
    return least - math.log(sum(math.exp(least - c) for c in costs))


def _weighed(rows: list[Row], first: Sequence[Parsed], second: Sequence[Parsed]) -> None:
    """A weight that is not clear, settled as a person would do it (the owner, 27 December 2026: look at the other lines). What counts is the box and the kilo: 300 g more or less in both weights
    do no harm. So all pairs of weights that are near each other count together, against all others: by the ink of both readers, the pieces, the size and the box, weighed with CLUES. Notebook
    sheets only. Both readers must have read a weight near the one that goes in, no other value of the line that the sum needs may be open, and it is always a pair that the ink allows."""
    weights = {NAMES["gross"], NAMES["net"]}
    clear = [k for k, r in enumerate(rows) if not r.doubts]
    if len(clear) < TO_COMPARE or min(len(first), len(second)) < ENOUGH:              # the clues were learned on lines that had all their looks
        return
    boxes = _pair([rows[k] for k in clear])
    near = lambda a, b: a[0] - a[1] == b[0] - b[1] and abs(a[0] - b[0]) <= CLOSE
    strange = lambda t: -math.log((1 - RARE) * math.exp(-t * t / 2) + RARE * 0.02)
    for k, row in enumerate(rows):
        if not weights & {*row.doubts} or {*row.doubts} - weights - {NAMES["size"], NAMES["first"]}:
            continue
        looks: dict[tuple[int, int], list] = {}
        for reader, family in enumerate((first, second)):
            for p in family:
                if p.ink[k].pairs:
                    looks.setdefault((reader, p.pair), []).append(p.ink[k])
        if len(looks) < 4:                                              # not all four readers
            continue
        costs = {pair: [statistics.mean([statistics.median(ink.pairs.get(pair, max(ink.end, *ink.pairs.values())) for ink in some) for (who, _), some in looks.items() if who == reader] or [9.0])
                        for reader in (0, 1)] for pair in {pair for some in looks.values() for ink in some for pair in ink.pairs}}
        was, fit = (row.gross, row.net), {}
        for pair in costs:
            row.gross, row.net = pair
            fit[pair] = D.against_the_others(rows, clear)[k], D.against_its_box(rows)[k]
        row.gross, row.net = was
        end = 2 * statistics.median(ink.end for some in looks.values() for ink in some)
        others = {pair: strange(t) + box for pair, (t, box) in fit.items()}
        least = min(others.values())
        together = {pair: sum(c) + min(MOST, others[pair] - least) for pair, c in costs.items()}
        best = min(together, key=lambda pair: (_all_of(v for q, v in together.items() if near(pair, q)) + 1e-3 * together[pair], pair))
        best = min((q for q in together if near(best, q)), key=lambda q: (together[q], q))
        read = [Counter((p.sheet.rows[k].gross, p.sheet.rows[k].net) for p in family).most_common(4) for family in (first, second)]
        if best[0] - best[1] not in boxes or fit[best][0] > STRANGE or fit[best][1] > UNUSUAL or not all(any(near(pair, best) for pair, _ in some) for some in read):
            continue
        if any(g - n in boxes and not near((g, n), best) for g, n in ((p.sheet.rows[k].gross, p.sheet.rows[k].net) for p in (*first, *second))):
            continue                                                    # a single look saw another kilo, or the other box of the page: that may be what is written
        middle = [{pair: statistics.median(i.pairs.get(pair, max(i.end, *i.pairs.values())) for i in some) for ink in some for pair in ink.pairs} for some in looks.values()]
        if any(not near(pair, best) for seen in middle for pair, cost in seen.items() if cost <= min(seen.values()) + 1e-6):
            continue                                                    # one of the four readers takes it for another kilo or another box
        ink = {pair: sum(c) for pair, c in costs.items()}
        here = _all_of(v for q, v in ink.items() if near(best, q))
        kinds: dict[str, list] = {"kilo": [end], "grams": [end], "box": [end]}
        lines: dict[str, list] = {"kilo": [3.0], "box": [3.0]}
        capped = {pair: min(6.0, cost) for pair, cost in others.items()}
        for q, v in ink.items():
            if near(best, q):
                continue
            kind = "box" if q[0] - q[1] != best[0] - best[1] else "kilo" if abs(q[0] - best[0]) >= 700 else "grams"
            kinds[kind].append(v - here)
            if kind != "grams":
                lines[kind].append(capped[q] - capped[best])
        cut = lambda x, most: max(-most, min(most, x))
        kilo, grams, box = (min(kinds[n]) for n in ("kilo", "grams", "box"))
        if min(kilo, grams, box) < APART_BY_INK:
            continue
        seen = sum(near(pair, best) * n for some in read for pair, n in some) / (len(first) + len(second))
        plain = min(kilo, grams, box) >= PLAINLY and seen >= 0.95
        t, in_box = min(fit[best][0], 5.0), min(fit[best][1], 4.0)
        share = min(sum(n for pair, n in some if near(pair, best)) / max(1, sum(n for pair, n in some if pair != (0, 0))) for some in read)
        behind = max(min(c[i] for q, c in costs.items() if near(q, best)) - min(c[i] for c in costs.values()) for i in (0, 1))
        clues = (1, cut(kilo, 18) / 6, cut(grams, 18) / 6, cut(box, 18) / 6, cut(min(lines["kilo"]), 6) / 3, cut(min(lines["box"]), 6) / 3, t, t * t / 4, in_box, share, 1, min(len(clear), 8) / 4, min(behind, 6) / 2,
                 min(cut(kilo, 18), cut(grams, 18), cut(box, 18)) / 6, max(0, 3 - min(kilo, grams, box)), best[0] // 100 % 10 in (1, 4, 7, 9))
        if plain or sum(a * b for a, b in zip(CLUES, clues)) >= SETTLED:
            row.gross, row.net = best
            row.doubts = [d for d in row.doubts if d not in weights]


def _read_there(p: Parsed, k: int, row: Row) -> bool:
    """Has this look read these carton numbers in the ink of the line, and not mended them or filled them in from the lines around?"""
    seen, ink = p.sheet.rows[k], p.ink[k]
    return (seen.first, seen.last) == (row.first, row.last) and bool(ink.margins) and not ({"first", "last"} & {*ink.mended} or {"first", "last", NAMES["first"]} & {*ink.assumed})


def _summed(rows: list[Row], total: int, first: Sequence[Parsed], second: Sequence[Parsed], weak: Sequence[int] = ()) -> set[int]:
    """Pieces that are not clear, or `weak`, on a page where every line's product is right and all lines together make the clear page total: then they are what the paper says. On 1,301 such lines of made-up
    pages 1 was wrong, a slip of the writer (28 December 2026). Both kinds of reader must have read these pieces themselves in some look, and not both of them any others clearly. Gives the lines whose pieces are proven."""
    proven: set[int] = set()
    names, fields = {NAMES["pieces"], NAMES["total"]}, ("pieces", "total")
    if len(rows) < 3 or sum(r.total for r in rows) != total or any({LINE, NAMES["cartons"]} & {*r.doubts} or r.cartons < 1 or r.cartons * r.pieces != r.total for r in rows):
        return proven
    for k, r in enumerate(rows):
        if not names & {*r.doubts} and k not in weak or any(names & {*p.ink[k].asks} for p in (*first, *second)):
            continue
        same = lambda p: (p.sheet.rows[k].pieces, p.sheet.rows[k].total) == (r.pieces, r.total)
        read = [any(same(p) and p.ink[k].margins and not {*fields} & {*p.ink[k].mended} for p in family) for family in (first, second)]
        other = [any(p.ink[k].margins and not same(p) for p in family) for family in (first, second)]
        if all(read) and not all(other):
            r.doubts = [d for d in r.doubts if d not in names]
            proven.add(k)
    return proven


def _counted(rows: list[Row], total: int, first: Sequence[Parsed], second: Sequence[Parsed], limits_of: D.Limits) -> None:
    """The cartons count themselves: how many cartons a line has is clear, and all lines together make the page total, so no line is missing; the first carton is 1, and the numbers that
    were read are just the ones that the counts give. Then the carton numbers are proven, though one look took "15-15 8" for 15-58 (28 December 2026: 25 of 25 carton numbers that were asked on
    real sheets had been read right). No value changes. And a look that has another carton number has mixed up the beginning of that line, so it says nothing about the size either."""
    open_ = {LINE, NAMES["cartons"]}
    end, slips = 0, set()
    for k, r in enumerate(rows):
        if open_ & {*r.doubts} or r.cartons < 1 or r.cartons * r.pieces != r.total or r.first != end + 1 or r.last < r.first:
            return
        if r.last - end != r.cartons:                                   # "03-06" and "06 x 38": a slip of the writer. That line is asked, and it says nothing against the others
            slips.add(k)
        end = r.last
    if sum(r.total for r in rows) != total or len(slips) > 1 or len(rows) < 3:
        return
    for k, r in enumerate(rows):
        if k in slips or any(NAMES["first"] in p.ink[k].asks for p in (*first, *second)) or not all(any(_read_there(p, k, r) for p in family) for family in (first, second)) or all(
                any((p.sheet.rows[k].first, p.sheet.rows[k].last) != (r.first, r.last) or {"first", "last"} & {f for f, _ in p.ink[k].said} for p in family) for family in (first, second)):
            continue                                                    # both saw another number too: the maker may have written it. And the rest of the page never takes the place of the second reader, and a number that was only counted on was not read
        r.doubts = [d for d in r.doubts if d != NAMES["first"]]
        if NAMES["size"] not in r.doubts or not r.size:
            continue
        families = [[p for p in family if (p.sheet.rows[k].first, p.sheet.rows[k].last) == (r.first, r.last) and p.ink[k].margins] for family in (first, second)]
        mixed_up = any((p.sheet.rows[k].first, p.sheet.rows[k].last) != (r.first, r.last) and p.sheet.rows[k].size != r.size for p in (*first, *second))        # else it is asked for another reason
        if mixed_up and all(len(f) >= 4 and 2 * len(f) >= len(family) and all(p.sheet.rows[k].size == r.size and p.ink[k].margins["size"] >= 2 * limits_of.margin and not {"size", NAMES["size"]} & {*p.ink[k].asks, *p.ink[k].assumed, *p.ink[k].mended, *(f for f, _ in p.ink[k].said)} for p in f)
               for f, family in zip(families, (first, second))):
            r.doubts.remove(NAMES["size"])


def _by_the_page_total(rows: list[Row], total: int, looks: Sequence[Parsed]) -> None:
    """A page total that is clear by itself proves the pieces of every line when they add up to it. When one line is open, it says what stands there, and some reader must have
    seen it. Two lines that are open may both be wrong by the same number, so they count only when nothing else was seen there."""
    names = {NAMES["pieces"], NAMES["total"]}
    if any(LINE in r.doubts or r.cartons < 1 for r in rows):
        return
    open_ = [k for k, r in enumerate(rows) if names & {*r.doubts}]
    if len(open_) == 1:
        row = rows[open_[0]]
        left = total - sum(r.total for r in rows) + row.total
        if left > 0 and left % row.cartons == 0 and (left == row.total or any(p.sheet.rows[open_[0]].total == left for p in looks)):
            row.pieces, row.total = left // row.cartons, left
    if sum(r.total for r in rows) == total and all(r.cartons * r.pieces == r.total for r in rows) and (len(open_) == 1 or len(open_) == 2 and all(
            p.ink[k].unknown or p.sheet.rows[k].total == rows[k].total for k in open_ for p in looks)):
        for k in open_:
            rows[k].doubts = [d for d in rows[k].doubts if d not in names]
    if sum(r.total for r in rows) == total and rows[0].first == 1 and not any(names & {*r.doubts} or r.cartons * r.pieces != r.total for r in rows):
        ends = [0]                                                      # no line is missing, so the cartons count themselves
        for r in rows:
            ends.append(ends[-1] + r.cartons)
        if 3 * sum(r.last == end for r, end in zip(rows, ends[1:])) >= 2 * len(rows):
            for r, before, end in zip(rows, ends, ends[1:]):
                r.first, r.last, r.doubts = before + 1, end, [d for d in r.doubts if d not in (NAMES["first"], NAMES["cartons"])]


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
    return Ink(margins, twin, one, any(i.bare for i in inks), min(i.cost for i in inks), set.intersection(*(i.mended for i in inks)), steady=steady, short=all(i.short for i in inks)), sure


HEAVY, LIKE = 5000, (0, 1, 5)   # grams, and the tenths of the gross weight that may be a 3, 4 or 8: a small carton with so much in it is asked then. 5 of 13 weights that all
                                # four readers took for others on made-up pages were a full carton that became a small one like this
OFTEN = 0.5                     # share of the looks of each reader. Costs 3 of 455 clear lines on 40 real sheets, and 1 of 90 made-up sheets that were right
NUMBERS = 0.25                  # the same for the carton numbers: 3 of 11 wrong sheets among 10,528 made-up ones had 14 to 22 = 11 on the paper. Costs 5 of 527 right ones,
                                # and 3 of 522 real lines

SAID = 2.0                      # nats: from here on a size is asked when even one look read another one and the page made it fit. A 44 that looked like 55 became 42

# nats: from here on, all readers of three pairs together prove a value that two of them alone leave open. See _votes(). A size has more to prove: the order in the ERP settles
# what is left there, and where 46 was made into 48 on the paper, all six readers saw the 48 with 26.
VOTES = {"first": 27.0, "last": 27.0, "size": 36.0, "cartons": 20.0, "pieces": 20.0, "total": 20.0, "gross": 20.0, "net": 20.0}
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


def _elsewhere(one: dict[tuple, list], two: dict[tuple, list], value: tuple) -> set[str]:
    """The fields in which some look of either reader, one that fits the rules of the page, shows something else than the values of the line."""
    return {f for seen in (one, two) for other, looks in seen.items() if any(ink.margins for ink, _ in looks) for f, a, b in zip(FIELDS, other, value) if a != b}


def _suggested(rows: list[Row]) -> None:
    """Better carton numbers to show a person where the program asks anyway: a dash that touches the 8 made carton 85 of it, between 7 and 9. No doubt is taken away, and no line without a doubt is touched."""
    clear = lambda k: NAMES["first"] not in rows[k].doubts and LINE not in rows[k].doubts
    for k, row in enumerate(rows):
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


def _rows(first: Sequence[Parsed], second: Sequence[Parsed], limit: float, limits: D.Limits = D.LIMITS, table: bool = False) -> tuple[list[Row], bool, list[int]]:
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
        # "15-58" for 15-15 and size 8: one of the two readers may have lost a sign, not both.
        if any(NEARLY in p.ink[k].assumed for p in (*first, *second)) and not any(p.ink[k].margins and not {NAMES["size"], NEARLY} & {*p.ink[k].assumed} for p in (*first, *second)):
            asks.add(NAMES["size"])
        if len(both) != 1:
            rows.append(_open(x, y, one, two, both, first[0].ink[k].unknown, second[0].ink[k].unknown))
            continue
        row = Row(*both[0], sorted(asks))
        rows.append(row)
        open_[k] = [*row.doubts]                                        # what the paper itself leaves open, whatever the readers say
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
        if x.short or y.short or min(x.twin, y.twin) < least or min(x.steady, y.steady) < STEADY or min(x.one, y.one) < max(D.ONE, least) or i in odd["net"]:
            D._weights_doubt(row)
        for f in FIELDS:
            need = D._need(f, limits, x.bare or y.bare, strange[i], box[i])
            if f == "size" and i in odd["size"]:
                need = max(need, D.STEP)
            # Both readers had to mend the same value to make it fit: then it is wrong on the paper, and no misreading.
            if not _both(x.margins[f], y.margins[f], need) or f in x.mended & y.mended:
                _doubt(row.doubts, NAMES[f])
    for k in agreed:                                                    # what the paper says counts, not only what fits: gross 4.5 with net 3.4 was entered as 4.1 and 3.4
        if sum(any(f in ("gross", "net") for f, _ in p.ink[k].said) for p in (*first, *second)) >= OTHERWISE:
            D._weights_doubt(rows[k])
    for i, k in enumerate(agreed):
        if i in odd["size"] and _two_or_eight(kept, i):
            _doubt(rows[k].doubts, NAMES["size"])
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
    if table:
        _of_the_table(rows, first, second, open_)
    _suggested(rows)
    _not_turned(rows, (*first, *second))
    return rows, all(sum(pair[i].cost for pair in agreed.values()) <= limits.page for i in (0, 1)), weak


CLEAR, APART = 1.0, 5.0         # nats, for our printed table: how clearly each of the four readers sees both weights, and how far away a digit is that would change both of them:
                                # farther when the weight is strange for its pieces, or its box for the weight
TOGETHER, ODD, SURE = 6.5, 5.0, 10.0        # the same for all four together. Beyond 10 nats no reader knows more; and no weight goes in this way that is stranger than 3 standard deviations


def _all_four(near: Sequence[float], strange: float, box: float) -> bool:
    """One reader who is not quite sure is outvoted when the others are, and the weight goes with the rest. Until 0.9.11 the least sure one decided alone. Of 8,531 lines of practice tables that only
    this lets through none was wrong (writers that were not used to find it), and it answers one question in five."""
    near = [min(n, SURE) for n in near]
    return (min(near) + 2 * statistics.mean(near)) / 3 - 0.55 * strange - 0.2 * box > TOGETHER and strange ** 2 / 2 + box <= ODD


def _of_the_table(rows: list[Row], first: Sequence[Parsed], second: Sequence[Parsed], open_: Mapping[int, Sequence[str]]) -> None:
    """Our own printed table is read box by box, by two readers that have learned it and by the two big ones. When the first look of all four shows the same weights clearly, nobody saw
    others, and they go with the pieces as on the other lines, they are no question. When any look shows others, they are one: an open 8 that all four took for a 4 made 3.400 kg of
    3.800, and only the 7 pieces said so. No sum proves a size. So it is asked when a reader of the table saw another one in any look, when it leaves the steps of the page
    (36, 38, 40), and when the next line has the same size and is more than the one carton with the rest, or has the same pieces: on 1,020 real lines 386 repeat the size of the
    line before, all of them with one carton. A 42 that every look takes for a 40 looks like that. And a weight or a size that one of the two readers of the table never saw, though
    it understood the line, or neither of them, is asked: 12.000 and 10.000 stood there, no carton weighs that, so both said nothing about the weights, and the two big ones took them for 11.000."""
    four = [*first[:2], *second[:2]]
    whole = len(four) == 4 and {p.pair for p in first[:2]} == {p.pair for p in second[:2]} == {0, 1}
    pair = lambda p, k: (p.sheet.rows[k].gross, p.sheet.rows[k].net)
    clear = [k for k, row in enumerate(rows) if whole and all(pair(p, k) == (row.gross, row.net) and p.ink[k].margins and not any(f in ("gross", "net") for f, _ in p.ink[k].said)
                                                              and min(p.ink[k].margins["gross"], p.ink[k].margins["net"]) > CLEAR for p in four)]
    strange, box = D.against_the_others(rows, clear), D.against_its_box(rows)
    for k, row in enumerate(rows):
        if {pair(p, k) for p in (*first, *second)} - {(0, 0), (row.gross, row.net)}:
            D._weights_doubt(row)
        elif k in clear:
            near = [min(p.ink[k].twin, p.ink[k].one) for p in four]
            # 7.500 and 6.800 with a slip of the writer are 7.800 and 6.800: another box, and the only one of its kind on the sheet
            if min(near) > APART + strange[k] ** 2 / 2 + box[k] or _all_four(near, strange[k], box[k]) and any(rows[j].gross - rows[j].net == row.gross - row.net for j in clear if j != k):
                row.doubts = [d for d in row.doubts if d not in (NAMES["gross"], NAMES["net"]) or d in open_.get(k, ())]
            else:
                D._weights_doubt(row)
        own = [p for p in (*first, *second) if p.pair == 0]
        if any(p.sheet.rows[k].size not in ("", row.size) or any(f == "size" and v != row.size for f, v in p.ink[k].said) for p in own):
            _doubt(row.doubts, NAMES["size"])
        knew = [[p.sheet.rows[k] for p in family if p.pair == 0 and LINE not in p.ink[k].unknown] for family in (first, second)]
        for names in (("gross", "net"), ("size",)) if own else ():             # sums prove the others
            saw = [any(all(getattr(r, name) == getattr(row, name) for name in names) for r in reader) for reader in knew]
            if not any(saw) or any(reader and not s for reader, s in zip(knew, saw)):
                for name in names:
                    _doubt(row.doubts, NAMES[name])
    sizes = [int(r.size) if r.size.isdigit() else 0 for r in rows]
    if any(sizes):                                                      # 3, a crossed out 6 and 8 is no 36/38
        for row in rows:
            if row.size and not row.size.isdigit():
                _doubt(row.doubts, NAMES["size"])
    jumps = Counter(b - a for a, b in zip(sizes, sizes[1:]) if a and b > a)
    step = min(jumps, key=lambda j: (-jumps[j], j), default=0)
    for k, (one, two) in enumerate(zip(rows, rows[1:])):
        if sizes[k] and sizes[k + 1] and sizes[k + 1] - sizes[k] not in (0, step) or one.size and one.size == two.size and (two.cartons > 1 or one.pieces == two.pieces):
            _doubt(one.doubts, NAMES["size"])
            _doubt(two.doubts, NAMES["size"])


OTHERWISE = 2                   # looks that saw another weight in the ink than the one that fits. On 25,699 made-up pages this finds 4 of 6 wrong weights, and asks about 2 of 100 right lines


def _two_or_eight(rows: list[Row], i: int) -> bool:
    """A size that breaks the even steps of the page, 40 and then 48, and would not with a 2 for the 8 at its end: every look of every reader was sure of an 8, and it was a 2."""
    size = rows[i].size
    if size[-1:] not in ("2", "8"):
        return False
    other = [*rows[:i], replace(rows[i], size=size[:-1] + ("8" if size[-1] == "2" else "2")), *rows[i + 1:]]
    return i not in D.uneven(other)["size"]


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
