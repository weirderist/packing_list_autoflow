"""Probability tables of ONE recogniser -> the most probable page that obeys the sheet's own rules, and how sure each value is.

Every line gets all the texts its table allows (not only the best one). parse.py splits them into values, so nothing is understood here that
parse.py would not understand. Then the page is searched for the cheapest chain of lines: carton numbers follow each other, counts, products,
box weights, sizes and the page total fit. Costs are in nats: 0 = the text the reader likes best, 3 = twenty times less probable.
Two numbers decide. COST: how far the page is from what the ink says. A high cost means the writer (or the reader) broke a rule, and that is
never repaired. MARGIN: how much dearer the best other page is in which this one value is different.
When the page is refused, alone() says what is certain line by line, and slips of the writer keep the reading of parse.py so that check() names them.
Such a page always carries a doubt or a broken rule: it is never typed in before a person has corrected it."""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from ..checks import CONFIRM, PAIRS, size_numbers, check
from ..sheet import Row, Sheet
from .parse import (CORRECTIONS, FIELDS, HEAD, HEADER, LINE, NAMES, TOTAL, Parsed, Written, _before, _cartons, _corrects, _counted, _doubt, _label, _mode, _plain, _size, _weights,
                    entries, parse, parse_line, parts, settle, spare)
from .recognise import ALPHABET


@dataclass(frozen=True)
class Limits:
    """What a page must reach, in nats. tools/measure_decode.py shows how they were chosen: of 8,670 pages accepted with these limits, made up
    from the ink of real lines, 1 would have been wrong in the ERP, by a weight. With 4 and 4 for weight and size it was 4 of 8,887, all weights."""
    line: float = 3.0           # highest cost of one line, and of the page total
    page: float = 6.0           # highest cost of all lines together
    margin: float = 2.0         # carton numbers, count, pieces, totals: the page's sums stand behind them
    weight: float = 5.0         # only the box and the weight per piece stand behind these
    size: float = 2.0           # only the order of the sizes stands behind this
    order: float = 4.0          # order and article number: no rule at all


LIMITS = Limits()
DEPTH = 9.0                     # texts dearer than this are not looked at
WIDTH = 120                     # texts kept at each step
STRAY = 2.5                     # the price of leaving out one sign at the start of a line; the numbers of the other cartons prove the rest
EDGES = 6000                    # a line that can go on in more ways than this is not a reading but a guess
DITTO = "DITTO"
SAME = {"=": "-", "X": "x", "O": "0", "I": "1"}         # signs that parse.py treats alike: their probabilities belong together
SIGNS = [""] + [SAME.get(c, c) for c in ALPHABET]
# In a carton line a gap is as good as a dash, and all other letters are one sign that fits nowhere but still counts as what the ink says.
CARTON = [""] + [SAME.get(c, "-" if c == " " else "." if c == ":" else c if c.isdigit() or c in 'Tx-/.,"' else "?") for c in ALPHABET]
X = CARTON.index("x")
GAPS = re.compile(r"([ \-=.,:~]+)")


# --- one table -> its texts

def _merged(prob: np.ndarray, signs: list[str] = SIGNS) -> np.ndarray:
    """Signs that mean the same share one column; the others of the group are empty."""
    p = np.asarray(prob, np.float64).copy()
    for i, sign in enumerate(signs):
        if i and (k := signs.index(sign)) != i:
            p[:, k] += p[:, i]
            p[:, i] = 0
    return p


def texts(p: np.ndarray, named: list[str] = SIGNS, depth: float = DEPTH, width: int = WIDTH) -> tuple[dict[str, float], float]:
    """Text -> cost for every text near the best one (prefix beam search), and the cost from which on texts may be missing."""
    least = math.exp(-depth)
    beams: dict[str, tuple[float, float]] = {"": (1.0, 0.0)}            # text -> probability that it ends in a blank, in its last sign
    whole = depth
    quiet = p[:, 0] >= 1 - least
    for t in range(len(p)):
        if quiet[t]:
            if t and quiet[t - 1]:
                continue                                                # a run of empty steps is one empty step
            beams = {s: (b + n, 0.0) for s, (b, n) in beams.items()}
            continue
        row = p[t]
        blank = float(row[0])
        signs = [(named[c], float(row[c])) for c in np.flatnonzero(row[1:] > least) + 1]
        chance = dict(signs)
        new: dict[str, list[float]] = {}
        for s, (b, n) in beams.items():
            last = s[-1:]
            both = b + n
            at = new.get(s)
            if at is None:
                at = new[s] = [0.0, 0.0]
            at[0] += both * blank
            if n and last in chance:
                at[1] += n * chance[last]
            for sign, q in signs:
                gain = (b if sign == last else both) * q
                if gain and named is CARTON and sign == last and sign in "-?":
                    at[1] += gain                                       # two dashes are as good as one
                elif gain:
                    other = new.get(s + sign)
                    if other is None:
                        new[s + sign] = [0.0, gain]
                    else:
                        other[1] += gain
        top = max(b + n for b, n in new.values())
        kept = [(s, b / top, n / top) for s, (b, n) in new.items() if b + n >= top * least]
        if len(kept) > width:
            kept.sort(key=lambda k: -k[1] - k[2])
            whole = min(whole, -math.log(kept[width][1] + kept[width][2]))
            kept = kept[:width]
        beams = {s: (b, n) for s, b, n in kept}
    return {s: -math.log(b + n) for s, (b, n) in beams.items()}, whole


def without(prob: np.ndarray, kind: str) -> np.ndarray:
    """The table with a gap where the reader reads a word that only names a number: "9.400 KG", "120 PCS", "391 SEA"."""
    best = prob.argmax(1)
    starts = [t for t, c in enumerate(best) if c and (t == 0 or c != best[t - 1])]
    text = "".join(ALPHABET[best[t] - 1] for t in starts)
    spans = spare(kind, text)
    if kind == "correction" and (at := _corrects(text)):
        spans = [(0, at)] + [(a, b) for a, b in spans if a >= at]       # "CORRECTION : 5 - 36/38 - 1x12 ..."
    if kind == "total" and (m := re.search(r"(?<=\d)[ .,:\-=/]+([A-Z0-9][A-Z0-9 .:]*)$", text)) and _mode(m[1]):
        spans = [m.span(1)]                                             # parse.py reads the ship mode
    if not spans:
        return prob
    p = np.array(prob, np.float64)
    for a, b in spans:
        last = starts[b - 1]
        while last + 1 < len(best) and best[last + 1] == best[last]:
            last += 1
        p[starts[a]:last + 1] = 0
        p[starts[a]:last + 1, 0] = 1
        p[starts[a], [0, 1 + ALPHABET.index(" ")]] = 0, 1
    return p


def _add(costs: dict, key, cost: float) -> None:
    old = costs.get(key)
    costs[key] = cost if old is None else -float(np.logaddexp(-old, -cost))


def _pieces(p: np.ndarray, named: list[str]) -> tuple[list[dict[str, float]], float]:
    """The table cut wherever nothing stands on the paper for sure. The pieces do not depend on each other, so each is searched alone, and
    that is both quick and deep. In each piece the best text costs 0; texts with a sign that fits nowhere are left out after that."""
    quiet = np.r_[True, p[:, 0] >= 1 - math.exp(-DEPTH), True]
    out, whole = [], DEPTH
    edges = np.flatnonzero(quiet[1:] != quiet[:-1])
    for a, b in zip(edges[::2], edges[1::2]):
        found, full = texts(p[a:b], named)
        low = min(found.values())
        whole = min(whole, full - low)
        out.append({t: c - low for t, c in found.items() if "?" not in t})
    return out, whole


def _joined(pieces: Sequence[dict[str, float]]) -> tuple[dict[str, float], float]:
    """Every way to put one text of each piece in a row, as far as DEPTH reaches."""
    line, whole = {"": 0.0}, DEPTH
    for piece in pieces:
        new: dict[str, float] = {}
        for text, cost in line.items():
            for more, extra in piece.items():
                if cost + extra <= DEPTH:
                    if text[-1:] == "-" == more[:1]:
                        more = more[1:]
                    _add(new, text + more, cost + extra)
        if len(new) > WIDTH:
            kept = sorted(new.items(), key=lambda k: k[1])
            whole, new = min(whole, kept[WIDTH][1]), dict(kept[:WIDTH])
        line = new
    return line, whole


# --- one carton line -> its values

@dataclass(frozen=True)
class Choice:
    values: tuple               # as FIELDS; the size may be DITTO
    gross_first: bool
    cost: float
    bare: bool = False          # no line total is written: "1x12 = 4.100 - 3.400"
    size_first: bool = False    # "36/38 - 1-4 - 4x30": one of 81 real sheets is written so
    stray: bool = False         # a sign before the carton number was left out

    @property
    def kind(self) -> tuple:
        """What stays the same on the whole page: which weight comes first, whether the size comes first, the pair of boxes, and whether single cartons
        and ranges have their totals."""
        habit = (self.bare, None) if self.values[3] == 1 else (None, self.bare)
        return self.gross_first, self.size_first, next(pair for pair in PAIRS if self.values[6] - self.values[7] in pair), *habit


def _together(page: tuple | None, line: tuple) -> tuple | None:
    """The kind of a page with one more line, or None when the line does not go with it."""
    if page is None:
        return line
    if page[:3] != line[:3] or any(a is not None and b is not None and a != b for a, b in zip(page[3:], line[3:])):
        return None
    return *page[:3], *(b if a is None else a for a, b in zip(page[3:], line[3:]))


# The four parts of a line: carton numbers | size and count | x | pieces and total | weights. parse.py reads each; the rest is filled in for it.

@lru_cache(4096)
def _numbers(text: str) -> tuple:
    t = _plain(text.replace("-", " ")).rstrip()             # a gap is a dash here, and "1 TO 4" would be 1-T0-4
    return tuple({(a, b) for a, b, _, one, two in _cartons(t, 0, len(t)) if a >= 1 and (one == two or b > a)}) if t[-1:].isdigit() else ()      # 11 is not "1 to 1"


@lru_cache(4096)
def _size_count(text: str) -> tuple:
    t = "1" + _plain(text.rstrip("-"))                      # "3 x 20": the gap before the x
    return tuple({(v["size"], v["cartons"]) for v, _, at in _before(t, len(t), DITTO, None) if at["size"][0] == 1 and v["cartons"] > 0})


@lru_cache(4096)
def _size_alone(text: str) -> tuple:
    t = _plain(text)
    found = _size(t, 0, len(t), DITTO)
    return (found[0],) if found else ()


@lru_cache(4096)
def _numbers_count(text: str) -> tuple:
    """"5-12-8" is cartons 5 to 12, 8 of them; "13-1" is carton 13. The count may touch the number before it."""
    groups = re.split(r"[ ~,.:]+", _plain(text.replace("-", " ")).strip(" ~,.:"))
    if not 2 <= len(groups) <= 3 or not all(g.isdigit() for g in groups):
        return ()
    ways = [groups] if len(groups) == 3 else [[groups[0], groups[0], groups[1]], *([groups[0], groups[1][:k], groups[1][k:]] for k in range(1, len(groups[1])))]
    ways = [tuple(map(int, w)) for w in ways]
    return tuple({(a, b, n) for a, b, n in ways if a >= 1 and b - a + 1 == n})


@lru_cache(1 << 14)
def _pieces_total(text: str, count: int) -> tuple:
    """Two numbers with a gap between them, count x the first = the second, or one number and no total. As in parse._after(), a dot may stand
    inside a number."""
    groups = GAPS.split(_plain(text).strip(" .-"))                      # digits, gap, digits, gap, digits ...
    if len(groups) == 1 and groups[0].isdigit() and len(groups[0]) <= 3 and int(groups[0]):
        return ((int(groups[0]), count * int(groups[0]), True),)
    if len(groups) < 3 or not all(g.isdigit() for g in groups[::2]):
        return ()
    found = set()
    for k in range(1, len(groups), 2):
        if all(g in (" ", ".") for g in groups[1:k:2] + groups[k + 2::2]):
            one, two = "".join(groups[:k:2]), "".join(groups[k + 1::2])
            if len(one) <= 5 and len(two) <= 7 and int(one) and count * int(one) == int(two):
                found.add((int(one), int(two), False))
    return tuple(found)


@lru_cache(8192)
def _two_weights(text: str) -> tuple:
    w = _weights(_plain(text), 0)
    if not w or w[0] % 100 or min(w[:2]) <= 0 or not any(abs(w[0] - w[1]) in pair for pair in PAIRS):
        return ()
    return ((max(w[:2]), min(w[:2]), w[0] > w[1]),)


def _parted(pieces: list[dict[str, float]], first, second) -> tuple[list[tuple[dict, dict]], float]:
    """Cuts one half of a line in two at every place where a dash (or ditto mark) may stand. `first` and `second` turn a text into values."""
    out, whole = [], DEPTH
    heads, tails = [_joined(())], [_joined(())]
    for i in range(1, len(pieces) + 1):
        heads.append(_joined([heads[-1][0], pieces[i - 1]]))
        tails.append(_joined([pieces[-i], tails[-1][0]]))
    for i in range(1, len(pieces)):
        (head, full), (tail, full2) = heads[i], tails[len(pieces) - i]
        ends = {t: c for t, c in head.items() if t[-1:] == "-"}
        starts = {t: c for t, c in tail.items() if t[:1] in ("-", '"')}
        for one, two in ((ends, {t: c for t, c in tail.items() if t[:1] != "-"}), ({t: c for t, c in head.items() if t[-1:] != "-"}, starts)):
            if not one or not two:
                continue
            left: dict[tuple, float] = {}
            for text, cost in one.items():
                for way in first(text):
                    _add(left, way, cost)
            if not left:
                continue
            right: dict[tuple, float] = {}
            for text, cost in two.items():
                for way in second(text):
                    _add(right, way, cost)
            if right:
                out.append((left, right))
                whole = min([whole, full, full2] + [f for _, f in heads[:i]] + [f for _, f in tails[:len(pieces) - i]])
    return out, whole


def choices(prob: np.ndarray) -> tuple[list[Choice], float]:
    """Everything a carton line can mean that fits its own arithmetic, and the cost from which on a meaning may be missing."""
    p = _merged(prob, CARTON)
    top = p.max(1)
    at = p[:, X]
    found: dict[tuple, float] = {}
    whole = DEPTH
    for t in range(1, len(p) - 1):                                      # every place where the x may stand
        if at[t] < 0.03 or at[t] < at[t - 1] or at[t] <= at[t + 1]:
            continue
        price = math.log(top[t] / at[t])
        a, b = t, t + 1
        while a > 0 and at[a - 1] > 0.001:
            a -= 1
        while b < len(p) and at[b] > 0.001:
            b += 1
        q = p.copy()                                                    # the x's own steps belong to it, not to a second x
        q[a:b, 0] += q[a:b, X]
        q[a:b, X] = 0
        before, full = _pieces(q[:t], CARTON)
        after, full2 = _pieces(q[t + 1:], CARTON)
        counted: dict[tuple, float] = {}
        full3 = DEPTH
        # A mark in the margin is often read as one more sign before the carton number.
        stray = len(before) > 2 and all(len(text) <= 1 for text in before[0])
        for pieces_, extra in [(before, price)] + [(before[1:], price + STRAY)] * stray:
            lefts, full5 = _parted(pieces_, _numbers, _size_count)
            for numbers_, sizes in lefts:
                for (first, last), cost in numbers_.items():
                    for (size, count), cost2 in sizes.items():
                        if last - first + 1 == count and extra + cost + cost2 <= DEPTH:
                            key = first, last, size, count, False, extra > price
                            counted[key] = min(counted.get(key, math.inf), extra + cost + cost2)
            lefts, full6 = _parted(pieces_, _size_alone, _numbers_count)
            for sizes, numbers_ in lefts:
                for size, cost in sizes.items():
                    for (first, last, count), cost2 in numbers_.items():
                        if extra + cost + cost2 <= DEPTH:
                            key = first, last, size, count, True, extra > price
                            counted[key] = min(counted.get(key, math.inf), extra + cost + cost2)
            full3 = min(full3, full5, full6)
        if not counted:
            continue
        whole = min(whole, full, full2, full3)
        for count in {key[3] for key in counted}:
            rights, full4 = _parted(after, lambda text: _pieces_total(text, count), _two_weights)
            whole = min(whole, full4)
            for sums, weights in rights:
                for (pieces, total, bare), cost in sums.items():
                    for (gross, net, gross_first), cost2 in weights.items():
                        for key, cost3 in counted.items():
                            if key[3] == count and cost + cost2 + cost3 <= DEPTH:
                                way = *key[:4], pieces, total, gross, net, gross_first, bare, *key[4:]
                                found[way] = min(found.get(way, math.inf), cost + cost2 + cost3)
    return [Choice(way[:8], way[8], max(0.0, cost), *way[9:]) for way, cost in found.items()], whole


def numbers(prob: np.ndarray, what: str = "pieces") -> tuple[dict[int, float], float]:
    """The page total, or the number of cartons: number -> cost."""
    pieces, whole = _pieces(_merged(prob), SIGNS)
    found, full = _joined(pieces)
    out: dict[int, float] = {}
    for text, cost in found.items():
        kind, n = _counted(text)
        if kind == what and n:
            _add(out, n, cost)
    return {n: max(0.0, c) for n, c in out.items()}, min(whole, full)


# --- the page

@dataclass
class Page:
    rows: list[Row]
    total: int
    costs: list[float]                      # of each line, then of the page total
    margins: list[dict[str, float]]         # for each row: field -> margin
    total_margin: float
    bare: set[int] = field(default_factory=set)     # rows without a line total


def search(lines: Sequence[tuple[list[Choice], float]], totals: dict[int, float], whole: float, limits: Limits = LIMITS) -> Page | None:
    """The cheapest page that obeys the rules, or None. Everything within reach of the largest margin asked for is compared."""
    reach = max(limits.margin, limits.weight, limits.size)
    budget = limits.page + reach
    if not lines or not totals or any(not c for c, _ in lines):
        return None
    rest = [min(totals.values())]                                       # least cost of everything below a line
    for found, _ in reversed(lines):
        rest.append(rest[-1] + min(c.cost for c in found))
    rest.reverse()
    if rest[0] > limits.page:
        return None
    most = max(totals)
    # A state is all that the lines below need to know: last carton, size, pieces so far, which weight comes first and the boxes.
    states: dict[tuple, float] = {(0, "", 0, None): 0.0}
    steps: list[list[tuple[tuple, tuple, tuple, float]]] = []
    for i, (found, _) in enumerate(lines):
        by_first: dict[int, list[Choice]] = {}
        for c in found:
            by_first.setdefault(c.values[0], []).append(c)
        new: dict[tuple, float] = {}
        edges = []
        for state, cost in states.items():
            last, above, pieces, kind = state
            for c in by_first.get(last + 1, ()):
                both = cost + c.cost
                size = above if c.values[2] == DITTO else c.values[2]
                if (both + rest[i + 1] > budget or not size or pieces + c.values[5] > most or not (all_ := _together(kind, c.kind))
                        or above and size_numbers(above) > size_numbers(size)):
                    continue
                to = (c.values[1], size, pieces + c.values[5], all_)
                edges.append((state, to, (*c.values[:2], size, *c.values[3:], c.bare), c.cost))
                if both < new.get(to, math.inf):
                    new[to] = both
        if not new or len(edges) > EDGES:
            return None
        states = new
        steps.append(edges)

    ends = {s: totals[s[2]] for s in states if s[2] in totals}          # least cost from a state to the end of the page
    if not ends:
        return None
    best = min(states[s] + c for s, c in ends.items())
    if best > limits.page:
        return None
    by_total: dict[int, float] = {}
    for s, c in ends.items():
        by_total[s[2]] = min(by_total.get(s[2], math.inf), states[s] + c)
    reached = _forward(steps)
    after = ends
    ways: list[dict[tuple, float]] = []                                 # per line: values -> cost of the best page with them
    for i in range(len(steps) - 1, -1, -1):
        before: dict[tuple, float] = {}
        here: dict[tuple, float] = {}
        for state, to, values, cost in steps[i]:
            if to in after:
                down = cost + after[to]
                before[state] = min(before.get(state, math.inf), down)
                page = reached[i][state] + down
                here[values] = min(here.get(values, math.inf), page)
        ways.append(here)
        after = before
    ways.reverse()

    chosen = [min(w, key=w.get) for w in ways]
    total = min(by_total, key=by_total.get)
    if sum(v[5] for v in chosen) != total or any(a[1] + 1 != b[0] for a, b in zip(chosen, chosen[1:])):
        return None                                                     # two pages equally good, and mixed here
    costs = []
    for values, edges in zip(chosen, steps):
        costs.append(min(cost for _, _, v, cost in edges if v == values))
    costs.append(totals[total])
    # Where texts had to be left out, a rival may have been among them.
    sight = min([budget - best, whole - costs[-1]] + [full - cost for (_, full), cost in zip(lines, costs)])
    margins = []
    for values, here in zip(chosen, ways):
        margins.append({f: max(0.0, min([sight] + [c - best for v, c in here.items() if v[k] != values[k]])) for k, f in enumerate(FIELDS)})
    other = max(0.0, min([sight] + [c - best for n, c in by_total.items() if n != total]))
    return Page([Row(*v[:-1]) for v in chosen], total, costs, margins, other, {i for i, v in enumerate(chosen) if v[-1]})


def _forward(steps: list, start: tuple = (0, "", 0, None)) -> list[dict[tuple, float]]:
    out: list[dict[tuple, float]] = [{start: 0.0}]
    for edges in steps:
        new: dict[tuple, float] = {}
        for state, to, _, cost in edges:
            both = out[-1].get(state, math.inf) + cost
            if both < new.get(to, math.inf):
                new[to] = both
        out.append(new)
    return out


# --- a page that does not fit as a whole: what can still be said about each line

UNREAD = DEPTH                  # the price of leaving a line out: dearer than any meaning that is looked at


@dataclass
class Alone:
    values: tuple | None                    # None: no meaning, or none that fits the lines around it
    cost: float = 0.0
    margins: dict[str, float] | None = None
    bare: bool = False


def alone(lines: Sequence[tuple[list[Choice], float]]) -> list[Alone]:
    """The cheapest meaning of every line when lines may be left out. Carton numbers still follow each other, sizes do not fall, and the box
    pair and the order of the weights are the same on the whole page; the page total is not looked at."""
    # A state: last carton, lines left out since then, size, whether a size was lost with a line since then, kind.
    states: dict[tuple, float] = {(0, 0, "", False, None): 0.0}
    steps: list[list[tuple[tuple, tuple, tuple | None, float]]] = []
    for found, _ in lines:
        new: dict[tuple, float] = {}
        edges = []
        least = min(states.values())
        for state, cost in states.items():
            if cost > least + 3 * UNREAD:
                continue
            last, out, above, lost, kind = state
            ways = [((last, out + 1, above, True, kind), None, UNREAD)]
            for c in found:
                first, size = c.values[0], above if c.values[2] == DITTO else c.values[2]
                if ((first == last + 1 if not out else first > last + out) and (all_ := _together(kind, c.kind))
                        and not (above and size and size_numbers(above) > size_numbers(size))):
                    # The size of a line that was left out is not known, so the ditto marks below it mean nothing for sure.
                    ditto = c.values[2] == DITTO
                    ways.append(((c.values[1], 0, size, lost and ditto, all_), (*c.values[:2], "" if lost and ditto else size, *c.values[3:], c.bare), c.cost))
            for to, values, price in ways:
                edges.append((state, to, values, price))
                if cost + price < new.get(to, math.inf):
                    new[to] = cost + price
        states = new
        steps.append(edges)
    best = min(states.values())
    after = dict.fromkeys(states, 0.0)
    reached = _forward(steps, (0, 0, "", False, None))
    result: list[Alone] = []
    for i in range(len(steps) - 1, -1, -1):
        before: dict[tuple, float] = {}
        here: dict[tuple | None, float] = {}
        price: dict[tuple | None, float] = {}
        for state, to, values, cost in steps[i]:
            if to not in after or state not in reached[i]:
                continue
            down = cost + after[to]
            before[state] = min(before.get(state, math.inf), down)
            page = reached[i][state] + down
            if page < here.get(values, math.inf):
                here[values], price[values] = page, cost
        after = before
        values = min(here, key=here.get)
        if values is None:
            result.append(Alone(None))
            continue
        sight = min(full for _, full in lines[max(0, i - 1):i + 2]) - price[values]     # beyond this a rival may have been left out
        margins = {f: max(0.0, min([sight] + [c - best for v, c in here.items() if v is not None and v[k] != values[k]])) for k, f in enumerate(FIELDS)}
        result.append(Alone(values[:-1], price[values], margins, values[-1]))
    return result[::-1]


# --- the header's numbers

NUMBER = re.compile(r"\d{4}")
_known_label = lru_cache(4096)(_label)


def _digits(prob: np.ndarray, name: str, several: bool = False) -> tuple[dict[str, float], float]:
    """All order or article numbers that a header line may show, with their costs, and the least cost of the others. `several`: more than one entry."""
    pieces, whole = _pieces(_merged(prob), SIGNS)
    (found, full), values = _joined(pieces), {}
    length = 9 if name == "order" else 6
    for whole_text, cost in found.items():
        for text in [whole_text[a:b] for a, b in parts(whole_text)] if several else [whole_text]:
            cut = NUMBER.search(text)                                   # the label stands before the number, and is the same for most texts
            label, at = _known_label(text[:cut.start() + 1] if cut else text)
            value = re.sub(r"[ .,:\-/()]", "", text[at:])
            if label == name and value.isdigit() and len(value) == length:
                _add(values, value, cost)
    return values, min(whole, full)


# --- all together

def sureness(margin: float) -> float:
    """A margin as a probability, the scale join.py works with."""
    return 1 / (1 + math.exp(-margin))


@dataclass
class Table:
    """Which line stands behind each row once the corrections are in their places."""
    at: list[int]                           # rows -> positions in the page's lines
    replaced: dict[int, int]                # row -> position of the old line
    again: list[int]                        # carton lines written once more below the total, without the word CORRECTIONS


def _best(choice: tuple[list[Choice], float]) -> Choice | None:
    return min(choice[0], key=lambda c: c.cost, default=None)


def _corrected(choice: tuple[list[Choice], float]) -> tuple[list[Choice], float]:
    """What a correction can mean. Nothing proves its carton number, so no sign before it may be left out."""
    return [c for c in choice[0] if not c.stray], choice[1]


def _in_place(at: list[int], new: Sequence[int], meanings: dict, limits: Limits) -> Table | None:
    """`new` lines take the places of the lines with the same carton numbers. None when that is not certain."""
    rows, replaced = list(at), {}
    here = [b and b.values[:2] for b in (_best(meanings[old]) for old in at)]
    for i in new:
        ways = _corrected(meanings[i])
        best = _best(ways)
        if best is None or best.values[2] == DITTO:
            return None
        cartons = best.values[:2]
        # No sum says which line a correction belongs to: its carton numbers must be clear by themselves.
        if min([ways[1]] + [c.cost for c in ways[0] if c.values[:2] != cartons]) - best.cost < limits.order:
            return None
        same = [k for k, c in enumerate(here) if c == cartons]
        if not same:                                                    # the old line is crossed out: its place is beside its neighbours
            for k in (k for k, c in enumerate(here) if c is None):
                above, below = (0, 0) if k == 0 else here[k - 1], here[k + 1] if k + 1 < len(here) else None
                if (above or below) and (not above or above[1] + 1 == cartons[0]) and (not below or cartons[1] + 1 == below[0]):
                    same.append(k)
        if len(same) != 1 or same[0] in replaced:
            return None
        replaced[same[0]] = at[same[0]]
        rows[same[0]], here[same[0]] = i, cartons
    return Table(rows, replaced, [])


def _table(lines: Sequence[Written], meanings: dict, limits: Limits) -> Table | None:
    at = [i for i, line in enumerate(lines) if line.kind == "carton"]
    end = next((i for i, line in enumerate(lines) if line.kind == "total"), len(lines))
    cartons = {i: b.values[:2] for i in at if (b := _best(meanings[i]))}
    again = [i for i in at if i > end and cartons.get(i) in [cartons.get(k, "") for k in at if k < end]]
    table = _in_place([i for i in at if i not in again], [i for i, line in enumerate(lines) if line.kind == "correction"], meanings, limits)
    if table:
        table.again = again
    return table


def _fits(table: Table, lines: Sequence[Written], tables: Sequence[np.ndarray], meanings: dict, limits: Limits) -> Page | None:
    found = [meanings[i] if row not in table.replaced else ([c for c in _corrected(meanings[i])[0] if c.values[2] != DITTO], meanings[i][1]) for row, i in enumerate(table.at)]
    if any(not ways for ways, _ in found):
        return None
    totals, whole = None, DEPTH
    for line, prob in zip(lines, tables, strict=True):
        if line.kind == "total":
            values, full = numbers(prob)
            whole = min(whole, full)
            totals = values if totals is None else {n: c + totals[n] for n, c in values.items() if n in totals}         # all must agree
    page = search(found, totals or {}, whole, limits)
    return page if page and max(page.costs) <= limits.line else None


def explain(lines: Sequence[Written], tables: Sequence[np.ndarray], limits: Limits = LIMITS, meanings: dict | None = None) -> tuple[Page, Table] | None:
    """The cheapest page that obeys the rules, whatever its margins are, and the lines behind its rows. None when there is none.
    `lines` are settled; `meanings`: choices() of the carton lines and corrections, when they are known already."""
    if meanings is None:
        meanings = _meanings(lines, tables)
    table = _table(lines, meanings, limits)
    if table is None or any(line.kind == "word" for line in lines) and not table.replaced:
        return None
    page = _fits(table, lines, tables, meanings, limits)
    if table.again:
        # Is it a correction without the word? Only when the page is right with it and wrong without it, or when it changes nothing.
        old, table = page, None if table.replaced else _in_place(table.at, table.again, meanings, limits)
        page = _fits(table, lines, tables, meanings, limits) if table else None
        if old and page and old.rows != page.rows or old and not page:
            return None
    return (page, table) if page else None


def _meanings(lines: Sequence[Written], tables: Sequence[np.ndarray]) -> dict[int, tuple[list[Choice], float]]:
    found = {i: choices(prob) for i, (line, prob) in enumerate(zip(lines, tables, strict=True)) if line.kind in ("carton", "correction")}
    # "13 - 38 - 1x12" is carton 13 of size 38, or size 13 in carton 38. One hand writes one order, and the whole page shows which.
    price = {way: sum(min((c.cost for c in ways if c.size_first == way), default=DEPTH) for ways, _ in found.values()) for way in (False, True)}
    if abs(price[False] - price[True]) > DEPTH:
        order = price[True] < price[False]
        found = {i: ([c for c in ways if c.size_first == order], full) for i, (ways, full) in found.items()}
    return found


def decode_page(lines: Sequence[Written], tables: Sequence[np.ndarray], limits: Limits = LIMITS) -> Parsed:
    """`lines` as parse() takes them, `tables` the same recogniser's probabilities for each line. The result goes to join() like parse()'s."""
    lines = settle(lines)
    tables = [without(prob, line.kind) for line, prob in zip(lines, tables, strict=True)]
    plain = parse(lines)
    out = _header(plain, lines, tables, limits)
    meanings = _meanings(lines, tables)
    found = explain(lines, tables, limits, meanings)
    if found is None:
        out.sheet.rows, out.sheet.total, out.sources, out.sure = plain.sheet.rows, plain.sheet.total, plain.sources, plain.sure
        table = _table(lines, meanings, limits)
        return _line_by_line(out, table, meanings, limits) if table else _refused(out)
    page, table = found
    sheet = out.sheet
    sheet.rows, sheet.total = page.rows, page.total
    sheet.doubts = [d for d in sheet.doubts if d in HEAD.values() or d == HEADER]
    out.sources = table.at
    out.sure = [{f: sureness(m) for f, m in margins.items()} for margins in page.margins]
    out.head["total"] = sureness(page.total_margin)
    if page.total_margin < limits.margin:
        _doubt(sheet.doubts, TOTAL)
    for line, prob in zip(lines, tables):
        if line.kind == "count" and numbers(prob, "cartons")[0].get(page.rows[-1].last, math.inf) > limits.line:
            _doubt(sheet.doubts, NAMES["cartons"])
    odd, strange, box = uneven(page.rows), against_the_others(page.rows), against_its_box(page.rows)
    for i, (row, margins) in enumerate(zip(page.rows, page.margins)):
        for f, margin in margins.items():
            if margin < _need(f, limits, i in page.bare, strange[i], box[i]) or i in odd.get(f, ()):
                _doubt(row.doubts, NAMES[f])
    out.mended, out.mended_total = _mended(page, table, plain, lines), page.costs[-1] > MENDED and plain.sheet.total != page.total
    _size_changed(page.rows, table, meanings)
    _same_size_same_doubt(page.rows)
    return out


MENDED = 0.3                    # a line that costs more was changed to fit


def _mended(page: Page, table: Table, plain: Parsed, lines: Sequence[Written]) -> list[set[str]]:
    """The fields of each row where the page's rules won over the most probable text. When that happens to both readers, the paper itself is probably
    wrong there (12 of 81 real sheets have a slip in a weight), and join() asks. Not for the carton numbers: the count and the lines around it leave
    only one value, whatever is written."""
    read = dict(zip(plain.sources, plain.sheet.rows))
    out = []
    for row, i, cost in zip(page.rows, table.at, page.costs):
        old = read.get(i)
        known = old is not None and LINE not in old.doubts
        if not known and cost > MENDED:                                 # a sign too many before the carton number is no repair of the rest
            old = parse_line(re.sub(r"^\W*\w[ .\-]*", "", lines[i].text), row.size)[0]
            known = LINE not in old.doubts
        out.append(set() if cost <= MENDED else {f for f in FIELDS[2:] if not known or getattr(old, f) != getattr(row, f)})
    return out


def _size_changed(rows: list[Row], table: Table, meanings: dict) -> None:
    """A correction gave a line another size. The ditto marks below it were written for the old one, or for the new one: nobody knows.
    And a line that is now the same as its neighbour was corrected by mistake: two equal lines would have been written as one (true for 1020 real lines)."""
    for k, old in table.replaced.items():
        load = lambda r: (r.size, r.pieces, r.gross, r.net)
        if any(load(rows[j]) == load(rows[k]) for j in (k - 1, k + 1) if 0 <= j < len(rows)):
            _doubt(rows[k].doubts, NAMES["first"])
        before = _best(meanings[old])
        size = before and (before.values[2] if before.values[2] != DITTO else rows[k - 1].size if k else "")
        if size != rows[k].size:
            for row, i in zip(rows[k + 1:], table.at[k + 1:]):
                if not any(c.values[2] == DITTO for c in meanings[i][0]):
                    break
                _doubt(row.doubts, NAMES["size"])


def _line_by_line(out: Parsed, table: Table, meanings: dict, limits: Limits) -> Parsed:
    """The page does not fit as a whole, so a person has to look at it. What is certain on its own needs no second look."""
    at = table.at
    plain = dict(zip(out.sources, zip(out.sheet.rows, out.sure)))
    rows, sure, literal = [], [], []
    for i, one in zip(at, alone([meanings[i] for i in at])):
        if one.values is None or one.cost > limits.line:
            row, known = plain.get(i, (Row(0, 0, "", 0, 0, 0, 0, 0, [LINE]), {}))
            literal.append(len(rows))
        else:
            row, known = Row(*one.values), {f: sureness(m) for f, m in one.margins.items()}
            for f, margin in one.margins.items():
                if margin < _need(f, limits, one.bare) or f == "size" and not row.size:
                    _doubt(row.doubts, NAMES[f])
            if not row.size and rows:
                row.size = rows[-1].size
        rows.append(row)
        sure.append(known)
    kept = [r for i, r in enumerate(rows) if not r.doubts and i not in literal]
    odd = uneven(kept)
    for k in odd["size"]:
        _doubt(kept[k].doubts, NAMES["size"])
    _size_changed(rows, table, meanings)
    _same_size_same_doubt(rows)
    out.sheet.rows, out.sources, out.sure = rows, at, sure
    # A line that was read well and breaks a rule is a slip of the writer: check() names it. A line with no meaning at all is written in a way
    # only parse.py knows (no line total), so its reading stays. A line whose meanings do not fit the lines around it was not read.
    broken = lambda: {p.row for p in check(Sheet(order="9" * 9, total=out.sheet.total, rows=rows)) if p.code not in CONFIRM and (p.row is not None or p.code == "total")}
    named = broken()
    for k in literal:
        if k not in named and meanings[at[k]][0]:
            _doubt(rows[k].doubts, LINE)
    if any(r.doubts for r in rows) or not broken():                     # when only the sums are wrong, that is what has to be said
        for f in ("gross", "net"):
            for k in odd[f]:
                _doubt(kept[k].doubts, NAMES[f])
    if not broken():                                                    # everything fits, but the page was too far from its ink: never clean
        _doubt(out.sheet.doubts, TOTAL)
    return out


def _same_size_same_doubt(rows: list[Row]) -> None:
    """A ditto mark is no better than the size it stands for."""
    for above, row in zip(rows, rows[1:]):
        if NAMES["size"] in above.doubts and row.size == above.size:
            _doubt(row.doubts, NAMES["size"])


CLEAR = 9.0                     # as clear as ink can be here (DEPTH). A strange weight as clear as this is what stands there, and checks.py says what is strange about it.
                                # It was 8 until both readers took one real 4 for a 1 with 8.0 to 8.6. The price of 9 on 40 real sheets: 1 of 353 clear lines


def _need(name: str, limits: Limits, bare: bool = False, strange: float = 0.0, box: float = 0.0) -> float:
    """`bare`: without a line total only the page total stands behind the pieces. `strange`, `box`: the less a weight fits the other lines, or its
    carton, the clearer its ink has to be (the chances multiply, so their nats add up)."""
    if name in ("gross", "net"):
        return min(limits.weight + strange ** 2 / 2 + box, max(CLEAR, limits.weight))
    return limits.size if name == "size" else limits.weight if bare and name in ("pieces", "total") else limits.margin


def _header(plain: Parsed, lines: Sequence[Written], tables: Sequence[np.ndarray], limits: Limits) -> Parsed:
    """The header as parse() has it, with the order and article number looked up in the tables."""
    out = Parsed(replace(plain.sheet, rows=[], doubts=[*plain.sheet.doubts]), [], [], dict(plain.head))
    for name in ("order", "article"):
        at = [i for i, line in enumerate(lines) if line.kind == "header" for entry in entries(line) if _label(entry.text)[0] == name]
        values, end = _digits(tables[at[0]], name, len(parts(lines[at[0]].text)) > 1) if len(at) == 1 else ({}, 0.0)
        if not values:
            continue
        if name == "order":
            out.orders, out.orders_end = values, end
        value = min(values, key=values.get)
        cost, margin = max(0.0, values[value]), max(0.0, min([end] + [c for v, c in values.items() if v != value]) - values[value])
        setattr(out.sheet, name, value)
        out.head[name] = sureness(margin)
        out.sheet.doubts = [d for d in out.sheet.doubts if d != HEAD[name]]
        if cost > limits.line or margin < limits.order:
            _doubt(out.sheet.doubts, HEAD[name])
    return out


def _refused(plain: Parsed) -> Parsed:
    """No page fits: what parse() made of the best texts, for the message. It may never look clean."""
    if not check(plain.sheet):
        for row in plain.sheet.rows:
            _doubt(row.doubts, LINE)
    return plain


# --- what no rule forbids, but no sheet does: a second look at the two values that no sum protects


ODD = 3.0                       # 4 of 69 real sheets have a line beyond it, and it notices 7 of 10 weights that are 400 g off
CLOTH, SCALE = 0.012, 60        # how much the weight of a line varies on real sheets: a share of it, and grams (they are written to 100 g)


def against_the_others(rows: list[Row]) -> list[float]:
    """How badly each net weight fits what the other lines foretell, in standard deviations. 0 when there is nothing to compare it with.
    net = pieces x (a + b x size) + c. Expected beforehand: a piece grows by about 0.8% for each size number, and the bags weigh about nothing."""
    out = [0.0] * len(rows)
    if len(rows) < 3:
        return out
    pieces, net, size = (np.array(v, float) for v in ([max(r.pieces, 1) for r in rows], [r.net for r in rows], [(size_numbers(r.size) or [0])[0] for r in rows]))
    spread = np.hypot(CLOTH * net, SCALE)
    m = np.stack([pieces, pieces * (size - size.mean()), np.ones(len(rows))], 1)
    for i in range(len(rows)):
        others = np.arange(len(rows)) != i
        each = float(np.median(net[others] / pieces[others]))
        known, before = np.diag([0, (0.02 * each) ** -2, 150.0 ** -2]), np.array([0, 0.008 * each, 0])
        w = m[others] / spread[others][:, None]
        cov = np.linalg.inv(w.T @ w + known)
        fit = cov @ (w.T @ (net[others] / spread[others]) + known @ before)
        out[i] = abs(float(net[i] - m[i] @ fit)) / math.sqrt(spread[i] ** 2 + float(m[i] @ cov @ m[i]))
    return out


HEAVY, BLUR, RARE = 5150, 200, 0.004      # net weight where the full carton takes over from the small one, how sharply, and how often anything happens


def against_its_box(rows: list[Row]) -> list[float]:
    """How unlikely each carton is for its net weight, in nats. Gross 7.4 read as 7.1 turns a full carton into a small one, and every sum still fits:
    then only the weight itself tells. From 904 lines of the 74 real sheets that use both cartons; 3 of them are beyond 2 nats, none beyond 3."""
    small = [r.gross - r.net in {box for _, box in PAIRS} for r in rows]
    out = []
    for r, is_small in zip(rows, small):
        chance = 1 / (1 + math.exp(min(50.0, max(-50.0, (r.net - HEAVY) / BLUR))))
        chance = min(1 - RARE, max(RARE, chance))
        out.append(-math.log(chance) if is_small else -math.log(1 - chance) if any(small) else 0.0)         # some makers use the full carton only
    return out


def uneven(rows: list[Row]) -> dict[str, set[int]]:
    """Rows whose size breaks the even steps of the page (38, 40, 44), or whose weight does not follow from the pieces of the other rows."""
    keys = [size_numbers(r.size) for r in rows]
    jumps = {i: tuple(b - a for a, b in zip(keys[i - 1], k)) + (len(k),) for i, k in enumerate(keys) if i and keys[i - 1] != k}
    after_gap = {i for i in jumps if rows[i - 1].last + 1 != rows[i].first}                 # lines are missing in between: several steps at once
    kinds = [jump for i, jump in jumps.items() if i not in after_gap]
    usual = max(kinds, key=kinds.count, default=None)
    several = lambda jump: usual and len(jump) == len(usual) and jump[-1] == usual[-1] and len({b / a for a, b in zip(usual, jump[:-1]) if a}) == 1 and all(
        a and b % a == 0 for a, b in zip(usual[:-1], jump[:-1]))
    size = {i for i, jump in jumps.items() if (not several(jump) if i in after_gap else jump != usual) or 2 * kinds.count(usual) <= len(kinds) > 1}

    weight = {i for i, t in enumerate(against_the_others(rows)) if t > ODD}
    # A digit misread by 3 turns one box into the other. On real sheets no small box is heavier than 5.6 kg net and no big one lighter than 4.6.
    weight |= {i for i, r in enumerate(rows) if not (r.net <= 6500 if r.gross - r.net in {small for _, small in PAIRS} else r.net >= 4200)}
    return {"size": size, "gross": weight, "net": weight}
