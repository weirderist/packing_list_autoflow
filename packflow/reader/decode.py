"""Probability tables of ONE recogniser -> the most probable page that obeys the sheet's own rules, and how sure each value is.

Every line gets all the texts its table allows (not only the best one). parse.py splits them into values, so nothing is understood here that
parse.py would not understand. Then the page is searched for the cheapest chain of lines: carton numbers follow each other, counts, products,
box weights, sizes and the page total fit. Costs are in nats: 0 = the text the reader likes best, 3 = twenty times less probable.
Two numbers decide. COST: how far the page is from what the ink says. A high cost means the writer (or the reader) broke a rule, and that is
never repaired. MARGIN: how much dearer the best other page is in which this one value is different.
When the page is refused, alone() says what is certain line by line, and slips of the writer keep the reading of parse.py so that check() names them.
Such a page always carries a doubt or a broken rule: it is never typed in before a person has corrected it."""
from __future__ import annotations

import itertools
import math
import re
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from ..checks import CONFIRM, PAIRS, size_numbers, check
from ..older import together
from ..sheet import TURNED, Row, Sheet
from .parse import (CORRECTIONS, FIELDS, HEAD, HEADER, LINE, Ink, NAMES, NEARLY, TOTAL, WEIGHS, Parsed, Written, _before, _cartons, _corrects, _counted, _doubt, _label, _mode, _plain, _size, _ways, _weights,
                    distance, entries, in_order, parse, parse_line, parts, settle, short_weights, spare)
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
MOST = 20000                    # grams: no carton of clothes weighs more. The ERP takes 12 kg at most, and the heaviest real one is 11.9
STRAY = 2.5                     # the price of leaving out one sign at the start of a line; the numbers of the other cartons prove the rest
NO_SIZE = 4.0                   # the price of a size that no maker uses. It is never clear, however black it is written
FITS = {bare: tuple(k for k, pair in enumerate(PAIRS) if bare in pair) for bare in WEIGHS}      # weight of an empty carton -> the pairs of boxes it belongs to
EDGES = 6000                    # a line that can go on in more ways than this is not a reading but a guess
DITTO = "DITTO"
SAME = {"=": "-", "X": "x", "O": "0", "I": "1"}         # signs that parse.py treats alike: their probabilities belong together
SIGNS = [""] + [SAME.get(c, c) for c in ALPHABET]
# In a carton line a gap is as good as a dash, and all other letters are one sign that fits nowhere but still counts as what the ink says.
CARTON = [""] + [SAME.get(c, "-" if c == " " else "." if c == ":" else c if c.isdigit() or c in 'Tx-/.,"' else "?") for c in ALPHABET]
X = CARTON.index("x")
AT = [SIGNS.index(str(d)) for d in range(10)]           # the column of each digit
GAPS = re.compile(r"([ \-=.,:~]+)")
PARTED = re.compile(r"[ ~,.:]+")
LN2 = math.log(2)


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
    quiet = (p[:, 0] >= 1 - least).tolist()
    blanks = p[:, 0].tolist()
    signs_at: list[list[tuple[str, float]]] = [[] for _ in blanks]
    steps, columns = np.nonzero(p[:, 1:] > least)
    for t, c, q in zip(steps.tolist(), columns.tolist(), p[steps, columns + 1].tolist()):
        signs_at[t].append((named[c + 1], q))
    alike = "-?" if named is CARTON else ""                             # two dashes are as good as one
    for t, blank in enumerate(blanks):
        if quiet[t]:
            if t and quiet[t - 1]:
                continue                                                # a run of empty steps is one empty step
            beams = {s: (b + n, 0.0) for s, (b, n) in beams.items()}
            continue
        signs = signs_at[t]
        chance = dict(signs)
        new: dict[str, list[float]] = {}
        get = new.get
        for s, (b, n) in beams.items():
            last = s[-1:]
            both = b + n
            at = get(s)
            if at is None:
                at = new[s] = [0.0, 0.0]
            at[0] += both * blank
            if n and last in chance:
                at[1] += n * chance[last]
            for sign, q in signs:
                if sign == last:
                    gain = b * q
                    if gain and sign in alike:
                        at[1] += gain
                        continue
                else:
                    gain = both * q
                if gain:
                    longer = s + sign
                    other = get(longer)
                    if other is None:
                        new[longer] = [0.0, gain]
                    else:
                        other[1] += gain
        top = max([b + n for b, n in new.values()])
        low = top * least
        kept = [(s, b / top, n / top) for s, (b, n) in new.items() if b + n >= low]
        if len(kept) > width:
            kept.sort(key=lambda k: -k[1] - k[2])
            whole = min(whole, -math.log(kept[width][1] + kept[width][2]))
            kept = kept[:width]
        beams = {s: (b, n) for s, b, n in kept}
    return {s: -math.log(b + n) for s, (b, n) in beams.items()}, whole


def without(prob: np.ndarray, kind: str) -> np.ndarray:
    """The table with a gap where the reader reads a word that only names a number: "9.400 KG", "120 PCS", "391 SEA"."""
    best = prob.argmax(1).tolist()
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


def _both(one: float, two: float) -> float:
    """The cost of either of two things: -log(e^-one + e^-two), as np.logaddexp works it out."""
    apart = two - one
    if apart == 0:
        return -(LN2 - one)
    return one - math.log1p(math.exp(-apart)) if apart > 0 else two - math.log1p(math.exp(apart))


def _add(costs: dict, key, cost: float) -> None:
    old = costs.get(key)
    costs[key] = cost if old is None else _both(old, cost)


def _pieces(p: np.ndarray, named: list[str], known: dict | None = None, same: tuple[int, int] = (0, 0), start: int = 0) -> tuple[list[dict[str, float]], float]:
    """The table cut wherever nothing stands on the paper for sure. The pieces do not depend on each other, so each is searched alone, and
    that is both quick and deep. In each piece the best text costs 0; texts with a sign that fits nowhere are left out after that.
    `known` keeps the pieces for another cut of the same table that starts at its step `start` and was changed only at the steps `same`."""
    quiet = np.r_[True, p[:, 0] >= 1 - math.exp(-DEPTH), True]
    out, whole = [], DEPTH
    edges = np.flatnonzero(quiet[1:] != quiet[:-1]).tolist()
    for a, b in zip(edges[::2], edges[1::2]):
        key = (a + start, b + start) if known is not None and (b + start <= same[0] or a + start >= same[1]) else None
        if key in known if key else False:
            piece, full = known[key]
        else:
            found, full = texts(p[a:b], named)
            low = min(found.values())
            piece, full = dict(sorted([(t, c - low) for t, c in found.items() if "?" not in t], key=lambda k: k[1])), full - low
            if key:
                known[key] = piece, full
        whole = min(whole, full)
        out.append(piece)
    return out, whole


def _joined(pieces: Sequence[dict[str, float]], cheapest_first: bool = False) -> tuple[dict[str, float], float]:
    """Every way to put one text of each piece in a row, as far as DEPTH reaches."""
    line, whole = {"": 0.0}, DEPTH
    for k, piece in enumerate(pieces):
        new: dict[str, float] = {}
        if not k:                                                       # nothing stands before the first piece
            new = {text: cost for text, cost in piece.items() if cost <= DEPTH}
        else:
            get, ways = new.get, list(piece.items())
            for text, cost in line.items():
                dash = text[-1:] == "-"
                for more, extra in ways:
                    both = cost + extra
                    if both <= DEPTH:
                        longer = text + (more[1:] if dash and more[:1] == "-" else more)
                        old = get(longer)
                        new[longer] = both if old is None else _both(old, both)
                    elif cheapest_first:
                        break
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
        return self.gross_first, self.size_first, FITS[self.values[6] - self.values[7]], *habit


def _together(page: tuple | None, line: tuple) -> tuple | None:
    """The kind of a page with one more line, or None when the line does not go with it."""
    if page is None:
        return line
    pairs = page[2] if page[2] == line[2] else tuple(p for p in page[2] if p in line[2])     # an empty carton of 900 g goes with 1200 and with 1100
    if page[:2] != line[:2] or not pairs or any(a is not None and b is not None and a != b for a, b in zip(page[3:], line[3:])):
        return None
    return *page[:2], pairs, *(b if a is None else a for a, b in zip(page[3:], line[3:]))


# The four parts of a line: carton numbers | size and count | x | pieces and total | weights. parse.py reads each; the rest is filled in for it.

@lru_cache(4096)
def _numbers(text: str) -> tuple:
    t = _plain(text.replace("-", " ")).rstrip()             # a gap is a dash here, and "1 TO 4" would be 1-T0-4
    return tuple({(a, b) for a, b, _, one, two in _cartons(t, 0, len(t)) if a >= 1 and in_order(a, b, one, two)}) if t[-1:].isdigit() else ()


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
    groups = PARTED.split(_plain(text.replace("-", " ")).strip(" ~,.:"))
    if not 2 <= len(groups) <= 3 or not all(g.isdigit() for g in groups):
        return ()
    ways = [groups] if len(groups) == 3 else [[groups[0], groups[0], groups[1]], *([groups[0], groups[1][:k], groups[1][k:]] for k in range(1, len(groups[1])))]
    ways = [tuple(map(int, w)) for w in ways]
    return tuple({(a, b, n) for a, b, n in ways if a >= 1 and b - a + 1 == n})


@lru_cache(1 << 14)
def _pieces_total(text: str) -> tuple[int, tuple[tuple[int, int, int], ...]]:
    """One number and no total, or 0; and all two numbers with a gap between them where the second is `count` times the first: (count, first, second). As in
    parse._after(), a dot may stand inside a number."""
    if any(c.isdigit() for c in text):                                  # "11-" is 11 and 11: the total beside it proves it. Two ditto marks alone prove nothing
        text = text.replace('"', "11")
    groups = GAPS.split(_plain(text).strip(" .-"))                      # digits, gap, digits, gap, digits ...
    if len(groups) == 1 and groups[0].isdigit() and len(groups[0]) <= 3 and int(groups[0]):
        return int(groups[0]), ()
    if len(groups) < 3 or not all(g.isdigit() for g in groups[::2]):
        return 0, ()
    found = []
    for k in range(1, len(groups), 2):
        if all(g in (" ", ".") for g in groups[1:k:2] + groups[k + 2::2]):
            one, two = "".join(groups[:k:2]), "".join(groups[k + 1::2])
            if len(one) <= 5 and len(two) <= 7 and int(one) and int(two) % int(one) == 0:
                found.append((int(two) // int(one), int(one), int(two)))
    return 0, tuple(found)


def _sums(read: list[tuple[int, tuple, float]], count: int) -> dict[tuple, float]:
    """Pieces, total and whether no total is written, for this number of cartons, with their costs. `read`: _pieces_total() of each text, and its cost."""
    out: dict[tuple, float] = {}
    for alone_, pairs, cost in read:
        if alone_:
            _add(out, (alone_, count * alone_, True), cost)
        else:
            for way in {(one, two, False) for n, one, two in pairs if n == count}:
                _add(out, way, cost)
    return out


@lru_cache(1 << 15)
def _two_weights(text: str) -> tuple:
    w = _weights(_plain(text), 0, short=True)
    if not w or w[0] % 100 or min(w[:2]) <= 0 or max(w[:2]) > MOST or not any(abs(w[0] - w[1]) in pair for pair in PAIRS):
        return ()
    return ((max(w[:2]), min(w[:2]), w[0] > w[1]),)


def _tails(pieces: list[dict[str, float]]) -> list[tuple[dict[str, float], float]]:
    """The texts of the last piece, of the last two and so on, up to all but the first."""
    tails = [_joined(())]
    for i in range(1, len(pieces)):
        tails.append(_joined([pieces[-i], tails[-1][0]]))
    return tails


def _cuts(pieces: list[dict[str, float]], tails: list | None = None) -> list[tuple[dict, dict, float]]:
    """One half of a line cut in two at every place where a dash (or ditto mark) may stand: the texts before, the texts after, and the cost from which on
    some may be missing. `tails`: _tails(pieces), when they are known."""
    out = []
    heads, tails = [_joined(())], tails or _tails(pieces)
    for piece in pieces[:-1]:
        heads.append(_joined([heads[-1][0], piece], True))
    full = [DEPTH]                                                      # of the first i heads (tails) together
    full2 = [DEPTH]
    for (_, f), (_, f2) in zip(heads, tails):
        full.append(min(full[-1], f))
        full2.append(min(full2[-1], f2))
    for i in range(1, len(pieces)):
        head, tail, whole = heads[i][0], tails[len(pieces) - i][0], min(full[i + 1], full2[len(pieces) - i + 1])
        ends = {t: c for t, c in head.items() if t[-1:] == "-"}
        starts = {t: c for t, c in tail.items() if t[:1] in ("-", '"')}
        for one, two in ((ends, {t: c for t, c in tail.items() if t[:1] != "-"}), ({t: c for t, c in head.items() if t[-1:] != "-"}, starts)):
            if one and two:
                out.append((one, two, whole))
    return out


def _values(texts_: dict[str, float], meaning) -> dict[tuple, float]:
    """What the texts can mean, and how dear each meaning is."""
    out: dict[tuple, float] = {}
    for text, cost in texts_.items():
        for way in meaning(text):
            old = out.get(way)
            out[way] = cost if old is None else _both(old, cost)
    return out


def _parted(cuts: list[tuple[dict, dict, float]], first, second) -> tuple[list[tuple[dict, dict]], float]:
    """`first` and `second` turn the texts before and after a cut into values."""
    out, whole = [], DEPTH
    for one, two, full in cuts:
        if (left := _values(one, first)) and (right := _values(two, second)):
            out.append((left, right))
            whole = min(whole, full)
    return out, whole


def _without_tick(piece: dict[str, float]) -> dict[str, float]:
    """The same texts without their first sign: the makers tick cartons off right beside the number, and "/16" reads as 116."""
    out: dict[str, float] = {}
    if not piece:                                                       # nothing that a carton number can be
        return out
    if len(min(piece, key=piece.get)) <= 1:                             # it stands alone, whatever it is
        out[""] = 0.0
    for text, cost in piece.items():
        if text[:1] in ("1", "/", "T", ",", ".") and text[1:2].isdigit():
            _add(out, text[1:], cost)
    return out


def _fronts(prob: np.ndarray, kept: dict | None = None) -> Iterable[tuple[dict[tuple, float], list[dict[str, float]], float]]:
    """_places_of_x(), worked out once for each table when there is a place to keep it: choices() and size_by_itself() both ask."""
    if kept is None:
        return _places_of_x(prob)
    if id(prob) not in kept:
        kept[id(prob)] = prob, list(_places_of_x(prob))
    return kept[id(prob)][1]


def _places_of_x(prob: np.ndarray) -> Iterator[tuple[dict[tuple, float], list[dict[str, float]], float]]:
    """For every place where the x of a carton line may stand: what the half before it can mean, the texts after it, and the cost from which on something
    may be missing. A meaning: first and last carton, size, count, whether the size comes first, whether a sign before the number was left out."""
    p = _merged(prob, CARTON)
    top = p.max(1)
    at = p[:, X].tolist()
    known: dict = {}                                                    # the pieces of the table that have nothing to do with the x
    for t in range(1, len(p) - 1):
        if at[t] < 0.03 or at[t] < at[t - 1] or at[t] <= at[t + 1]:
            continue
        price = math.log(float(top[t]) / at[t])
        a, b = t, t + 1
        while a > 0 and at[a - 1] > 0.001:
            a -= 1
        while b < len(p) and at[b] > 0.001:
            b += 1
        q = p.copy()                                                    # the x's own steps belong to it, not to a second x
        q[a:b, 0] += q[a:b, X]
        q[a:b, X] = 0
        before, whole = _pieces(q[:t], CARTON, known, (a, t))
        counted: dict[tuple, float] = {}
        # A mark in the margin is often read as one more sign before the carton number.
        ways, tails = [(before, price)], _tails(before)
        if len(before) > 2 and (rest := _without_tick(before[0])):
            ways.append(([rest, *before[1:]], price + STRAY))
        for pieces_, extra in ways:
            cuts = _cuts(pieces_, tails)
            lefts, full = _parted(cuts, _numbers, _size_count)
            for numbers_, sizes in lefts:
                for (first, last), cost in numbers_.items():
                    for (size, count), cost2 in sizes.items():
                        if last - first + 1 == count and extra + cost + cost2 <= DEPTH:
                            key = first, last, size, count, False, extra > price
                            counted[key] = min(counted.get(key, math.inf), extra + cost + cost2)
            lefts, full2 = _parted(cuts, _size_alone, _numbers_count)
            for sizes, numbers_ in lefts:
                for size, cost in sizes.items():
                    for (first, last, count), cost2 in numbers_.items():
                        if extra + cost + cost2 <= DEPTH:
                            key = first, last, size, count, True, extra > price
                            counted[key] = min(counted.get(key, math.inf), extra + cost + cost2)
            whole = min(whole, full, full2)
        if counted:
            after, full = _pieces(q[t + 1:], CARTON, known, (t + 1, b), t + 1)
            yield counted, after, min(whole, full)


def choices(prob: np.ndarray, kept: dict | None = None) -> tuple[list[Choice], float]:
    """Everything a carton line can mean that fits its own arithmetic, and the cost from which on a meaning may be missing."""
    found: dict[tuple, float] = {}
    whole = DEPTH
    for counted, after, full in _fronts(prob, kept):
        whole = min(whole, full)
        halves = [([(*way, cost) for text, cost in one.items() if any(way := _pieces_total(text))], two, full_) for one, two, full_ in _cuts(after)]
        weighed: dict[int, dict] = {}
        by_count: dict[int, list[tuple[tuple, float]]] = {}
        for key, cost in counted.items():
            by_count.setdefault(key[3], []).append((key, cost))
        for count in {key[3] for key in counted}:
            for k, (read, two, full) in enumerate(halves):
                if not (sums := _sums(read, count)):
                    continue
                if k not in weighed:
                    weighed[k] = _values(two, _two_weights)
                if not (weights := weighed[k]):
                    continue
                whole = min(whole, full)
                for (pieces, total, bare), cost in sums.items():
                    for (gross, net, gross_first), cost2 in weights.items():
                        for key, cost3 in by_count[count]:
                            if cost + cost2 + cost3 <= DEPTH:
                                way = *key[:4], pieces, total, gross, net, gross_first, bare, *key[4:]
                                found[way] = min(found.get(way, math.inf), cost + cost2 + cost3)
    return [Choice(way[:8], way[8], cost, *way[9:]) for way, cost in ((way, max(0.0, cost) + (0.0 if _usual(way[2]) else NO_SIZE)) for way, cost in found.items())
            if cost <= DEPTH], whole


def size_by_itself(prob: np.ndarray, kept: dict | None = None) -> tuple[str, float]:
    """The size of a line whose sums or weights are wrong, and its margin: the half before the x is enough for it. "" when it is not clear."""
    costs: dict[str, float] = {}
    whole = DEPTH
    for counted, _, full in _fronts(prob, kept):
        whole = min(whole, full)
        for key, cost in counted.items():
            costs[key[2]] = min(costs.get(key[2], math.inf), cost)
    best = min(costs, key=costs.get, default="")
    if not best or costs[best] > LIMITS.line:
        return "", 0.0
    return best, max(0.0, min([whole] + [c for size, c in costs.items() if size != best]) - costs[best])


@lru_cache(1024)
def _usual(size: str) -> bool:
    """All 1,020 real lines have an even number, or a pair that begins with one: 44/46, or 18/19 for children. 41/42 is a misread 40/42."""
    n = size_numbers(size)
    if len(n) == 1 and 0 < n[0] < 10:
        return True                                                     # only small_sizes() lets a size of one digit in
    return size == DITTO or len(n) in (1, 2) and n[0] % 2 == 0 and (len(n) == 1 or n[1] - n[0] in (1, 2))


def one_by_one(sizes: Sequence[str]) -> bool:
    """Children's and short sizes go up in ones: 18, 19, 20 to 25, on 4 of 249 real orders. An odd size is as good as any other there (31 December 2026: every line with one was asked). `sizes`: of the
    lines of a page from top to bottom, "" where none is known."""
    known = [int(s) for s in sizes if s.isdigit()]
    return (len(known) >= 5 and 2 * len(known) > len(sizes) and all(17 <= n <= 29 for n in known) and all(b - a in (0, 1) for a, b in zip(known, known[1:]))
            and len({n for n in known if n % 2}) >= 2 and len({n for n in known if n % 2 == 0}) >= 2)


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
        by_first: dict[int, list[tuple[Choice, tuple]]] = {}
        for c in found:
            by_first.setdefault(c.values[0], []).append((c, c.kind))
        new: dict[tuple, float] = {}
        edges = []
        for state, cost in states.items():
            last, above, pieces, kind = state
            for c, own in by_first.get(last + 1, ()):
                both = cost + c.cost
                size = above if c.values[2] == DITTO else c.values[2]
                if (both + rest[i + 1] > budget or not size or pieces + c.values[5] > most or not (all_ := _together(kind, own))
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
    # Where texts had to be left out, a rival may have been among them. One in another line costs what that line left out AND another meaning of this line.
    hidden = [full - cost for (_, full), cost in zip(lines, costs)] + [whole - costs[-1]]
    margins = []
    for i, (values, here) in enumerate(zip(chosen, ways)):
        extra, elsewhere = _another(lines[i][0], values, costs[i], hidden[i]), min(hidden[:i] + hidden[i + 1:])
        margins.append({f: max(0.0, min([budget - best, hidden[i], elsewhere + extra[k]] + [c - best for v, c in here.items() if v[k] != values[k]])) for k, f in enumerate(FIELDS)})
    extra = max(0.0, min([whole] + [c for n, c in totals.items() if n != total]) - costs[-1])
    other = max(0.0, min([budget - best, hidden[-1], min(hidden[:-1]) + extra] + [c - best for n, c in by_total.items() if n != total]))
    return Page([Row(*v[:-1]) for v in chosen], total, costs, margins, other, {i for i, v in enumerate(chosen) if v[-1]})


def _another(found: Sequence[Choice], values: tuple, cost: float, hidden: float) -> list[float]:
    """For each field: how much dearer the cheapest meaning of a line is in which this field is different. A ditto mark counts as another size: what it stands
    for is decided above it."""
    return [max(0.0, min([hidden] + [c.cost - cost for c in found if c.values[k] != values[k]])) for k in range(len(FIELDS))]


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
        meant = [(c.values[0], c.values[1], c.values[2], c.values[2] == DITTO, c.kind, (*c.values[3:], c.bare), c.cost) for c in found]
        fits: dict[tuple, tuple | None] = {}                            # the same few kinds meet again and again
        rises: dict[tuple, bool] = {}
        for state, cost in states.items():
            if cost > least + 3 * UNREAD:
                continue
            last, out, above, lost, kind = state
            ways = [((last, out + 1, above, True, kind), None, UNREAD)]
            for first, end, size, ditto, own, rest, price in meant:
                if first != last + 1 if not out else first <= last + out:
                    continue
                if (kind, own) not in fits:
                    fits[kind, own] = _together(kind, own)
                if not (all_ := fits[kind, own]):
                    continue
                if ditto:
                    size = above
                elif above and size:
                    if (above, size) not in rises:
                        rises[above, size] = size_numbers(above) <= size_numbers(size)
                    if not rises[above, size]:
                        continue
                # The size of a line that was left out is not known, so the ditto marks below it mean nothing for sure.
                ways.append(((end, 0, size, lost and ditto, all_), (first, end, "" if lost and ditto else size, *rest), price))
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
        # Beyond this a rival may have been left out: in this line, or in a neighbour together with another meaning of this line.
        sight = lines[i][1] - price[values]
        near = min([full for _, full in lines[max(0, i - 1):i] + lines[i + 1:i + 2]] or [DEPTH]) - price[values]
        extra = _another(lines[i][0], values, price[values], sight)
        margins = {f: max(0.0, min([sight, near + extra[k]] + [c - best for v, c in here.items() if v is not None and v[k] != values[k]])) for k, f in enumerate(FIELDS)}
        result.append(Alone(values[:-1], price[values], margins, values[-1]))
    return result[::-1]


# --- the header's numbers

NUMBER = re.compile(r"\d{4}")


def _digits(prob: np.ndarray, name: str, several: bool = False) -> tuple[dict[str, float], float]:
    """All order or article numbers that a header line may show, with their costs, and the least cost of the others. `several`: more than one entry."""
    pieces, whole = _pieces(_merged(prob), SIGNS)
    (found, full), values = _joined(pieces), {}
    length = 9 if name == "order" else 6
    for whole_text, cost in found.items():
        for text in [whole_text[a:b] for a, b in parts(whole_text)] if several else [whole_text]:
            cut = NUMBER.search(text)                                   # the label stands before the number, and is the same for most texts
            label, at = _label(text[:cut.start() + 1] if cut else text)
            value = re.sub(r"[ .,:\-/()]", "", text[at:])
            if name == "order" and not label and (m := re.search(r"(?<!\d)(\d{9})[ ./:,\-]*$", text)):
                label, value = name, m[1]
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


def _before_the_word(prob: np.ndarray) -> np.ndarray | None:
    """"306 Pcs" in a hurried hand is read as "306 R4" or "306 8409": the same table with nothing behind the number. None when nothing like that stands there."""
    best = prob.argmax(1).tolist()
    starts = [t for t, c in enumerate(best) if c and (t == 0 or c != best[t - 1])]
    text = "".join(ALPHABET[best[t] - 1] for t in starts)
    if not (m := re.fullmatch(r"\W*\d{2,4}( +)[^ ]{2,6}\W*", text)):
        return None
    p = np.array(prob, np.float64)
    p[starts[m.start(1)]:] = 0
    p[starts[m.start(1)]:, 0] = 1
    return p


def _totals(lines: Sequence[Written], tables: Sequence[np.ndarray]) -> tuple[dict[int, float] | None, float]:
    """Every page total that the ink allows, with its cost, and the least cost of the others. None: no total is written."""
    totals, whole = None, DEPTH
    for line, prob in together(lines, tables):
        if line.kind == "total":
            values, full = numbers(prob)
            if (number := _before_the_word(prob)) is not None:          # the lines of the page say which of the two it is
                for n, cost in numbers(number)[0].items():
                    values[n] = min(values.get(n, math.inf), cost + WORD)
            whole = min(whole, full)
            totals = values if totals is None else {n: c + totals[n] for n, c in values.items() if n in totals}         # all must agree
    return totals, whole


def _fits(table: Table, lines: Sequence[Written], tables: Sequence[np.ndarray], meanings: dict, limits: Limits) -> Page | None:
    found = [meanings[i] if row not in table.replaced else ([c for c in _corrected(meanings[i])[0] if c.values[2] != DITTO], meanings[i][1]) for row, i in enumerate(table.at)]
    if any(not ways for ways, _ in found):
        return None
    totals, whole = _totals(lines, tables)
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


def _once(known: dict | None, key: tuple, table: np.ndarray, make):
    """A table is worked out once: another look at the page changes only a few of its lines. `known` keeps the table too, so its id stays its own."""
    if known is None:
        return make()
    if key not in known:
        known[key] = table, make()
    return known[key][1]


def _kept(known: dict | None, name: str) -> dict | None:
    return None if known is None else known.setdefault(name, {})


def _meanings(lines: Sequence[Written], tables: Sequence[np.ndarray], known: dict | None = None, raw: Sequence[np.ndarray] = ()) -> dict[int, tuple[list[Choice], float]]:
    """`raw`: the tables as the reader gave them, by which `known` finds them again."""
    found = {i: _once(known, ("choices", id(raw[i]), line.kind) if known is not None else (), raw[i] if known is not None else prob, lambda: choices(prob, _kept(known, "fronts")))
             for i, (line, prob) in enumerate(together(lines, tables)) if line.kind in ("carton", "correction")}
    # "13 - 38 - 1x12" is carton 13 of size 38, or size 13 in carton 38. One hand writes one order, and the whole page shows which.
    plain = lambda c: c.cost - (0.0 if _usual(c.values[2]) else NO_SIZE)
    likely = [min(ways, key=plain).values[2] for ways, _ in found.values() if ways]
    if one_by_one(["" if size == DITTO else size for size in likely]):
        found = {i: ([replace(c, cost=plain(c)) if c.values[2].isdigit() and 17 <= int(c.values[2]) <= 29 else c for c in ways], full) for i, (ways, full) in found.items()}
    price = {way: sum(min((c.cost for c in ways if c.size_first == way), default=DEPTH) for ways, _ in found.values()) for way in (False, True)}
    if abs(price[False] - price[True]) > DEPTH:
        order = price[True] < price[False]
        found = {i: ([c for c in ways if c.size_first == order], full) for i, (ways, full) in found.items()}
    return found


def above_the_table(lines: Sequence[Written], tables: Sequence[np.ndarray]) -> list[int]:
    """The lines before carton 1 that mean nothing as a carton line: the names of the columns, in a hand or a layout that is_columns() cannot read."""
    lines, tables = _turned(settle(lines), tables, {})
    out: list[int] = []
    for i, line in enumerate(lines):
        if line.kind != "carton":
            continue
        best = _best(choices(without(tables[i], line.kind)))
        if best and best.cost <= LIMITS.line:
            return out if best.values[0] == 1 else []
        out.append(i)
        if len(out) > 3:
            return []
    return []


def _quick(lines: Sequence[Written], but: Collection[int] = ()) -> list[Written]:
    """Without how sure each sign is, except for the lines `but`. For carton lines that takes long to work out (recognise.Later), and it only says something
    about a line that has no meaning."""
    return [replace(line, confidence=()) if line.kind in ("carton", "correction") and i not in but else line for i, line in enumerate(lines)]


# --- the sizes of children: "01-01  5  01x40  40  8.9  9.9". Such small numbers are no sizes on any other page: beside a carton number they could be a part of it. So only a page whose carton
# numbers are all written with two digits, one after the other from 01-01 on, with such a size behind them, is read this way, with a number of its own for every size.

BY_X = re.compile(r"(?<!\d)(?:[O0] ?(\d)|(\d{1,2})) ?[X×*] ?[O0]?\d")
SMALLEST, LARGEST_SMALL = 2, 16
small_code = lambda size: str(20 + 2 * size)                            # 5 is read as 30, 12 as 44: even numbers in the same order


def small_sizes(lines: Sequence[Written], known: bool = False) -> dict[int, tuple[int, int, str, list[str], int]]:
    """For such a page: carton line -> its first and last carton, its size ('"': as above), what of that is not sure, and where its number of cartons stands. Empty for any other page.
    `known`: an earlier look has shown that it is such a page."""
    out, last, hits, exact, seen, above = {}, 0, 0, 0, 0, 0
    for i, line in enumerate(lines):
        if line.kind != "carton":
            continue
        text = line.text.upper()
        m = BY_X.search(text)
        front = re.sub(r"\D", "", text[:m.start()].replace("O", "0")) if m else ""
        if not out and not front.startswith("01"):
            continue                                                    # still the heading
        seen += 1
        count = int(m[1] or m[2]) if m else 0
        own = (int(front[:2]), int(front[2:4])) if len(front) >= 4 else (0, 0)
        ways = [(last + 1, last + count)] if (last or not out) and count else []
        if last < own[0] <= own[1] and own not in ways:
            ways.append(own)                                            # the paper says 03-06 and 06x38: what stands there counts, and the rules of the page ask about it
        if not count or not ways:
            last = 0
            continue
        ditto, found = '"' in text[:m.start()], []
        for way in ways:
            named = f"{way[0]:02}{way[1]:02}"
            off = 0.75 * (last > 0 and way[0] != last + 1)              # a number of cartons that was misread above must not move all lines below it
            costs = {str(n): off + distance(front, f"{named}{n}") + 2 * (n < above) for n in range(SMALLEST, LARGEST_SMALL + 1)}           # sizes do not go down
            costs['"'] = off + min(distance(front, named) + (0 if ditto else 1.5), distance(front, named + "11") + 0.5) if above else 9
            size, other = sorted(costs, key=costs.get)[:2]
            found.append((costs[size], costs[other], way, size, named))
        cost, second, (first, end), size, named = min(found, key=lambda w: w[0])
        unsure = [NAMES["first"]] * (not front.startswith(named)) + ([NAMES["size"]] if cost > 1 or second - cost < (0.5 if cost <= 0.5 else 1) else [NEARLY] * (cost > 0.5))
        out[i] = first, end, size, unsure, m.start(1 if m[1] else 2)
        above = above if size == '"' else int(size)
        last, hits, exact = end, hits + (cost <= 1 and front[:2] == f"{first:02}"), exact + (cost == 0)
    return out if known or hits >= max(4, 0.6 * seen) and exact >= max(3, 0.4 * seen) else {}


def _small(lines: list[Written], tables: Sequence[np.ndarray], memory: dict) -> tuple[list[Written], list[np.ndarray], dict[int, list[str]], bool]:
    found = small_sizes(lines, "small" in memory)
    if found:
        memory["small"] = True
    else:
        return lines, list(tables), {}, False
    lines, tables, assumed = list(lines), list(tables), {}
    for i, line in enumerate(lines):
        if line.kind == "carton" and i < min(found):
            lines[i] = replace(line, kind="header")
    for i, (first, last, size, unsure, cut) in found.items():
        begin = f"{first}-" + (f"{last}-" if last > first else "") + ('"-' if size == '"' else f"{small_code(int(size))}-")
        made = _once(memory, ("small", id(tables[i]), begin, cut), tables[i], lambda: _begun(tables[i], lines[i].text, cut, begin))
        if made is not None:
            sure = lines[i].confidence
            tables[i], lines[i] = made[0], replace(lines[i], text=begin + lines[i].text[cut:], confidence=(1.0,) * len(begin) + tuple(sure[cut:]) if len(sure) == len(lines[i].text) else ())
            assumed[i] = unsure
    return lines, tables, assumed, True


def _as_written(out: Parsed) -> Parsed:
    """The sizes as they stand on the paper again."""
    back = {small_code(n): str(n) for n in range(SMALLEST, LARGEST_SMALL + 1)}
    for row in out.sheet.rows:
        row.size = back.get(row.size, row.size)
    return out


# --- a page that writes the pieces before the cartons: "2-4 - 40 - 30x3 = 90" is 30 pieces in each of 3 cartons (two notebook pages of December 2026)

PIECES_FIRST = re.compile(r"(?<!\d)(\d{1,3})( *X *)(\d{1,2})(?!\d)")


def _other_way(text: str) -> tuple[int, int, int, int] | None:
    """Where the two numbers around the x stand in a carton line: "30x3" is 30 from a to b and 3 from c to d. None when they are not clear."""
    m = PIECES_FIRST.search(plain) if len(plain := _plain(text)) == len(text) else None
    return (m.start(1), m.end(1), m.start(3), m.end(3)) if m else None


def _swapped(whole, a: int, b: int, c: int, d: int) -> list:
    return [whole[:a], whole[c:d], whole[b:c], whole[a:b], whole[d:]]


def pieces_first(lines: Sequence[Written], said: dict[int, set[bool]] | None = None) -> bool:
    """Does this page write the pieces before the cartons? Its own carton numbers and line totals have to say so on two lines at least, and hardly one may say the opposite. A line
    that can be read both ways, "2x2", says nothing. `said`: what the lines have said to the same reader in its earlier looks (31 Dec: of 600 looks at usual pages none is taken for one)."""
    said = {} if said is None else said
    for i, line in enumerate(lines):
        if line.kind == "carton" and (at := _other_way(line.text)):
            one, two = bool(_ways(line.text, "40")[0]), bool(_ways("".join(_swapped(line.text, *at)), "40")[0])
            if one != two:
                said.setdefault(i, set()).add(two)
    turned, usual = (sum(way in ways for ways in said.values()) for way in (True, False))
    return turned >= 2 and turned > 4 * usual


def _turned(lines: Sequence[Written], tables: Sequence[np.ndarray], memory: dict) -> tuple[list[Written], list[np.ndarray]]:
    """On such a page every carton line with its two numbers changed round, in the text and in what the reader saw, so that every rule holds for it as for any other page. A line where that is
    not possible stays as it is: its carton numbers do not fit then, and it is asked."""
    lines, tables = list(lines), list(tables)
    if not pieces_first(lines, memory.setdefault("which number comes first", {})):
        return lines, tables
    memory[TURNED] = True
    for i, line in enumerate(lines):
        if line.kind not in ("carton", "correction") or not (at := _other_way(line.text)):
            continue
        made = _once(memory, ("turned", id(tables[i]), at), tables[i], lambda: _table_turned(tables[i], len(line.text), at))
        if made is None:
            continue
        sure = tuple(line.confidence)
        tables[i], lines[i] = made[0], replace(line, text="".join(_swapped(line.text, *at)), confidence=sum(_swapped(sure, *at), ()) if len(sure) == len(line.text) else ())
    return lines, tables


def _table_turned(table: np.ndarray, signs: int, at: tuple[int, int, int, int]) -> tuple[np.ndarray] | None:
    best = table.argmax(1)
    starts = [t for t, c in enumerate(best) if c and (t == 0 or c != best[t - 1])]
    if len(starts) != signs:
        return None
    def cut(k: int) -> int:                                             # in the middle of the gap before sign k
        if k in (0, signs):
            return 0 if k == 0 else len(best)
        end = next(t for t in range(starts[k - 1], len(best)) if best[t] != best[starts[k - 1]])
        return (end + starts[k]) // 2
    return (np.concatenate(_swapped(table, *map(cut, at))),)


NUMBERLESS = re.compile(r'[ .,\-]*("|\d{0,3})[ .,\-]*(?=\d{1,2} ?[X×*] ?\d)')


SPOILT = re.compile(r"[ .,]*(\d{1,3}-?\d{0,3}) +(\d{2}(?:/\d{2})?) +0?(\d{1,2}) ?[X×*] ?\d")          # a carton number that is none, then size, cartons and pieces as they should be


def _goes_on(lines: Sequence[Written], at: int, last: int) -> bool:
    """Does the next carton line begin right after carton `last`, with as many cartons as its numbers say?"""
    below = next((line for line in lines[at + 1:] if line.kind == "carton"), None)
    row, way = parse_line(below.text, "40") if below else (None, None)
    return way is not None and row.first == last + 1 and row.last - row.first + 1 == row.cartons


def _counted_on(lines: list[Written], tables: Sequence[np.ndarray], memory: dict) -> tuple[list[Written], list[np.ndarray], dict[int, list[str]]]:
    """A carton line without its number or its size, "\" 1x5 5 3.200-2.500" (the 21 before it has a ring around it), or a last one whose number goes back, 74 and then 70: read as if the
    number that follows from the line above stood there, and a ditto mark for the size. Everything behind it is read as always. Gives which line has what of that: join() asks about
    it unless somebody has seen it or the page proves it."""
    lines, tables, assumed, last, numbers_, chain = list(lines), list(tables), {}, 0, set(), True
    end = max((i for i, line in enumerate(lines) if line.kind == "carton"), default=-1)
    for i, line in enumerate(lines):
        if line.kind != "carton":
            continue
        row, way = parse_line(line.text, "40")
        cut, names, cartons, text = None, [], 1, _plain(line.text)
        if way is None and last and (m := NUMBERLESS.match(text)) and m.end() < len(text):
            cut, names = m.end(), [name for name, seen in ((NAMES["first"], m[1] == str(last + 1)), (NAMES["size"], m[1] == '"')) if not seen]
            cartons = int(re.match(r"\d+", text[cut:])[0])
            start = '"-'
        elif way is None and last and (m := SPOILT.match(text)) and not any(int(n) == last + 1 for n in m[1].split("-") if n) and _goes_on(lines, i, last + int(m[3])):
            cut, names, cartons, start = m.start(2), [NAMES["first"]], int(m[3]), ""                          # "60-0 50 01x21 21 ..." between 9 and 11: only its number is spoilt
        elif way is not None and i == end and chain and last and row.first <= last and row.cartons >= 1 and "size" in way.spans and (row.first, row.last) not in numbers_:      # else it is a line written again
            cut, names, cartons, start = way.spans["size"][0], [NAMES["first"]], row.cartons, ""
        if cut is None or len(text) != len(line.text):
            chain &= way is not None and row.first == last + 1 and row.last - row.first + 1 == row.cartons
            last = row.last if way is not None else 0
            numbers_.add((row.first, row.last))
            continue
        first, last = last + 1, last + cartons
        numbers_.add((first, last))
        begin = (f"{first}-" if cartons == 1 else f"{first}-{last}-") + start
        made = _once(memory, ("counted", id(tables[i]), begin, cut), tables[i], lambda: _begun(tables[i], line.text, cut, begin))
        if made is None:
            continue
        tables[i], sure = made[0], line.confidence
        lines[i] = replace(line, text=begin + line.text[cut:], confidence=(1.0,) * len(begin) + tuple(sure[cut:]) if len(sure) == len(line.text) else sure)
        assumed[i] = names
    return lines, tables, assumed


def _begun(table: np.ndarray, text: str, cut: int, begin: str) -> tuple[np.ndarray] | None:
    """The table of a line with another beginning: `begin`, surely, and then what the reader saw from sign `cut` of its text on."""
    best = table.argmax(1)
    starts = [t for t, c in enumerate(best) if c and (t == 0 or c != best[t - 1])]
    if len(starts) != len(text) or not 0 < cut < len(starts):
        return None
    before = next(t for t in range(starts[cut - 1], len(best)) if best[t] != best[starts[cut - 1]])
    p = np.full((2 * len(begin), table.shape[1]), 1e-7, np.float32)
    p[::2, 0] = 1
    for i, sign in enumerate(begin):
        p[2 * i + 1, SIGNS.index(sign)] = 1
    return (np.concatenate([p, table[(before + starts[cut]) // 2:]]).astype(np.float32),)


def decode_page(lines: Sequence[Written], tables: Sequence[np.ndarray], limits: Limits = LIMITS, known: dict | None = None) -> Parsed:
    """`lines` as parse() takes them, `tables` the same recogniser's probabilities for each line. The result goes to join() like parse()'s.
    `known`: an empty dict, given again with every look at the same page, saves working out what has not changed."""
    memory = known if known is not None else {}
    lines, tables = _turned(settle(lines), tables, memory)
    lines, tables, unsure, small = _small(lines, tables, memory)
    if small:
        out = _decoded(lines, tables, limits, known, unsure)
        return _as_written(out)
    lines, tables, assumed = _counted_on(lines, tables, memory)
    out = _decoded(lines, tables, limits, known, assumed)
    if memory.get(TURNED):                                              # its own safety test was missed by one page (1 of 839 without a question, 31 December 2026): a person compares it once
        _doubt(out.sheet.doubts, TURNED)
    return out


def _decoded(lines: list[Written], tables: Sequence[np.ndarray], limits: Limits, known: dict | None, assumed: dict[int, list[str]]) -> Parsed:
    raw = tables
    tables = [_once(known, ("without", id(prob), line.kind), prob, lambda: without(prob, line.kind)) for line, prob in together(lines, tables)]
    plain = parse(_quick(lines))
    out = _header(plain, lines, tables, limits, known, raw)
    meanings = _meanings(lines, tables, known, raw)
    out.totals = _totals(lines, tables)[0] or {}
    found = explain(lines, tables, limits, meanings)
    if found is None:
        table = _table(lines, meanings, limits)
        plain = plain if table else parse(lines)
        out.sheet.rows, out.sheet.total, out.sources, out.sure = plain.sheet.rows, plain.sheet.total, plain.sources, plain.sure
        out = _line_by_line(out, table, meanings, limits, tables, lines, known, raw) if table else _refused(out)
        for i, ink in zip(out.sources, out.ink):
            ink.assumed = assumed.get(i, [])
            ink.pairs, ink.end = _allowed(meanings.get(i))
        return out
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
        if line.kind == "count" and min(numbers(prob, what)[0].get(page.rows[-1].last, math.inf) for what in ("cartons", "pieces")) > limits.line:       # "29" alone, or "29 ctn"
            _doubt(sheet.doubts, NAMES["cartons"])
    strange, box = against_the_others(page.rows), against_its_box(page.rows)
    odd = uneven(page.rows, strange)
    read = dict(zip(plain.sources, plain.sheet.rows))
    out.ink = [Ink(margins, *_twins(tables[i], row, min(margins["gross"], margins["net"]), known), k in page.bare, cost, *_mended(row, cost, read.get(i), lines[i]), short=short_weights(lines[i].text, row.gross, row.net))
               for k, (row, margins, i, cost) in enumerate(zip(page.rows, page.margins, table.at, page.costs))]
    for i, (row, margins) in enumerate(zip(page.rows, page.margins)):
        if out.ink[i].short or _one_doubt(out.ink[i], min(limits.weight + strange[i] ** 2 / 2 + box[i], TWIN)):
            _weights_doubt(row)
        for f, margin in margins.items():
            if margin < _need(f, limits, i in page.bare, strange[i], box[i]) or i in odd.get(f, ()) and (f != "size" or margin < STEP):
                _doubt(row.doubts, NAMES[f])
    out.mended, out.mended_total = [seen.mended for seen in out.ink], page.costs[-1] > MENDED and plain.sheet.total != page.total
    _size_changed(page.rows, table, meanings, out.ink)
    _same_size_same_doubt(page.rows)
    for i, ink in zip(out.sources, out.ink):
        ink.assumed = assumed.get(i, [])
        ink.pairs, ink.end = _allowed(meanings.get(i))
    return out


def _allowed(choice: tuple[list[Choice], float] | None) -> tuple[dict[tuple[int, int], float], float]:
    """Every gross and net that the ink of a line allows, with what it costs more than the cheapest, and what any other pair costs at least: for join._plain()."""
    pairs: dict[tuple[int, int], float] = {}
    for way in choice[0] if choice else ():
        at = way.values[6], way.values[7]
        pairs[at] = min(way.cost, pairs.get(at, math.inf))
    least = min(pairs.values(), default=0.0)
    return {at: cost - least for at, cost in pairs.items()}, min(DEPTH, choice[1] - least) if choice else 0.0


WORD = 0.5                      # nats for taking what stands behind a page total for a word
MENDED = 0.3                    # a line that costs more was changed to fit


def _mended(row: Row, cost: float, old: Row | None, line: Written) -> tuple[set[str], set[tuple]]:
    """The fields of a row where the page's rules won over the most probable text, and what that text said there. When that happens to both readers, the paper itself is probably
    wrong there (12 of 81 real sheets have a slip in a weight), and join() asks. The carton numbers are never called changed: the count and the lines
    around them leave only one value. But what the text said there is kept too."""
    if cost <= MENDED:
        return set(), set()
    numbers = 0
    if old is None or LINE in old.doubts:                               # a sign too many before the carton number is no repair of the rest
        numbers = 2                                                     # and the number itself is not known then
        old = parse_line(re.sub(r"^\W*\w[ .\-]*", "", line.text), row.size)[0]
    if LINE in old.doubts:
        return {*FIELDS[2:]}, set()
    said = {(f, getattr(old, f)) for f in FIELDS[numbers:] if getattr(old, f) != getattr(row, f)}
    return {f for f, _ in said} - {"first", "last"}, {(f, v) for f, v in said if v}


def _size_changed(rows: list[Row], table: Table, meanings: dict, ink: list[Ink]) -> None:
    """A correction gave a line another size. The ditto marks below it were written for the old one, or for the new one: nobody knows.
    And a line that is now the same as its neighbour was corrected by mistake: two equal lines would have been written as one (true for 1020 real lines)."""
    for k, old in table.replaced.items():
        load = lambda r: (r.size, r.pieces, r.gross, r.net)
        if any(load(rows[j]) == load(rows[k]) for j in (k - 1, k + 1) if 0 <= j < len(rows)):
            _doubt(rows[k].doubts, NAMES["first"])
            _doubt(ink[k].asks, NAMES["first"])
        before = _best(meanings[old])
        size = before and (before.values[2] if before.values[2] != DITTO else rows[k - 1].size if k else "")
        if size != rows[k].size:
            for row, i, seen in zip(rows[k + 1:], table.at[k + 1:], ink[k + 1:]):
                if not any(c.values[2] == DITTO for c in meanings[i][0]):
                    break
                _doubt(row.doubts, NAMES["size"])
                _doubt(seen.asks, NAMES["size"])


def _line_by_line(out: Parsed, table: Table, meanings: dict, limits: Limits, tables: Sequence[np.ndarray], lines: Sequence[Written], memory: dict | None = None,
                  raw: Sequence[np.ndarray] = ()) -> Parsed:
    """The page does not fit as a whole, so a person has to look at it. What is certain on its own needs no second look."""
    at = table.at
    each = list(zip(at, alone([meanings[i] for i in at])))
    if unread := {i for i, one in each if one.values is None or one.cost > limits.line}:
        again = parse(_quick(lines, unread))
        out.sources, out.sheet.rows, out.sure = again.sources, again.sheet.rows, again.sure
    plain = dict(zip(out.sources, zip(out.sheet.rows, out.sure)))
    rows, sure, literal, ink = [], [], [], []
    above: tuple[str, float] = ("", 0.0)                                # the size that a ditto mark here stands for, and how clear it is
    for i, one in each:
        if i in unread:
            row, known = plain.get(i, (Row(0, 0, "", 0, 0, 0, 0, 0, [LINE]), {}))
            literal.append(len(rows))
            ink.append(Ink({}, unknown=[*row.doubts]))
            size, clear = _once(memory, ("size", id(raw[i])), raw[i], lambda: size_by_itself(tables[i], _kept(memory, "fronts"))) if memory is not None else size_by_itself(tables[i])
            above = (above[0], min(above[1], clear)) if size == DITTO else (size, clear)
        else:
            if not one.values[2] and above[0]:                          # the line above has a slip, but its size can be read
                one.values = (*one.values[:2], above[0], *one.values[3:])
                one.margins["size"] = min(one.margins["size"], above[1])
            row, known = Row(*one.values), {f: sureness(m) for f, m in one.margins.items()}
            ink.append(Ink(one.margins, *_twins(tables[i], row, min(one.margins["gross"], one.margins["net"]), memory), one.bare, one.cost, *_mended(row, one.cost, plain[i][0] if i in plain else None, lines[i]),
                           [] if row.size else [NAMES["size"]], short=short_weights(lines[i].text, row.gross, row.net)))
            for f, margin in one.margins.items():
                if margin < _need(f, limits, one.bare) or f == "size" and not row.size:
                    _doubt(row.doubts, NAMES[f])
            above = row.size, one.margins["size"]
            if not row.size and rows:
                row.size = rows[-1].size
        rows.append(row)
        sure.append(known)
    for k in _ticked(rows, literal, [meanings[i][0] for i in at]):
        for f in ("first", "last"):
            ink[k].margins[f] = min(ink[k].margins[f], STRAY)
        _doubt(rows[k].doubts, NAMES["first"])
    sound = [i for i, r in enumerate(rows) if not r.doubts and i not in literal]
    kept = [rows[i] for i in sound]
    others = against_the_others(kept)
    for i, strange, box in list(zip(sound, others, against_its_box(kept))):
        if ink[i].short or _one_doubt(ink[i], min(limits.weight + strange ** 2 / 2 + box, TWIN)):
            _weights_doubt(rows[i])
        for f in ("gross", "net"):
            if ink[i].margins.get(f, DEPTH) < _need(f, limits, strange=strange, box=box):
                _doubt(rows[i].doubts, NAMES[f])
    odd = uneven(kept, others)
    for k in odd["size"]:
        if ink[sound[k]].margins.get("size", 0.0) < STEP:
            _doubt(kept[k].doubts, NAMES["size"])
    _size_changed(rows, table, meanings, ink)
    _same_size_same_doubt(rows)
    out.sheet.rows, out.sources, out.sure, out.ink = rows, at, sure, ink
    # A line that was read well and breaks a rule is a slip of the writer: check() names it. A line with no meaning at all is written in a way
    # only parse.py knows (no line total), so its reading stays. A line whose meanings do not fit the lines around it was not read.
    broken = lambda: {p.row for p in check(Sheet(order="9" * 9, total=out.sheet.total, rows=rows)) if p.code not in CONFIRM and (p.row is not None or p.code == "total")}
    named = broken()
    for k in literal:
        if k not in named and meanings[at[k]][0]:
            _doubt(rows[k].doubts, LINE)
            _doubt(ink[k].unknown, LINE)
    if any(r.doubts for r in rows) or not broken():                     # when only the sums are wrong, that is what has to be said
        for f in ("gross", "net"):
            for k in odd[f]:
                _doubt(kept[k].doubts, NAMES[f])
    if not broken():                                                    # everything fits, but the page was too far from its ink: never clean
        _doubt(out.sheet.doubts, TOTAL)
    return out


def _ticked(rows: list[Row], out: list[int], ways: list[list[Choice]]) -> list[int]:
    """Below a line that was left out nothing proves a carton number, and who ticks one line off ticks them all: 14, 15 with a tick before each number may be
    4, 5. The lines after such a gap when every one of them can be read so."""
    found, run, last = [], [], 0
    for k, row in enumerate([*rows, None]):
        if row is None or k in out:
            if run and run[0] and all(_unticked(rows[j], ways[j], last) for j in run):
                found += run
            last, run = rows[run[-1]].last if run else last, []
        else:
            run.append(k)
    return found


def _unticked(row: Row, ways: list[Choice], last: int) -> bool:
    """`last`: the last carton above the gap."""
    return any(c.stray and str(row.first).endswith(str(c.values[0])) and last < c.values[0] and c.values[3:8] == (row.cartons, row.pieces, row.total, row.gross, row.net) for c in ways)


def _same_size_same_doubt(rows: list[Row]) -> None:
    """A ditto mark is no better than the size it stands for. And a size that no maker uses is asked about."""
    ones = one_by_one([row.size for row in rows])
    for row in rows:
        if row.size and not _usual(row.size) and not (ones and row.size.isdigit()):
            _doubt(row.doubts, NAMES["size"])
    for above, row in zip(rows, rows[1:]):
        if NAMES["size"] in above.doubts and row.size == above.size:
            _doubt(row.doubts, NAMES["size"])


CLEAR = 9.0                     # as clear as ink can be here (DEPTH). A strange weight as clear as this is what stands there, and checks.py says what is strange about it.
                                # It was 8 until both readers took one real 4 for a 1 with 8.0 to 8.6. The price of 9 on 40 real sheets: 1 of 353 clear lines


STEP = 7.0                      # nats: a size that breaks the even steps of the page has to be this clear. Makers do leave sizes out: 3 of 40 real sheets
TWIN = 8.0                      # nats: the most that is asked of a digit that stands in both weights, when the weight is strange
ONE = 9.0                       # and always of a 1 that may be a 4 or a 7: a thin 4 was read as 1 by both readers with 7.4 and 8.6 (7 of 10 errors in 10,369 made-up pages)


def _twins(prob: np.ndarray, row: Row, least: float, known: dict | None = None) -> tuple[float, float]:
    """See _same_digits(). A line that is as it was in the look before is not weighed again."""
    return _once(known, ("twins", id(prob), row.gross, row.net, least), prob, lambda: _same_digits(prob, row, least))


def _runs(best: list[int]) -> tuple[list[int], list[int]]:
    """Where each sign of the most probable text starts, and where the steps with something else begin again."""
    starts, ends, last = [], [], 0
    for t, c in enumerate(best):
        if c != last:
            if last:
                ends.append(t)
            if c:
                starts.append(t)
            last = c
    return starts, ends + [len(best)] if last else ends


def _same_digits(prob: np.ndarray, row: Row, least: float) -> tuple[float, float]:
    """One hand wrote both weights: when the same digit in gross and net could be the same other digit (9.4 and 8.4 read as 9.1 and 8.1), the page's rules
    hold for both, and the ink counts once, not twice. How clear the clearer of the two signs is, where that is least; and the same for a 1 that could
    be a 4 or a 7. `least`: how clear the weights are by their margins."""
    twin = one = math.inf
    shared = {*str(row.gross // 100)} & {*str(row.net // 100)}
    if not shared:
        return twin, one
    best = prob.argmax(1).tolist()
    starts, ends = _runs(best)
    text = "".join(SIGNS[best[t]] for t in starts)
    where = _weight_digits(text, row.gross, row.net)
    if not where:                                                       # changing the digit in both weights costs at least the margin: the clearer one has half of it
        return least / 2, least / 2 if "1" in shared else one
    edges = [0] + [(b + a) // 2 for b, a in zip(ends, starts[1:])] + [len(best)]
    seen = {k: np.log(np.maximum(prob[edges[k]:edges[k + 1]].max(0).astype(float), 1e-12)) for part in where for k, *_ in part}
    for (i, own, high), (j, own2, low) in itertools.product(*where):
        for d in range(10) if own == own2 else ():
            if d == own:
                continue
            clear = max(float(seen[k][AT[own]] - seen[k][AT[d]]) for k in (i, j))
            thin = own == 1 and d in (4, 7)
            gross, net = row.gross + (d - own) * high, row.net + (d - own) * low
            if clear < (one if thin else twin) and gross - net in WEIGHS and 0 < net and gross <= MOST:
                twin, one = (twin, clear) if thin else (clear, one)
    return twin, one


Digits = "list[tuple[int, int, int]]"         # place in the text, digit, what it is worth in grams


@lru_cache(4096)
def _weight_digits(text: str, gross: int, net: int) -> tuple[Digits, Digits] | None:
    """Where the digits of the two weights stand in the most probable text of a line. A rule of the page may have changed some of them, zeros at the end
    may be missing, the numbers may touch, and one sign too many may stand between them."""
    ways = []
    for start in [m.start() for m in re.finditer(r"(?<![\d.])\d", text)][-4:]:
        at = [k for k in range(start, len(text)) if text[k].isdigit()]
        for flip, (one, two) in enumerate(((str(gross), str(net)), (str(net), str(gross)))):
            for p, q in itertools.product(range(len(one.rstrip("0")), len(one) + 1), range(len(two.rstrip("0")), len(two) + 1)):
                extra = len(at) - p - q
                for drop in {0: (None,), 1: range(len(at))}.get(extra, ()):
                    kept = [k for n, k in enumerate(at) if n != drop]
                    changed = sum(text[k] != d for k, d in zip(kept, one[:p] + two[:q]))
                    touch = not any(c in " -=" for c in text[kept[p - 1]:kept[p]])
                    ways.append((changed + 1.5 * extra + 0.5 * touch, flip, p, kept, one, two[:q]))
    if not ways or min(ways)[0] > 3:
        return None
    _, flip, p, kept, one, two = min(ways)
    worth = lambda whole, n: 10 ** (len(str(whole)) - 1 - n)
    a = [(k, int(d), worth(one, n)) for n, (k, d) in enumerate(zip(kept, one[:p]))]
    b = [(k, int(d), worth(gross if flip else net, n)) for n, (k, d) in enumerate(zip(kept[p:], two))]
    return (b, a) if flip else (a, b)


def _one_doubt(ink: Ink, least: float) -> bool:
    """True when a digit of both weights is not clear enough. `least`: what this weight needs."""
    return ink.twin < least or ink.one < max(ONE, least)


def _weights_doubt(row: Row) -> None:
    _doubt(row.doubts, NAMES["gross"])
    _doubt(row.doubts, NAMES["net"])


def _need(name: str, limits: Limits, bare: bool = False, strange: float = 0.0, box: float = 0.0) -> float:
    """`bare`: without a line total only the page total stands behind the pieces. `strange`, `box`: the less a weight fits the other lines, or its
    carton, the clearer its ink has to be (the chances multiply, so their nats add up)."""
    if name in ("gross", "net"):
        return min(limits.weight + strange ** 2 / 2 + box, max(CLEAR, limits.weight))
    if name in ("first", "last"):                                       # a tick read as a 1 must never pass where no line above proves the number
        return max(limits.margin, STRAY + 0.5)
    return limits.size if name == "size" else limits.weight if bare and name in ("pieces", "total") else limits.margin


def _leaning(prob: np.ndarray) -> float:
    """How many nats the end of this line looks more like SEA than like AIR, whatever stands before it. A reader that makes "NOR" of a small "SHP:SEA" still knows which of the two it is:
    they have no letter in the same place."""
    of = lambda sign: np.maximum(prob[:, [i for i, s in enumerate(SIGNS) if s == SAME.get(sign, sign)]].sum(1), 1e-12).tolist()
    gap, costs = of(""), []
    for word in ("SEA", "AIR"):
        a, a_, b, b_, c, c_ = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0              # the chance of being in each letter, and in the gap behind it
        for none, x, y, z in zip(gap, *map(of, word)):
            a, a_, b, b_, c, c_ = (1 + a) * x, (a + a_) * none, (a + a_ + b) * y, (b + b_) * none, (b + b_ + c) * z, (c + c_) * none
        costs.append(-math.log(max(c + c_, 1e-300)))
    return costs[1] - costs[0]


def _header(plain: Parsed, lines: Sequence[Written], tables: Sequence[np.ndarray], limits: Limits, known: dict | None = None, raw: Sequence[np.ndarray] = ()) -> Parsed:
    """The header as parse() has it, with the order and article number looked up in the tables."""
    out = Parsed(replace(plain.sheet, rows=[], doubts=[*plain.sheet.doubts]), [], [], dict(plain.head), modes=plain.modes, boxes=plain.boxes, air=plain.air)
    for i, line in enumerate(lines):
        if line.kind == "header" and len(line.text) <= 26 and len(tables[i]):
            whole = raw[i] if len(raw) else tables[i]
            out.leaning[i] = _once(known, ("leaning", id(whole)), whole, lambda: _leaning(tables[i]))
    for name in ("order", "article"):
        at = [i for i, line in enumerate(lines) if line.kind == "header" for entry in entries(line) if _label(entry.text)[0] == name]
        if not at and name == "order":                                  # "LO NO: 990000001": nothing else has 9 digits
            at = [i for i, line in enumerate(lines) if line.kind == "header" and not _label(line.text)[0] and re.search(r"(?<!\d)\d{9}[ ./:,\-]*$", line.text)]
        values, end = _once(known, (name, id(raw[at[0]])) if known is not None else (), raw[at[0]] if known is not None else tables[at[0]],
                            lambda: _digits(tables[at[0]], name, len(parts(lines[at[0]].text)) > 1)) if len(at) == 1 else ({}, 0.0)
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


def against_the_others(rows: list[Row], sound: Sequence[int] | None = None) -> list[float]:
    """How badly each net weight fits what the other lines foretell, in standard deviations. 0 when there is nothing to compare it with.
    net = pieces x (a + b x size) + c. Expected beforehand: a piece grows by about 0.8% for each size number, and the bags weigh about nothing.
    `sound`: the lines to compare with; of these the ones that do not fit the rest are left out too, one after the other: a wrong weight must not make the
    right ones look strange, nor hide itself."""
    if len(rows) < 3:
        return [0.0] * len(rows)
    pieces, net, size = (np.array(v, float) for v in ([max(r.pieces, 1) for r in rows], [r.net for r in rows], [(size_numbers(r.size) or [0])[0] for r in rows]))
    spread = np.hypot(CLOTH * net, SCALE)
    m = np.stack([pieces, pieces * (size - size.mean()), np.ones(len(rows))], 1)

    def compared(with_: np.ndarray) -> list[float]:
        out = []
        for i in range(len(rows)):
            others = with_ & (np.arange(len(rows)) != i)
            if others.sum() < 2:
                out.append(0.0)
                continue
            each = float(np.median(net[others] / pieces[others]))
            known, before = np.diag([0, (0.02 * each) ** -2, 150.0 ** -2]), np.array([0, 0.008 * each, 0])
            w = m[others] / spread[others][:, None]
            cov = np.linalg.inv(w.T @ w + known)
            fit = cov @ (w.T @ (net[others] / spread[others]) + known @ before)
            out.append(abs(float(net[i] - m[i] @ fit)) / math.sqrt(spread[i] ** 2 + float(m[i] @ cov @ m[i])))
        return out

    basis = np.ones(len(rows), bool) if sound is None else np.isin(np.arange(len(rows)), sound)
    out = compared(basis)
    if sound is None:
        return out
    for _ in range(int(basis.sum()) // 4):                              # at most a quarter of the lines
        worst = max(np.flatnonzero(basis), key=lambda i: out[i])
        if out[worst] <= ODD:
            break
        basis[worst] = False
        out = compared(basis)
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


def uneven(rows: list[Row], strange: Sequence[float] | None = None) -> dict[str, set[int]]:
    """Rows whose size breaks the even steps of the page (38, 40, 44), or whose weight does not follow from the pieces of the other rows.
    `strange`: what against_the_others() says, when it is known."""
    keys = [size_numbers(r.size) for r in rows]
    jumps = {i: tuple(b - a for a, b in zip(keys[i - 1], k)) + (len(k),) for i, k in enumerate(keys) if i and keys[i - 1] != k}
    after_gap = {i for i in jumps if rows[i - 1].last + 1 != rows[i].first}                 # lines are missing in between: several steps at once
    kinds = [jump for i, jump in jumps.items() if i not in after_gap]
    usual = max(kinds, key=kinds.count, default=None)
    several = lambda jump: usual and len(jump) == len(usual) and jump[-1] == usual[-1] and len({b / a for a, b in zip(usual, jump[:-1]) if a}) == 1 and all(
        a and b % a == 0 for a, b in zip(usual[:-1], jump[:-1]))
    size = {i for i, jump in jumps.items() if (not several(jump) if i in after_gap else jump != usual) or 2 * kinds.count(usual) <= len(kinds) > 1}

    weight = {i for i, t in enumerate(against_the_others(rows) if strange is None else strange) if t > ODD}
    # A digit misread by 3 turns one box into the other. On real sheets no small box is heavier than 5.6 kg net and no big one lighter than 4.6.
    weight |= {i for i, r in enumerate(rows) if not (r.net <= 6500 if r.gross - r.net in {small for _, small in PAIRS} else r.net >= 4200)}
    return {"size": size, "gross": weight, "net": weight}
