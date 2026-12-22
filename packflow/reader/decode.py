"""Probability tables of ONE recogniser -> the most probable page that obeys the sheet's own rules, and how sure each value is.

Every line gets all the texts its table allows (not only the best one). parse.py splits them into values, so nothing is understood here that
parse.py would not understand. Then the page is searched for the cheapest chain of lines: carton numbers follow each other, counts, products,
box weights, sizes and the page total fit. Costs are in nats: 0 = the text the reader likes best, 3 = twenty times less probable.
Two numbers decide. COST: how far the page is from what the ink says. A high cost means the writer (or the reader) broke a rule, and that is
never repaired. MARGIN: how much dearer the best other page is in which this one value is different.
When the page is refused, the plain reading of parse.py comes back, so the maker is told what the page says; it always carries a doubt."""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from ..checks import BOXES, size_numbers, check
from ..sheet import Row
from .parse import FIELDS, HEAD, HEADER, LINE, NAMES, TOTAL, Parsed, Written, _after, _before, _cartons, _doubt, _is_corrections, _label, _plain, _total, _weights, parse
from .recognise import ALPHABET


@dataclass(frozen=True)
class Limits:
    """What a page must reach, in nats. tools/measure_decode.py shows how they were chosen."""
    line: float = 3.0           # highest cost of one line, and of the page total
    page: float = 6.0           # highest cost of all lines together
    margin: float = 2.0         # carton numbers, count, pieces, totals: the page's sums stand behind them
    weight: float = 4.0         # only the box and the weight per piece stand behind these
    size: float = 4.0           # only the order of the sizes stands behind this
    order: float = 4.0          # order and article number: no rule at all


LIMITS = Limits()
DEPTH = 9.0                     # texts dearer than this are not looked at
WIDTH = 120                     # texts kept at each step
EDGES = 6000                    # a line that can go on in more ways than this is not a reading but a guess
DITTO = "DITTO"
SAME = {"=": "-", "X": "x", "O": "0", "I": "1"}         # signs that parse.py treats alike: their probabilities belong together
SIGNS = [""] + [SAME.get(c, c) for c in ALPHABET]
# In a carton line a gap is as good as a dash, and all other letters are one sign that fits nowhere but still counts as what the ink says.
CARTON = [""] + [SAME.get(c, "-" if c == " " else "." if c == ":" else c if c.isdigit() or c in 'Tx-/.,"' else "?") for c in ALPHABET]
X = CARTON.index("x")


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


# The four parts of a line: carton numbers | size and count | x | pieces and total | weights. parse.py reads each; the rest is filled in for it.

@lru_cache(4096)
def _numbers(text: str) -> tuple:
    t = _plain(text).rstrip(" -")
    return tuple({(a, b) for a, b, *_ in _cartons(t, 0, len(t)) if a >= 1 and b >= a}) if t[-1:].isdigit() else ()


@lru_cache(4096)
def _size_count(text: str) -> tuple:
    t = "1" + _plain(text)
    return tuple({(v["size"], v["cartons"]) for v, _, at in _before(t, len(t), DITTO, None) if at["size"][0] == 1 and v["cartons"] > 0})


@lru_cache(4096)
def _pieces_total(text: str, count: int) -> tuple:
    t = _plain(text).rstrip(" -") + "-9.000-8.000"
    return tuple({(v["pieces"], v["total"]) for v, _, fits, _, special in _after(t, 0, count) if fits and special != "alone" and (v["gross"], v["net"]) == (9000, 8000)})


@lru_cache(8192)
def _two_weights(text: str) -> tuple:
    w = _weights(_plain(text), 0)
    if not w or w[0] % 100 or min(w[:2]) <= 0 or abs(w[0] - w[1]) not in BOXES:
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
        lefts, full3 = _parted(before, _numbers, _size_count)
        counted: dict[tuple, float] = {}
        for numbers_, sizes in lefts:
            for (first, last), cost in numbers_.items():
                for (size, count), cost2 in sizes.items():
                    if last - first + 1 == count and price + cost + cost2 <= DEPTH:
                        key = first, last, size, count
                        counted[key] = min(counted.get(key, math.inf), price + cost + cost2)
        if not counted:
            continue
        whole = min(whole, full, full2, full3)
        for count in {key[3] for key in counted}:
            rights, full4 = _parted(after, lambda text: _pieces_total(text, count), _two_weights)
            whole = min(whole, full4)
            for sums, weights in rights:
                for (pieces, total), cost in sums.items():
                    for (gross, net, gross_first), cost2 in weights.items():
                        for key, cost3 in counted.items():
                            if key[3] == count and cost + cost2 + cost3 <= DEPTH:
                                way = *key, pieces, total, gross, net, gross_first
                                found[way] = min(found.get(way, math.inf), cost + cost2 + cost3)
    return [Choice(way[:-1], way[-1], max(0.0, cost)) for way, cost in found.items()], whole


def numbers(prob: np.ndarray) -> tuple[dict[int, float], float]:
    """The page total: number -> cost."""
    pieces, whole = _pieces(_merged(prob), SIGNS)
    found, full = _joined(pieces)
    out: dict[int, float] = {}
    for text, cost in found.items():
        if (n := _total(text)) is not None:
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
    # A state is all that the lines below need to know: last carton, size, pieces so far, which weight comes first.
    states: dict[tuple, float] = {(0, "", 0, None): 0.0}
    steps: list[list[tuple[tuple, tuple, tuple, float]]] = []
    for i, (found, _) in enumerate(lines):
        by_first: dict[int, list[Choice]] = {}
        for c in found:
            by_first.setdefault(c.values[0], []).append(c)
        new: dict[tuple, float] = {}
        edges = []
        for state, cost in states.items():
            last, above, pieces, gross_first = state
            for c in by_first.get(last + 1, ()):
                both = cost + c.cost
                size = above if c.values[2] == DITTO else c.values[2]
                if (both + rest[i + 1] > budget or not size or pieces + c.values[5] > most or gross_first not in (None, c.gross_first)
                        or above and size_numbers(above) > size_numbers(size)):
                    continue
                to = (c.values[1], size, pieces + c.values[5], c.gross_first)
                edges.append((state, to, (*c.values[:2], size, *c.values[3:]), c.cost))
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
    return Page([Row(*v) for v in chosen], total, costs, margins, other)


def _forward(steps: list) -> list[dict[tuple, float]]:
    out: list[dict[tuple, float]] = [{(0, "", 0, None): 0.0}]
    for edges in steps:
        new: dict[tuple, float] = {}
        for state, to, _, cost in edges:
            both = out[-1][state] + cost
            if both < new.get(to, math.inf):
                new[to] = both
        out.append(new)
    return out


# --- the header's numbers

def _digits(prob: np.ndarray, name: str) -> tuple[str, float, float] | None:
    """Order or article number of a header line: value, cost, margin."""
    pieces, whole = _pieces(_merged(prob), SIGNS)
    (found, full), values = _joined(pieces), {}
    length = 9 if name == "order" else 6
    for text, cost in found.items():
        label, at = _label(text)
        value = re.sub(r"[ .,:\-/()]", "", text[at:])
        if label == name and value.isdigit() and len(value) == length:
            _add(values, value, cost)
    if not values:
        return None
    value = min(values, key=values.get)
    rivals = [c for v, c in values.items() if v != value]
    return value, max(0.0, values[value]), max(0.0, min([whole, full] + rivals) - values[value])


# --- all together

def sureness(margin: float) -> float:
    """A margin as a probability, the scale join.py works with."""
    return 1 / (1 + math.exp(-margin))


def explain(lines: Sequence[Written], tables: Sequence[np.ndarray], limits: Limits = LIMITS) -> Page | None:
    """The cheapest page that obeys the rules, whatever its margins are. None when there is none, or when a line was corrected."""
    if any(line.kind != "header" and _is_corrections(line.text) for line in lines):              # those pages are left to parse.py
        return None
    found, totals, whole = [], None, DEPTH
    for line, table in zip(lines, tables, strict=True):
        if line.kind == "carton":
            found.append(choices(table))
            if not found[-1][0]:
                return None
        elif line.kind == "total":
            values, full = numbers(table)
            whole = min(whole, full)
            totals = values if totals is None else {n: c + totals[n] for n, c in values.items() if n in totals}         # all must agree
    page = search(found, totals or {}, whole, limits)
    return page if page and max(page.costs) <= limits.line else None


def decode_page(lines: Sequence[Written], tables: Sequence[np.ndarray], limits: Limits = LIMITS) -> Parsed:
    """`lines` as parse() takes them, `tables` the same recogniser's probabilities for each line. The result goes to join() like parse()'s."""
    plain = parse(list(lines))
    out = _header(plain, lines, tables, limits)
    page = explain(lines, tables, limits)
    if page is None:
        out.sheet.rows, out.sheet.total, out.sources, out.sure = plain.sheet.rows, plain.sheet.total, plain.sources, plain.sure
        return _refused(out)
    sheet = out.sheet
    sheet.rows, sheet.total = page.rows, page.total
    sheet.doubts = [d for d in sheet.doubts if d in HEAD.values() or d == HEADER]
    out.sources = [i for i, line in enumerate(lines) if line.kind == "carton"]
    out.sure = [{f: sureness(m) for f, m in margins.items()} for margins in page.margins]
    out.head["total"] = sureness(page.total_margin)
    if page.total_margin < limits.margin:
        _doubt(sheet.doubts, TOTAL)
    odd = uneven(page.rows)
    for i, (row, margins) in enumerate(zip(page.rows, page.margins)):
        for f, margin in margins.items():
            need = limits.size if f == "size" else limits.weight if f in ("gross", "net") else limits.margin
            if margin < need or i in odd.get(f, ()):
                _doubt(row.doubts, NAMES[f])
    return out


def _header(plain: Parsed, lines: Sequence[Written], tables: Sequence[np.ndarray], limits: Limits) -> Parsed:
    """The header as parse() has it, with the order and article number looked up in the tables."""
    out = Parsed(replace(plain.sheet, rows=[], doubts=[*plain.sheet.doubts]), [], [], dict(plain.head))
    for name in ("order", "article"):
        at = [i for i, line in enumerate(lines) if line.kind == "header" and _label(line.text)[0] == name]
        got = _digits(tables[at[0]], name) if len(at) == 1 else None
        if got is None:
            continue
        value, cost, margin = got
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


def uneven(rows: list[Row]) -> dict[str, set[int]]:
    """Rows whose size breaks the even steps of the page (38, 40, 44), or whose weight does not follow from the pieces of the other rows."""
    keys = [size_numbers(r.size) for r in rows]
    jumps = {i: tuple(b - a for a, b in zip(keys[i - 1], k)) + (len(k),) for i, k in enumerate(keys) if i and keys[i - 1] != k}
    kinds = list(jumps.values())
    usual = max(kinds, key=kinds.count, default=None)
    size = {i for i, jump in jumps.items() if jump != usual or 2 * kinds.count(usual) <= len(kinds) > 1}

    # net = pieces x (a + b x size) + c, worked out from all other rows. Real sheets keep to it within 3% and 200 g.
    weight: set[int] = set()
    if len(rows) >= 5:
        pieces, net, step = (np.array(v, float) for v in ([r.pieces for r in rows], [r.net for r in rows], [k[0] for k in keys]))
        m = np.stack([pieces, pieces * (step - step.mean()), np.ones(len(rows))], 1) / np.maximum(net, 3000)[:, None]
        for i in range(len(rows)):
            others = np.arange(len(rows)) != i
            fit = np.linalg.lstsq(m[others], (net / np.maximum(net, 3000))[others], rcond=None)[0]
            if abs(net[i] - m[i] @ fit * max(net[i], 3000)) > 200 + 0.03 * net[i]:
                weight.add(i)
    # A digit misread by 3 turns one box into the other. On real sheets no small box is heavier than 5.6 kg net and no big one lighter than 4.6.
    weight |= {i for i, r in enumerate(rows) if not (r.net <= 6500 if r.gross - r.net == 700 else r.net >= 3500)}
    return {"size": size, "gross": weight, "net": weight}
