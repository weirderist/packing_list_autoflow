"""Printed forms that are filled in by hand: the printed boxes show for sure which number stands in which row and column. Each box is read by itself."""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import permutations, product as every_way

import cv2
import numpy as np

from ..checks import BOXES, ONE_ORDER, PAIRS, SEEN, box_sizes, box_text
from ..known import neighbour
from ..sheet import PRINTED
from .parse import _grams, distance
from .prepare import PITCH, Page, PhotoError, _cut_rows, straighten
from .recognise import ALPHABET, Later, Text, own_readers
from .solve import numbers_in

COLUMNS = 5             # fewer upright lines than this: a notebook page, with its margin lines at most
REACH = 0.45            # share of the page's height that an upright line of the table must cover
LEANS = 0.035           # two degrees: upright lines that lean more show a photo taken at an angle
LEVEL, ASKEW = 7, 30    # degrees: from where on a photo is turned level before anything is looked for in it, and how far askew it may be


def _dark(page: Page) -> np.ndarray:
    b, g, r = cv2.split(page.image)
    gray = cv2.GaussianBlur(cv2.min(cv2.min(b, g), r), (3, 3), 0)
    dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 41, 10)
    dark[page.seen == 0] = 0
    return dark


def _upright(page: Page) -> np.ndarray:
    return cv2.morphologyEx(_dark(page), cv2.MORPH_OPEN, np.ones((int(0.8 * PITCH), 1), np.uint8))


def uprights(page: Page) -> list[np.ndarray]:
    """The upright lines of a printed table, each as its x at every y of the page, from left to right. Every page is asked more than once, so it keeps them."""
    if "uprights" not in vars(page):
        vars(page)["uprights"] = _with_the_cut_ones(page, _uprights(page))
    return vars(page)["uprights"]


def _with_the_cut_ones(page: Page, found: list[np.ndarray]) -> list[np.ndarray]:
    """The outer lines of a table, put right with its printed rows. The edge of the paper on a table looks like a line, but no row reaches it: it goes. The outer line itself is often
    just outside the photo: when the rows run on to the edge of the photo, a whole column stands there and no writing is cut off, then this edge is the missing line. Where
    writing is cut off, the page remembers that side: see cut_off()."""
    if len(found) <= COLUMNS:
        return found
    h, w = page.seen.shape
    level = cv2.morphologyEx(_dark(page), cv2.MORPH_OPEN, np.ones((1, int(0.4 * PITCH)), np.uint8))
    out, middle, rules = [*found], h // 2, [int(y) for y in page.rules if 8 <= y < h - 8]

    def rows_between(one: np.ndarray, two: np.ndarray) -> float:
        """The share of the printed rows that go all the way from one upright line to the other."""
        full = 0
        for y in rules:
            a, b = sorted((float(one[y]), float(two[y])))
            part = level[y - 7:y + 8, int(a + 0.15 * PITCH):max(int(a + 0.15 * PITCH) + 1, int(b - 0.1 * PITCH))]
            full += part.size > 0 and float(part.max(0).mean()) > 0.7 * 255
        return full / max(1, len(rules))

    for side in (0, 1):
        while len(out) > COLUMNS + 1 and rows_between(out[-side], out[1 - 3 * side]) < 0.2:
            out.pop(-side)
        seen = page.seen if side == 0 else page.seen[:, ::-1]
        ys = np.flatnonzero((seen > 0).any(1))
        if len(ys) < 0.5 * h:
            continue
        border = np.polyval(np.polyfit(ys, (seen[ys] > 0).argmax(1), 1), np.arange(h)).astype(np.float32)
        border = np.clip(border if side == 0 else w - 1 - border, 0, w - 1)
        if abs(float(border[middle] - out[-side][middle])) < 0.8 * PITCH or rows_between(border, out[-side]) < 0.6:
            continue
        if _cut_rows(replace(page, margin_x=0), side):
            vars(page)["cut"] = ("left", "right")[side]
        else:
            out.insert(0 if side == 0 else len(out), border)
    return out


def cut_off(page: Page) -> str:
    """The side of the photo at which a column of this form is cut off in the middle of the writing, or ""."""
    return vars(page).get("cut", "")


def _uprights(page: Page) -> list[np.ndarray]:
    long = _upright(page)
    h, w = long.shape
    n, parts, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(long, np.ones((9, 3), np.uint8)))
    pieces = []
    for i in range(1, n):
        x, y, a, b = stats[i, :4]
        if b < 0.9 * PITCH or a > 0.35 * b + 12:
            continue
        ys, xs = np.nonzero(parts[y:y + b, x:x + a] == i)
        slope, start = np.polyfit(ys + y, xs + x, 1) if b > 2 * PITCH else (0.0, float(xs.mean() + x))
        pieces.append((y, y + b, slope, start, ys + y, xs + x))
    pieces.sort(key=lambda p: p[0] - p[1])                              # the longest first
    lines: list[list] = []
    for p in pieces:
        for line in lines:
            middle = (p[0] + p[1]) / 2
            if abs(line[0][2] * middle + line[0][3] - np.mean(p[5])) < 0.22 * PITCH and all(min(p[1], q[1]) - max(p[0], q[0]) < 0.3 * PITCH for q in line):
                line.append(p)
                break
        else:
            if p[1] - p[0] > 2 * PITCH:
                lines.append([p])
    out = []
    for line in lines:
        if sum(p[1] - p[0] for p in line) < REACH * h:
            continue
        ys, xs = np.concatenate([p[4] for p in line]), np.concatenate([p[5] for p in line])
        out.append(np.polyval(np.polyfit(ys, xs, 2 if np.ptp(ys) > 0.6 * h else 1), np.arange(h)).astype(np.float32))
    return sorted(out, key=lambda x: float(x[h // 2]))


Cell = "tuple[tuple[int, int, int, int], np.ndarray]"               # place on the page, and crop
Seen = "tuple[np.ndarray, Text]"                                     # what one reader makes of it
ROWS = 3                # fewer lines than this prove no column
FIRST = [(0, 0), (0, 1), (2, 0), (1, 0), (2, 1), (1, 1)]             # in a box the first look is nearly always enough, and all readers have seen it already
LONGEST = 5.0           # seconds for the other looks: a person compares every line of a form all the same
TALL = 0.58             # of the distance between two rows: a stroke this high is a bracket or a slash, no digit


@dataclass
class Table:
    """Which column of a form says what, found out from the numbers themselves: cartons x pieces = total, gross - net = the weight of a carton, and the
    carton numbers go on by the number of cartons."""
    rows: list[int]
    cartons: int
    count: int
    total: int
    net: int
    gross: int
    pieces: int = -1                                    # -1: one column for each size, see `sizes`
    size: int = -1                                      # -1: beside the carton numbers, or in `sizes`
    sizes: dict[int, str] = field(default_factory=dict)
    last: dict[int, int] = field(default_factory=dict)  # row -> its last carton, from the counts
    guessed: set[int] = field(default_factory=set)      # rows whose number of cartons is not proved by a product


def is_form(page: Page) -> bool:
    return len(uprights(page)) > COLUMNS


def lean(page: Page) -> float:
    """How far the upright lines of a printed table lean, as pixels to the right for each row of pixels down. 0 when there is no such table."""
    if len(lines := uprights(page)) > COLUMNS:
        return float(np.median([(x[-1] - x[0]) / len(x) for x in lines]))
    dark = cv2.resize(_dark(page), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    h, w = dark.shape
    best = 3, 0.0                                                       # some of the lines may be cut off at the edge of the page: straight() looks whether it is a form
    for by in np.arange(-0.18, 0.181, 0.02):
        level = cv2.warpAffine(dark, np.float32([[1, -by, by * h / 2], [0, 1, 0]]), (w, h))
        level = cv2.morphologyEx((level > 50).astype(np.uint8), cv2.MORPH_OPEN, np.ones((int(0.3 * PITCH), 1), np.uint8))
        full = cv2.dilate(level, np.ones((1, 3), np.uint8)).sum(0) > REACH * h
        best = max(best, (int((np.diff(full.astype(np.int8)) == 1).sum()), float(by)), key=lambda b: b[0])
    return best[1]


def level(photo: np.ndarray) -> Page | None:
    """A form on a photo that was held askew. From about 9 degrees on straighten() does not find its rows, or takes a few of them for a notebook page. So the photo is turned
    until its long lines run along the edges, and that counts only when a form is seen then. None: the photo is not askew, or shows no form."""
    small = cv2.resize(photo, None, fx=(k := 800 / max(photo.shape[:2])), fy=k, interpolation=cv2.INTER_AREA).min(2)
    dark = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 21, 10)
    h, w = dark.shape

    def sharp(degrees: float) -> float:
        """High when many dark points stand in the same row or the same column: then the printed lines are level."""
        turned = cv2.warpAffine(dark, cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1), (w, h)).astype(np.float32)
        return sum(float((np.diff(turned.sum(axis)) ** 2).sum()) for axis in (0, 1))
    best = max(range(-ASKEW, ASKEW + 1, 2), key=sharp)
    if abs(best) < LEVEL - 1:
        return None
    best = max((best + d / 2 for d in range(-3, 4)), key=sharp)
    h, w = photo.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), best, 1)
    wide, high = int(h * abs(m[0, 1]) + w * abs(m[0, 0])), int(h * abs(m[0, 0]) + w * abs(m[0, 1]))
    m[:, 2] += (wide - w) / 2, (high - h) / 2
    turned = cv2.warpAffine(photo, m, (wide, high), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    try:
        page = straight(turned, straighten(turned))
    except PhotoError:
        return None
    return page if is_form(page) else None


def straight(photo: np.ndarray, page: Page) -> Page:
    """straighten() only moves things up and down: when the photo was taken at an angle, the rows of a form are level, but its columns lean and its corners
    are cut off. So the photo is turned back first. Any other page stays as it is. The page remembers the photo it was cut from, for upside_down()."""
    vars(page)["photo"] = photo
    if abs(by := lean(page)) < LEANS:
        return page
    h, w = photo.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -math.degrees(math.atan(by)), 1)
    wide, high = int(h * abs(m[0, 1]) + w * abs(m[0, 0])), int(h * abs(m[0, 0]) + w * abs(m[0, 1]))
    m[:, 2] += (wide - w) / 2, (high - h) / 2
    turned = cv2.warpAffine(photo, m, (wide, high), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    try:
        again = straighten(turned)
    except PhotoError:
        return page
    vars(again)["photo"] = turned
    return again if len(uprights(again)) > max(COLUMNS, len(uprights(page)) - 1) else page


def from_above(photo: np.ndarray) -> Page | None:
    """A form on a photo that was taken at an angle, see square.py. None when no form is seen then either."""
    from .square import square
    if (flat := square(photo)) is None:
        return None
    try:
        page = straight(flat, straighten(flat))
    except PhotoError:
        return None
    return page if is_form(page) else None


def _without_bracket(ids: list[int], stats: np.ndarray) -> list[int]:
    """"1 x 14 => 14 }": the bracket at the end holds two lines together and belongs to one of them only because its middle is there. It made that box twice as high, the writing in it half as big,
    and was read as one more digit: every line under a bracket was asked (an office, 31 December 2026). It is much higher than a digit, and stands behind all other strokes."""
    if len(ids) < 4:
        return ids
    end = max(stats[i, 0] + stats[i, 2] for i in ids)
    last = max((i for i in ids if stats[i, 0] >= end - 0.6 * PITCH), key=lambda i: stats[i, 3], default=None)
    if last is None:
        return ids
    x = int(stats[last, 0])
    piece = [i for i in ids if stats[i, 0] >= x - 0.08 * PITCH]         # it may be broken in two, above all where it runs along the wall of the column
    rest = [i for i in ids if i not in piece]
    x, y = (min(int(stats[i, k]) for i in piece) for k in (0, 1))
    w, h = end - x, max(int(stats[i, 1] + stats[i, 3]) for i in piece) - y
    digit = float(np.median([stats[i, 3] for i in rest if stats[i, 3] > 0.2 * PITCH] or [PITCH]))
    if (len(rest) < 3 or h < max(TALL * PITCH, 1.4 * digit) or w > 0.8 * h
            or x < max(stats[i, 0] + stats[i, 2] for i in rest) - 0.08 * PITCH):
        return ids
    return rest


def boxes(page: Page, edges: list[np.ndarray], ink: np.ndarray, braces: Collection[tuple[int, int]] = (),
          weights: Collection[int] = (), below: tuple[int, int] | None = None) -> dict[tuple[int, int], tuple[tuple[int, int, int, int], np.ndarray]]:
    """(row, column) -> place and crop of what is written in a box. Row k lies above the k-th ruled line. A stroke belongs where its middle is. `braces`: the boxes with "1 x 14 => 14 }", where a
    bracket at the end is left out. Only there: anywhere else a high last stroke is a digit. `weights`: the columns in which no stroke belongs to two lines: see _cut_apart(). `below`: the column of the totals
    and the last line of the table: what stands under it is not written between the ruled lines, see _in_one_row()."""
    from .blank import _without_rings
    from .lines import _crop, _loose_ends, _strokes
    h, w = ink.shape
    ink = ink.copy()
    ys = np.arange(h)
    printed = cv2.dilate(_upright(page), np.ones((1, 5), np.uint8)) > 0
    for x in edges:
        at = np.round(x).astype(int)
        for d in range(-14, 15):                                        # the line itself, where it really runs, and a little around where it should
            across = np.clip(at + d, 0, w - 1)
            ink[ys, across] = np.where(printed[ys, across] | (abs(d) <= 4), 0, ink[ys, across])
    on = (ink > 60).astype(np.uint8)
    ink[(on > 0) & (_without_rings(on, PITCH, 1.35) == 0)] = 0
    parts, stats, middle, good = _strokes(ink)
    if weights and _cut_apart(ink, parts, stats, good, page.rules, edges, weights):
        parts, stats, middle, good = _strokes(ink)
    lower = np.array(page.rules, np.float32) + 0.08 * PITCH
    found: dict[tuple[int, int], list[int]] = {}
    for i in np.flatnonzero(good):
        y = float(middle[i])
        x = float(stats[i, 0] + stats[i, 2] / 2)
        row = int(np.searchsorted(lower, y))
        column = sum(float(e[min(int(y), h - 1)]) < x for e in edges) - 1
        rim = min(min(abs(float(stats[i, 0]) - 5 - e[min(int(y), h - 1)]), abs(float(stats[i, 0] + stats[i, 2]) + 4 - e[min(int(y), h - 1)])) for e in edges)
        if stats[i, 2] <= 5 and rim <= 4:                               # what is left of a printed line is no 1: it is thin, and stands right beside it
            continue
        if 0 <= column < len(edges) - 1 and row < len(lower):
            found.setdefault((row, column), []).append(int(i))
    if below:
        _in_one_row(found, below, stats, middle)
    out = {}
    for at, ids in found.items():
        ids = [i for i in ids if i not in _loose_ends(np.array(ids), stats)]
        if at in braces:
            ids = _without_bracket(ids, stats)
        if weights and at[1] == len(edges) - 2:
            ids = _without_the_tip(ids, stats, float(edges[-1][min(int(middle[ids[0]]), h - 1)]) if ids else 0.0)
        if not any(stats[i, 3] > 0.25 * PITCH for i in ids) and sum(stats[i, 3] > 0.13 * PITCH for i in ids) < 2:      # small print has two signs at least
            continue
        y0, y1 = int(min(stats[i, 1] for i in ids)), int(max(stats[i, 1] + stats[i, 3] for i in ids))
        got = _crop(ink, np.isin(parts[y0:y1], ids), 0, y0)
        if got:
            out[at] = got
    return out


def _without_the_tip(ids: list[int], stats: np.ndarray, wall: float) -> list[int]:
    """The tip of a check mark beside the table, which reaches over its last line: 3.800 was read as "3-800 R" (2 January 2027). It is small, stands right at the line and far behind the number."""
    if len(ids) < 3:
        return ids
    last = max(ids, key=lambda i: stats[i, 0])
    rest = [i for i in ids if i != last]
    x, _, w, h = (int(v) for v in stats[last, :4])
    return rest if wall - x - w < 0.15 * PITCH and max(w, h) < 0.4 * PITCH and x - max(stats[i, 0] + stats[i, 2] for i in rest) > 0.5 * PITCH else ids


def _in_one_row(found: dict[tuple[int, int], list[int]], below: tuple[int, int], stats: np.ndarray, middle: np.ndarray) -> None:
    """The page total stands anywhere under the table, also across a printed line: of 313 the 33 was in one row and the 1 in the next, the sheet had no total, and a carton 12 that was read as 12 to 22
    went into the ERP (2 January 2027). Digits whose middles are at the same height are one number, in the row of most of them."""
    column, last = below
    at = {i: r for (r, c), ids in found.items() if c == column and r > last for i in ids if 0.25 * PITCH < stats[i, 3] < 1.4 * PITCH and 3 < stats[i, 2] < 1.6 * PITCH}
    groups: list[list[int]] = []
    for i in sorted(at, key=lambda i: float(middle[i])):
        if groups and middle[i] - middle[groups[-1][0]] < 0.4 * PITCH:
            groups[-1].append(i)
        else:
            groups.append([i])
    for ids in groups:
        rows = Counter(at[i] for i in ids)
        if len(rows) == 2:
            home = max(rows, key=lambda r: (rows[r], -r))
            for i in ids:
                if at[i] != home:
                    found[at[i], column].remove(i)
                    found[home, column].append(i)
    for key in [key for key, ids in found.items() if not ids]:
        del found[key]


def _cut_apart(ink: np.ndarray, parts: np.ndarray, stats: np.ndarray, good: np.ndarray, rules: Sequence[float], edges: list[np.ndarray], columns: Collection[int]) -> int:
    """The tail of a 7 that touches the 6 of the line below: both were one stroke, 7.000 lost its 7 and 6.700 had two digits above each other (31 December 2026). Such a stroke is cut where it is
    thinnest, close to the ruled line between them. Only when a good part of a digit is left on both sides, and only in `columns`: a bracket beside the totals does belong to two lines."""
    lines, cut = np.asarray(rules, np.float32), 0
    for i in np.flatnonzero(good & (stats[:, 3] > 1.15 * PITCH) & (stats[:, 3] < 2.2 * PITCH) & (stats[:, 2] < 1.2 * PITCH)):
        x, y, a, b = (int(v) for v in stats[i, :4])
        column = sum(float(e[min(y + b // 2, len(e) - 1)]) < x + a / 2 for e in edges) - 1
        between = [float(at) for at in lines if y + 0.3 * PITCH < at < y + b - 0.45 * PITCH]
        if column not in columns or len(between) != 1:
            continue
        top, end = int(between[0] - 0.05 * PITCH), int(min(between[0] + 0.45 * PITCH, y + b - 0.4 * PITCH))
        own = parts[top:end, x:x + a] == i
        across = own.sum(1)
        if len(across) < 3 or not across.min() or across.min() > 0.25 * PITCH:
            continue
        thin = np.flatnonzero(across <= across.min() + 1)
        at = int(thin[len(thin) // 2])
        ink[top + at - 1:top + at + 2, x:x + a][parts[top + at - 1:top + at + 2, x:x + a] == i] = 0
        cut += 1
    return cut


def _number_alone(crop: np.ndarray) -> np.ndarray:
    """The page total without the word behind it: "1073 PACK" was read as 10734, and the office was told that the lines do not add up (30 December 2026). What stands behind a gap wider than
    any between two digits is no part of the number."""
    dark = (crop < 170).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark)
    tall = [i for i in range(1, n) if stats[i, 3] > 0.2 * PITCH]
    if len(tall) < 3:
        return crop
    high, end, many, widest = float(np.median([stats[i, 3] for i in tall])), 0, 0, 0
    for i in sorted(tall, key=lambda i: stats[i, 0]):
        gap = int(stats[i, 0]) - end
        # Who writes wide has such a gap between all digits: 1056 was 10, and a sheet without its total proves nothing (made-up pages, 2 January 2027)
        if many >= 2 and gap > 0.45 * high and (gap > 2.2 * max(widest, 1) or gap > 0.9 * high):
            return cv2.copyMakeBorder(crop[:, :end + 4], 0, 0, 0, 8, cv2.BORDER_CONSTANT, value=255)
        widest = max(widest, gap) if many else 0
        end, many = max(end, int(stats[i, 0] + stats[i, 2])), many + 1
    return crop


def _word_behind(crop: np.ndarray, digits: int) -> bool:
    """Does something stand behind the first `digits` signs of the page total that is set off from them, further than they are from each other? "1043 Pcs." with a narrow gap was read as 104390
    (31 December 2026)."""
    dark = (crop < 170).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark)
    tall = sorted((i for i in range(1, n) if stats[i, 3] > 0.2 * PITCH), key=lambda i: stats[i, 0])
    if len(tall) < 3:
        return False
    high, gaps, signs, end = float(np.median([stats[i, 3] for i in tall])), [], [], 0
    for i in tall:
        gaps.append(int(stats[i, 0]) - end)
        signs.append(max(1, round(stats[i, 2] / (0.75 * high))))         # two that hang together are as wide as two
        end = max(end, int(stats[i, 0] + stats[i, 2]))
    at = max(range(1, len(gaps)), key=lambda k: gaps[k])
    return sum(signs[:at]) == digits and gaps[at] > 0.33 * high and all(gaps[at] >= 1.25 * g for k, g in enumerate(gaps) if k not in (0, at))


def before_bracket(crop: np.ndarray) -> np.ndarray | None:
    """"23 ] 163": the sum of two lines behind a bracket is no part of this one. None when no stroke is higher than a digit can be."""
    dark = (crop < 170).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark)
    high = [int(stats[i, 3]) for i in range(1, n) if stats[i, 3] > 0.2 * PITCH]
    if len(high) < 2:
        return None
    least = int(max(TALL * PITCH, 1.35 * np.median(high)))
    wide = cv2.morphologyEx(cv2.dilate(dark, np.ones((1, 9), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))       # it may lean a little, or have gaps
    stem = np.flatnonzero(cv2.morphologyEx(wide, cv2.MORPH_OPEN, np.ones((least, 1), np.uint8)).any(0)) if least <= dark.shape[0] else []
    if not len(stem) or stem[0] < 0.25 * PITCH:
        return None
    # The bracket leans: its slope is seen above the digits, and everything is cut along it down to its foot.
    n, parts, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((7, 5), np.uint8)))
    tall = max((i for i in range(1, n) if stats[i, 0] <= stem[-1] and stats[i, 0] + stats[i, 2] >= stem[0]), key=lambda i: stats[i, 3], default=0)
    if not tall:                                                        # two digits, one above the other, looked like one high stroke
        return None
    rows = range(stats[tall, 1] + stats[tall, 3] // 7, stats[tall, 1] + stats[tall, 3] // 2)
    at = [(y, float(np.median(np.flatnonzero(parts[y] == tall)))) for y in rows if (parts[y] == tall).any()]
    slope, start = np.polyfit(*zip(*at), 1) if len(at) > 5 else (0.0, float(stem[0]))
    edge = np.minimum(slope * np.arange(dark.shape[0]) + start, dark.shape[1]) - 6
    left = (dark * (np.arange(dark.shape[1])[None, :] < edge[:, None])).astype(np.uint8)
    n, parts, stats, _ = cv2.connectedComponentsWithStats(left)
    digits = [i for i in range(1, n) if stats[i, 3] > 0.2 * PITCH]
    if not digits:
        return None
    top, bottom = min(stats[i, 1] for i in digits), max(stats[i, 1] + stats[i, 3] for i in digits)
    start, end = min(stats[i, 0] for i in digits), max(stats[i, 0] + stats[i, 2] for i in digits)
    own = np.where(cv2.dilate(left, np.ones((3, 3), np.uint8)) > 0, crop, 255).astype(np.uint8)[top:bottom, start:end]
    return cv2.copyMakeBorder(own, 5, 5, 8, 8, cv2.BORDER_CONSTANT, value=255)


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text.upper().replace("O", "0").replace("I", "1"))


def _numbers(texts: Sequence[str]) -> set[int]:
    """The numbers that readers see in a box. A printed name is none, though it has an O and an I in it."""
    return {int(d) for t in texts if not re.search(r"[A-HJ-NP-Z]", t.upper()) and (d := _digits(t)) and len(d) <= 5 and int(d) and not re.search(r"\d\D+\d", t.strip(" .-"))}


def _weights(texts: Sequence[str]) -> set[int]:
    return {w.grams for t in texts for w in _grams(t.strip()) if 300 <= w.grams <= 20000}


def understand(texts: dict[tuple[int, int], list[str]], columns: int, own: int = -1) -> Table | None:
    """`texts`: what the readers see in each box. None when the numbers do not prove which column is which. `own`: the pieces that in_two() took out of "4 x 16": on a page with single cartons only,
    1 x 9 = 9, they look like the total (a made-up page, 29 December 2026)."""
    rows = sorted({r for r, _ in texts})
    number = {at: _numbers(t) for at, t in texts.items()}
    weight = {at: _weights(t) for at, t in texts.items()}
    empty = {bare for pair in PAIRS for bare in pair}
    fits = lambda r, a, b: any(y - x in empty for x in weight.get((r, a), ()) for y in weight.get((r, b), ()))
    pairs = {(a, b): [r for r in rows if fits(r, a, b)] for a, b in permutations(range(columns), 2)}
    (net, gross), weighed = max(pairs.items(), key=lambda p: len(p[1]))
    if len(weighed) < ROWS:
        return None
    best: tuple | None = None
    others = [c for c in range(columns) if c not in (net, gross)]
    for count, total in permutations(others, 2):
        if own in (count, total):
            continue
        held = {r: [x for x in others if x not in (count, total) and any(a * b == t for a in number.get((r, count), ()) for b in number.get((r, x), ())
                                                                        for t in number.get((r, total), ()))] for r in rows}
        proved = [r for r in rows if held[r]]
        if len(proved) < max(ROWS, 0.5 * len(weighed)) or best and len(proved) + 2 < best[0][0]:
            continue
        single = Counter(x for r in proved for x in held[r])
        column, hits = single.most_common(1)[0]
        one = hits >= 0.8 * len(proved)
        for cartons in others:
            if cartons in (count, total) or one and cartons == column:
                continue
            last, guessed, run, right = {}, set(), 0, 0
            columns_here = [column] if one else sorted({x for r in proved for x in held[r]} - {cartons})      # carton 22 with 22 pieces in it
            # The first rows may be the only ones of their size, and hard to read: a filled box of any size makes a row.
            anywhere = columns_here if one else [x for x in others if x not in (count, total, cartons)]
            for r in _table_rows(texts, number, weight, weighed, (cartons, count, total, net, gross), columns_here, anywhere):
                a, sure = _how_many(texts.get((r, cartons), ()), number.get((r, count), set()), [number.get((r, x), set()) for x in columns_here], number.get((r, total), set()), run)
                run += a
                last[r] = run
                guessed |= set() if sure else {r}
                right += any(_digits(t).endswith(str(run)) for t in texts.get((r, cartons), ()))
            score = len(proved), right, one
            if right >= max(2, 0.4 * len(last)) and (best is None or score > best[0]):
                best = score, Table(sorted(last), cartons, count, total, net, gross, column if one else -1, last=last, guessed=guessed), {*columns_here}
    if best is None:
        return None
    table, held = best[1], best[2]
    first = table.rows[0]
    if table.pieces < 0:
        head = max((r for r in rows if r < first and sum((r, c) in texts for c in held) >= 0.5 * len(held)), default=None)
        used = {table.cartons, table.count, table.total, net, gross}
        table.sizes = _in_steps({c: _sizes_in(texts.get((head, c), ())) for c in range(columns) if c not in used and (c in held or (head, c) in texts)})
        return table if held <= {*table.sizes} else None                # sizes that cannot be read are left to the person
    used = {table.cartons, table.count, table.total, table.pieces, net, gross}
    for c in range(columns):
        if c not in used and sum(bool(_size_in(texts.get((r, c), ()))) for r in table.rows) >= 0.4 * len(table.rows):
            table.size = c
    return table


def _row_of_names(texts: dict[tuple[int, int], list[str]], columns: int) -> int:
    """The row in which the names of our own table are printed, as the readers of numbers see them; -1 when there is none. This only says where to look, _is_ours() decides."""
    if columns != len(OURS) + 1:
        return -1
    names = [{name} if c < 4 else {*OURS[4:]} for c, name in enumerate(OURS)]
    found = Counter(r for (r, c), seen in texts.items() if c < len(OURS) and any(_nearest(t) in names[c] for t in seen))
    row, many = max(found.items(), key=lambda f: (f[1], -f[0]), default=(-1, 0))
    return row if many >= 3 else -1


def _by_its_names(texts: dict[tuple[int, int], list[str]], names: int, net: int, own: int) -> Table | None:
    """The table below the printed names of our blank, when its numbers prove too little: a short list, or one with brackets and a slip in it. It went the way of the notebook pages then, and
    lines got lost (made-up pages, 29 December 2026)."""
    number = {at: _numbers(t) for at, t in texts.items()}
    filled = lambda r, *columns: sum(any(re.search(r"\d", t) for t in texts.get((r, c), ())) for c in columns)
    rows: list[int] = []
    for r in sorted({r for r, _ in texts if r > names}):                 # two boxes make a line: it is shown to a person, never left out. Below the lines stands only the total of the page
        if filled(r, 0, 2, 3, 4, 5) >= 2 and r <= (rows[-1] if rows else names) + 6:
            # "40x30x40 = 13" and "TOTAL 497" below an empty row, without a weight, where every line has two: a sum, and no carton (30 December 2026)
            if len(rows) >= 3 and r > rows[-1] + 1 and not filled(r, 4, 5) and all(filled(k, 4, 5) == 2 for k in rows):
                continue
            # "1572 | PACKS" below an empty row, with a word in the next column that looks like a weight (2 January 2027): no carton number, no pieces, and exactly what the lines make
            if len(rows) >= 3 and r > rows[-1] + 1 and not filled(r, 0, 2) and _is_the_sum(number.get((r, 3), ()), [number.get((k, 3), set()) for k in rows]):
                continue
            rows.append(r)
    if not rows:
        return None
    last, guessed, run = {}, set(), 0
    for r in rows:
        a, sure = _how_many(texts.get((r, 0), ()), number.get((r, 2), set()), [number.get((r, own), set())], number.get((r, 3), set()), run)
        run += a
        last[r] = run
        guessed |= set() if sure else {r}
    return Table(rows, 0, 2, 3, net, 9 - net, own, size=1, last=last, guessed=guessed)


def _is_the_sum(totals: Collection[int], lines: Sequence[Collection[int]]) -> bool:
    """Can the totals of the lines, each as one of the readers saw it, make this number?"""
    sums = {0}
    for some in lines:
        sums = {a + b for a in sums for b in some}
        if not sums or len(sums) > 5000:
            return False
    return bool(sums & {*totals})


def _raised(texts: dict[tuple[int, int], list[str]], names: int) -> dict[int, int]:
    """Our blank: total, net and gross written one row too high or too low, where the total had been written over. The row has both weights and neither carton number nor pieces, the one beside it has
    these and no weight: they are one line (2 January 2027: it counted as two, and every carton number behind it was wrong). {its row: the row of the line}."""
    digits = lambda r, c: any(re.search(r"\d", t) for t in texts.get((r, c), ()))
    half = lambda r: r > names and not any(digits(r, c) for c in (0, 1, 2)) and all(_weights(texts.get((r, c), ())) for c in (4, 5))
    waits = lambda r: r > names and digits(r, 0) and digits(r, 2) and not digits(r, 4) and not digits(r, 5)
    out = {}
    for r in sorted({r for r, _ in texts}):
        if half(r) and len(line := [k for k in (r - 1, r + 1) if waits(k)]) == 1:
            out[r] = line[0]
    return out if len({*out.values()}) == len(out) else {}


def _with_raised(cells: dict, raised: Mapping[int, int]) -> dict:
    """The total and the weights of these rows in the row of their line. What stood there as the total was struck out."""
    out = {at: cell for at, cell in cells.items() if at[0] not in raised}
    out.update({(raised[r], c): cell for (r, c), cell in cells.items() if r in raised and c in (3, 4, 5)})
    return out


def _table_rows(texts: dict, number: dict, weight: dict, weighed: list[int], columns: tuple[int, ...], pieces: list[int], anywhere: list[int]) -> list[int]:
    """Every written row of the table. A row that is hard to read belongs to it as well: it must be shown to a person, never be left out."""
    cartons, count, total, net, gross = columns
    product = lambda r: any(a * b in number.get((r, total), ()) for x in pieces for a in number.get((r, count), ()) for b in number.get((r, x), ()))
    # Readers make a number of a printed name now and then, but not the same one.
    agreed = lambda at: any(n > 1 for n in Counter(d for t in texts.get(at, ()) for d in _numbers([t])).values())
    filled = lambda r: any(re.search(r"\d", t) for t in texts.get((r, cartons), ())) + sum(agreed((r, c)) for c in (count, total)) + any(agreed((r, x)) for x in anywhere)
    # A carton number and two weights make a line, whatever they say. The last one of a page had a broken total, and 6.200 / 5.500 read as 6.200 / 5.600 fits no box: it was left
    # out, and nothing else on the page told. Below the lines stand only sums; above them stand names, so there both weights have to be weights.
    written = lambda r: all(any(re.search(r"\d", t) for t in texts.get((r, c), ())) for c in (cartons, net, gross))
    first, last = weighed[0], weighed[-1]
    while product(first - 1) or filled(first - 1) >= 4 or written(first - 1) and weight[first - 1, net] and weight[first - 1, gross]:
        first -= 1
    while product(last + 1) or filled(last + 1) >= 4:
        last += 1
    # The edge of the paper far below the table gives signs in every column, and no two readers see the same number in any (made-up pages, 29 December 2026).
    last = max([last, *(r for r, _ in texts if r > last and written(r) and (r <= last + 6 or any(agreed((r, c)) for c in columns if c >= 0)))])
    return [r for r in range(first, last + 1) if sum(a == r for a, _ in texts) >= 2]


def _how_many(named: Sequence[str], counts: set[int], pieces: list[set[int]], totals: set[int], before: int) -> tuple[int, bool]:
    """The number of cartons of a row, and whether the product proves it. `named`: what is read in the box of the carton numbers."""
    says = lambda a: any(_digits(t).endswith(str(before + a)) for t in named)
    good = [a for a in counts if a and any(a * b in totals for held in pieces for b in held)]
    if good:
        return min(good, key=lambda a: (not says(a), a)), True
    shared = [t // b for held in pieces for b in held if b for t in totals if t % b == 0 and 0 < t // b <= 100]
    counted = [a for a in counts if a]
    for some in (shared, counted):                                      # what the carton number says too comes first: carton 12 with "1x1" and 11 behind it was 12 to 22 (2 January 2027)
        if told := [a for a in some if says(a)]:
            return min(told), False
    if some := shared or counted:
        return min(some), False
    ends = [int(d[-k:]) - before for t in named if (d := _digits(t)) for k in range(1, len(d) + 1)]
    return min((a for a in ends if 0 < a <= 60), default=1), False


def _sizes_in(texts: Sequence[str]) -> Counter:
    """How many readers see which size: 38, 44/46 or 104/110."""
    found: Counter = Counter()
    for t in texts:
        t = t.upper().replace("O", "0").replace("I", "1").strip(" .,-:")
        if m := re.fullmatch(r"(\d{2,3})(?: ?[/1.,\-] ?(\d{2,3}))?", t):
            found[m[1] if not m[2] else f"{m[1]}/{m[2]}"] += 1
    return found


def _size_in(texts: Sequence[str]) -> str:
    return next((size for size, _ in _sizes_in(texts).most_common(1)), "")


def _in_steps(seen: dict[int, Counter]) -> dict[int, str]:
    """The printed sizes above the columns go up in even steps: 36, 38, 40. When most columns fit such a row of numbers, it holds for all of them: a
    printed 54 was read as 50. Without such a row nothing is known, and "" leaves the size to a person."""
    columns = sorted(seen)
    votes = {c: {int(size): n for size, n in seen[c].items() if size.isdigit()} for c in columns}
    best, most = None, 0
    for c in columns:
        for start in votes[c]:
            for step in (1, 2, 4, 6):
                fits = sum(start + step * (o - c) in votes[o] for o in columns)
                if fits > most:
                    best, most = (c, start, step), fits
    if best is None or most < max(3, 0.7 * len(columns)):
        return dict.fromkeys(columns, "")
    c, start, step = best
    return {o: str(start + step * (o - c)) for o in range(columns[0], columns[-1] + 1)}


# --- a form as a sheet

PRINT = np.full(1 + len(ALPHABET), 1e-7)


def _printed(text: str) -> tuple[np.ndarray, Text]:
    """What is known without reading, as if a reader had seen it without any doubt."""
    steps = []
    for sign in text:
        step, gap = PRINT.copy(), PRINT.copy()
        step[1 + ALPHABET.index(sign)] = gap[0] = 1.0
        steps += [step, gap]
    return np.array(steps), Text(text, [1.0] * len(text))


def _joined(parts: Sequence[tuple[np.ndarray, Text]]) -> tuple[np.ndarray, Text]:
    text = "".join(t.text for _, t in parts)
    return np.concatenate([table for table, _ in parts]), Text(text, Later(len(text), lambda: [c for _, t in parts for c in t.confidence]))


def _a_one(stats: np.ndarray, good: np.ndarray, middle: np.ndarray, i: int, dark: np.ndarray) -> bool:
    """A thin, high stroke is mostly what is left of a printed upright line. But a 1 looks the same: "16" cartons were 6, and order numbers lost their first digit (2 January 2027). It is a 1 when it
    does not go on in the row above or below and a sign of about its height stands right beside it."""
    x, y, a, b = (int(v) for v in stats[i, :4])
    if b > 0.95 * PITCH or _printed_upright(dark, x, x + a, y, y + b):
        return False
    gap = np.maximum(stats[:, 0] - x - a, x - stats[:, 0] - stats[:, 2])
    return bool((good & (np.arange(len(stats)) != i) & (np.abs(middle - middle[i]) < 0.3 * PITCH) & (stats[:, 3] > 0.45 * b) & (stats[:, 3] < 1.1 * PITCH) & (stats[:, 2] >= 9) & (gap > 0) & (gap < 0.75 * PITCH)).any())


def _rooms(page: Page, h: int, ink: np.ndarray) -> tuple:
    """The printed boxes in the first `h` rows of the page: what printed lines close in on all sides. Their places, which strokes of the pen or of the print stand in each,
    a function that cuts some of these strokes out, and all strokes: (places, which are good, middles)."""
    from .lines import _crop, _strokes
    gray = cv2.GaussianBlur(page.image[:h].min(2), (3, 3), 0)
    dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 41, 10)
    walls = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, int(1.2 * PITCH)), np.uint8)) | cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((int(0.5 * PITCH), 1), np.uint8))
    walls = cv2.morphologyEx(walls, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    walls[-3:] = 255
    n, room, rooms, _ = cv2.connectedComponentsWithStats((walls == 0).astype(np.uint8), connectivity=4)
    parts, stats, middle, good = _strokes(ink.copy())
    inside: dict[int, list[int]] = {}
    for i in np.flatnonzero(good):
        x, y = int(stats[i, 0] + stats[i, 2] / 2), int(middle[i])
        if y < h and stats[i, 3] < 1.1 * PITCH and (not (stats[i, 2] < 9 and stats[i, 3] > 0.62 * PITCH) or _a_one(stats, good, middle, int(i), dark)):
            around = room[max(0, y - 6):y + 7, max(0, x - 6):x + 7]
            if k := int(np.bincount(around.ravel(), minlength=1).argmax()):
                inside.setdefault(k, []).append(int(i))

    def written(among: Sequence[int], top: float, end: float, tied: Sequence[int] = ()) -> np.ndarray | None:
        """`tied`: strokes that belong to the row above or below too. Only what stands between `top` and `end` is taken of them."""
        ids = [i for i in among if top < middle[i] < end]
        if not tied and not any(stats[i, 3] > 0.2 * PITCH for i in ids):
            return None
        a, b = max(0, int(top)), int(end)
        y0 = int(min([stats[i, 1] for i in ids] + [max(a, stats[i, 1]) for i in tied]))
        y1 = int(max([stats[i, 1] + stats[i, 3] for i in ids] + [min(b, stats[i, 1] + stats[i, 3]) for i in tied]))
        mask = np.isin(parts[y0:y1], ids)
        if tied:
            mask[max(0, a - y0):max(0, b - y0)] |= np.isin(parts[max(a, y0):min(b, y1)], tied)
        return _crop(ink, mask, 0, y0)[1]
    return rooms, inside, written, (stats, good, middle)


def _heading(page: Page, bottom: float, ink: np.ndarray, look: Callable, edges: Sequence[np.ndarray] = (), columns: Sequence[np.ndarray] = ()) -> list[tuple[str, np.ndarray]]:
    """What stands behind the printed names above the table: ("STYLE NO", crop of the value). `edges`: the upright lines, when all those of the heading are among them.
    `columns`: those of the table below, for our own blank."""
    from .parse import TWO_X
    h, w = int(min(bottom, page.image.shape[0])), page.image.shape[1]
    if h < PITCH:
        return []
    rooms, inside, written, (stats, good, middle) = _rooms(page, h, ink)

    names = {"style": "STYLE NO", "order": "ORDER NO", "article": "AR NO", "colour": "COLOUR", "ship": "SHIP"}
    out, cartons, sizes, by_hand = [], [], [], []
    for k in sorted(inside, key=lambda k: (rooms[k, 1], rooms[k, 0])):
        x, y, a, b = (int(v) for v in rooms[k, :4])
        if b > 2.2 * PITCH or (own := written(inside[k], y - 6, y + b + 6)) is None:
            continue
        # The box beside it may be higher: some forms have one for several names. Then only what stands beside this name belongs to it.
        value, beside = next(((v, o) for o in sorted(inside, key=lambda o: rooms[o, 0]) if abs(rooms[o, 0] - x - a) < 0.4 * PITCH and rooms[o, 1] < y + b / 2 < rooms[o, 1] + rooms[o, 3]
                      and (v := written(inside[o], y - 0.1 * PITCH, y + b + 0.1 * PITCH)) is not None), (None, -1))
        if value is not None and (more := _behind_a_stroke(rooms, inside, beside, edges)):
            value = written(more, y - 0.1 * PITCH, y + b + 0.1 * PITCH)
        texts = look(own)
        if any(_like(t, "BOXSIZECARTONS") for t in texts):
            by_hand.append((x, y, a, b))
        if any(TWO_X.search(t.upper()) for t in texts):                 # "40x30x40 = 68", or printed, with the number beside it
            if value is not None:                                       # an empty box is often left with a corner of its printed lines, which looks like a 7
                value = written([i for i in inside[beside] if not _of_a_line(stats[i], rooms[beside])], y - 0.1 * PITCH, y + b + 0.1 * PITCH)
            if value is not None or any(re.search(r"[=\-] ?\d", t) for t in texts) or 2 * sum(bool(BEHIND_A_SIZE.search(t.upper())) for t in texts) >= len(texts):
                sizes.append((x, y))
                out.append(("BOX", own))
                if value is not None:
                    out.append(("CARTONS", value))                      # so many of them, in the box beside it
            continue
        half = len(texts) // 2                                          # each reader looks twice: as at a heading, and as at a carton line
        read = [{_name_in(t) for t in texts[i::half]} for i in range(half)]
        name, readers = Counter(n for seen in read for n in seen if n).most_common(1)[0] if any(n for seen in read for n in seen) else ("", 0)
        if sum(any(_is_carton(t) for t in texts[i::half]) for i in range(half)) >= 2:
            cartons.append((x, x + a, y, b))
        if name in names and readers >= 2 and not len(edges) and (whole := _whole_entry(page, rooms, (x, y, a, b), (stats, good, middle), written)) is not None:
            value = whole
        if name == "ship" and readers >= 2 and _nothing_beside(rooms, ink, (x, y, a, b)):              # also when a corner of its printed lines looks like a value
            out.append((NO_MODE, own))
        elif value is not None and readers >= 2 and name in names:
            out.append((names[name], value))
    # "CARTON | 40 x 30 x 40 = 68" in a low row: the strokes of the pen reach from line to line and look like walls. What stands between two names is one entry.
    every = [i for some in inside.values() for i in some]
    every += [int(i) for i in np.flatnonzero(good) if int(i) not in {*every} and middle[i] < h and 0.2 * PITCH < stats[i, 3] < 1.1 * PITCH and stats[i, 2] >= 9]
    for x, start, y, b in cartons:
        end = min((o[0] for o in cartons if o[0] > x and abs(o[2] - y) < 0.4 * PITCH), default=w)
        if any(start - 6 < at < end and abs(top - y) < 0.4 * PITCH for at, top in sizes):
            continue
        entry = written([i for i in every if start < stats[i, 0] + stats[i, 2] / 2 < end], y - 6, y + b + 6)
        if entry is None:
            continue
        line = cv2.morphologyEx((entry < 170).astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, int(0.9 * PITCH)), np.uint8))       # a rest of the printed line makes a 5 of a 3
        entry = np.where(cv2.dilate(line, np.ones((7, 3), np.uint8)) > 0, 255, entry).astype(np.uint8)
        if sum(bool(TWO_X.search(t.upper().replace("O", "0"))) for t in look(entry)) >= 2:
            out.append(("BOX", entry))
    return _by_its_place(rooms, inside, written, look, by_hand, columns, out) if len(by_hand) == 2 and len(columns) else out


def _by_its_place(rooms: np.ndarray, inside: dict[int, list[int]], written: Callable, look: Callable, by_hand: list, columns: Sequence[np.ndarray], head: list) -> list[tuple[str, np.ndarray]]:
    """Our own blank has seven rows above the names of its columns, always the same. Where the left border was too pale in a photo, STYLE, ORDER NO and COLOR stood outside of the table for the program,
    and a well written order number was thrown away; and a box size without a number of cartons behind it was no box size (an office, 29 December 2026). `by_hand`: the places of the two names
    BOX SIZE, CARTONS. What _heading() has found by its name stays."""
    from .parse import TWO_X
    (x, y, a, b), (_, low, _, _) = sorted(by_hand, key=lambda place: place[1])
    step = low - y
    if not 0.4 * PITCH < step < 1.3 * PITCH:
        return head

    def beside(row: int) -> tuple[np.ndarray | None, int]:
        """What stands behind the name in this row, counted from the first BOX SIZE, CARTONS; and the box where it ends."""
        middle = y + b / 2 + row * step
        # Writing that crosses the line between two rows makes one box of them; written() takes only what stands in this row.
        here = sorted((k for k in inside if rooms[k, 1] < middle < rooms[k, 1] + rooms[k, 3] and rooms[k, 3] < 2.4 * step), key=lambda k: rooms[k, 0])
        start = next((k for k in here if abs(rooms[k, 0] - x - a) < 0.4 * PITCH), None)
        if start is None:
            return None, -1
        ids = _behind_a_stroke(rooms, {k: inside[k] for k in here}, start, columns) or inside[start]
        return written(ids, middle - 0.5 * step, middle + 0.5 * step), max((k for k in here if set(inside[k]) & set(ids)), key=lambda k: rooms[k, 0])

    known = {name for name, _ in head}
    more = []
    for row, name in enumerate(("STYLE NO", "ORDER NO", "COLOUR", "AR NO", "SHIP"), -5):
        if name not in known and not (name == "SHIP" and NO_MODE in known) and (value := beside(row)[0]) is not None:
            more.append((name, value))
    boxes = []
    for row in (0, 1):
        value, end = beside(row)
        seen = look(value) if value is not None else []
        if not seen or 2 * sum(bool(TWO_X.search(t.upper().replace("O", "0"))) for t in seen) < len(seen):
            continue
        boxes.append(("BOX", value))
        right = rooms[end, 0] + rooms[end, 2]
        after = next((k for k in inside if 0 <= rooms[k, 0] - right < 12 and abs(rooms[k, 1] + rooms[k, 3] / 2 - y - b / 2 - row * step) < 0.35 * step and rooms[k, 3] < 1.3 * step), None)
        if after is not None and (count := written(inside[after], rooms[after, 1] - 6, rooms[after, 1] + rooms[after, 3] + 6)) is not None:
            boxes.append(("CARTONS", count))
    if sum(name == "BOX" for name, _ in boxes) > sum(name == "BOX" for name, _ in head):
        head = [(name, crop) for name, crop in head if name not in ("BOX", "CARTONS")] + boxes
    return more + head


def _boxes_in_rows(cells: dict, end: int, column: int, look: Callable, head: list[tuple[str, np.ndarray]], closer: Callable = lambda crop: ()) -> list[tuple[str, np.ndarray]]:
    """The two lines BOX SIZE, CARTONS of our own blank stand in the rows of its table. On a page that leans a little _heading() lost one of them (29 December 2026), and then every small carton was
    asked. `head`: what _heading() found; its boxes give way only when the rows show more. `closer`: every look of all readers, for the two rows right above the names, where nothing but a size
    can stand: an x like a Greek alpha was a 2 or a 0 for most looks, and the small cartons had no size (two sheets of 2 January 2027)."""
    from .parse import TWO_X
    packed: list[tuple[str, np.ndarray]] = []
    size = lambda texts: sum(bool(TWO_X.search(t.upper().replace("O", "0"))) for t in texts) >= 2
    for r in range(end):
        if (r, column) in cells and (size(look(cells[r, column][1])) or r >= end - 2 and size(closer(cells[r, column][1]))):
            packed.append(("BOX", cells[r, column][1]))
            if (r, column + 1) in cells:
                packed.append(("CARTONS", cells[r, column + 1][1]))
    many = lambda some: (sum(name == "BOX" for name, _ in some), sum(name == "CARTONS" for name, _ in some))
    if many(packed) <= many(head):
        return head
    return [(name, crop) for name, crop in head if name not in ("BOX", "CARTONS")] + packed


def _for_children(sizes: Collection[str]) -> dict[str, str]:
    """Children's sizes, 128/134 and 140/146, on 14 of 279 real lists: a line with them could not be read at all, because a size has two digits everywhere else in the decoder (2 January 2027). Each
    gets a size of two digits in the same order, 32/34 for 128/134. {} when the page has others."""
    real = {size for size in sizes if size != '"'}
    numbers = {size: [int(n) for n in size.split("/")] for size in real if re.fullmatch(r"\d{2,3}/\d{3}", size)}
    if not real or {*numbers} != real or any(b - a != 6 or a % 6 != 2 or not 92 <= a <= 182 for a, b in numbers.values()):
        return {}
    small = lambda n: 20 + (n - 92) // 3
    return {size: f"{small(a)}/{small(b)}" for size, (a, b) in numbers.items()}


def _total_below(page: Page, table: Table, edges: Sequence[np.ndarray]) -> np.ndarray | None:
    """The page total, written under the table because every line was used (an office, 29 December 2026: `image` ends in the middle of it). The topmost writing under the column of the totals."""
    from .lines import LOOKS, _crop, _strokes, clean_ink
    if (strip := vars(page).get("below")) is None:
        return None
    ink = clean_ink(replace(page, image=strip, rules=[], red_y=-PITCH // 2, seen=np.full(strip.shape[:2], 255, np.uint8)), LOOKS[0]).copy()
    parts, stats, middle, good = _strokes(ink)
    left, right = float(edges[table.total][-1]) - 0.3 * PITCH, float(edges[table.total + 1][-1]) + 0.3 * PITCH
    ids = [int(i) for i in np.flatnonzero(good) if left < stats[i, 0] + stats[i, 2] / 2 < right and 0.2 * PITCH < stats[i, 3] < 1.4 * PITCH]
    if not ids:
        return None
    first = min(middle[i] for i in ids)
    ids = [i for i in ids if middle[i] < first + 0.6 * PITCH]
    return found[1] if len(ids) >= 2 and (found := _crop(ink, np.isin(parts, ids), 0, 0)) else None


def _wrong_product(looks: Sequence, total: int) -> bool:
    """Is "8x10=70" written in one box, plainly? `looks`: (cartons, pieces, product) as each look saw them, in text. The bracket behind it looks like a 1: 701. One digit instead of another one is too
    little to say so, beside a bracket. But 1x5=15 and 1x12=112 are slips too, and they went in without a question (made-up pages, 29 December 2026)."""
    right = str(total)
    said = [str(pair[2]) for pair in looks if pair and pair[2]]
    if not said:
        return False
    alike = lambda value: sum(t in (value, value + "1", value + "7") for t in said)
    value = max({*said}, key=lambda v: (alike(v), -len(v)))
    return len(value) >= max(2, len(right)) and not value.startswith(right) and 4 * alike(value) >= 3 * len(looks)


def _heights(cells: dict[int, np.ndarray], texts: dict[int, Sequence[str]]) -> tuple[dict[int, int], float]:
    """How high the writing is in every row, and how high a size is as a rule; 0 when no size can be read."""
    def high(crop: np.ndarray) -> int:
        rows = np.flatnonzero((crop < 200).any(1))                      # thin strokes are pale in a small photo
        return int(rows[-1] - rows[0]) + 1 if len(rows) else 0
    tall = {r: high(crop) for r, crop in cells.items()}
    written = [tall[r] for r in tall if sum(bool(re.search(r"[2-9]\d|1[0235-9]", t)) for t in texts.get(r, ())) * 2 > len(texts.get(r, ()))]
    return tall, float(np.median(written)) if written else 0.0


def _is_digit(texts: Sequence[str]) -> bool:
    """Is it one digit rather than two small strokes? Readers see those as 11, 1, a 4 or nothing, now this and now that; a 4 or a 0 that every look sees is what is left of a size."""
    return len(texts) > 1 and ({*texts} == {"4"} or {*texts} == {"0"})


def _ditto_marks(cells: dict[int, np.ndarray], texts: dict[int, Sequence[str]]) -> set[int]:
    """The rows whose size is two small strokes: less than half as high as the sizes that were written out, and no reader sees two digits there but 0, 1, 4 and 7. (The readers have learned digits only:
    they see 11, 14, 4, 0 or nothing.)"""
    tall, usual = _heights(cells, texts)
    return {r for r, h in tall.items() if 0.12 * usual < h < 0.5 * usual and all(len(t) <= 1 or set(t) <= {*"0147"} for t in (re.sub(r"\D", "", t) for t in texts.get(r, ())))}


NO_MODE = "NO SHIP MODE"                # an entry of the heading: its box is there, and nobody wrote anything into it


def _nothing_beside(rooms: np.ndarray, ink: np.ndarray, name: tuple[int, int, int, int]) -> bool:
    """Is the box to the right of this printed name there, and empty? Not only without a word: a word that touches a printed line, or is too faint to count as strokes, is still something."""
    x, y, a, b = name
    beside = [k for k in range(1, len(rooms)) if abs(rooms[k, 0] - x - a) < 0.4 * PITCH and rooms[k, 1] < y + b / 2 < rooms[k, 1] + rooms[k, 3] and rooms[k, 2] > PITCH and rooms[k, 3] < 2.2 * PITCH]
    if len(beside) != 1:
        return False
    x, y, a, b = (int(v) for v in rooms[beside[0], :4])
    edge = 5                                                            # rests of the printed lines
    return int((ink[y + edge:y + b - edge, x + edge:x + a - edge] > INKED).sum()) < SPECKS


INKED, SPECKS = 40, 25                  # `ink` is 0 where there is none; so many pixels in an empty box are dust


def _behind_a_stroke(rooms: np.ndarray, inside: dict[int, list[int]], first: int, edges: Sequence[np.ndarray]) -> list[int]:
    """A long 7 looks like a printed wall, and of "67-ABC" only the 6 was left (28 December 2026). All strokes from this box to the next real line of the table, [] when it ends at one already."""
    x, y, a, b = (int(v) for v in rooms[first, :4])
    at_line = lambda right: any(abs(e[min(y + b // 2, len(e) - 1)] - right) < 0.25 * PITCH for e in edges)
    ids, right = [*inside[first]], x + a
    for k in sorted(inside, key=lambda k: rooms[k, 0]):
        if not at_line(right) and 0 <= rooms[k, 0] - right < 12 and abs(rooms[k, 1] + rooms[k, 3] / 2 - y - b / 2) < 0.4 * b:
            ids, right = ids + inside[k], int(rooms[k, 0] + rooms[k, 2])
    return ids if right > x + a and at_line(right) else []


def _printed_upright(dark: np.ndarray, x0: float, x1: float, top: float, end: float) -> bool:
    """Is the wall between x0 and x1 in the row from `top` to `end` a printed line, or a long stroke of the pen? A printed one goes straight on through the row above or the row below."""
    high, at = end - top, np.arange(math.floor(x0) - 2, math.ceil(x1) + 3)
    for begin in (top - 0.95 * high, top + 0.05 * high):                # with the row above, with the row below
        ys = np.arange(max(0, int(begin)), min(len(dark), int(begin + 1.9 * high)))
        if len(ys) < 1.7 * high:
            continue                                                    # the page ends there
        middle = (top + end) / 2
        for slope in np.arange(-0.08, 0.081, 0.01):
            xs = np.rint(at[:, None] + slope * (ys - middle)[None]).astype(int)
            hit = np.zeros(xs.shape, bool)
            for aside in (-1, 0, 1):
                inner = (xs + aside >= 0) & (xs + aside < dark.shape[1])
                hit[inner] |= dark[np.broadcast_to(ys, xs.shape)[inner], (xs + aside)[inner]] > 0
            if hit.mean(1).max() > THROUGH:
                return True
    return False


THROUGH = 0.9                           # so much of two rows is dark along a printed upright line; a pen stroke of one row reaches a little more than half


def _whole_entry(page: Page, rooms: np.ndarray, name: tuple[int, int, int, int], strokes: tuple, written: Callable) -> np.ndarray | None:
    """Everything that stands beside this printed name, up to the next printed upright line. On 30 December 2026 three of five sheets lost their order number: the stem of a 4, a 1 or a 7 reached
    from line to line and counted as a wall, and of 457114000 only the 4 was left. A letter that touches one of the row above is cut off at the line between them, and what is left of the
    printed lines is no writing. None: there is no box beside it, or nothing in it."""
    x, y, a, b = name
    stats, good, middle = strokes
    row = sorted((k for k in range(1, len(rooms)) if rooms[k, 1] < y + b / 2 < rooms[k, 1] + rooms[k, 3] and rooms[k, 3] > 0.5 * b and rooms[k, 0] > x + a / 2), key=lambda k: rooms[k, 0])
    if not row or rooms[row[0], 0] - x - a >= 0.4 * PITCH:
        return None
    y0, y1 = max(0, int(y - 1.2 * b)), int(y + 2.2 * b)
    dark = cv2.adaptiveThreshold(cv2.GaussianBlur(page.image[y0:y1].min(2), (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 41, 10)
    start, right = int(rooms[row[0], 0]), int(rooms[row[0], 0] + rooms[row[0], 2])
    for k in row[1:]:
        if rooms[k, 0] + rooms[k, 2] <= right:                          # a small room inside a letter
            continue
        if not -3 <= rooms[k, 0] - right < 14 or _printed_upright(dark, right, rooms[k, 0], y - y0, y + b - y0):
            break
        right = int(rooms[k, 0] + rooms[k, 2])

    ids, tied = [], []
    for i in np.flatnonzero(good):
        left, top, wide, high = (int(v) for v in stats[i, :4])
        if not start - 3 < left + wide / 2 < right + 3 or top > y + b or top + high < y:
            continue
        if (wide < 6 or wide < 9 and high > 0.6 * min(b, PITCH)) and min(abs(left - start), abs(right - left - wide)) < 12:
            continue                                                    # of an upright line
        if wide > 0.6 * PITCH and wide > 3 * high:
            continue                                                    # of a line between two rows
        if high < 1.1 * PITCH:
            if y + 0.1 * b < middle[i] < y + b:                         # not the tail of a letter in the row above
                ids.append(int(i))
        elif high < 2.2 * PITCH and min(top + high, y + b) - max(top, y) > 0.4 * b:
            tied.append(int(i))
    return written(ids, y - 0.1 * PITCH, y + b + 0.1 * PITCH, tied)


IN_PRINT = tuple(BOXES.values())        # the sizes that are printed on our own table, from left to right


def _boxes_in_print(page: Page, table: Table, edges: list[np.ndarray], ink: np.ndarray, look: Callable) -> list[tuple[tuple[int, int, int], np.ndarray]]:
    """Our own table has "BOX: 40X30X40" and "40X30X20" printed right above the names of its columns, each with the number of cartons written beside it. On a small photo the print is too
    small for readers that have learned handwriting: 40x30x90, and nothing at all for the other (28 December 2026). Its place says which one it is. The sizes that have a number, with the
    crop of that number; [] when this row is not there or two readers agree on any other size."""
    foot = float(page.rules[table.rows[0] - 1])
    rooms, inside, written, (stats, _, _) = _rooms(page, int(min(foot + 0.5 * PITCH, page.image.shape[0])), ink)
    at = [float(e[min(int(foot), len(e) - 1)]) for e in edges]
    row = [k for k in inside if 0.5 * PITCH < foot - rooms[k, 1] - rooms[k, 3] < 1.4 * PITCH and rooms[k, 3] < 1.2 * PITCH]
    between = lambda k, left, right: at[left] - 0.25 * PITCH < rooms[k, 0] and rooms[k, 0] + rooms[k, 2] < at[right] + 0.25 * PITCH
    cut = lambda ids: written(ids, 0, page.image.shape[0])
    out, near = [], False
    # The second size is printed above TOTAL, or above GROSS WT on the first print of the table (then nothing stands above TOTAL).
    second = (3, 4, 5) if cut([i for k in row if between(k, 3, 4) for i in inside[k] if not _of_a_line(stats[i], rooms[k])]) is not None else (4, 5, 6)
    for size, (a, b, c) in zip(IN_PRINT, ((0, 2, 3), second)):
        if (name := cut([i for k in row if between(k, a, b) for i in inside[k]])) is None:
            return []
        texts = look(name)
        half = len(texts) // 2                                          # each reader looks twice
        other = Counter(found for k in range(half) for found in {tuple(int(n) for n in m) for t in texts[k::half]
                                                                 for m in re.findall(r"(\d\d) ?[X×*] ?(\d\d) ?[X×*] ?(\d\d)", t.upper().replace("O", "0"))[:1]} if found != size)
        if other and max(other.values()) >= 2:
            return []
        name = box_text([size]).upper()
        near |= any(distance(t.upper().replace("O", "0")[k:k + len(name)], name) <= 2 for t in texts for k in range(max(1, len(t) - len(name) + 1)))
        number = cut([i for k in row if between(k, b, c) for i in inside[k] if not _of_a_line(stats[i], rooms[k])])
        if number is not None:
            out.append((size, number))
    return out if near else []


def _of_a_line(stroke: Sequence[int], room: Sequence[int]) -> bool:
    """What is left of the printed lines around a box, often a whole corner: it reaches the wall at one side, and is only 1 or 2 pixels thick. A pen makes 3 at least."""
    x, _, a, b, ink = (int(v) for v in stroke[:5])
    return min(x - int(room[0]), int(room[0]) + int(room[2]) - x - a) <= 2 and ink <= 2.5 * (a + b)


def _is_carton(text: str) -> bool:
    text = re.sub(r"[^A-Z0-9]", "", text.upper()).replace("0", "O").replace("1", "I").replace("5", "S")
    return min(distance(text, word) for word in ("CARTOON", "CARTON", "BOXSIZE", "CTNSIZE")) <= 1


NAMES_IN_PRINT = {"style": ("STYLENO", "STYLE"), "order": ("ORDERNO", "KORDERNO", "ORDER"), "article": ("ARTICLENO", "ARTNO", "ARNO", "ARTICLE"), "colour": ("COLOUR", "COLOR"),
                  "ship": ("MODE", "MODEOFSHIPMENT", "SHIPMODE", "SHIPMENT", "SHIP"),
                  "": ("CALLORDERNO", "ORDERQTY", "CUTQTY", "CARTOON", "CARTON", "TOTALQTY", "DATE", "SIZE", "EXCESSSHORT", "BUYER", "SEASON", "SUPPNO", "MANUFACTURER", "OFFERQTY",
                       "TOTALCARTONS", "TOTALGWT", "TOTALNETTWT", "QTY", "TOTALCTN", "NETWEIGHT", "GROSSWEIGHT", "TOTALPCS", "CTNNO")}


def _name_in(text: str) -> str:
    """Which entry of the heading a printed name stands for. Names that look alike are known too: "CALL ORDER NO" and "ORDER QTY" are not the order."""
    text = re.sub(r"[^A-Z0-9]", "", text.upper()).replace("0", "O").replace("1", "I").replace("5", "S")
    off, name = min((distance(text, word) / len(word), name) for name, words in NAMES_IN_PRINT.items() for word in words)
    return name if off <= 0.25 else ""


OURS = ("CARTOONNO", "SIZE", "CARTOONXPCS", "TOTAL", "GROSSWT", "NETWT")       # the printed table that has its own safety test, column by column
ALSO_OURS = {"CARTOONNO": ("CTNNO", "CARTONNO"), "CARTOONXPCS": ("CTNXPCS", "CARTONXPCS")}         # the same blank as another office prints it (31 December 2026)
COLUMN_NAMES = ("CTNNO", "CTNNOS", "BOXNO", "COLOUR", "STYLE", "QTY", "PCS", "PIECES", "PCSPERCTN", "PCSCTN", "CARTONS", "NOOFCTN", "NOOFCARTONS", "TOTALQTY", "TOTALPCS", "TOTALPIECES", "TOTALCTN",
                "GROSSWEIGHT", "NETWEIGHT", "NETNETWT", "TOTALGWT", "TOTALNWT", "TOTALGROSSWT", "TOTALNETWT", "TARE", "CBM", "BOXSIZE", "DIMENSION", "RATIO", "REMARKS")      # what other forms call their columns
UNCLEAR = 2             # so many of the six names may be hard to read on a small photo, when each of them is nearer to its own name than to any other


def _is_ours(page: Page, table: Table, both: int, edges: list[np.ndarray], ink: np.ndarray, look: Callable) -> bool:
    """Is this exactly the printed table OURS? Its six names stand right above the first line, each in its column, and the numbers say the same about every column.
    A name counts when two looks at it see it; for at most two of them it is enough when no other name of a column comes as near. With any doubt it is a form like all others, and a
    person compares it."""
    if len(edges) != len(OURS) + 1 or (table.cartons, table.size, table.count, table.total) != (0, 1, 2, 3) or (table.gross, table.net) not in ((4, 5), (5, 4)) or both != 2:
        return False
    names = OURS if table.gross == 4 else (*OURS[:4], OURS[5], OURS[4])         # another blank of the offices has the net weight first (29 December 2026)
    foot = float(page.rules[table.rows[0] - 1])
    rooms, inside, written, (stats, good, _) = _rooms(page, int(min(foot + 0.5 * PITCH, page.image.shape[0])), ink)
    found, unclear, seen, high = set(), set(), set(), []

    def judge(column: int, own: np.ndarray) -> None:
        texts = look(own)
        if sum(any(_like(text, name) for name in (names[column], *ALSO_OURS.get(names[column], ()))) for text in texts) >= 2:
            found.add(column)
        elif sum(_nearest(text) == names[column] for text in texts) >= 2 and not any(_like(text, name) for text in texts for name in COLUMN_NAMES):
            unclear.add(column)

    for k in inside:
        x, y, a, b = (int(v) for v in rooms[k, :4])
        column = sum(float(e[min(int(foot), len(e) - 1)]) < x + a / 2 for e in edges) - 1
        if not 0 <= column < len(OURS) or b > 2.2 * PITCH or abs(y + b - foot) > 0.45 * PITCH or (own := written(inside[k], y - 6, y + b + 6)) is None:
            continue
        judge(column, own)
        seen.add(column)
        high.append(b)
    # A line above the names that is too pale in a copy joins a box with the row above it (30 December 2026: only GROSS WT was missing, and the sheet lost the readers of the table).
    # The columns say where the name stands.
    for column in {*range(len(OURS))} - seen if len(found) >= len(OURS) - UNCLEAR else ():
        left, right = (float(edges[column + k][min(int(foot), len(edges[column + k]) - 1)]) for k in (0, 1))
        here = [int(i) for i in np.flatnonzero(good) if left + 4 < stats[i, 0] + stats[i, 2] / 2 < right - 4 and stats[i, 3] < 0.9 * PITCH]
        if (own := written(here, foot - float(np.median(high)) - 6, foot + 6)) is not None:
            judge(column, own)
    return len(found | unclear) == len(OURS) and len(unclear - found) <= UNCLEAR


def _not_the_tested_one(page: Page, table: Table, ink: np.ndarray, look: Callable) -> bool:
    """A blank like ours that has no safety test of its own: the net weight stands first, or the box size is written by hand."""
    return table.net < table.gross or _box_by_hand(page, table, ink, look)




def _box_by_hand(page: Page, table: Table, ink: np.ndarray, look: Callable) -> bool:
    """Is it the blank page of docs/packing-list-table.pdf? There "BOX SIZE, CARTONS" is printed twice above the names of the columns, and the size is written by hand. In its own safety test
    3 of 1,932 went in wrong (28 December 2026) and 11 of 4,756 (31 December), more than allowed; since then _perhaps_nine() asks about most of those. One look at one of the two names is enough."""
    foot = float(page.rules[table.rows[0] - 1])
    rooms, inside, written, _ = _rooms(page, int(min(foot + 0.5 * PITCH, page.image.shape[0])), ink)
    for k in inside:
        _, y, _, b = (int(v) for v in rooms[k, :4])
        if b < 2.2 * PITCH and 0.5 * PITCH < foot - y - b < 3.5 * PITCH and (own := written(inside[k], y - 6, y + b + 6)) is not None and any(_like(text, "BOXSIZECARTONS") for text in look(own)):
            return True
    return False


def _plain(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper()).translate(str.maketrans("01258", "OIZSB")).replace("IN", "W")


def _like(text: str, name: str) -> bool:
    """A printed name as the readers see it, who have only learned handwriting: GR0SSWT, GROSS INT."""
    return distance(_plain(text), _plain(name)) <= 0.25 * len(name)


def _nearest(text: str) -> str:
    """The one name of a column that comes nearest to a text, "" when none does by half of its letters or two come equally near: ORDSSIT is GROSS WT and nothing else."""
    off = sorted((distance(_plain(text), _plain(name)) / max(len(name), len(_plain(text))), name) for name in {*OURS, *COLUMN_NAMES})
    return off[0][1] if off[0][0] < 0.5 and off[0][0] < off[1][0] else ""


def upside_down(page: Page) -> Page:
    """The ruled lines do not show which side of a form is up. The photo is cut out anew, because a page has room for a heading only above its first row: turned as it is, it had
    lost the order number."""
    if (photo := vars(page).get("photo")) is not None:
        way = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get((page.turned + 180) % 360)
        try:
            again = straighten(photo if way is None else cv2.rotate(photo, way), turn=False)
            if len(uprights(again)) >= len(uprights(page)):
                again.turned = (page.turned + 180) % 360
                return again
        except PhotoError:
            pass
    h = page.image.shape[0]
    return replace(page, image=cv2.rotate(page.image, cv2.ROTATE_180), seen=cv2.rotate(page.seen, cv2.ROTATE_180), rules=sorted(h - 1 - y for y in page.rules), red_y=0,
                   margin_x=0, turned=(page.turned + 180) % 360, at_edge=page.at_edge[::-1])


WHOLE_LINE = re.compile(r"\W*(\d{1,3})? ?[X×*] ?(\d{1,3})(?: ?[=\-.>]+ ?(\d{1,5})(?:\D.*)?)?\W*")
RIM = 8                 # so many white columns has a crop on both sides (lines._crop)
NO_X = re.compile(r"\W*\d[\d.]{2,5} ?[=\-.>]+ ?\d{1,5}\W*")                       # "127-7": 1x7 = 7
WITH_TOTAL = re.compile(r"\W*\d{0,3} ?[X×*] ?\d{1,3} ?[=\-.>]+ ?\d{1,5}\W*")       # "30 x 27 = 810" in one box
PRODUCT = re.compile(r"\W*(\d{1,3}) ?[X×*] ?(\d{1,3})\W*")


def _taken_apart(texts: Sequence[str]) -> list[tuple | None]:
    """(cartons, pieces, product) of a box like "30 x 27 = 810" as each look saw them, in text."""
    return [m.groups() if (m := WHOLE_LINE.fullmatch(t.upper())) else None for t in texts]


def _only_pieces(texts: dict[tuple[int, int], list[str]], names: int, both: int) -> bool:
    """Do only the pieces stand under CARTON X PCS, "40" for the cartons 3 and 4 with 80 beside it? On such a sheet of 30 December 2026 every line was asked, and every value had been read right."""
    rows = [r for r in {r for r, c in texts if c == both and r > names} if _numbers(texts[r, both]) and _numbers(texts.get((r, both + 1), ()))]
    fits = [r for r in rows if any(p and t % p == 0 and 0 < t // p <= 60 for p in _numbers(texts[r, both]) for t in _numbers(texts[r, both + 1]))]
    return len(rows) >= ROWS and not any(PRODUCT.fullmatch(t.upper()) for r in rows for t in texts[r, both]) and len(fits) >= 0.7 * len(rows)


def _with_counts(texts: dict[tuple[int, int], list[str]], names: int, both: int) -> dict[tuple[int, int], list[str]]:
    """The same as if "2 x 40" stood there. Each look by itself: what it saw as pieces and as the total have to go together, else it says nothing about the cartons."""
    out = dict(texts)
    for (r, c), seen in texts.items():
        if c == both and r > names and (r, both + 1) in texts:
            pairs = zip(seen, texts[r, both + 1])
            out[r, c] = [f"{int(b) // int(a)}x{int(a)}" if a.isdigit() and b.isdigit() and int(a) and int(b) % int(a) == 0 and 0 < int(b) // int(a) <= 60 else a
                         for a, b in ((_digits(a), _digits(b)) for a, b in pairs)] + list(seen[len(texts[r, both + 1]):])
    return out


def product_column(texts: dict[tuple[int, int], list[str]]) -> int:
    """The column of a form in which cartons and pieces stand together, "4 x 16", as in the agreed format. -1: there is none."""
    found = Counter(c for (_, c), seen in texts.items() if any(PRODUCT.fullmatch(t.upper()) for t in seen))
    return found.most_common(1)[0][0] if found and found.most_common(1)[0][1] >= ROWS else -1


def with_its_x(text: str, count: int, made: Collection[int]) -> str:
    """"127" in the box of a line of one carton with 7 behind the =: the x was read as a 2 (an office, 31 December 2026). The number of cartons is known from the carton numbers, one sign stands
    where the x must be, and count x pieces is one of the numbers behind the = (`made`). Else the text as it is."""
    digits = re.sub(r"\D", "", text)
    if re.search(r"[X×*]", text.upper()) or not digits.startswith(str(count)) or len(digits) < len(str(count)) + 2:
        return text
    pieces = digits[len(str(count)) + 1:]
    return f"{count}x{pieces}" if pieces[0] != "0" and count * int(pieces) in made else text


def _adds_up(text: str, count: int) -> bool:
    """Does the box say itself that it was read right: "1x14=14", with as many cartons as the carton numbers say?"""
    if (m := WHOLE_LINE.fullmatch(text.upper())) and m[1] and m[3]:
        return int(m[1]) == count and count * int(m[2]) == int(m[3])
    left, _, right = re.sub(r"[=.>\-]+", "=", text).strip("= ").rpartition("=")
    return bool(NO_X.fullmatch(text)) and right.isdigit() and with_its_x(left, count, {int(right)}) != left


def own_product(digits: str, products: Collection[int]) -> str:
    """What stands behind the "=>" of a line, without the head of the arrow and the hook of a bracket, which are read as digits: 5190 and 1901 for 5 x 38 = 190 (an office, 31 December 2026). Only when
    what is left is exactly cartons x pieces as they were read. One text says nothing about a slip of the writer, 1 x 3 = 13: see own_products()."""
    if not digits or int(digits) in products:
        return digits
    return next((less for less in (digits[:-1], digits[1:], digits[1:-1]) if less and less[0] != "0" and int(less) in products), digits)


def own_products(texts: Sequence[str], products: Collection[int]) -> list[str]:
    """The same for all looks at a box, and only when one of them saw the right number by itself. "1x3=13" is a slip, every look sees 13, and it was taken for 3 without a word (8 of the 11 wrong sheets
    in the safety test of 1 January 2027)."""
    if not any((d := _digits(t)) and int(d) in products for t in texts):
        return [*texts]
    return [own if (own := own_product(d := _digits(t), products)) != d else t for t in texts]


def _perhaps(numbers: Collection[int]) -> set[int]:
    return {int(less) for n in map(str, numbers) for less in (n, n[:-1], n[1:], n[1:-1]) if less}


def in_two(texts: dict[tuple[int, int], list[str]], both: int, pieces: int) -> dict[tuple[int, int], list[str]]:
    """The same as if the cartons stood in the column `both` and the pieces in a column of their own, `pieces`. What nobody can take apart says nothing."""
    out = {at: seen for at, seen in texts.items() if at[1] != both}
    for (r, c), seen in texts.items():
        if c == both and (parts := [m.groups() for t in seen if (m := PRODUCT.fullmatch(t.upper()))]):
            out[r, both], out[r, pieces] = ([part[k] for part in parts] for k in (0, 1))
    return out


def read_form(page: Page, models: list, development: bool = False, orders: dict[str, list[str]] | None = None):
    """The sheet on a printed form and the place of each row, or None when the page is no form or its columns cannot be proved. The boxes of a row are
    read one by one and put together as a line in the agreed order; from there on every rule is the same as for any other sheet."""
    from . import look_at_all
    from .lines import LOOKS, clean_ink, shown
    from .parse import HEAD, LINE, NAMES, TWO_X
    from .solve import apply, certain, contradicted, costs_of, from_boxes, out_of_order, settle, size_in
    from .stages import in_stages

    edges = uprights(page)
    if len(edges) < COLUMNS + 1:
        return None
    shared: dict = {}
    raised: dict[int, int] = {}                                         # a row whose values belong to the line beside it, see _raised()
    below: tuple[int, int] | None = None

    def cells(cut, braces: Collection[tuple[int, int]] = (), weights: Collection[int] = ()) -> dict:
        found = boxes(page, edges, clean_ink(page, cut, shared), braces, weights, below)
        return _with_raised(found, raised) if raised else found

    cuts = {LOOKS[0]: cells(LOOKS[0])}
    crops = {at: [crop for crop in (cell[1], before_bracket(cell[1])) if crop is not None] for at, cell in cuts[LOOKS[0]].items()}
    memory: dict = {}

    def read(model, crop: np.ndarray, kind: str = "carton") -> tuple[np.ndarray, Text]:
        key = id(model), kind, crop.shape, crop.tobytes()
        if key not in memory:
            memory[key] = model.look(crop, kind)
        return memory[key]

    def ahead(jobs: Sequence[tuple]) -> None:
        """Reads these boxes at the same time, (reader, crop, kind) each. read() finds them in the memory then."""
        waiting = {key: job for job in jobs if (key := (id(job[0]), job[2], job[1].shape, job[1].tobytes())) not in memory}
        memory.update(zip(waiting, look_at_all(waiting.values())))

    def looks(crop: np.ndarray, some: list, kinds: Sequence[str] = ("header", "carton")) -> list[str]:
        """What these readers see in one box, each as every kind."""
        jobs = [(m, crop, kind) for kind in kinds for m in some]
        ahead(jobs)
        return [read(*job)[1].text for job in jobs]

    def seen_by(some: list, which: Collection[tuple[int, int]]) -> dict[tuple[int, int], list[str]]:
        ahead([(m, crop, "carton") for at in which for crop in crops[at] for m in some])
        return {at: [read(m, crop)[1].text for crop in crops[at] for m in some] for at in which}

    small = [models[0], models[min(1, len(models) - 1)], models[-1]]
    above, printed = clean_ink(page, LOOKS[0], shared), lambda crop: looks(crop, small, ("header",))
    cut_at: dict[int, tuple[int, int]] = {}
    only_pieces, names = False, -1
    by_name = None                                                      # our blank, known by its printed names alone: a person compares it, always
    own_pieces, both = len(edges) - 1, -1                               # the number of a column that is not on the paper, for forms with "4 x 16" in one box
    for some in (models[:2], models)[:1 + (len(models) > 2)]:
        texts = seen_by(some, crops)
        if not raised and (here := _row_of_names(texts, len(edges))) >= 0 and (found := _raised(texts, here)):
            raised.update(found)
            cuts[LOOKS[0]], crops, texts = (_with_raised(d, raised) for d in (cuts[LOOKS[0]], crops, texts))
        both = product_column(texts)
        if table := understand(texts if both < 0 else in_two(texts, both, own_pieces), len(edges) - (both < 0), own_pieces if both >= 0 else -1):
            break
    else:
        names = _row_of_names(texts, len(edges))
        column = _with_totals(texts) if names < 0 else OURS.index("CARTOONXPCS")
        if column < 0:
            return None
        some, uncut = models[:2], texts
        cut_at = _between(cuts[LOOKS[0]], column, lambda crop: looks(crop, some), lambda r: _taken_apart(uncut.get((r, column), ())))
        cuts[LOOKS[0]] = _apart(cuts[LOOKS[0]], column, cut_at)
        crops.update({at: [cuts[LOOKS[0]][at][1]] for r in cut_at for at in ((r, column), (r, column + 1)) if at in cuts[LOOKS[0]]})
        crops = {at: seen for at, seen in crops.items() if at in cuts[LOOKS[0]]}
        both, texts = column, seen_by(models, crops)
        only_pieces = names >= 0 and _only_pieces(texts, names, column)
        if only_pieces:
            texts = _with_counts(texts, names, column)
        table = understand(in_two(texts, both, own_pieces), len(edges), own_pieces)
        if not table and names >= 0:
            by_name = next((t for net in (4, 5) if (t := _by_its_names(in_two(texts, both, own_pieces), names, net, own_pieces)) and _is_ours(page, replace(t, rows=[names + 1]), both, edges, above, printed)), None)
            table = by_name
        if not table:
            return None
    own = own_readers() if by_name or _is_ours(page, table, both, edges, above, printed) else []
    proven = bool(own) and not raised and not cut_at and not by_name and not only_pieces and not _not_the_tested_one(page, table, above, printed)
    readers = [*own, *models[2:4]] if own else models                   # who reads the values; the printed names stay with the readers that know them
    tidy = bool(own) and not proven                                     # the table with its own safety test is read exactly as it was tested
    cartons_of = {r: table.last[r] - (table.last[table.rows[k - 1]] if k else 0) for k, r in enumerate(table.rows)}
    below = (table.total, table.rows[-1]) if tidy else None
    weights = () if proven else tuple(c for c in (table.gross, table.net) if c >= 0)
    if weights:                                                         # a 7 that touches the 6 of the line below, see _cut_apart()
        again = cells(LOOKS[0], weights=weights)
        under_it = lambda at: below and at[1] == table.total and at[0] > table.rows[-1]
        for at in [at for at in cuts[LOOKS[0]] if under_it(at) and at not in again]:       # a piece of the page total that went to the rest of it
            for some in (cuts[LOOKS[0]], crops, texts):
                some.pop(at, None)
        for at, cell in again.items():
            if under_it(at) or at[1] in weights and at[0] in table.rows and cell[0] != cuts[LOOKS[0]].get(at, (None,))[0]:       # the 1 in the middle of 313 changes no place
                cuts[LOOKS[0]][at], crops[at], texts[at] = cell, [cell[1]], looks(cell[1], models[:2])
    braces: set[tuple[int, int]] = set()
    if tidy and both >= 0:                                              # the lines under a bracket once more, without it
        for (r, c), cell in cells(LOOKS[0], {(r, both) for r in table.rows if r not in cut_at}).items():
            if c == both and r in cartons_of and r not in cut_at and cell[0] != cuts[LOOKS[0]].get((r, c), cell)[0]:
                seen = looks(cell[1], models[:2])
                if any(_adds_up(t, cartons_of[r]) for t in seen):       # the long stroke of a 4 is no bracket: 1x14 was 1x1 without it, and only this showed it
                    braces.add((r, c))
                    cuts[LOOKS[0]][r, c], crops[r, c], texts[r, c] = cell, [cell[1]], seen
    if tidy and table.total == both + 1:                                # the columns were clear without it, but "1x14=4" in one box has to be looked at in two parts all the same
        product = {(r, c): cell for (r, c), cell in cuts[LOOKS[0]].items() if c == both and r in table.rows and r not in cut_at
                   and any(WITH_TOTAL.fullmatch(t.upper()) or NO_X.fullmatch(t) for t in texts.get((r, c), ()))}
        whole_box = {r: _taken_apart(texts[r, both]) for r, _ in product}
        if more := _between(product, both, lambda crop: looks(crop, models[:2] if not cut_at else readers[:4]), whole_box.get, cartons_of.get):
            cut_at = {**cut_at, **more}
            cuts[LOOKS[0]] = _apart(cuts[LOOKS[0]], both, more)
            crops.update({at: [cuts[LOOKS[0]][at][1]] for r in more for at in ((r, both), (r, both + 1)) if at in cuts[LOOKS[0]]})
            crops = {at: seen for at, seen in crops.items() if at in cuts[LOOKS[0]]}
    if tidy:
        for (r, c), some in crops.items():
            if c in (table.net, table.gross, both):
                crops[r, c] = [_closer(crop, brace=c == both) for crop in some[:1]]
            elif c == table.total and r > table.rows[-1]:
                crops[r, c] = [_number_alone(crop) for crop in some]
    texts = seen_by(readers, [at for at in crops if table.rows[0] <= at[0] <= table.rows[-1] or at[1] == table.total])
    if only_pieces:
        texts = _with_counts(texts, names, both)
    if tidy:
        for r in {*cut_at} & {*table.rows}:
            texts[r, both] = [with_its_x(t, cartons_of[r], _perhaps(_numbers(texts.get((r, table.total), ())))) for t in texts.get((r, both), ())]
            products = {int(m[1]) * int(m[2]) for t in texts[r, both] if (m := PRODUCT.fullmatch(t.upper())) and int(m[1]) == cartons_of[r]}
            texts[r, table.total] = own_products(texts.get((r, table.total), ()), products)
    apart = {r: _taken_apart(texts.get((r, both), ())) for r in table.rows} if both >= 0 else {}
    if both >= 0:
        texts = in_two(texts, both, own_pieces)
    number = {at: _numbers(t) for at, t in texts.items()}
    together = _one_total_for_two(table, number, own_pieces if both >= 0 else table.pieces)
    for r, product in together.items():
        texts[r, table.total], number[r, table.total] = [str(product)] * len(readers), {product}
    beside = table.size < 0 and not table.sizes                          # "36/1,2": the size and the carton numbers in one box
    held = {r: next((c for c in table.sizes if (r, c) in texts), -1) if table.sizes else table.pieces for r in table.rows}
    first = {r: 1 + (table.last[table.rows[k - 1]] if k else 0) for k, r in enumerate(table.rows)}
    size, unsure = {}, {}
    before = 0
    for r in {*table.guessed}:                                          # now with all readers: does a product prove the number of cartons?
        a = table.last[r] - first[r] + 1
        if a in number.get((r, table.count), ()) and any(a * b in number.get((r, table.total), ()) for b in number.get((r, held[r]), ())):
            table.guessed.discard(r)
    for r in table.rows:
        seen = texts.get((r, table.cartons), ())
        if beside:
            size[r], unsure[r] = _beside(seen, first[r], table.last[r], before)
            before = int(size[r] or before)
        else:
            unsure[r] = ["first"] if _contradicts(seen, first[r], table.last[r]) or not (_same_cartons(seen, first[r], table.last[r]) or tidy and _from_to(seen, first[r], table.last[r])) else []
        if r in table.guessed:
            unsure[r].append("cartons")
    sums = [r for r in sorted({r for r, c in texts if c == table.total}) if r > table.rows[-1] and number[r, table.total]]
    whole = sum(a * b for r in table.rows for a, b in [next(((a, b) for a in number.get((r, table.count), ()) for b in number.get((r, held[r]), ())
                                                            if a * b in number.get((r, table.total), ())), (0, 0))])
    # Below the lines stand sums of one size, and the total of the page: the one that the lines add up to, or the largest.
    sums = [r for r in sums if whole in number[r, table.total]][:1] or sorted(sums, key=lambda r: -max(number[r, table.total]))[:1]
    under: dict = {}
    if tidy and not sums and (crop := _total_below(page, table, edges)) is not None:
        seen, r = [read(m, crop)[1].text for m in readers], max(r for r, _ in texts) + 9
        value, times = Counter(n for t in seen for n in _numbers([t])).most_common(1)[0] if any(_numbers([t]) for t in seen) else (0, 0)
        if 4 * times >= 3 * len(seen) and value >= whole > 0.6 * value:          # a line that was not read may be missing in `whole`; anything else down there is a note
            texts[r, table.total], number[r, table.total], under[r, table.total], sums = seen, _numbers(seen), ((0, 0, *crop.shape[::-1]), crop), [r]
    # Without the names of the columns. The rows of the heading may be lower than those of the table, and then the first line that is counted stands below these names.
    top = page.rules[table.rows[0] - 2] if table.rows[0] > 1 else max(0.0, page.rules[0] + (table.rows[0] - 2) * (page.rules[1] - page.rules[0]))
    head = _heading(page, top, clean_ink(page, LOOKS[0], shared), lambda crop: looks(crop, models), edges if proven else (), edges if tidy else ())
    if tidy and both > 0:
        head = _boxes_in_rows(cuts[LOOKS[0]], table.rows[0] - 1, both, lambda crop: looks(crop, small, ("header",)), head, lambda crop: looks(crop, models))
    packed, by_box, lost, box_looks = [], {}, {}, []
    for name, crop in head:
        if name in ("BOX", "CARTONS"):
            seen = looks(crop, models)
            if name == "BOX":
                box_looks.append(seen)
                packed.append(_box_size(seen))
                if not packed[-1][0]:
                    lost[len(packed) - 1] = seen
            if packed[-1][0] and (n := _so_many(seen, name == "CARTONS")):
                by_box[box_text([packed[-1][0]])] = n
    if proven and not ({size for size, clear in packed if clear} >= {*IN_PRINT}) and (there := _boxes_in_print(page, table, edges, above, lambda crop: looks(crop, models))):
        packed, by_box = [(size, True) for size, _ in there], {box_text([size]): n for size, crop in there if (n := _so_many(looks(crop, models), True))}
    by_box, mended = _of_this_sheet(by_box, table.last[table.rows[-1]]) if tidy else (by_box, by_box)
    for k, seen in lost.items():                                        # only the entry for the person who is asked: it proves nothing, so it comes after all that is proved with the boxes
        if k < len(packed) and not packed[k][0]:
            packed[k] = _without_a_stroke(seen), False
    no_mode = {name for name, _ in head} & {NO_MODE, "SHIP"} == {NO_MODE}
    head = [(name, crop) for name, crop in head if name not in ("BOX", "CARTONS", NO_MODE)]
    kinds = ["header"] * len(head) + ["carton"] * len(table.rows) + ["total"] * len(sums)

    alone = lambda r, k: [{int(pair[k])} if pair and pair[k] else set() for pair in apart.get(r, ())] if both >= 0 else [_numbers([t]) for t in texts.get((r, table.count if not k else held[r]), ())]

    def total_of(r: int) -> list[set[int]]:
        """What every look saw as the total of this line alone. On a page with brackets it stands behind the =, and in the next column only for a line that has no bracket."""
        beside_it = [_numbers([t]) for t in texts.get((r, table.total), ())]
        if r in cut_at:                                                 # behind the = a stroke in front is a 1, not a bracket: "/60" was 160
            return [_numbers([re.sub(r"^\W*/", "1", t)]) for t in texts.get((r, table.total), ())]
        if both < 0:
            return beside_it
        inside = [{int(pair[2])} if pair and pair[2] else set() for pair in apart.get(r, ())]
        if any(inside):
            return inside if cut_at or not any(beside_it) else beside_it
        made = lambda k: {a * b for a in number.get((k, table.count), ()) for b in number.get((k, held[k]), ())} if k in held else set()
        in_bracket = [k for k in (r - 1, r + 1) if k in cut_at or (k, table.total) not in texts]        # a line with a total of its own beside it is in no bracket
        of_two = {a + b for a in made(r) for k in in_bracket for b in (number.get((k, table.total), ()) if k in cut_at else made(k))}       # what stands behind its =, where there is one
        return [] if cut_at and any(of_two & seen for seen in beside_it) else beside_it
    votes_of = lambda some: from_boxes([{"cartons": alone(r, 0), "pieces": alone(r, 1), "total": total_of(r)} for r in some], [[_pair_in(t, first[r], table.last[r]) for t in texts.get((r, table.cartons), ())] if not beside else [] for r in some])
    whole_page = costs_of([_numbers([t]) for t in texts.get((sums[0], table.total), ())]) if sums else {}
    solved, plain_size, marks = {}, {}, set()
    if tidy:                                                            # first the numbers that prove each other. Then the readers look at the lines again, and only the weights are left to be judged by the ink
        solved = {r: s for r, s in zip(table.rows, certain(votes_of(table.rows), whole_page, by_box)) if s}
        for r, s in solved.items():
            said = texts.get((r, table.cartons), ())
            s.unread = (s.unread or _another_range(said, s.first, s.last)) and not (_same_cartons(said, s.first, s.last) or _from_to(said, s.first, s.last)) or _both_say_another(said[:2], s.first, s.last) or _hardly_seen(said, s.first, s.last)
            s.slip = s.slip or ("total" if _wrong_product(apart.get(r, ()), s.way.total) else "")
            first[r], table.last[r], unsure[r] = s.first, s.last, []
        if table.size >= 0:
            some, seen = {r: cell[1] for r in table.rows if (cell := cuts[LOOKS[0]].get((r, table.size)))}, {r: texts.get((r, table.size), ())[:len(readers)] for r in table.rows}
            above, small_marks, (tall, usual) = "", _ditto_marks(some, seen), _heights(some, seen)
            for r in table.rows:
                same = r in small_marks or size_in(seen[r], "") == '"'
                if same and _is_digit(seen[r]) and tall.get(r, 0) > 0.7 * usual > 0:           # a 42 that had lost its 2 (a made-up page, 29 December 2026)
                    above = ""
                    continue
                if here := '"' if r in small_marks else size_in(seen[r], above):
                    plain_size[r] = here
                if same:
                    marks.add(r)
                above = "" if here == '"' else here

    stands_for = _for_children(plain_size.values())
    for r in table.rows if stands_for else ():                          # beside such sizes no reader of lines can make anything of one that is not plain: the line is read without it, and the size is asked
        if r not in plain_size:
            unsure[r].append("size")

    def cell_of(look: int, r: int, c: int) -> tuple | None:
        if (r, c) in under:
            return under[r, c]
        cut = LOOKS[look].cut
        if cut not in cuts:
            cuts[cut] = _apart(cells(cut, braces, weights), both, cut_at)
        return cuts[cut].get((r, c))

    def box(look: int, model, r: int, c: int) -> tuple[np.ndarray, Text] | None:
        how, cell = LOOKS[look], cell_of(look, r, c)
        if cell is None:
            return None
        crop = _closer(cell[1], brace=c == both) if tidy and c in (table.net, table.gross, both) else _number_alone(cell[1]) if tidy and c == table.total and r not in held else cell[1]
        if c == table.total and r in held and (own := before_bracket(crop)) is not None:
            product = {a * b for a in number.get((r, table.count), ()) for b in number.get((r, held[r]), ())}
            if not product & _numbers([read(model, crop)[1].text]):
                crop = own
        return read(model, shown(crop, how))

    def line(look: int, model, r: int) -> tuple[np.ndarray, Text] | None:
        a, b = first[r], table.last[r]
        dash, by, is_ = _printed("-"), _printed("x"), _printed("=")
        own = _printed(f"{a}" if a == b else f"{a}-{b}")
        what = _printed(size[r] or '"') if beside else _printed(table.sizes[held[r]] or '"') if table.sizes else _printed(stands_for.get(plain_size[r], plain_size[r])) if r in plain_size else _printed('"') if stands_for else box(look, model, r, table.size) or _printed('"') if table.size >= 0 else None
        in_one = both >= 0 and (table.count, held[r]) == (both, own_pieces)
        done = solved.get(r)
        printed_box = {both: f"{done.way.cartons}x{done.way.pieces}", table.count: str(done.way.cartons), held[r]: str(done.way.pieces), table.total: str(done.way.total)} if done else {}
        if done and in_one:
            printed_box[both] = f"{done.way.cartons}x{done.way.pieces}"
        rest = [_printed(printed_box[c]) if c in printed_box else _printed(str(together[r])) if c == table.total and r in together else box(look, model, r, c)
                for c in ((both,) if in_one else (table.count, held[r])) + (table.total, table.net, table.gross)]
        # "5x16" struck out and "4x16" beside it is 5x164x16. That looks like the size of a carton, and the line was taken for a note and left out (made-up tables, 27 December 2026).
        if what is None or any(p is None for p in rest) or in_one and TWO_X.search(rest[0][1].text.upper()):
            return _joined([own, dash]) if look == 0 else None          # it stays a line of the sheet: _from_boxes() fills in what is there
        if only_pieces and not done:                                    # the paper says "40", and with 80 beside it that is 2x40. The line total still has to be read as the product
            rest[0] = _joined([_printed(f"{b - a + 1}x"), rest[0]])
        if in_one:
            return _joined([own, dash, what, dash, rest[0], is_, rest[1], is_, rest[2], dash, rest[3]])
        return _joined([own, dash, what, dash, rest[0], by, rest[1], is_, rest[2], is_, rest[3], dash, rest[4]])

    def heading(i: int, look: int) -> np.ndarray:
        """The second and the third look cut the lines out in another way, but the heading is cut out once. So the order number and SEA or AIR are shown narrower and wider there, or it
        would be the same picture three times. Only these two, because nothing on the paper proves them and each look costs time."""
        name, crop = head[i]
        return shown(crop, LOOKS[{2: 3, 1: 4}.get(look, look) if _name_in(name) in ("order", "ship") else look])

    def see(look: int, pair: int, which: dict[int, str]) -> dict:
        two = readers[2 * pair:2 * pair + 2]
        top = models[2 * pair:2 * pair + 2] if tidy else two            # the readers of the table have only learned order numbers with 9 digits: 165101 became 231262326
        rows = [table.rows[i - len(head)] for i in which if len(head) <= i < len(head) + len(table.rows)]
        total = [sums[i - len(head) - len(table.rows)] for i in which if i >= len(head) + len(table.rows)]
        places = [(r, c) for r in rows for c in {both if both >= 0 else held[r], *([table.size] if table.size >= 0 else []), table.count, table.total, table.net, table.gross}] + [(r, table.total) for r in total]
        ahead([(m, heading(i, look), "header") for i in which if i < len(head) for m in (top[0], top[-1])]
              + [(m, shown(cell[1], LOOKS[look]), "carton") for at in places if (cell := cell_of(look, *at)) is not None for m in (two[0], two[-1])])
        out = {}
        for i in which:
            k = i - len(head)
            if i < len(head):
                name, crop = head[i]
                got = tuple(_joined([_printed(name + ": "), read(m, heading(i, look), "header")]) for m in (top[0], top[-1]))
            elif k < len(table.rows):
                got = tuple(line(look, m, table.rows[k]) for m in (two[0], two[-1]))
            else:
                got = tuple(box(look, m, sums[k - len(table.rows)], table.total) for m in (two[0], two[-1]))
            if all(g is not None for g in got):
                out[i] = got
        return out

    if table.sizes:                                                     # nobody could say which size stands above the column: never the size of the line before
        for r in table.rows:
            if not table.sizes.get(held[r]):
                unsure[r].append("size")

    def sizes_of(r: int) -> str:
        return size.get(r) or (table.sizes.get(held[r], "") if table.sizes else _size_in(texts.get((r, table.size), ())) if table.size >= 0 else "")

    sheet, sources = in_stages(kinds, see, max(1, len(readers) // 2), development, orders, FIRST, LONGEST, table=bool(own))
    back = {stand_in: size for size, stand_in in stands_for.items()}
    for row in sheet.rows:
        row.size = back.get(row.size, row.size)
    if own and HEAD["order"] not in sheet.doubts:                       # only the readers of the table have seen this number. Both took an 8 for a 2 once, and that was a real order too
        seen = [_digits(text) for name, crop in head if _name_in(name) == "order" for text in looks(crop, models[:2], ("header",))]
        if sheet.order not in seen:
            sheet.doubts.append(HEAD["order"])
    if HEAD["order"] not in sheet.doubts or tidy and orders and neighbour(sheet, orders):        # both readers took an 8 for a 2, and that is an order of the same style too (a made-up page, 30 December 2026)
        sheet.doubts = [d for d in sheet.doubts if d != ONE_ORDER]
    if not sheet.ship and not no_mode and HEAD["ship"] not in sheet.doubts:             # the box for it was not found, or something in it that nobody could read
        sheet.doubts.append(HEAD["ship"])
    sheet.box = box_text(sorted(dict.fromkeys(size for size, _ in packed if size), key=lambda b: -b[0] * b[1] * b[2])[:2])
    sheet.by_box = {size: n for size, n in mended.items() if size in sheet.box}
    if tidy:
        for i, size in _with_an_edge([r.size for r in sheet.rows]).items():
            sheet.rows[i].size = size
            sheet.rows[i].doubts += [d for d in ("size",) if d not in sheet.rows[i].doubts]
    whole_sum = sum(r.total for r in sheet.rows)
    behind = len(str(sheet.total or "")) - len(str(whole_sum))
    if tidy and whole_sum and 0 < behind <= 3 and str(sheet.total).startswith(str(whole_sum)):
        sheet.total = whole_sum                                         # "1043 Pcs." read as 104390. Asked, unless the gap in front of the word is seen: the lines could have been lost too
        if not any(_word_behind(crop, len(str(whole_sum))) for (r, c), some in crops.items() if c == table.total and r > table.rows[-1] for crop in some[:1]):
            sheet.doubts += [d for d in ("page total",) if d not in sheet.doubts]
    elif tidy and sheet.total and whole_sum and abs(sheet.total // 10 - whole_sum) <= 0.05 * whole_sum:
        sheet.total //= 10                                              # "497 Rs", read as 4978: the lines say that a letter stands there. A person sees it
        sheet.doubts += [d for d in ("page total",) if d not in sheet.doubts]
    if packed and not all(clear for _, clear in packed) and HEAD["box"] not in sheet.doubts:
        sheet.doubts.append(HEAD["box"])
    # Our printed blank has passed its safety test on 1 January 2027 (1 of 6,847 sheets that went in was wrong, 0 of 1,838 without a question), so only what is not clear is asked (the owner, 31 December
    # 2026). A table that no reader has learned and no test has seen is compared by a person once.
    if not own:
        sheet.doubts.append(PRINTED)
    places = []
    for row, i in zip(sheet.rows, sources):
        r = table.rows[i - len(head)]
        if LINE in row.doubts or not row.gross or not row.pieces or row.cartons * row.pieces != row.total:
            _from_boxes(row, first[r], table.last[r], sizes_of(r), *(texts.get((r, c), ()) for c in (table.count, held[r], table.total, table.net, table.gross)))
        if table.sizes:
            row.size = table.sizes.get(held[r], "")
        for name in unsure.get(r, ()):
            if NAMES[name] not in row.doubts:
                row.doubts.append(NAMES[name])
        y = page.rules[r - 1] if r else 0
        x0, x1 = (int(edges[k][min(int(y), len(edges[k]) - 1)]) for k in (0, -1))
        places.append((max(0, x0), int(y), x1 - max(0, x0), int(page.rules[r] - y)))
    rows_at = [table.rows[i - len(head)] for i in sources]
    if tidy:
        for r, row in zip(rows_at, sheet.rows):
            if r in solved:
                apply(row, solved[r])
            if r in plain_size and plain_size[r] != '"':
                row.size, row.doubts = plain_size[r], [d for d in row.doubts if d != NAMES["size"]]
        for (r, row), above in zip(list(zip(rows_at, sheet.rows))[1:], sheet.rows):
            if plain_size.get(r) == '"' and NAMES["size"] not in above.doubts and LINE not in above.doubts and above.size:
                row.size, row.doubts = above.size, [d for d in row.doubts if d != NAMES["size"]]
        # Who writes ditto marks does not write the same size out again: 40 was a 42 (made-up pages, 29 December 2026). Some do both on one sheet, so only a single line that is out of step is asked.
        again = [k for k, (r, row) in enumerate(zip(rows_at, sheet.rows)) if k and r not in marks and row.size and row.size == sheet.rows[k - 1].size]
        for k in {*out_of_order([row.size for row in sheet.rows]), *_of_another_step([row.size for row in sheet.rows]), *(again if len(again) == 1 and len(marks) > 1 else ())}:
            if NAMES["size"] not in sheet.rows[k].doubts:
                sheet.rows[k].doubts.append(NAMES["size"])
        for row, name in zip(sheet.rows, contradicted(votes_of(rows_at), sheet.rows)):
            if name and NAMES[name] not in row.doubts and LINE not in row.doubts:
                row.doubts.append(NAMES[name])
        if _box_of_another_weight(sheet) and HEAD["box"] not in sheet.doubts:
            sheet.doubts.append(HEAD["box"])
    else:
        settle(sheet, votes_of(rows_at), whole_page, lambda k, s: _same_cartons(texts.get((rows_at[k], table.cartons), ()), s.first, s.last))
    for row in sheet.rows:                                              # a 9 that looks like a 7: a person sees it at once. On 14,593 made-up pages of the older table 6 of its 7 wrong weights were one (2 January 2027)
        if getattr(row, "nine", False):
            row.doubts += [NAMES[f] for f in ("gross", "net") if NAMES[f] not in row.doubts]
    if own and HEAD["box"] in sheet.doubts and (box := _box_by_its_weights(sheet, box_looks)):
        old, sheet.box = sheet.box.split(", "), box
        sheet.by_box = {size if size in box else min((new for new in box.split(", ") if new not in old), default=""): n for size, n in sheet.by_box.items()}
        sheet.by_box.pop("", None)
        sheet.doubts = [d for d in sheet.doubts if d != HEAD["box"]]
    for r, row in zip(rows_at, sheet.rows):
        if r in raised.values() and LINE not in row.doubts:             # two rows of the paper made this line: a person looks at it
            row.doubts.append(LINE)
    for i in _of_another_box(sheet.rows, sheet.box) if own else ():
        if NAMES["gross"] not in sheet.rows[i].doubts:
            sheet.rows[i].doubts.append(NAMES["gross"])
    return sheet, places


def _with_totals(texts: dict[tuple[int, int], list[str]]) -> int:
    """The column with "30 x 27 = 810" in one box, while the next one only has a total for two lines with a bracket (29 December 2026). -1: there is none."""
    found = Counter(c for (_, c), seen in texts.items() if any(WITH_TOTAL.fullmatch(t.upper()) for t in seen))
    return found.most_common(1)[0][0] if found and found.most_common(1)[0][1] >= ROWS else -1


def _equals_in(dark: np.ndarray, start: int, end: int) -> tuple[int, int, bool] | None:
    """Where in these columns the short flat strokes of an = or a dash stand, from left to right, and whether there are two, one above the other. A digit may touch it: "=1" in 1x5=15 (made-up pages,
    29 December 2026)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark[:, start:end].astype(np.uint8))
    parts = [tuple(int(v) for v in part[:4]) for part in stats[1:]]
    flat = [(x, y, w, h) for x, y, w, h in parts if 0.12 * PITCH <= w <= 0.9 * PITCH and w >= 1.2 * h and h <= 0.3 * PITCH]
    both = lambda one, two: min(one[0] + one[2], two[0] + two[2]) - max(one[0], two[0])
    flat = [one for one in flat if not any(both(one, two) > 0.5 * one[2] for two in parts if two[3] > 0.3 * PITCH)]        # the bar of a 5 or a 7
    if not flat:
        return None
    pair = any(both(one, two) > 0.6 * max(one[2], two[2]) and 0 < two[1] - one[1] - one[3] < 0.4 * PITCH for one in flat for two in flat)
    return start + min(x for x, *_ in flat), start + max(x + w for x, _, w, _ in flat), pair


def _between(cells: dict, column: int, look: Callable, whole: Callable = lambda r: (), count: Callable = lambda r: 0) -> dict[int, tuple[int, int]]:
    """Row -> where the = or the arrow of "30 x 27 = 810" begins and ends on the page. A real =, two strokes one above the other, always parts the box: what stands behind it is what the writer made of
    the line, also when it is wrong. Anything else does so only where both sides say the same. `whole`: (cartons, pieces, product) as each look saw them in the whole box. In 1x12=112 the first 1
    behind the = was taken for the =, and then the rest was right."""
    out = {}
    for (r, c), ((left, *_), crop) in cells.items():
        if c != column:
            continue
        dark = crop < 170
        ink = np.flatnonzero(dark.any(0))
        if not len(ink):
            continue
        groups = np.split(ink, np.flatnonzero(np.diff(ink) > 3) + 1)
        high = [int(np.ptp(np.flatnonzero(dark[:, g[0]:g[-1] + 1].any(1)))) + 1 for g in groups]
        places = [at for g in groups[2:] if (at := _equals_in(dark, int(g[0]), int(g[-1]) + 1)) and at[1] < ink[-1]]
        if not places:                                                  # it is low as a rule, but a stroke of the line above may stand in it. A high and narrow one is a 1, never an =
            places = [(int(groups[k][0]), int(groups[k][-1]) + 1, False) for k in sorted(range(2, len(groups) - 1), key=lambda k: high[k]) if len(groups[k]) >= 0.6 * high[k]]
        for a, b, real in places:
            front = look(crop[:, :a])
            products = {int(m[1]) * int(m[2]) for t in front if (m := PRODUCT.fullmatch(t.upper()))}
            behind = _numbers(look(crop[:, b:])) if products or count(r) else set()
            if not products and count(r):                               # the x was read as a digit: only where both sides say the same
                products, real = {int(m[1]) * int(m[2]) for t in front if (m := PRODUCT.fullmatch(with_its_x(t, count(r), _perhaps(behind)).upper()))}, False
            behind = {int(own_product(str(n), products)) for n in behind}
            if real and behind:
                out[r] = left + a - RIM, left + b - RIM
                break
            if same := products & behind:
                if not all(_wrong_product(whole(r), product) for product in same):
                    out[r] = left + a - RIM, left + b - RIM
                break
    return out


def _apart(cells: dict, column: int, cut_at: dict[int, tuple[int, int]]) -> dict:
    """The boxes with what stands behind the = moved into the next column, in place of the total for two lines."""
    out = dict(cells)
    for r, (a, b) in cut_at.items():
        out.pop((r, column + 1), None)
        if cell := cells.get((r, column)):
            (x, y, w, h), crop = cell
            for c, one, start in (column, crop[:, :max(0, a - x + RIM)], x), (column + 1, crop[:, max(0, b - x + RIM):], b):
                if one.shape[1] > 8 and (one < 170).any():
                    out[r, c] = (start, y, one.shape[1], h), one
                elif c == column:
                    out.pop((r, c), None)
    return out


def _one_total_for_two(table: Table, number: dict[tuple[int, int], set[int]], pieces: int) -> dict[int, int]:
    """1 x 25 and 1 x 11 with a bracket, and one total for both, 36, beside the second. Taken for the total of its line it made 36 pieces of 11 (29 December 2026). Row -> what the line itself
    makes, for both lines, when only one way goes together. Each reader still reads the pieces, and the page total still has to agree."""
    if pieces < 0 or table.sizes:
        return {}
    out: dict[int, int] = {}
    products = lambda r: {a * b for a in number.get((r, table.count), ()) for b in number.get((r, pieces), ())}
    for r, s in zip(table.rows, table.rows[1:]):
        totals = number.get((s, table.total), set())
        if number.get((r, table.total)) or r in out or products(s) & totals:
            continue
        ways = {(a, b) for a in products(r) for b in products(s) if a + b in totals}
        if len(ways) == 1:
            out[r], out[s] = ways.pop()
    return out


def _of_another_step(sizes: Sequence[str]) -> list[int]:
    """The lines whose size is no pair like the others: 66/67 among 62/64 and 58/60 was 66/68 (a made-up page, 29 December 2026)."""
    steps = {k: int(m[2]) - int(m[1]) for k, size in enumerate(sizes) if (m := re.fullmatch(r"(\d+)/(\d+)", size))}
    usual, times = Counter(steps.values()).most_common(1)[0] if steps else (0, 0)
    return [k for k, step in steps.items() if step != usual] if 2 * times > len(steps) else []


def _box_by_its_weights(sheet, looks: Sequence[Sequence[str]]) -> str:
    """The boxes of a page whose size was not clear, when the weights of its cartons leave only one way; "" when they do not. Gross minus net of every line that is clear has to be a weight of the same pair:
    1.000 and 0.700 are 40x30x40 and 40x30x20, 1.200 and 0.900 are 60x30x40 and 60x30x20. What was read must be exactly that, or 40x30 with a last side that no carton has: 40x30x70 and 40x30x52 were a
    40x30x20 written up to the line of the next column (1 and 2 January 2027). On 276 lists of the ERP no carton of 1.000 or 0.700 was 40x30 with any other side. 40x40x40 is one, so it stays a question."""
    from .join import LINE, NAMES
    bare = [row.gross - row.net for row in sheet.rows if not {NAMES["gross"], NAMES["net"], LINE} & {*row.doubts}]
    written, usual = box_sizes(sheet.box) or [], {**BOXES, **{weight: size for weight, size in SEEN}}
    pair = max(PAIRS, key=lambda pair: sum(weight in pair for weight in bare))
    strange_lines = sum(weight not in pair for weight in bare)
    if not written or len(bare) < 3 or 2 * len(bare) < len(sheet.rows) or bare.count(pair[0]) < 2 or 5 * strange_lines > len(bare):
        return ""
    right = [usual[weight] for weight in pair if weight in bare]
    if {*written} == {*right}:
        return box_text(right)                                          # a line with another weight is asked by itself
    plain = lambda t: re.sub(r"[ .]", "", t.upper().replace("O", "0").replace("×", "X"))
    others = [new for new in right if new not in written]
    wrong = [size for size in written if size not in right]
    if strange_lines or len(others) != 1 or others[0] not in BOXES.values():
        return ""
    name = box_text(others).upper()
    if not wrong:                                                       # its first digit was cut off: 0x30x20 in most looks
        return box_text(right) if any(2 * sum(plain(t).endswith(name[1:]) for t in seen) >= len(seen) > 0 for seen in looks) else ""
    impossible = wrong[0][:2] == (40, 30) and wrong[0][2] not in (20, 30, 40)
    seen_right = min(wrong[0]) < 20 and any(plain(t) == name for seen in looks for t in seen)
    return box_text(right) if len(wrong) == 1 and len(written) == len(right) and (impossible or seen_right) else ""


def _box_of_another_weight(sheet) -> bool:
    """The heading names one usual box, and every carton weighs like the other one: 40x30x40 over cartons of 700 g was 40x30x20. checks.py sees it too, but only after the first questions are answered."""
    named, bare = box_sizes(sheet.box) or [], {row.gross - row.net for row in sheet.rows} & {*BOXES}
    return len(named) == 1 and named[0] in BOXES.values() and bool(bare) and all(BOXES[weight] != named[0] for weight in bare)


def _of_another_box(rows: Sequence, box: str) -> list[int]:
    """The heading names one box and a few lines weigh like another one: which lines? 6.300 / 5.300 in a list of 40x30x20 is a slip of the pen, or the heading is not complete. The question
    about the box alone does not say where to look (a made-up table, 27 December 2026)."""
    named = box_sizes(box) or []
    if len(named) != 1:
        return []
    bare = [row.gross - row.net for row in rows]
    known = {weight for pair in PAIRS for weight in pair}
    own = {weight for weight, size in (*BOXES.items(), *SEEN) if size == named[0]} or {weight for weight, _ in Counter(b for b in bare if b in known).most_common(1)}
    other = [i for i, weight in enumerate(bare) if weight in known - own]
    return other if 2 * len(other) < len(rows) else []


def _closer(crop: np.ndarray, brace: bool = False) -> np.ndarray:
    """"8  .  500" with wide gaps around the dot was read as 86500: the readers have learned numbers that stand together. The same writing with narrower gaps. `brace`: without a curly
    bracket at the end, one high stroke behind a gap, which was read as a 4 or a 9 (29 December 2026)."""
    dark = crop < 170
    ink = np.flatnonzero(dark.any(0))
    if not len(ink):
        return crop
    gap = int(0.2 * PITCH)
    groups = np.split(ink, np.flatnonzero(np.diff(ink) > gap) + 1)
    if brace and len(groups) > 2:
        high = lambda group: int(np.ptp(np.flatnonzero(dark[:, group[0]:group[-1] + 1].any(1)))) + 1
        usual = float(np.median([high(group) for group in groups[:-1]]))
        if groups[-1][-1] - groups[-1][0] < 0.45 * PITCH and high(groups[-1]) > 1.25 * usual and groups[-1][0] - groups[-2][-1] > 0.25 * PITCH:
            groups.pop()
    blank = np.full((crop.shape[0], gap), 255, crop.dtype)
    out = [crop[:, max(0, groups[0][0] - 8):groups[0][0]]]
    for group in groups:
        out += [crop[:, group[0]:group[-1] + 1], blank]
    return np.concatenate(out[:-1] + [blank[:, :8]], 1)


def _from_to(texts: Sequence[str], first: int, last: int) -> bool:
    """"3 to 5" as readers of numbers see it: 3605, 3.005, 71010 for "7 to 10". The numbers of cartons have said already which cartons they are; most looks have to agree."""
    form = re.compile(rf"{first}(?:[1567]?0|T0){last}")
    seen = [re.sub(r"[^0-9T]", "", text.upper().replace("O", "0")) for text in texts]
    return first < last and 2 * sum(bool(form.fullmatch(text)) for text in seen) > len(seen)


def _same_cartons(texts: Sequence[str], first: int, last: int) -> bool:
    """Does the box of the carton numbers say what the numbers of cartons say: "5", or "2-5"? The whole last number counts, not how it ends: a 15 that somebody wrote for carton 5 went in
    as 5, without a word. A stroke beside the number makes a longer one of it now and then, but not for most looks; and 7819 is 18-19 without its dash. "05" is carton 5, and between two cartons that
    follow each other the comma or the stroke of "4,5" is read as a 1: 415 (offices, 31 December 2026: all of these were asked, and all had been read right)."""
    def way(text: str) -> tuple[bool, bool]:
        parts = [part.lstrip("0") for part in re.findall(r"\d+", text)] or [""]
        if _with_a_comma(text, first, last):
            return True, False
        end = parts[-1]
        together = first < last and len(parts) == 1 and len(end) == len(f"{first}{last}")
        return end == str(last) or "".join(parts) == f"{first}{last}", len(end) > len(str(last)) and end.endswith(str(last)) and not together
    seen = [way(text) for text in texts]
    return sum(same for same, _ in seen) > sum(longer for _, longer in seen)


def _with_a_comma(text: str, first: int, last: int) -> bool:
    """Is this "4,5" with its comma read as a 1? Only for two cartons that follow each other, and the number of cartons has to say the same: see _same_cartons()."""
    return last == first + 1 and bool(re.fullmatch(rf"0*{first}10*{last}", _digits(text)))


def _pair_in(text: str, first: int, last: int) -> tuple[int, int] | None:
    whole = re.fullmatch(r"\W*(0\d)(0\d|\d\d)\W*", text.upper().replace("O", "0"))             # "0307" is 03-07 without its dash: no carton number of four digits begins with a 0 (2 January 2027)
    if whole and 0 < int(whole[1]) <= int(whole[2]):
        return int(whole[1]), int(whole[2])
    return (first, last) if _with_a_comma(text, first, last) else numbers_in(text)


def _contradicts(texts: Sequence[str], first: int, last: int) -> bool:
    """The number of cartons says 29 to 52, and the paper plainly says 30-52, or 8-28 for 8 to 27: most looks see the same other two numbers. The writer meant one of them, so a person is asked, always
    (entry 00276 of 29 December 2026: the small carton went in as 28, and the paper calls it 29)."""
    pairs = Counter(tuple(int(n) for n in found) for t in texts if len(found := re.findall(r"\d+", t.upper().replace("O", "0"))) == 2)
    seen, times = pairs.most_common(1)[0] if pairs else ((first, last), 0)
    return seen != (first, last) and seen[0] < seen[1] and 2 * times > len(texts)


def _ends_there(first: int, last: int) -> Callable[[str], bool]:
    """Do these digits say first to last, whatever became of the dash or the word between them, and with a stroke behind them?"""
    form = re.compile(rf"0*{last}\d?" if first == last else rf"0*{first}\d{{0,2}}0*{last}\d?")
    return lambda digits: bool(form.fullmatch(digits)) or digits.endswith(str(last))


def _both_say_another(texts: Sequence[str], first: int, last: int) -> bool:
    """`texts`: the two readers that know our table. Both see the same digits, and those are other carton numbers: 47012 is 4 TO 12, not 4 to 11."""
    seen = {_digits(t) for t in texts}
    return len(texts) == 2 and len(seen) == 1 and (digits := seen.pop()) != "" and not _ends_there(first, last)(digits)


def _hardly_seen(texts: Sequence[str], first: int, last: int) -> bool:
    """Do most looks that see a number there see another one? 21, 28, nothing and 21 for carton 28: the paper said 29."""
    seen = [d for t in texts if (d := _digits(t))]
    return len(seen) > 2 and 2 * sum(map(_ends_there(first, last), seen)) < len(seen)


def _another_range(texts: Sequence[str], first: int, last: int) -> bool:
    """Does the paper say other carton numbers, though the numbers of cartons and the boxes in the heading prove these? Either one look at least sees two other numbers, and none sees these: 2-10 for the
    cartons 2 to 9. Or nearly every look sees the same digits, and in no look they end with the last carton: 5117 is 5/17, not 5-16. 76 191 is 76-91, with its dash read as a 1."""
    pairs = {pair for t in texts if (pair := numbers_in(t))}
    if (first, last) in pairs:
        return False
    if any(a < b and not str(b).endswith(str(last)) for a, b in pairs):
        return True
    seen = [_digits(t) for t in texts]
    times = Counter(d for d in seen if d).most_common(1)
    return bool(times) and 4 * times[0][1] >= 3 * len(seen) > 6 and not any(map(_ends_there(first, last), seen))


def _beside(texts: Sequence[str], first: int, last: int, before: int) -> tuple[str, list[str]]:
    """The size in a box like "36/1,2" ("" when only the carton numbers stand there), and what of it is not sure. The numbers of cartons say which cartons
    they are, so the box only has to agree."""
    seen = [_digits(t) for t in texts]
    numbers = {f"{last}"} if first == last else {f"{first}{last}", f"{first}{str(last)[-1]}"}
    alone = sum(d in numbers for d in seen)
    if alone >= 2:
        return "", []
    sizes = Counter(d[:2] for d in seen if len(d) >= 3 and int(d[:2]) % 2 == 0 and int(d[:2]) >= before)       # sizes do not go down
    agree = any(d.endswith(str(last)) for d in seen)
    best = sizes.most_common(1)[0] if sizes else ("", 0)
    unsure = ([] if agree else ["first"]) + ([] if best[1] >= 3 else ["size"])
    return best[0], unsure


def _from_boxes(row, first: int, last: int, size: str, count, pieces, total, net, gross) -> None:
    """A line that the readers do not agree on, filled in as far as its boxes go together. Every value keeps its doubt: a person has to look."""
    a = last - first + 1
    b = next((n for n, _ in Counter(n for t in pieces for n in _numbers([t])).most_common() if a * n in _numbers(total)), 0)
    b = b or next((t // a for t, _ in Counter(n for t in total for n in _numbers([t])).most_common() if t % a == 0 and 0 < t // a < 200), 0)
    row.first, row.last, row.cartons, row.pieces, row.total = first, last, a, b, a * b
    row.size = size or row.size
    empty = {bare for pair in PAIRS for bare in pair}
    pairs = Counter((x, y) for t in net for x in _weights([t]) for u in gross for y in _weights([u]) if y - x in empty)
    if pairs:
        row.net, row.gross = pairs.most_common(1)[0][0]


BEHIND_A_SIZE = re.compile(r"\d ?[X×*] ?\d+ ?[X×*] ?\d\d\W{0,3}\d")      # "40x30x20 = 3 BOX" whose "=" was read as ":" or not at all (an office, 29 December 2026)


def _so_many(texts: Sequence[str], alone: bool) -> int:
    """The number of cartons beside a box size, or behind it: "40x30x40 = 53". 0 when fewer than half of the looks agree."""
    form = r"\D{0,2}(\d{1,3})\D{0,2}" if alone else r".*X ?\w{1,4} ?= ?(\d{1,3})\W*|.*X.*X ?\w{1,4} ?[\-:.] ?(\d{1,3})\W*"
    word = r".*X.*X ?\d\d ?[=\-:.] ?(\d{1,3}?)\W*[0378B][0O]\W?X\W*"          # "= 37 BOX": 3700X, 3730X, 37.80X
    texts = [t.upper().replace("×", "X").strip() for t in texts]
    found = Counter(int(m[m.lastindex]) for t in texts if (m := re.fullmatch(form, t)))
    n, times = found.most_common(1)[0] if found else (0, 0)
    if alone and n == 1 and 2 * times <= len(texts) and sum(not t for t in texts) == len(texts) - times:
        return 0                                                        # nothing was written there: one reader took a speck or the line of the table for a 1, the other saw nothing (1 January 2027)
    if 2 * times >= len(texts):
        return n
    said = Counter(int(m[1]) for t in texts if (m := re.fullmatch(word, t))) if not alone else None        # "03 BOX" was 3330X for five looks of eight: with the word behind it nearly all have to agree
    n, times = said.most_common(1)[0] if said else (0, 0)
    return n if 4 * times >= 3 * len(texts) else 0


def _with_an_edge(sizes: Sequence[str]) -> dict[int, str]:
    """A 40 on a piece of paper that was stuck over another number: its edge is a stroke behind the size, and all readers saw 401 (30 December 2026). No size is that large; without the stroke it
    fits between the lines above and below. It stays a question, which the order in the ERP can answer."""
    first = [int(m[0]) if (m := re.match(r"\d+", size)) else 0 for size in sizes]
    out = {}
    for i, size in enumerate(sizes):
        if re.fullmatch(r"\d\d[1I|/]", size) and first[i] > 200:
            above, below = next((n for n in first[:i][::-1] if 0 < n < 200), 0), next((n for n in first[i + 1:] if 0 < n < 200), 999)
            if (above or below < 999) and above <= int(size[:2]) <= below and min(abs(int(size[:2]) - n) for n in (above, below)) <= 2:
                out[i] = size[:2]
    return out


def _of_this_sheet(by_box: dict[str, int], cartons: int) -> tuple[dict[str, int], dict[str, int]]:
    """"33 BOX" and "1 BOX" were read as 330 and 130 on a sheet with 34 cartons (30 December 2026). A count larger than the whole sheet has letters of the word in it: it proves nothing. The counts
    as they were read, without such ones, and the same with those that the word leaves when only one way gives all cartons."""
    clear = {size: n for size, n in by_box.items() if n <= cartons}
    if len(clear) == len(by_box):
        return by_box, by_box
    ways = [[n] if n <= cartons else [int(str(n)[:k]) for k in range(1, len(str(n))) if 0 < int(str(n)[:k]) <= cartons] for n in by_box.values()]
    fits = [way for way in every_way(*ways) if sum(way) == cartons]
    return clear, dict(zip(by_box, fits[0])) if len(fits) == 1 else clear


def _without_a_stroke(texts: Sequence[str]) -> tuple[int, int, int] | None:
    """"401x30x40" in several looks: a small stroke behind the 40 was read as a 1 (an office, 31 December 2026). No carton is that long. The usual size that is left without it; always asked."""
    found: Counter = Counter()
    for t in texts:
        if m := re.search(r"(?<!\d)(\d{2,3}) ?[X×*] ?(\d{2,3}) ?[X×*] ?(\d{2,3})(?!\d)", t.upper().replace("O", "0")):
            ways = [{n} if len(n) == 2 else {n[:i] + n[i + 1:] for i, sign in enumerate(n) if sign == "1"} for n in m.groups()]
            found.update({size for size in BOXES.values() if all(str(n) in way for n, way in zip(size, ways))})
    return next(iter(found)) if len(found) == 1 and max(found.values()) >= 2 else None


def _box_size(texts: Sequence[str]) -> tuple[tuple[int, int, int] | None, bool]:
    """The size of a carton in one box of the heading, and whether it is clear."""
    found = Counter(tuple(int(n) for n in m) for t in texts for m in re.findall(r"(\d\d) ?[X×*] ?(\d\d) ?[X×*] ?(\d\d)", t.upper().replace("O", "0"))[:1])
    if not found:
        return None, False
    size, times = found.most_common(1)[0]
    if min(size) < 10:                                                  # 40x30x00: no box, and nobody could get past it with Enter anyway
        return None, False
    return size, times >= 2 and size in BOXES.values()
