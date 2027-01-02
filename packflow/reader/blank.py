"""Paper without ruled lines: the rows of writing themselves show how the page lies. Nothing on such a page proves that a row was followed rightly, and a
row joined with the weights of the next one still adds up. So the sheet carries the doubt BLANK, and a person compares every line of it."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .prepare import PITCH, Page, PhotoError, _paper, improve

INK = 25                # darkness from which on a point counts as writing
ROWS = 5                # fewer rows of writing are no packing list
DIGIT = 33              # height of a digit on a straightened page; the readers have learned from such pages
STEEP = 0.05            # three degrees: rows that climb more than this on the whole page are made level first
NEAR = 0.46             # of the distance between two rows: a word further off the line of a row than this is not part of it
TALL = 1.25             # of the same distance: a stroke higher than this reaches into another row
SMALL = 0.7             # of the usual height of a sign: smaller ones follow the rows that the others make
LOST = "The rows of writing cannot be told apart. Take the photo again, closer and in good light, and use a white page with lines."


@dataclass
class Word:
    """Strokes that stand close together."""
    x0: float
    x1: float
    y0: float
    y1: float
    strokes: list[int]
    x: float = 0.0
    y: float = 0.0              # the middle of its digits


def straighten_blank(img: np.ndarray, cut: bool = True) -> Page:
    """Like straighten(), for a page without ruled lines: every row of writing is followed from word to word, however it climbs, and put on a line of its
    own. The page has to be photographed upright. Raises PhotoError when no rows of writing are seen. `cut`: False when what looks like the edge of the paper
    may be a shadow."""
    corners = _corners(img) if cut else None
    if corners is not None:
        img = _cut_out(img, corners)
    flat = _without_edges(improve(img))
    dark = _writing(flat)
    if abs(by := _climb(dark)) > STEEP:
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), math.degrees(math.atan(by)), 1)
        wide, high = int(h * abs(m[0, 1]) + w * abs(m[0, 0])), int(h * abs(m[0, 0]) + w * abs(m[0, 1]))
        m[:, 2] += (wide - w) / 2, (high - h) / 2
        img = cv2.warpAffine(img, m, (wide, high), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        flat = _without_edges(improve(img))
        dark = _writing(flat)
    pitch = _distance(dark)
    if not pitch:
        raise PhotoError(LOST)
    count, parts, stats, _ = cv2.connectedComponentsWithStats(_without_rings((dark > INK).astype(np.uint8), pitch))
    strokes, dots, brackets = _kinds(parts, stats, pitch)
    strokes = _without_sums(strokes, stats, brackets, pitch)
    tall = [i for i in strokes if stats[i, 3] > TALL * pitch]           # a number struck out so that it touches the row above: no word of either row
    strokes = [i for i in strokes if i not in tall]
    full = SMALL * float(np.median([stats[i, 3] for i in strokes] or [0.0]))
    words = _words([i for i in strokes if stats[i, 3] >= full], stats, pitch)       # a scrap of an arrow must not begin a row and draw numbers to it
    dots += [i for i in strokes if stats[i, 3] < full]
    rows, slope = _follow(words, pitch, dark.shape)
    rows = _worth(_without_ticks(_joined(rows, slope, dark.shape, pitch), slope, dark.shape, pitch), dark.shape, pitch)
    if len(rows) < ROWS:
        raise PhotoError(LOST)
    return _on_lines(img, flat, parts, stats, rows, dots, tall, slope, pitch)


def _corners(img: np.ndarray) -> np.ndarray | None:
    """The four corners of the paper on a table, or None when it fills the photo."""
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(cv2.medianBlur(small, 5), cv2.COLOR_BGR2HSV).astype(np.float32)
    white = np.clip(hsv[:, :, 2] - 1.2 * hsv[:, :, 1], 0, 255).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    _, on = cv2.threshold(white, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    outlines, _ = cv2.findContours(cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not outlines:
        return None
    biggest = max(outlines, key=cv2.contourArea)
    hull = cv2.convexHull(biggest)
    area, whole = cv2.contourArea(hull), small.shape[0] * small.shape[1]
    if not 0.2 * whole < area < 0.97 * whole or cv2.contourArea(biggest) < 0.85 * area:
        return None
    for e in np.arange(0.01, 0.08, 0.005):
        four = cv2.approxPolyDP(hull, e * cv2.arcLength(hull, True), True)
        if len(four) == 4:
            p = four.reshape(4, 2).astype(np.float32) * 4
            total, apart = p.sum(1), p[:, 0] - p[:, 1]
            four = np.float32([p[total.argmin()], p[apart.argmax()], p[total.argmax()], p[apart.argmin()]])
            top, right, bottom, left = np.linalg.norm(four - np.roll(four, -1, 0), axis=1)
            # The edge of a shadow is no edge of the paper: nobody photographs a page so that one side is half as long as the other.
            return four if min(top, bottom) > 0.5 * max(top, bottom) and min(left, right) > 0.5 * max(left, right) else None
    return None


def _cut_out(img: np.ndarray, corners: np.ndarray) -> np.ndarray:
    far = lambda a, b: float(np.linalg.norm(corners[a] - corners[b]))
    w, h = int(max(far(1, 0), far(2, 3))), int(max(far(3, 0), far(2, 1)))
    move = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    edge = max(4, int(0.012 * w))
    return np.ascontiguousarray(cv2.warpPerspective(img, move, (w, h), flags=cv2.INTER_CUBIC)[edge:-edge, edge:-edge])


def _without_edges(flat: np.ndarray) -> np.ndarray:
    """The dark edge that a scanner leaves at the side of the paper looks like a long 1 behind every line."""
    h, w = flat.shape[:2]
    dark = (flat.max(2) < 200).astype(np.uint8)
    n, parts, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((h // 40, 3), np.uint8)))
    x, y, a, b = (stats[:, k] for k in range(4))
    side = ((x + a > 0.98 * w) | (x < 0.02 * w)) & (b > 0.15 * h) & (a < 0.06 * w)
    side |= ((y + b > 0.98 * h) | (y < 0.02 * h)) & (a > 0.15 * w) & (b < 0.06 * h)
    side[0] = False
    gone = side[parts].astype(np.uint8)
    # Digits written right up to the edge of the paper hang together with it only because the gaps were closed above. They stay.
    _, strokes, small, _ = cv2.connectedComponentsWithStats(dark & gone)
    digit = (small[:, 2] >= 0.01 * w) & (small[:, 2] < 0.12 * w) & (small[:, 3] >= 0.008 * h) & (small[:, 3] < 0.05 * h) & (small[:, 3] < 3 * small[:, 2])
    digit[0] = False
    keep = cv2.dilate(digit[strokes].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    out = flat.copy()
    out[(cv2.dilate(gone, np.ones((7, 7), np.uint8)) > 0) & ~keep] = 245
    return out


def _writing(flat: np.ndarray) -> np.ndarray:
    dark = np.clip(215 - flat[:, :, 2].astype(np.int16), 0, 160).astype(np.uint8)
    h, w = dark.shape
    _, parts, stats, _ = cv2.connectedComponentsWithStats((dark > INK).astype(np.uint8))
    other = (stats[:, 3] > 0.12 * h) | (stats[:, 2] > 0.35 * w) | (stats[:, 4] < 6)
    other[0] = True
    dark[other[parts]] = 0
    return dark


def _climb(dark: np.ndarray) -> float:
    """How much the rows climb on the whole page, as pixels down for each pixel to the right: then the rows of points are either full or empty."""
    small = cv2.resize(dark, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.float32)
    h, w = small.shape
    sharp = {}
    for by in np.arange(-0.24, 0.241, 0.02):
        level = cv2.warpAffine(small, np.float32([[1, 0, 0], [-by, 1, by * w / 2]]), (w, h))
        sharp[float(by)] = float((np.diff(level.sum(1)) ** 2).sum())
    best = max(sharp, key=sharp.get)
    return best if sharp[best] > 1.2 * sharp[min(sharp, key=abs)] else 0.0


def _distance(dark: np.ndarray) -> float:
    """How far apart the rows of writing are, 0 when that is not clear: narrow strips of the page are compared with themselves, moved down."""
    h, w = dark.shape
    alike = np.zeros(200)
    for x in range(0, w - 60, 60):
        p = (dark[:, x:x + 60] > INK).mean(1)
        p = cv2.GaussianBlur((p - p.mean()).astype(np.float32).reshape(-1, 1), (1, 9), 0).ravel()
        if p.std() < 1e-3:
            continue
        f = np.fft.rfft(p, 2 * h)
        c = np.fft.irfft(f * np.conj(f))[:200]
        alike[:len(c)] += c / c[0]
    if alike[0] <= 0:
        return 0.0
    alike /= alike[0]
    peaks = [i for i in range(16, 150) if alike[i] > 0.05 and alike[i] == alike[max(0, i - 6):i + 7].max()]
    most = max((alike[i] for i in peaks), default=0.0)
    return float(next((i for i in peaks if alike[i] > 0.6 * most), 0))


def _without_rings(on: np.ndarray, pitch: float, least: float = 2.0) -> np.ndarray:
    """Some writers put a ring around the number of a small carton. What stands in it counts, also where it touches the ring.
    `least`: how many times as high as the usual sign a ring is."""
    n, parts, stats, _ = cv2.connectedComponentsWithStats(on)
    usual = float(np.median([s[3] for s in stats[1:] if s[3] >= 0.16 * pitch] or [0.0]))
    out = on.copy()
    for i in range(1, n):
        x, y, w, h = stats[i, :4]
        if not (least * usual < h < 2.2 * pitch and 0.9 * h < w < 3 * pitch and x < 0.35 * on.shape[1]):
            continue
        ring = cv2.copyMakeBorder((parts[y:y + h, x:x + w] == i).astype(np.uint8), 2, 2, 2, 2, cv2.BORDER_CONSTANT)
        outlines, _ = cv2.findContours(cv2.morphologyEx(ring, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        full = np.zeros_like(ring)
        cv2.drawContours(full, outlines, -1, 1, cv2.FILLED)
        if full.sum() < 0.45 * w * h:                                   # nothing round is closed
            continue
        depth = cv2.distanceTransform(full, cv2.DIST_L2, 5)[2:-2, 2:-2]
        spot = out[y:y + h, x:x + w]
        rim = (parts[y:y + h, x:x + w] == i) & (depth < 0.13 * h)
        if least < 2 and not _something_in(np.where(rim, 0, spot) * (full[2:-2, 2:-2] > 0), h):
            continue
        spot[rim] = 0
    return out


def _something_in(rest: np.ndarray, high: int) -> bool:
    """Is a number left in this ring? Of a 28 written in one stroke, an 18 and a wide 8 only specks were left: they were the writing itself, and 128/134 was read as 11/34 (2 January 2027)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8))
    return any(stats[i, 3] > 0.25 * high for i in range(1, n))


def _kinds(parts: np.ndarray, stats: np.ndarray, pitch: float) -> tuple[list[int], list[int], list[int]]:
    """Strokes of signs, dots and dashes, and closing brackets."""
    every = [i for i in range(1, len(stats)) if stats[i, 4] >= 6]
    big = [i for i in every if stats[i, 3] >= 0.16 * pitch]
    usual = float(np.median([stats[i, 3] for i in big])) if big else 0.0
    strokes, brackets = [], []
    for i in big:
        x, y, w, h = stats[i, :4]
        tall = h > 1.6 * usual and w < 0.75 * h and x > 0.35 * parts.shape[1]
        (brackets if tall and _is_bracket(parts[y:y + h, x:x + w] == i) else strokes).append(i)
    column = _one_column(brackets, stats, pitch)
    return strokes + [i for i in brackets if i not in column], [i for i in every if stats[i, 3] < 0.16 * pitch], column


def _one_column(brackets: list[int], stats: np.ndarray, pitch: float) -> list[int]:
    """The brackets that stand below each other. Fewer than three, or tall signs here and there, are no brackets."""
    best: list[int] = []
    at = {i: (stats[i, 0] + stats[i, 2], stats[i, 1] + stats[i, 3] / 2) for i in brackets}
    for a in brackets:
        for b in brackets:
            if at[b][1] - at[a][1] < 2 * pitch or abs(at[b][0] - at[a][0]) > 0.25 * (at[b][1] - at[a][1]):
                continue
            lean = (at[b][0] - at[a][0]) / (at[b][1] - at[a][1])
            on = [i for i in brackets if abs(at[i][0] - at[a][0] - lean * (at[i][1] - at[a][1])) < 0.45 * pitch]
            best = max(best, on, key=len)
    return best if len(best) >= 3 else []


def _is_bracket(on: np.ndarray) -> bool:
    """A closing bracket is one thin stroke in nearly every row of points, and its ends do not reach further to the right than its middle."""
    h, w = on.shape
    thick = on.sum(1)
    ends = [int(np.flatnonzero(row).max()) for row in on if row.any()]
    k = max(1, h // 6)
    return float(np.median(thick)) < 0.45 * h and float((thick <= np.median(thick) + 2).mean()) > 0.6 and max(ends[:k]) <= max(ends) and np.median(ends[k:-k] or ends) >= 0.45 * w


def _ruled(g: Word, x: float, y: float, w: float, h: float, stats: np.ndarray) -> bool:
    """Does the sign touch the height of a line that somebody drew along the page total, and that hangs together with another digit of it?"""
    return any(c > 2 * d and a <= x and x + w <= a + c and y < b + d and b < y + h for a, b, c, d in (stats[i, :4] for i in g.strokes))


def _words(strokes: list[int], stats: np.ndarray, pitch: float) -> list[Word]:
    out: list[Word] = []
    last: dict[int, float] = {}
    for i in sorted(strokes, key=lambda i: stats[i, 0]):
        x, y, w, h = (float(v) for v in stats[i, :4])
        middle, best = y + h / 2, None
        for g in out:
            if not (x - g.x1 < 0.42 * pitch and (x + w > g.x1 - 0.2 * pitch or _ruled(g, x, y, w, h, stats))):
                continue
            if min(y + h, g.y1) - max(y, g.y0) > 0.45 * min(h, g.y1 - g.y0) and (best is None or abs(middle - last[id(g)]) < abs(middle - last[id(best)])):
                best = g
        if best is None:
            best = Word(x, x + w, y, y + h, [])
            out.append(best)
        best.x1 = max(best.x1, x + w)
        best.y0, best.y1 = min(best.y0, y), max(best.y1, y + h)
        best.strokes.append(i)
        last[id(best)] = middle
    for g in out:
        g.x, g.y = (g.x0 + g.x1) / 2, float(np.median([stats[i, 1] + stats[i, 3] / 2 for i in g.strokes]))
    return out


def _terms_of(x, y, shape: tuple[int, int]) -> np.ndarray:
    x, y = np.asarray(x, float) / shape[1] * 2 - 1, np.asarray(y, float) / shape[0] * 2 - 1
    return np.stack([np.ones_like(x), x, y, x * y, y * y], -1)


def _follow(words: list[Word], pitch: float, shape: tuple[int, int]) -> tuple[list[list[Word]], np.ndarray]:
    """The rows, and how rows climb in every part of the page: each round links the words with what the round before found."""
    slope, rows = np.zeros(5), []
    for _ in range(6):
        rows = []
        for word in sorted(words, key=lambda g: g.x0):
            best, least = None, NEAR * pitch
            for row in rows:
                before = row[-1]
                if word.x0 < before.x1 - 0.25 * pitch:
                    continue
                climb = float(_terms_of((word.x + before.x) / 2, (word.y + before.y) / 2, shape) @ slope)
                off = abs(word.y - before.y - climb * (word.x - before.x))
                if off < least:
                    best, least = row, off
            if best is None:
                rows.append([word])
            else:
                best.append(word)
        steps = [(a, b) for row in rows if len(row) > 2 for a, b in zip(row, row[1:]) if b.x - a.x > 0.5 * pitch]
        if len(steps) < 6:
            break
        at = _terms_of([(a.x + b.x) / 2 for a, b in steps], [(a.y + b.y) / 2 for a, b in steps], shape)
        climbs = np.array([(b.y - a.y) / (b.x - a.x) for a, b in steps])
        weight = np.array([min(b.x - a.x, 4 * pitch) / pitch for a, b in steps])
        keep = weight.copy()
        for _ in range(8):                                              # links that do not go with the others count less and less
            k = at * keep[:, None]
            slope = np.linalg.solve(at.T @ k + np.diag([0.05, 1, 1, 1, 1]), k.T @ climbs)
            keep = weight / (1 + ((at @ slope - climbs) / 0.03) ** 2)
    return rows, slope


def _height(row: list[Word], x: float, slope: np.ndarray, shape: tuple[int, int]) -> float:
    """Where the row runs at x; beyond its ends it goes on as the page climbs there."""
    end = row[0] if x < row[0].x else row[-1] if x > row[-1].x else None
    if end is None:
        return float(np.interp(x, [g.x for g in row], [g.y for g in row]))
    return end.y + float(_terms_of((x + end.x) / 2, end.y, shape) @ slope) * (x - end.x)


def _without_ticks(rows: list[list[Word]], slope: np.ndarray, shape: tuple[int, int], pitch: float) -> list[list[Word]]:
    """Some writers tick every number off. A tick between two rows that are next to each other is no row of its own: there is no room for one."""
    signs = lambda row: sum(len(g.strokes) for g in row)
    full = [row for row in rows if signs(row) > 4]

    def squeezed(row: list[Word]) -> bool:
        x, y = float(np.mean([g.x for g in row])), float(np.mean([g.y for g in row]))
        near = [_height(other, x, slope, shape) - y for other in full]
        above, below = max((n for n in near if n < 0), default=-np.inf), min((n for n in near if n >= 0), default=np.inf)
        return below - above < 1.5 * pitch
    text = lambda row: signs(row) > 3 or any(len(g.strokes) > 2 for g in row)           # "SEA" between two lines of the heading is a word, a tick has one stroke or two
    return [row for row in rows if text(row) or not squeezed(row)]


def _joined(rows: list[list[Word]], slope: np.ndarray, shape: tuple[int, int], pitch: float) -> list[list[Word]]:
    """Without parts of rows: words that stand a little too high or too low for their row, and fit into a gap of it or behind its end."""
    rows = sorted(rows, key=len)
    k = 0
    while k < len(rows):
        part, best, least = rows[k], None, 0.55 * pitch
        for row in rows[k + 1:]:
            if len(row) < 2 or any(min(a.x1, b.x1) - max(a.x0, b.x0) > 0.2 * pitch for a in part for b in row):
                continue
            off = float(np.median([abs(_height(row, g.x, slope, shape) - g.y) for g in part]))
            if off < least:
                best, least = row, off
        if best is None:
            k += 1
            continue
        best += part
        best.sort(key=lambda g: g.x)
        rows.pop(k)
        rows.sort(key=len)
        k = 0
    return rows


def _worth(rows: list[list[Word]], shape: tuple[int, int], pitch: float) -> list[list[Word]]:
    """Without specks and what lies at the edge of the paper, from top to bottom."""
    edge = 0.012 * shape[1]
    speck = lambda row: len(row) == 1 and len(row[0].strokes) == 1 and row[0].y1 - row[0].y0 < 0.25 * pitch and row[0].x1 - row[0].x0 < pitch
    out = [[g for g in row if g.x1 > edge and g.x0 < shape[1] - edge] for row in rows if not speck(row)]
    return sorted((row for row in out if row), key=lambda row: float(np.mean([g.y for g in row])))


def _without_sums(strokes: list[int], stats: np.ndarray, brackets: list[int], pitch: float) -> list[int]:
    """Some writers add up the lines of one size behind a bracket: 64, 30 } 94. The sums are no part of a carton line, and they stand between two rows.
    Where the weights begin is seen in the lines with a clear gap before them; without three such lines everything stays."""
    x, y, w, h = (stats[:, k].astype(float) for k in range(4))
    beside = {b: sorted((i for i in strokes if y[b] - 0.3 * pitch < y[i] + h[i] / 2 < y[b] + h[b] + 0.3 * pitch and x[i] + w[i] / 2 > x[b] + w[b] / 2), key=lambda i: x[i])
              for b in brackets}
    begins = []
    for after in beside.values():
        end = x[after[0]] if after else 0.0
        for i in after:
            if x[i] - end > 0.6 * pitch:
                begins.append(x[i])
                break
            end = max(end, x[i] + w[i])
            if end - x[after[0]] > 2 * pitch:
                break
    if len(begins) < 3:
        return strokes
    cut = float(np.median(begins)) - 0.3 * pitch
    sums = {i for after in beside.values() for i in after if x[i] + w[i] / 2 < cut}
    for after in beside.values():                                       # the page climbs, so the last digit of a sum may stand behind the cut: it goes with the digit before it
        end = None
        for i in after:
            if i in sums or end is not None and x[i] - end < 0.3 * pitch:
                sums.add(i)
                end = max(end or 0.0, x[i] + w[i])
            elif end is not None:
                break
    for b in brackets:                                                  # "62" once for two lines, halfway between them, belongs to neither
        if h[b] > 1.15 * pitch:
            before = [i for i in strokes if x[b] - 1.6 * pitch < x[i] + w[i] / 2 < x[b] + w[b] / 2 and y[b] - 0.1 * pitch < y[i] + h[i] / 2 < y[b] + 1.1 * h[b]]
            if before and all(abs(y[i] + h[i] / 2 - y[b] - h[b] / 2) < 0.22 * h[b] for i in before):
                sums.update(before)
    return [i for i in strokes if i not in sums]


def _divided(parts: np.ndarray, stats: np.ndarray, tall: list[int], rows: list[list[Word]], lines: list[np.ndarray], pitch: float) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Strokes that join two rows, cut halfway between them: each part is a stroke of its own. Also returned: stroke -> its row."""
    parts, stats, whose = parts.copy(), [*stats], {}
    for i in tall:
        x, y, w, h = (int(v) for v in stats[i][:4])
        ys, xs = np.nonzero(parts[y:y + h, x:x + w] == i)
        ys, xs = ys + y, xs + x
        off = np.stack([np.abs(line[xs] - ys) if row[0].x0 - 2.5 * pitch < x + w / 2 < row[-1].x1 + 2.5 * pitch else np.full(len(xs), np.inf) for line, row in zip(lines, rows)])
        near = off.argmin(0)
        points = np.bincount(near, minlength=len(rows))
        main = int(points.argmax())
        if not np.isfinite(off[main]).any():
            continue
        whose[i] = main
        for k in np.flatnonzero(points >= 0.25 * len(xs)):              # less than that is the tail of a 9
            if k != main:
                a, b = xs[near == k], ys[near == k]
                parts[b, a] = len(stats)
                whose[len(stats)] = int(k)
                stats.append(np.array([a.min(), b.min(), np.ptp(a) + 1, np.ptp(b) + 1, len(a)], stats[i].dtype))
        a, b = np.nonzero(parts[y:y + h, x:x + w] == i)
        stats[i] = np.array([x + b.min(), y + a.min(), np.ptp(b) + 1, np.ptp(a) + 1, len(a)], stats[i].dtype)
    return parts, np.array(stats), whose


def _unsure(rows: list[list[Word]], lines: list[np.ndarray], slope: np.ndarray, shape: tuple[int, int], high: float) -> set[int]:
    """Rows in which a word may belong to the row above or below. Every carton line has the same entries, so rows that never cross and never come close can be
    joined in one way only. `high`: the usual height of a digit. A word that jumps off its row by half the way to the next one is no proof either."""
    out: set[int] = set()
    for k, (a, b) in enumerate(zip(rows, rows[1:])):
        x0, x1 = int(max(a[0].x0, b[0].x0)), int(min(a[-1].x1, b[-1].x1, shape[1] - 1))
        if x1 > x0 and float((lines[k + 1][x0:x1 + 1] - lines[k][x0:x1 + 1]).min()) < 0.8 * high:
            out |= {k, k + 1}
    for k, row in enumerate(rows):
        for a, b in zip(row, row[1:]):
            off = abs(b.y - a.y - float(_terms_of((a.x + b.x) / 2, (a.y + b.y) / 2, shape) @ slope) * (b.x - a.x))
            for x in (min(int(a.x), shape[1] - 1), min(int(b.x), shape[1] - 1)):
                near = min((abs(float(lines[j][x] - lines[k][x])) for j in (k - 1, k + 1) if 0 <= j < len(rows) and rows[j][0].x0 <= x <= rows[j][-1].x1), default=np.inf)
                if off > 0.5 * near:
                    out.add(k)
    return out


def _on_lines(img: np.ndarray, flat: np.ndarray, parts: np.ndarray, stats: np.ndarray, rows: list[list[Word]], dots: list[int], tall: list[int], slope: np.ndarray,
              pitch: float) -> Page:
    """Every row cut out along its own line and put on a page with lines PITCH apart. Only its own strokes go with it."""
    h, w = parts.shape
    xs = np.arange(w, dtype=np.float32)
    lines = []
    for row in rows:                                                    # the height of the row at every x; beyond its ends it goes on as the page climbs there
        x, y = np.array([g.x for g in row]), np.array([g.y for g in row])
        line = np.interp(xs, x, y)
        for end, side in ((0, xs < x[0]), (-1, xs > x[-1])):
            line[side] = y[end] + float(_terms_of(x[end], y[end], (h, w)) @ slope) * (xs[side] - x[end])
        lines.append(line)
    parts, stats, whose = _divided(parts, stats, tall, rows, lines, pitch)
    owner = np.full(len(stats), -1)
    for i, k in whose.items():
        owner[i] = k
    for k, row in enumerate(rows):
        for g in row:
            owner[g.strokes] = k
    for i in dots:
        x, y = int(stats[i, 0] + stats[i, 2] / 2), stats[i, 1] + stats[i, 3] / 2
        near = [abs(line[min(x, w - 1)] - y) if row[0].x0 - 2.5 * pitch < x < row[-1].x1 + 2.5 * pitch else np.inf for line, row in zip(lines, rows)]
        if min(near) < 0.55 * pitch:
            owner[i] = int(np.argmin(near))
    digits = [stats[i, 3] for row in rows for g in row for i in g.strokes if stats[i, 2] < 1.5 * stats[i, 3]]
    usual = max(1.0, float(np.median(digits)))
    scale = DIGIT / usual
    left, right = max(0, int(min(row[0].x0 for row in rows) - pitch)), min(w, int(max(row[-1].x1 for row in rows) + pitch))
    wide, page, places = int((right - left) * scale), [], []
    across = np.arange(wide, dtype=np.float32) / scale + left
    down = (np.arange(PITCH, dtype=np.float32) - PITCH / 2) / scale
    of = owner[parts]
    for k, (row, line) in enumerate(zip(rows, lines)):
        level = np.interp(across, xs, line).astype(np.float32)
        x, y = np.broadcast_to(across, (PITCH, wide)).astype(np.float32), (level[None, :] + down[:, None]).astype(np.float32)
        own = cv2.dilate((of == k).astype(np.uint8), np.ones((3, 3), np.uint8)) & ((of == k) | (of < 0)).astype(np.uint8)
        alone = np.where(own[:, :, None] > 0, flat, 245).astype(np.uint8)
        page.append(cv2.remap(alone, x, y, cv2.INTER_CUBIC, borderValue=(245, 245, 245)))
        # What the person sees marked: all signs of the row, the small ones too, but no bracket that reaches into the next row and no edge of the paper.
        mine = [stats[i, :4] for i in np.nonzero(owner == k)[0] if stats[i, 3] < 2 * usual and 1 < stats[i, 0] and stats[i, 0] + stats[i, 2] < w - 1]
        mine = np.array(mine or [stats[i, :4] for g in row for i in g.strokes])
        (a, top), (b, bottom) = mine[:, :2].min(0) - 4, (mine[:, :2] + mine[:, 2:]).max(0) + 4
        a, top = max(0, int(a)), max(0, int(top))
        places.append((a, top, min(w, int(b)) - a, min(h, int(bottom)) - top))
    image = np.vstack([np.full((PITCH, wide, 3), 245, np.uint8), *page, np.full((PITCH, wide, 3), 245, np.uint8)])
    rules = [round((k + 0.87) * PITCH) for k in range(len(rows) + 2)]
    return Page(image, rules, round(0.25 * PITCH), 0, np.full(image.shape[:2], 255, np.uint8), 0, PITCH / scale, float(np.median(_paper(img))), (False, False), lined=False,
                shown=flat, places=places, unsure=_unsure(rows, lines, slope, (h, w), usual))
