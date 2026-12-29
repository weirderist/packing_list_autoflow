"""Straightened page -> one clean crop per written line. Every carton line sits between two ruled lines."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from .prepare import PITCH, Page, red_prints

FAINT, SURE = 0.28, 0.48      # share of the pen's usual darkness: a stroke may fade to FAINT but reaches SURE somewhere
PEN = 130                    # darkness of the pen after clean_ink


@dataclass(frozen=True)
class Look:
    """How the writing is taken out of the photo, and how a line is shown to the readers. A faint stroke that one look loses is there in another, which
    shows more dirt in return; and a sign that a reader takes for another one is often read right when it is a little narrower, wider or leans."""
    dark: int = 85              # this many percent of the writing are paler than what counts as the pen's darkness
    grow: float = 0.0           # share of the pen's darkness: strokes grow along what is at least so dark
    width: float = 1.0
    lean: float = 0.0           # how far the top goes to the left, as a share of the height
    level: bool = False         # the page total is freed of the bars that touch it and turned level by its own digits. Not in the first look: the
                                # readers learned from totals as they were cut out before, and read 3 of 45 worse this way, but 3 others only this way

    @property
    def cut(self) -> Look:
        """The look that cuts the same lines out of the photo."""
        return Look(self.dark, self.grow, level=self.level)


LOOKS = Look(), Look(60, 0.13, level=True), Look(40, level=True), Look(width=0.88), Look(width=1.12), Look(lean=0.18), Look(lean=-0.18)


def shown(crop: np.ndarray, look: Look) -> np.ndarray:
    h, w = crop.shape
    if look.width != 1:
        return cv2.resize(crop, (max(8, round(w * look.width)), h), interpolation=cv2.INTER_AREA if look.width < 1 else cv2.INTER_LINEAR)
    if look.lean:
        side = int(abs(look.lean) * h) + 1
        move = np.float32([[1, look.lean, side - look.lean * h / 2], [0, 1, 0]])
        return cv2.warpAffine(crop, move, (w + 2 * side, h), flags=cv2.INTER_LINEAR, borderValue=255)
    return crop


@dataclass
class Line:
    kind: str                           # "header", "carton", "total" (struck totals give more than one) or "note"
    box: tuple[int, int, int, int]      # x, y, width, height on Page.image
    crop: np.ndarray                    # gray, dark writing on white, only this line's strokes


def _once(shared: dict | None, name: str, make):
    """What is the same for every look at a page is worked out once."""
    if shared is None:
        return make()
    if name not in shared:
        shared[name] = make()
    return shared[name]


def _darkness(page: Page) -> tuple[np.ndarray, np.ndarray]:
    """How much darker than the paper every point is, and where the notebook's red print is."""
    red_channel = page.image[:, :, 2]       # red print is almost invisible here, blue and black ink are dark
    small = cv2.resize(red_channel, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    paper = cv2.resize(cv2.medianBlur(small, 21), (red_channel.shape[1], red_channel.shape[0]))
    ink = cv2.subtract(paper, red_channel)
    solid = 245 - np.minimum(red_channel, 245)
    ink = np.where(solid > 140, np.maximum(ink, solid), ink).astype(np.uint8)       # scribbled-over blobs stay solid
    pale, red = red_prints(page.image, 11, 18)      # also catches paper with a pink tint, so only its long lines are used
    pale = cv2.morphologyEx(pale, cv2.MORPH_OPEN, np.ones((PITCH // 2, 1), np.uint8)) | cv2.morphologyEx(
        pale, cv2.MORPH_OPEN, np.ones((1, PITCH), np.uint8))
    return ink, cv2.dilate(red | pale, np.ones((3, 3), np.uint8)) > 0


def _more(ink: np.ndarray, than: float) -> np.ndarray:
    """1 where whole numbers up to 255 are greater, otherwise 0."""
    return cv2.threshold(ink, math.floor(than), 1, cv2.THRESH_BINARY)[1]


def clean_ink(page: Page, look: Look = LOOKS[0], shared: dict | None = None) -> np.ndarray:
    """Darkness of the writing (0 = paper, about PEN = pen) with red print, ruled lines and shadows taken out."""
    ink, red = _once(shared, "darkness", lambda: _darkness(page))
    writing = ink[page.red_y + PITCH // 2:]
    writing = writing[writing > 40]
    pen = float(np.percentile(writing, look.dark)) if len(writing) else PEN
    ink = cv2.convertScaleAbs(ink, alpha=PEN / max(pen, 50))
    ink[red & (ink < 0.6 * PEN)] = 0
    ink = _without_rules(_without_uprights(ink), page.rules)
    ink[page.seen == 0] = 0
    return ink


def _without_uprights(ink: np.ndarray) -> np.ndarray:
    """Takes out long upright lines: the margin line and the edge of the page."""
    joined = cv2.morphologyEx(_more(ink, 0.2 * PEN), cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))
    joined = cv2.dilate(joined, np.ones((1, 5), np.uint8))      # the line may lean a little
    long = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((int(1.5 * PITCH), 1), np.uint8))
    long = cv2.dilate(long, np.ones((1, 5), np.uint8))
    out = ink.copy()
    out[(long > 0) & (ink < math.ceil(0.95 * PEN))] = 0
    return out


def _without_rules(ink: np.ndarray, rules: list[int]) -> np.ndarray:
    """Takes the ruled lines out but leaves pen strokes that cross or touch them."""
    h, w = ink.shape
    out = ink.copy()
    zone = np.zeros_like(ink)
    cols = np.arange(w)
    for y0 in rules:
        if y0 < 16 or y0 > h - 17:
            continue
        band = ink[y0 - 16:y0 + 17].astype(np.float32)
        smooth = cv2.blur(cv2.erode(band, np.ones((1, 9), np.uint8)), (81, 1))[6:27]
        at = smooth.argmax(0).astype(np.float32)
        at = np.round(cv2.blur(at.reshape(1, -1), (41, 1)).ravel()).astype(int) + 6       # row of the line in band
        rows = np.arange(-4, 5)[:, None] + at
        values = band[rows, cols]
        # The usual darkness of the empty line, row by row, so a pen stroke along it still sticks out.
        wide = np.lib.stride_tricks.sliding_window_view(np.pad(values, ((0, 0), (120, 120)), mode="edge"), 241, axis=1)[:, :w:16]
        level = np.partition(wide, 84, axis=2)[:, :, 84].astype(float).repeat(16, axis=1)[:, :w]         # percentile 35 of 241
        pen = np.maximum(level * 1.35, level + 0.16 * PEN)
        over = np.minimum(band[at - 6, cols], band[at - 5, cols]) > 0.4 * PEN
        under = np.minimum(band[at + 6, cols], band[at + 5, cols]) > 0.4 * PEN
        crosses = cv2.dilate((over | under).astype(np.uint8).reshape(1, -1), np.ones((1, 3), np.uint8)).ravel() > 0
        left = np.where(crosses | (values > pen), values, 0)
        # Runs longer than any digit are pieces of the line that were darker than the rest.
        runs = cv2.morphologyEx((left > FAINT * PEN).astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, int(0.65 * PITCH)), np.uint8))
        left[(runs > 0) & ~crosses & (left < 0.85 * PEN)] = 0
        out[rows + y0 - 16, cols] = left
        zone[rows + y0 - 16, cols] = 1
    # What is left inside a line and touches no writing outside it is dirt of the line itself.
    on = _more(out, FAINT * PEN)
    n, labels = cv2.connectedComponents(on)
    at = np.flatnonzero(on.view(bool))
    own = labels.ravel()[at]
    outside = np.bincount(own[zone.ravel()[at] == 0], minlength=n)
    out.ravel()[at[outside[own] < 5]] = 0
    return out


def _side(part: np.ndarray, top: np.ndarray, under: np.ndarray, u: int, y0: int, near: float, end: float) -> tuple[float, float, float]:
    """The upright of a frame between `near` and `end` of its bars: how much of the way from bar to bar has ink, and its x at both bars. Of the straight lines that are all ink the
    one nearest to `end`, or else the one with the most ink."""
    thick = cv2.dilate(part, np.ones((1, 3), np.uint8))
    a = np.arange(int(min(near, end)), int(max(near, end)) + 1, 2)
    lean = np.arange(-int(0.35 * PITCH), int(0.35 * PITCH) + 1, 2)
    a, b = (v.ravel() for v in np.meshgrid(a, lean, indexing="ij"))
    b = a + b
    steps = np.linspace(0.08, 0.92, 30)[:, None]
    xs = np.round(a + (b - a) * steps).astype(int) - u
    y_top = np.polyval(top, a)
    ys = np.round(y_top + (np.polyval(under, b) - y_top) * steps).astype(int) - y0
    inside = (xs >= 0) & (xs < part.shape[1]) & (ys >= 0) & (ys < part.shape[0])
    score = np.where(inside, thick[np.clip(ys, 0, part.shape[0] - 1), np.clip(xs, 0, part.shape[1] - 1)], 0).mean(0)
    if not len(score):
        return 0.0, end, end
    sure = np.flatnonzero(score >= min(0.9, score.max()))
    far = np.abs((a + b)[sure] / 2 - end)
    k = int(sure[np.lexsort((-score[sure], np.round(far / 4)))[0]])
    return float(score[k]), float(a[k]), float(b[k])


def _frames(ink: np.ndarray, left: float) -> np.ndarray | None:
    """Some makers draw a frame around the numbers of every small carton. Its uprights were read as a 1 or a slash, 06-06 as 06-061, and then the lines beside it were asked too (28 December
    2026). A frame is a bar above and a bar below, about as long as each other, with an upright at one end at least that reaches from bar to bar. No digit is as high as that. Only at the
    left of the page (`left`), where the carton numbers stand: a total between two bars has no uprights. The points of all frames, None when there is none."""
    w = int(min(left, ink.shape[1]))
    on = _more(ink[:, :w], FAINT * PEN)
    joined = cv2.morphologyEx(cv2.dilate(on, np.ones((5, 1), np.uint8)), cv2.MORPH_CLOSE, np.ones((1, 15), np.uint8))
    long = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((1, int(1.5 * PITCH)), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(long, connectivity=8)
    flat = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((1, int(0.45 * PITCH)), np.uint8))       # longer than any stroke at the foot or the head of a digit
    bars = []
    for i in range(1, n):
        x, y, a, b = (int(v) for v in stats[i, :4])
        if a < 5 * PITCH and b < 0.5 * PITCH:
            ys, xs = np.nonzero(labels[y:y + b, x:x + a] == i)
            line = np.polyfit(xs + x, ys + y, 1)
            for _ in range(2):                                          # the rest of a bar that the pen left out for a moment
                u, v = max(0, x - int(1.5 * PITCH)), min(w, x + a + int(1.5 * PITCH))
                ys, xs = np.nonzero(flat[max(0, y - PITCH // 2):y + b + PITCH // 2, u:v])
                ys, xs = ys + max(0, y - PITCH // 2), xs + u
                near = np.abs(ys - np.polyval(line, xs)) < 0.2 * PITCH
                if near.sum() < 20 or not 1.5 * PITCH < np.ptp(xs[near]) < 4.5 * PITCH:
                    break
                line, x, a = np.polyfit(xs[near], ys[near], 1), int(xs[near].min()), int(np.ptp(xs[near])) + 1
            at = np.arange(x, x + a)
            on_bar = np.clip(np.round(np.polyval(line, at)).astype(int)[:, None] + np.arange(-4, 5), 0, ink.shape[0] - 1)
            if a < 5 * PITCH and abs(line[0]) < 0.12 and np.median(ink[on_bar, at[:, None]].max(1)) > 0.5 * PEN:          # drawn with the pen, not what is left of a ruled line
                bars.append((x, x + a, line))
    out = None
    for x0, x1, top in bars:
        for u0, u1, under in bars:
            a, b = max(x0, u0), min(x1, u1)
            middle = (a + b) / 2
            high = float(np.polyval(under, middle) - np.polyval(top, middle))
            if not 0.6 * PITCH < high < 1.35 * PITCH or b - a < 0.6 * max(x1 - x0, u1 - u0):
                continue
            y0, y1 = int(np.polyval(top, middle) - 0.3 * PITCH), int(np.polyval(under, middle) + 0.3 * PITCH)
            u, v = max(0, min(x0, u0) - int(0.4 * PITCH)), min(w, max(x1, u1) + int(0.4 * PITCH))
            if y0 < 0 or y1 > ink.shape[0]:
                continue
            part = on[y0:y1, u:v]
            left_side = _side(part, top, under, u, y0, middle - 0.6 * PITCH, min(x0, u0) - 0.35 * PITCH)
            right_side = _side(part, top, under, u, y0, middle + 0.6 * PITCH, max(x1, u1) + 0.35 * PITCH)
            if max(left_side[0], right_side[0]) < 0.9:
                continue
            rows, cols = np.arange(y0, y1)[:, None], np.arange(u, v)
            bars_at = (cv2.dilate(flat[y0:y1, u:v], np.ones((3, 9), np.uint8)) > 0) & (np.minimum(np.abs(rows - np.polyval(top, cols)), np.abs(rows - np.polyval(under, cols))) < 0.09 * PITCH)
            foot = cv2.dilate(cv2.morphologyEx(part, cv2.MORPH_OPEN, np.ones((int(0.2 * PITCH), 1), np.uint8)), np.ones((1, 3), np.uint8)) > 0       # a digit that touches a bar keeps its foot
            gone = bars_at & ~foot
            for sure, at_top, at_foot in (left_side, right_side):
                if sure >= 0.9:
                    y_top, y_foot = np.polyval(top, at_top), np.polyval(under, at_foot)
                    x_at = at_top + (rows - y_top) * (at_foot - at_top) / (y_foot - y_top)
                    gone |= (np.abs(cols - x_at) < 0.075 * PITCH) & (rows > y_top - 0.08 * PITCH) & (rows < y_foot + 0.08 * PITCH)
                    gone |= bars_at & (np.abs(cols - x_at) < 0.2 * PITCH)
            # What is left of an upright that does not reach both bars: "(" or "/" before the first digit, or a hook behind the last. The outermost stroke, and it stands alone.
            m, own, box, _ = cv2.connectedComponentsWithStats((part.view(bool) & ~gone & (rows > np.polyval(top, cols)) & (rows < np.polyval(under, cols) + 0.05 * PITCH)).astype(np.uint8), connectivity=8)
            real = [k for k in range(1, m) if box[k, 3] > 0.3 * PITCH]
            for (sure, _, _), end, way in ((left_side, min(x0, u0), 1), (right_side, max(x1, u1), -1)):
                if sure < 0.9 and len(real) > 2:
                    k = min(real, key=lambda k: way * (2 * box[k, 0] + box[k, 2]))
                    if abs(box[k, 0] + box[k, 2] / 2 + u - end) < 0.4 * PITCH and box[k, 2] < 0.4 * PITCH and box[k, 3] > 0.5 * high and box[k, 4] < 9 * np.hypot(box[k, 2], box[k, 3]):
                        gone |= cv2.dilate((own == k).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            # "06-06" stands in a frame: four digits, two of which may touch. A single digit between two leftover pieces of ruled line is no frame.
            m, _, box, _ = cv2.connectedComponentsWithStats((part.view(bool) & ~gone & (rows > np.polyval(top, cols)) & (rows < np.polyval(under, cols))).astype(np.uint8), connectivity=8)
            at_left, at_right = max(min(x0, u0), left_side[1] if left_side[0] >= 0.9 else 0) - u, (min(max(x1, u1), right_side[1]) if right_side[0] >= 0.9 else max(x1, u1)) - u
            digits = sum(box[k, 3] > 0.25 * PITCH and at_left < box[k, 0] + box[k, 2] / 2 < at_right for k in range(1, m))
            if digits < 3 or at_right - at_left < 1.8 * PITCH:
                continue
            if out is None:
                out = np.zeros(ink.shape, bool)
            out[y0:y1, u:v] |= gone
    return out


def _strokes(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Connected pen strokes: label image, stats (x, y, w, h, area), middle y, and which ones are real ink."""
    on = _more(ink, FAINT * PEN)
    n, labels, stats, centroid = cv2.connectedComponentsWithStats(on, connectivity=8)
    # Words tied together by a leftover piece of ruled line: take the piece out and look again.
    tied = np.zeros(n, bool)
    for i in np.flatnonzero(stats[:, 2] > 1.2 * PITCH):
        tied[i] = i > 0 and not _is_bar(labels, stats, i)
    if tied.any():
        runs = cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((1, int(0.65 * PITCH)), np.uint8))
        at = np.flatnonzero(runs.view(bool))
        at = at[tied[labels.ravel()[at]]]
        if len(at):
            ink.ravel()[at] = 0
            n, labels, stats, centroid = cv2.connectedComponentsWithStats(_more(ink, FAINT * PEN), connectivity=8)
    good = (np.bincount(labels[_more(ink, SURE * PEN).view(bool)], minlength=n) > 0) & (stats[:, 4] >= 12)
    good[0] = False
    middle = np.where(stats[:, 2] > 1.2 * PITCH, centroid[:, 1], stats[:, 1] + stats[:, 3] / 2)
    return labels, stats, middle, good


def _redness(page: Page) -> np.ndarray:
    """How much redder than the paper around it every point is."""
    red = page.image[:, :, 2].astype(np.int16) - page.image[:, :, 0]
    paper = cv2.medianBlur(np.clip(red + 128, 0, 255).astype(np.uint8), 41).astype(np.int16) - 128
    return (red - paper).astype(np.float32)


def _margin_line(red: np.ndarray, top: int) -> tuple[int, float] | None:
    """Where the red margin line starts and how it leans, or None when there is hardly any red."""
    ys, xs = np.nonzero(cv2.blur(red, (3, 9))[top:, :int(0.45 * red.shape[1])] > 8)
    if len(ys) < PITCH:
        return None
    best = (0, 0, 0.0)
    for slope in np.arange(-0.1, 0.101, 0.005):
        count = np.bincount(np.maximum(xs - slope * (ys + top) + 200, 0).astype(int))
        best = max(best, (int(count.max()), int(count.argmax()) - 200, float(slope)))
    return best[1:]


def _margin_scraps(page: Page, labels: np.ndarray, stats: np.ndarray, good: np.ndarray, shared: dict | None = None) -> list[int]:
    """What is left of the red margin line looks like a 1 before the carton number. A real 1 has the colour of the pen,
    so only narrow upright strokes on the line that are clearly redder than the pen of this page are named."""
    red = _once(shared, "redness", lambda: _redness(page))
    line = _once(shared, "margin line", lambda: _margin_line(red, page.red_y + PITCH // 4))
    if line is None:
        return []
    x0, slope = line

    def colour(i: int) -> float:
        x, y, a, b = stats[i, :4]
        return float(red[y:y + b, x:x + a][labels[y:y + b, x:x + a] == i].mean())

    x, y, a, b = stats[:, :4].T
    writing = np.flatnonzero(good & (y > page.red_y) & (b > 0.3 * PITCH) & (a > 0.2 * PITCH))
    if len(writing) < 10:
        return []
    pen = float(np.median([colour(i) for i in writing[::max(1, len(writing) // 60)]]))
    on_line = np.abs(x + a / 2 - x0 - slope * (y + b / 2)) < 0.35 * PITCH
    short = (a < 0.16 * PITCH) & (b > 0.12 * PITCH) & (b > 2 * a)
    long = (b > 1.2 * PITCH) & (a < 0.15 * b + 0.16 * PITCH)              # a piece through several rows may lean
    upright = good & on_line & (y > page.red_y) & (short | long)
    return [i for i in np.flatnonzero(upright) if colour(i) > min(5.0, pen / 2 + 2)]


def _without_braces(labels: np.ndarray, stats: np.ndarray, centre: np.ndarray, good: np.ndarray, top: float, left: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The strokes without braces and what stands behind them. Where a brace touches the last digit before it, 60, only the brace goes."""
    braces, behind = _braces(stats, centre, good, top, left)
    if not braces:
        return labels, stats, centre, good
    good = good.copy()
    usual = float(np.median(stats[braces, 2]))
    for i in braces:
        x, y, w, h = (int(v) for v in stats[i, :4])
        if w > 1.4 * usual:
            part = labels[y:y + h, x:x + w - int(usual)]
            ys, xs = np.nonzero(part == i)
            if len(ys) >= 12:
                part[ys, xs] = len(stats)
                box = [x + xs.min(), y + ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, len(ys)]
                stats, centre, good = np.vstack([stats, np.array([box], stats.dtype)]), np.append(centre, box[1] + box[3] / 2), np.append(good, True)
    good[braces + behind] = False
    return labels, stats, centre, good


def _braces(stats: np.ndarray, centre: np.ndarray, good: np.ndarray, top: float, left: float) -> tuple[list[int], list[int]]:
    """Some makers put a brace behind the totals of two lines, "96 }" and "13 }", and what they make together behind it: 109. The brace was read as one more digit, and the
    sum as a part of one of the lines. The strokes of the braces and of these sums, when at least two braces stand below each other: one tall stroke may be anything."""
    tall = [i for i in np.flatnonzero(good) if stats[i, 1] > top and stats[i, 0] > left and 1.15 * PITCH < stats[i, 3] < 2.7 * PITCH and 0.25 * PITCH < stats[i, 2] < 1.1 * PITCH
            and stats[i, 4] < 0.4 * stats[i, 2] * stats[i, 3]]
    found = [i for i in tall if any(j != i and abs(stats[i, 0] + stats[i, 2] - stats[j, 0] - stats[j, 2]) < 0.8 * PITCH and abs(stats[i, 1] - stats[j, 1]) > PITCH for j in tall)]
    out = []
    for i in found:
        x, y, w, h = stats[i, :4]
        end = x + w
        inside = [k for k in np.flatnonzero(good) if k != i and stats[k, 0] > x + 0.4 * w and y < centre[k] < y + h and stats[k, 3] < PITCH]
        for k in sorted(inside, key=lambda k: stats[k, 0]):
            if stats[k, 0] - end > 0.5 * PITCH or stats[k, 0] + stats[k, 2] > x + w + 2 * PITCH:
                break
            out.append(int(k))
            end = max(end, stats[k, 0] + stats[k, 2])
    return [int(i) for i in found], out


def _is_bar(labels: np.ndarray, stats: np.ndarray, i: int) -> bool:
    """A long stroke, as drawn over and under the page total: at nearly every x it is only a pen's width high."""
    x, y, w, h, area = stats[i]
    if w < 1.15 * PITCH or h > 1.2 * w or area > 9 * np.hypot(w, h):
        return False
    part = labels[y:y + h, x:x + w] == i
    height = h - part[::-1].argmax(0) - part.argmax(0)
    return float(np.percentile(height, 85)) < 0.2 * PITCH and height.max() < 0.4 * PITCH      # a digit on it: not only a bar


def _touched_bar(part: np.ndarray) -> tuple[np.ndarray, float] | None:
    """The bar over a page total that touches a digit or the tail of the line above it, and so was not seen as one: its points in the stroke, and its
    slope in degrees. None when the stroke has no long thin run."""
    h, w = part.shape
    if w < 1.5 * PITCH:
        return None
    top = part.argmax(0)
    height = h - part[::-1].argmax(0) - top
    runs, start = [], None
    for x, thin in enumerate([*(height < 0.2 * PITCH), False]):
        if thin and start is None:
            start = x
        elif not thin and start is not None:
            runs.append((x - start, start))
            start = None
    long, x0 = max(runs, default=(0, 0))
    if long < 1.15 * PITCH:
        return None
    xs, middle = np.arange(x0, x0 + long), (top + height / 2)[x0:x0 + long]
    line = np.polyfit(xs, middle, 1)
    if np.abs(np.polyval(line, xs) - middle).max() > 0.25 * PITCH:
        return None                         # bent: the long tail of a digit
    ys = np.arange(h)[:, None]
    bar = part & (np.abs(ys - np.polyval(line, np.arange(w))) < 0.12 * PITCH)
    bar[:, x0:x0 + long] = part[:, x0:x0 + long]
    return bar, float(np.degrees(np.arctan(line[0])))


def _is_straight(labels: np.ndarray, stats: np.ndarray, i: int) -> bool:
    """One straight pen stroke in any direction."""
    x, y, w, h, _ = stats[i]
    points = cv2.findNonZero((labels[y:y + h, x:x + w] == i).astype(np.uint8))
    return min(cv2.minAreaRect(points)[1]) < 0.17 * PITCH


Window = "tuple[int, int, int, int]"          # left, top, right, bottom


def _grown(ink: np.ndarray, mask: np.ndarray, x0: int, y0: int, least: float, room: Window) -> tuple[np.ndarray, int, int]:
    """The strokes of the mask with their faint ends, at most 6 points further, but never along what is left of a ruled line, nor out of the `room`. Also
    where the new mask begins."""
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if len(ys) == 0:
        return mask, x0, y0
    around = lambda by: (max(room[0], x0 + int(xs[0]) - by), max(room[1], y0 + int(ys[0]) - by), min(room[2], x0 + int(xs[-1]) + 1 + by), min(room[3], y0 + int(ys[-1]) + 1 + by))
    a, t, b, e = around(6)
    out = np.zeros((e - t, b - a), np.uint8)
    out[y0 + ys[0] - t:y0 + ys[-1] + 1 - t, x0 + xs[0] - a:x0 + xs[-1] + 1 - a] = mask[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    A, T, B, E = around(6 + 26)                                          # what a ruled line is shows only in a piece as wide as this
    there = _more(ink[T:E, A:B], least * PEN)
    flat = cv2.morphologyEx(there, cv2.MORPH_OPEN, np.ones((1, 26), np.uint8)) & ~cv2.morphologyEx(there, cv2.MORPH_OPEN, np.ones((9, 1), np.uint8))
    there &= ~flat & 1
    there = there[t - T:e - T, a - A:b - A]
    for _ in range(6):
        out = out | cv2.dilate(out, np.ones((3, 3), np.uint8)) & there
    return out, a, t


def _around(stats: np.ndarray, which: Sequence[int] | np.ndarray) -> Window:
    """The smallest window with these strokes in it."""
    x, y, w, h = stats[which, :4].T
    return int(x.min()), int(y.min()), int((x + w).max()), int((y + h).max())


def _crop(ink: np.ndarray, mask: np.ndarray, x0: int, y0: int, angle: float = 0.0, grow: float = 0.0,
          room: Window | None = None) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Tight box and gray crop of the masked strokes. mask covers the page from (x0, y0). `room`: the part of the page that the strokes may grow in, the
    mask when it is not given."""
    if grow:
        mask, x0, y0 = _grown(ink, mask, x0, y0, grow, room or (x0, y0, x0 + mask.shape[1], y0 + mask.shape[0]))
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if len(ys) == 0:
        return None
    t, b, l, r = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
    soft = cv2.dilate(mask[t:b, l:r].astype(np.uint8), np.ones((3, 3), np.uint8))
    part = ink[y0 + t:y0 + b, x0 + l:x0 + r].astype(np.float32) * soft
    crop = 255 - np.clip(part * 1.5, 0, 255).astype(np.uint8)
    crop = cv2.copyMakeBorder(crop, 5, 5, 8, 8, cv2.BORDER_CONSTANT, value=255)
    if abs(angle) > 3:
        h, w = crop.shape
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        W, H = (int(abs(m[0, 0]) * w + abs(m[0, 1]) * h), int(abs(m[0, 1]) * w + abs(m[0, 0]) * h))
        m[:, 2] += (W - w) / 2, (H - h) / 2
        crop = cv2.warpAffine(crop, m, (W, H), flags=cv2.INTER_CUBIC, borderValue=255)
        dark = crop < 200
        ys, xs = np.flatnonzero(dark.any(1)), np.flatnonzero(dark.any(0))
        if len(ys):
            crop = crop[max(0, ys[0] - 5):ys[-1] + 6, max(0, xs[0] - 8):xs[-1] + 9]
    return (int(x0 + l), int(y0 + t), int(r - l), int(b - t)), crop


def _bands(page: Page) -> np.ndarray:
    """Lower edge of each writing band below the red line; a line of writing sits on or a little over its ruled line."""
    rules = [y for y in page.rules if y > page.red_y + 0.45 * PITCH]
    return np.array(rules + [page.image.shape[0]], np.float32) + 0.13 * PITCH


def find_lines(page: Page) -> list[Line]:
    """All written lines in reading order: header lines, carton lines, page total."""
    return [line for line in find_all(page) if line.kind != "note"]


def find_all(page: Page, look: Look = LOOKS[0], shared: dict | None = None) -> list[Line]:
    """The same with the notes: words below the table on the left, such as a ship mode or CORRECTIONS. All below the table is in reading order.
    `shared`: an empty dict, given again with every look at the same page, saves work. The first look leaves there where a carton line may be "missed"."""
    ink = clean_ink(page, look, shared)
    # Found in the plain look only: in the fainter ones the rests of the ruled lines look like bars.
    frames = _once(shared, "frames", lambda: _frames(ink if look == LOOKS[0] else clean_ink(page, LOOKS[0], shared), page.margin_x + 1.5 * PITCH if page.margin_x else 0.3 * page.image.shape[1]))
    if frames is not None:
        ink = np.where(frames, 0, ink).astype(ink.dtype)
    labels, stats, centre, good = _strokes(ink)
    good[_margin_scraps(page, labels, stats, good, shared)] = False
    labels, stats, centre, good = _without_braces(labels, stats, centre, good, page.red_y, page.margin_x + 5 * PITCH)
    lower = _bands(page)
    upper = np.concatenate([[page.red_y + 0.05 * PITCH], lower[:-1]])
    ids = np.flatnonzero(good)
    bar = np.zeros(len(stats), bool)
    for i in np.flatnonzero(good & (stats[:, 2] >= 1.15 * PITCH)):
        bar[i] = _is_bar(labels, stats, i)
    good &= centre > page.red_y - 3.7 * PITCH           # the table above the page
    row = np.searchsorted(lower, centre)
    row[centre < upper[0]] = -1
    row[~good] = -2

    _settle_borderline(row, ids, stats, centre, lower)

    big = [i for i in ids if stats[i, 3] > 0.2 * PITCH and row[i] >= 0]
    if not big:
        return _header(ink, labels, stats, good, page.image.shape[0], look.grow)
    left, right = np.percentile(stats[big, 0], 2), np.percentile(stats[big, 0] + stats[big, 2], 98)
    texts: list[list[int]] = [[] for _ in lower]
    for i, k in zip(ids.tolist(), row[ids].tolist()):
        if 0 <= k < len(texts) and not bar[i]:
            texts[k].append(i)
    full = [_full_width(t, stats, left, right) for t in texts]
    cartons = _longest_run(full, [_nearly_empty(t, stats) for t in texts])
    if not cartons:
        return _header(ink, labels, stats, good, page.image.shape[0], look.grow)

    # "TOTAL = 558" below the table, with scraps of the other page or of a shadow beside it, spans the page too. But its writing does not.
    wide = {k: _written(texts[k], stats) for k in range(len(full)) if full[k]}
    usual, end = (float(np.median([wide[k][n] for k in cartons if k in wide])) for n in (0, 1))
    short = lambda k: full[k] and wide[k][0] < 0.6 * usual and wide[k][1] < end - 2.5 * PITCH          # narrow, and nothing where the weights stand
    while len(cartons) > 1 and short(cartons[-1]):
        cartons = cartons[:-1]
        while len(cartons) > 1 and not full[cartons[-1]]:
            cartons = cartons[:-1]
    first, last = cartons[0], cartons[-1]
    later = [k for k in range(last + 1, len(full)) if full[k] and not short(k)]          # lines written again under CORRECTIONS
    out = _header(ink, labels, stats, good & (row < first), int(upper[first]), look.grow)
    below: list[Line] = []
    ticks = _ticks({k: texts[k] for k in cartons + later}, stats, page.margin_x)
    tall = [i for i in ids if stats[i, 3] > 1.15 * PITCH and not bar[i]]
    for k in cartons + later:
        y0, y1 = max(0, int(upper[k] - 0.6 * PITCH)), min(ink.shape[0], int(lower[k] + 0.5 * PITCH))
        part = labels[y0:y1]
        own = (row == k) & ~bar
        gone = {*_loose_ends(np.flatnonzero(own), stats), *ticks.get(k, ())}
        own[[*gone]] = False
        mask = own[part]
        for i in tall:                      # strokes of two lines that touch: cut them at the ruled line
            if i not in gone and stats[i, 1] < y1 and stats[i, 1] + stats[i, 3] > y0:
                same = part == i
                mask[same] = False
                a, b = max(0, int(upper[k]) - y0), int(lower[k]) - y0
                mask[a:b] |= same[a:b]
        got = _crop(ink, mask, 0, y0, grow=look.grow)
        if got:
            (out if k <= last else below).append(Line("carton", *got))
    below += _totals(ink, labels, stats, ids, row, bar, last, later, look)
    if shared is not None and look == LOOKS[0]:
        shared["missed"] = _missed(texts, stats, usual, last, later, below, upper, lower)
    return out + sorted(below, key=lambda line: line.box[1] + line.box[3] / 2)


def _missed(texts: list[list[int]], stats: np.ndarray, usual: float, last: int, later: list[int], below: list[Line], upper: np.ndarray,
            lower: np.ndarray) -> list[tuple[float, float]]:
    """Top and bottom of the rows between the table and the page total, or the page's end without one, that hold as much writing as half a carton line: the last
    line of the table may be there and was not found. No carton number follows it, so only the page total shows that it is missing. On 40 real sheets no
    row is like that, and always the last line is when it is hidden from _longest_run()."""
    end = max((int(np.searchsorted(lower, line.box[1] + line.box[3] / 2)) for line in below if line.kind == "total"), default=len(texts))
    return [(float(upper[k]), float(lower[k])) for k in range(last + 1, min(end, len(texts))) if k not in later
            and sum(int(stats[i, 3] > 0.25 * PITCH) for i in texts[k]) >= 5 and _written(texts[k], stats)[0] >= 0.5 * usual]


def _settle_borderline(row: np.ndarray, ids: np.ndarray, stats: np.ndarray, centre: np.ndarray, lower: np.ndarray) -> None:
    """Writing often sinks onto the ruled line near the page edge. A stroke close to the border of two bands joins
    the line whose nearest digits are level with it."""
    sure, unsure = [], []
    tall, level, rows = stats[:, 3].tolist(), centre.tolist(), row.tolist()
    nearest = np.abs(lower - centre[ids][:, None])
    for i, gap in zip(ids.tolist(), nearest.min(1).tolist()):
        (unsure if gap < 0.25 * PITCH and tall[i] < 0.9 * PITCH else sure).append(i)
    closest_row = dict(zip(ids.tolist(), nearest.argmin(1).tolist()))
    x = (stats[:, 0] + stats[:, 2] / 2).tolist()
    in_row: dict[int, list[int]] = {}
    for i in sure:
        if 0.25 * PITCH < tall[i] < 1.1 * PITCH:
            in_row.setdefault(rows[i], []).append(i)
    for i in sorted(unsure, key=lambda i: x[i]):
        k = closest_row[i]
        gap = {}
        for r in (k, k + 1):
            closest = sorted([j for j in in_row.get(r, ()) if abs(x[j] - x[i]) < 2 * PITCH], key=lambda j: abs(x[j] - x[i]))[:2]
            if closest:
                gap[r] = abs(level[i] - sum(level[j] for j in closest) / len(closest))
        if gap:
            r = min(gap, key=gap.get)
            if gap[r] < 0.6 * PITCH:
                row[i] = r
                if tall[i] > 0.25 * PITCH:
                    in_row.setdefault(r, []).append(i)


def _ticks(texts: dict[int, list[int]], stats: np.ndarray, margin: int) -> dict[int, list[int]]:
    """Marks beside the carton numbers: the makers tick cartons off, or count them. They stand left of the red margin line, or, where that is not
    seen, left of where the other lines begin. The numbers above and below prove a carton number, so a digit taken for a mark can never pass."""
    groups = {}
    for k, ids in texts.items():
        groups[k] = []
        for i in sorted(ids, key=lambda i: stats[i, 0]):
            x, end = int(stats[i, 0]), int(stats[i, 0] + stats[i, 2])
            if groups[k] and x - groups[k][-1][1] < 0.3 * PITCH:
                groups[k][-1][1] = max(end, groups[k][-1][1])
                groups[k][-1][2].append(i)
            else:
                groups[k].append([x, end, [i]])
    if not groups:
        return {}
    usual = float(np.median([g[0][0] for g in groups.values() if g]))
    out = {}
    for k, g in groups.items():
        if len(g) < 4 or g[0][1] - g[0][0] > PITCH:
            continue
        (x, end, ids), after = g[0], g[1][0]
        if end < margin + 0.1 * PITCH and after > margin - 0.35 * PITCH if margin else x < usual - 0.8 * PITCH and abs(after - usual) < PITCH < after - end:
            out[k] = ids
    return out if len(out) <= 0.7 * len(groups) else {}             # nearly every line: then this hand writes there


def _loose_ends(ids: np.ndarray, stats: np.ndarray) -> list[int]:
    """Flat scraps before the first and after the last digit: leftovers of ruled lines, never part of a number."""
    out = []
    for order in (sorted(ids, key=lambda i: stats[i, 0]), sorted(ids, key=lambda i: -stats[i, 0] - stats[i, 2])):
        for i in order:
            w, h = stats[i, 2:4]
            if h > 0.22 * PITCH or (h > 0.1 * PITCH and w < 2.5 * h):       # squashed last zeros are only 13 px high
                break
            out.append(i)
    return out


def _longest_run(full: list[bool], empty: list[bool]) -> list[int]:
    """The longest block of full lines; one empty line inside the block does not end it."""
    runs: list[list[int]] = [[]]
    for k, yes in enumerate(full):
        if yes:
            if runs[-1] and k - runs[-1][-1] > 1 and not (k - runs[-1][-1] == 2 and empty[k - 1]):
                runs.append([])
            runs[-1].append(k)
    return max(runs, key=len)


def _written(ids: list[int], stats: np.ndarray) -> tuple[float, float]:
    """How wide the writing of a line is, without the gaps between its columns, and where it ends. Single strokes far from all others are scraps and do
    not count."""
    runs: list[list[float]] = []                                        # start, end, number of strokes
    for i in sorted((i for i in ids if stats[i, 3] > 0.25 * PITCH), key=lambda i: stats[i, 0]):
        a, b = float(stats[i, 0]), float(stats[i, 0] + stats[i, 2])
        if runs and a - runs[-1][1] <= 0.6 * PITCH:
            runs[-1][1:] = max(runs[-1][1], b), runs[-1][2] + 1
        else:
            runs.append([a, b, 1])
    return sum(b - a for a, b, n in runs if n > 1), max((b for _, b, n in runs if n > 1), default=0.0)


def _nearly_empty(ids: list[int], stats: np.ndarray) -> bool:
    return sum(int(stats[i, 3] > 0.3 * PITCH) for i in ids) <= 1


def _full_width(ids: list[int], stats: np.ndarray, left: float, right: float) -> bool:
    """Carton lines run from the carton number to the weights; headings and totals do not."""
    bins = np.zeros(12, bool)
    for i in ids:
        a, b = ((v - left) / max(1.0, right - left) * 12 for v in (stats[i, 0], stats[i, 0] + stats[i, 2]))
        bins[max(0, int(a)):max(0, int(b)) + 1] = True
    return len(ids) >= 6 and bins.sum() >= 8 and bool(bins[9:].any())


def _header(ink: np.ndarray, labels: np.ndarray, stats: np.ndarray, use: np.ndarray, bottom: int, grow: float = 0.0) -> list[Line]:
    """Header lines ignore the ruled lines, so they are found as rows of ink, with their own common slant."""
    ids = np.flatnonzero(use & (stats[:, 3] > 0.2 * PITCH) & (stats[:, 3] < 1.6 * PITCH))
    if not len(ids):
        return []
    cx, cy = stats[:, 0] + stats[:, 2] / 2, stats[:, 1] + stats[:, 3] / 2
    weight = np.minimum(stats[:, 2], PITCH)
    best, slant, rows = -1.0, 0.0, np.zeros(1)
    own_y, own_x, own_weight = cy[ids], cx[ids], weight[ids]
    for t in np.arange(-0.08, 0.081, 0.01):
        p = np.bincount(np.clip(own_y - t * own_x + 200, 0, bottom + 399).astype(int), own_weight, bottom + 400)
        p = cv2.GaussianBlur(p.reshape(-1, 1), (1, 0 | 41), 9).ravel()
        if (p ** 2).sum() > best:
            best, slant, rows = float((p ** 2).sum()), float(t), p
    peaks: list[int] = []
    least = 0.15 * rows.max()
    for y in np.argsort(-rows):
        if rows[y] < least:
            break
        if all(abs(y - q) > 0.5 * PITCH for q in peaks):
            peaks.append(int(y))
    if not peaks:
        return []
    peaks = sorted(peaks + _small_words(own_y - slant * own_x + 200, stats[ids], peaks))
    near = np.abs((cy - slant * cx + 200)[:, None] - np.array(peaks)).argmin(1)
    second = _second_column(stats, use, near, len(peaks))
    out = []
    for right in (False, True) if second else (False,):                     # the left column first, then the one beside it
        for k in range(len(peaks)):
            of = use & (near == k)
            if k in second:
                of &= (stats[:, 0] >= second[k]) == right
            elif right:
                continue
            if not of.any():
                continue
            a, t, b, e = _around(stats, of)
            got = _crop(ink, of[labels[t:e, a:b]], a, t, grow=grow, room=(0, 0, ink.shape[1], ink.shape[0]))
            if got:
                out.append(Line("header", *got))
    return out


def _small_words(level: np.ndarray, strokes: np.ndarray, peaks: Sequence[int]) -> list[int]:
    """AIR alone on a line has so little ink beside a long colour that it was no line of its own, and became a part of the colour (29 December 2026). Where a few strokes stand together,
    clearly between the lines that were found. `level`: how low each stroke stands."""
    lone = [i for i in np.argsort(strokes[:, 0]).tolist() if strokes[i, 3] > 0.3 * PITCH and min(abs(level[i] - p) for p in peaks) > 0.6 * PITCH]
    words: list[list[int]] = []
    for i in lone:
        for word in words:
            if abs(level[i] - level[word[-1]]) < 0.3 * PITCH and strokes[i, 0] - max(strokes[j, 0] + strokes[j, 2] for j in word) < 0.6 * PITCH:
                word.append(i)
                break
        else:
            words.append([i])
    out: list[int] = []
    for word in words:
        width = max(strokes[j, 0] + strokes[j, 2] for j in word) - min(strokes[j, 0] for j in word)
        y = int(np.median(level[word]))
        if width > 0.7 * PITCH and (len(word) > 1 or width > PITCH) and all(abs(y - q) > 0.5 * PITCH for q in out):
            out.append(y)
    return out


def _second_column(stats: np.ndarray, use: np.ndarray, near: np.ndarray, rows: int) -> dict[int, int]:
    """Some makers write the heading in two columns: "ORDER NO: 990000001" and far to the right "MODE: SEA". Read as one line, the second became a part of the order number.
    Heading line -> where its second column begins. There are at least three such lines, they begin below each other, and what stands to the left of the gap is a name with
    its value: a name alone, with a wide gap before its value, is no column."""
    found = {}
    for k in range(rows):
        parts = sorted((int(stats[i, 0]), int(stats[i, 0] + stats[i, 2])) for i in np.flatnonzero(use & (near == k)) if stats[i, 3] > 0.2 * PITCH)
        end, gaps = parts[0][1] if parts else 0, []
        for a, b in parts[1:]:
            gaps.append((a - end, a))
            end = max(end, b)
        wide = max(gaps, default=(0, 0))
        if wide[0] > 2.5 * PITCH:
            left = max((b for a, b in parts if a < wide[1]), default=0) - parts[0][0]
            found[k] = wide[1], left > 4 * PITCH and any(0.35 * PITCH < gap < 2.5 * PITCH and a < wide[1] for gap, a in gaps)
    if not found:
        return {}
    usual = float(np.median([a for a, _ in found.values()]))
    kept = {k: (a, named) for k, (a, named) in found.items() if abs(a - usual) < 1.2 * PITCH}
    return {k: a - int(0.1 * PITCH) for k, (a, _) in kept.items()} if len(kept) >= 3 and sum(named for _, named in kept.values()) >= 2 else {}


def _slope(digits: np.ndarray, bars: list[float]) -> float:
    """How a page total climbs, in degrees: like the bar that climbs most like its digits, or like the digits alone when no bar does. `digits`: the
    stats of its strokes."""
    tall = digits[(digits[:, 3] > 0.25 * PITCH) & (digits[:, 2] < 1.5 * digits[:, 3])]
    if len(tall) < 3:
        return float(np.median(bars)) if bars else 0.0
    own = float(np.degrees(np.arctan(np.polyfit(tall[:, 0] + tall[:, 2] / 2, tall[:, 1] + tall[:, 3] / 2, 1)[0])))
    near = min([0.0, *bars], key=lambda angle: abs(angle - own))
    return near if abs(near - own) < 10 else own


def _slope_of_ink(mask: np.ndarray) -> float:
    """How a page total climbs, in degrees, when its digits touch each other or a bar and _slope() has nothing to go by: it is turned until its ink takes the
    least height. 0.0 when it is level, or when turning it changes little."""
    ys, xs = np.nonzero(mask)
    height = {}
    for angle in range(-50, 51, 2):
        y = ys * np.cos(np.radians(angle)) - xs * np.sin(np.radians(angle))
        height[angle] = float(np.subtract(*np.percentile(y, (96, 4))))
    least = min(height.values())
    best = float(np.mean([a for a, h in height.items() if h <= 1.04 * least]))
    return best if abs(best) >= 12 and height[0] > 1.2 * least else 0.0


def _without(labels: np.ndarray, stats: np.ndarray, i: int, gone: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Stroke i without some of its points: labels and stats with what is left of it as new strokes, and their numbers."""
    x, y, w, h = stats[i, :4]
    labels = labels.copy()
    own = labels[y:y + h, x:x + w]
    left = (own == i) & ~gone
    own[own == i] = 0
    n, parts, box, _ = cv2.connectedComponentsWithStats(left.astype(np.uint8))
    own[left] = parts[left] + len(stats) - 1
    box = box[1:] + np.array([x, y, 0, 0, 0])
    return labels, np.vstack([stats, box]), list(range(len(stats), len(stats) + n - 1))


def _totals(ink: np.ndarray, labels: np.ndarray, stats: np.ndarray, ids: np.ndarray, row: np.ndarray, bar: np.ndarray, last: int, later: list[int],
            look: Look = LOOKS[0]) -> list[Line]:
    """The page total below the last carton line, turned level by the slope of the bars drawn around it."""
    below = [i for i in ids if row[i] > last and row[i] not in later and not bar[i] and stats[i, 3] > 0.15 * PITCH]
    if not below:
        return []
    angles = []
    for i in list(below) if look.level else ():
        x, y, w, h = stats[i, :4]
        found = _touched_bar(labels[y:y + h, x:x + w] == i)
        if not found and w > 0.8 * PITCH and _is_straight(labels, stats, i):        # a short bar: no digit is so long and thin
            ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
            ys, xs = ys + y, xs + x
            angles.append(float(np.degrees(np.arctan(np.polyfit(xs, ys, 1)[0]))))
            below.remove(i)
        if found:
            angles.append(found[1])
            labels, stats, rest = _without(labels, stats, i, found[0])
            end = np.median([stats[j, 1] + stats[j, 3] for j in ids if row[j] == last])
            below = [j for j in below if j != i] + [j for j in rest if stats[j, 3] > 0.15 * PITCH and stats[j, 1] + stats[j, 3] / 2 > end]
    if not below:
        return []
    # Only the part of the page with these strokes, and with room to join them. It starts at an even place, where the count of the parts goes on as on the whole page.
    page_h, page_w = labels.shape
    a, t, b, e = _around(stats, below)
    a, t = max(0, a - 2 * PITCH) // 2 * 2, max(0, t - 2 * PITCH) // 2 * 2
    here_ = labels[t:min(page_h, e + 2 * PITCH), a:min(page_w, b + 2 * PITCH)]
    chosen = np.zeros(len(stats), bool)
    chosen[below] = True
    mask = chosen[here_]
    n, group, box, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask.astype(np.uint8), np.ones((PITCH // 7, int(1.1 * PITCH)), np.uint8)))
    box = box + np.array([a, t, 0, 0, 0])
    for i in ids:
        if bar[i] and row[i] >= last:
            x, y, w, h = stats[i, :4]
            ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
            ys, xs = ys + y, xs + x
            angles.append(np.degrees(np.arctan(np.polyfit(xs, ys, 1)[0])))
    members: dict[int, list[int]] = {}
    for i in below:                                                     # once for each stroke: a page full of notes has hundreds of both
        x, y, w, h = stats[i, :4]
        own = labels[y:y + h, x:x + w] == i
        members.setdefault(int(group[y - t:y - t + h, x - a:x - a + w][own][0]), []).append(i)
    out = []
    for k in sorted(range(1, n), key=lambda k: box[k, 1]):
        parts = members.get(k, [])
        w, h = stats[parts, 2], stats[parts, 3]
        digits = np.count_nonzero((h > 0.2 * PITCH) & (w < 1.5 * h)) + 2 * np.count_nonzero((w > 0.9 * PITCH) & (h > 0.35 * PITCH))
        word = False
        if digits < 2 or box[k, 0] + box[k, 2] >= ink.shape[1] - 2:             # letters that touch, or a word with a crumb of a ruled line between it and the edge: AIR was lost so (29 December 2026)
            letters = [i for i in parts if stats[i, 3] > 0.35 * PITCH and not _is_straight(labels, stats, i)]
            tall = [i for i in parts if stats[i, 3] > 0.35 * PITCH]
            word = len(tall) > 1 and bool(letters) and max(stats[i, 0] + stats[i, 2] for i in tall) + 0.6 * PITCH < ink.shape[1] and np.ptp(stats[tall, 1]) < 0.4 * PITCH
            parts = tall if word else parts
        if not word and (digits < 2 or all(_is_straight(labels, stats, i) for i in parts)):
            continue                        # a speck or a tick
        if not word and box[k, 0] + box[k, 2] >= ink.shape[1] - 2:
            continue                        # the fold of the notebook, or writing of the next page: a total that is cut off could not be read either
        angle = _slope(stats[parts], angles) if look.level else float(np.median(angles)) if angles else 0.0
        kind = "note" if word or box[k, 0] + box[k, 2] / 2 < 0.3 * ink.shape[1] else "total"
        here = np.isin(here_, parts) if word else mask & (group == k)
        if look.level and abs(angle) < 7:
            angle = _slope_of_ink(here) or angle
        if kind == "total" and (tick := _tick_beside(parts, labels, stats)):
            here &= here_ != tick
        got = _crop(ink, here, a, t, angle, look.grow, (0, 0, page_w, page_h))
        if got:
            out.append(Line(kind, *got))
    return out


def _tick_beside(parts: list[int], labels: np.ndarray, stats: np.ndarray) -> int:
    """The one thin stroke that stands well apart to the right of the digits of a total: whoever checked it ticked it, and 419 / was read as 4191. 0: none.
    A real 1 that is taken away here does no harm: the total then differs from what the lines add up to, and is asked."""
    tall = sorted((i for i in parts if stats[i, 3] > 0.3 * PITCH), key=lambda i: stats[i, 0])
    if len(tall) < 3:
        return 0
    ends = np.maximum.accumulate([stats[i, 0] + stats[i, 2] for i in tall])
    gaps = [int(stats[b, 0] - end) for end, b in zip(ends, tall[1:])]
    apart = gaps[-1] > 0.6 * PITCH and gaps[-1] > 2.5 * max(max(gaps[:-1]), 0.1 * PITCH)
    x, y, w, h = stats[tall[-1], :4]
    thin, long = sorted(cv2.minAreaRect(cv2.findNonZero((labels[y:y + h, x:x + w] == tall[-1]).astype(np.uint8)))[1])
    return int(tall[-1]) if apart and thin < min(0.28 * PITCH, 0.35 * long) else 0                 # a tick may have a small hook


def same_lines(lines: list[Line], others: list[Line]) -> list[Line | None]:
    """For every line of one look the same line in another look at the page, or None where that look has not found it."""
    middle = lambda line: line.box[1] + line.box[3] / 2
    beside = lambda line, other: line.kind == "header" and min(line.box[0] + line.box[2], other.box[0] + other.box[2]) < max(line.box[0], other.box[0])      # the other column
    out = []
    for line in lines:
        near = min((other for other in others if other.kind == line.kind and not beside(line, other)), key=lambda other: abs(middle(other) - middle(line)), default=None)
        out.append(near if near and abs(middle(near) - middle(line)) < 0.5 * line.box[3] else None)
    return out
