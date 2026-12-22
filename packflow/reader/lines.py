"""Straightened page -> one clean crop per written line. Every carton line sits between two ruled lines."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .prepare import PITCH, Page, red_print

FAINT, SURE = 0.28, 0.48      # share of the pen's usual darkness: a stroke may fade to FAINT but reaches SURE somewhere
PEN = 130                    # darkness of the pen after clean_ink


@dataclass
class Line:
    kind: str                           # "header", "carton", "total" (struck totals give more than one) or "note"
    box: tuple[int, int, int, int]      # x, y, width, height on Page.image
    crop: np.ndarray                    # gray, dark writing on white, only this line's strokes


def clean_ink(page: Page) -> np.ndarray:
    """Darkness of the writing (0 = paper, about PEN = pen) with red print, ruled lines and shadows taken out."""
    red_channel = page.image[:, :, 2]       # red print is almost invisible here, blue and black ink are dark
    small = cv2.resize(red_channel, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    paper = cv2.resize(cv2.medianBlur(small, 21), (red_channel.shape[1], red_channel.shape[0]))
    ink = cv2.subtract(paper, red_channel)
    solid = 245 - np.minimum(red_channel, 245)
    ink = np.where(solid > 140, np.maximum(ink, solid), ink).astype(np.uint8)       # scribbled-over blobs stay solid
    writing = ink[page.red_y + PITCH // 2:]
    pen = float(np.percentile(writing[writing > 40], 85)) if (writing > 40).any() else PEN
    ink = cv2.convertScaleAbs(ink, alpha=PEN / max(pen, 50))
    pale = red_print(page.image)            # also catches paper with a pink tint, so only its long lines are used
    pale = cv2.morphologyEx(pale, cv2.MORPH_OPEN, np.ones((PITCH // 2, 1), np.uint8)) | cv2.morphologyEx(
        pale, cv2.MORPH_OPEN, np.ones((1, PITCH), np.uint8))
    red = cv2.dilate(red_print(page.image, 18) | pale, np.ones((3, 3), np.uint8))
    ink[(red > 0) & (ink < 0.6 * PEN)] = 0
    ink = _without_rules(_without_uprights(ink), page.rules)
    ink[page.seen == 0] = 0
    return ink


def _without_uprights(ink: np.ndarray) -> np.ndarray:
    """Takes out long upright lines: the margin line and the edge of the page."""
    joined = cv2.morphologyEx((ink > 0.2 * PEN).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))
    joined = cv2.dilate(joined, np.ones((1, 5), np.uint8))      # the line may lean a little
    long = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((int(1.5 * PITCH), 1), np.uint8))
    long = cv2.dilate(long, np.ones((1, 5), np.uint8))
    return np.where((long > 0) & (ink < 0.95 * PEN), 0, ink).astype(np.uint8)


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
        level = np.percentile(wide, 35, axis=2).repeat(16, axis=1)[:, :w]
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
    n, labels, stats, _ = cv2.connectedComponentsWithStats((out > FAINT * PEN).astype(np.uint8))
    outside = np.bincount(labels[zone == 0], minlength=n)
    dirt = outside < 5
    dirt[0] = False
    out[dirt[labels]] = 0
    return out


def _strokes(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Connected pen strokes: label image, stats (x, y, w, h, area), middle y, and which ones are real ink."""
    on = (ink > FAINT * PEN).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    # Words tied together by a leftover piece of ruled line: take the piece out and look again.
    tied = np.array([i > 0 and stats[i, 2] > 1.2 * PITCH and not _is_bar(labels, stats, i) for i in range(n)])
    runs = cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((1, int(0.65 * PITCH)), np.uint8))
    ink[(runs > 0) & tied[labels]] = 0
    n, labels, stats, centroid = cv2.connectedComponentsWithStats((ink > FAINT * PEN).astype(np.uint8), connectivity=8)
    top = np.zeros(n)
    np.maximum.at(top, labels.ravel(), ink.ravel())
    good = (top > SURE * PEN) & (stats[:, 4] >= 12)
    good[0] = False
    middle = np.where(stats[:, 2] > 1.2 * PITCH, centroid[:, 1], stats[:, 1] + stats[:, 3] / 2)
    return labels, stats, middle, good


def _margin_scraps(page: Page, labels: np.ndarray, stats: np.ndarray, good: np.ndarray) -> list[int]:
    """What is left of the red margin line looks like a 1 before the carton number. A real 1 has the colour of the pen,
    so only narrow upright strokes on the line that are clearly redder than the pen of this page are named."""
    red = page.image[:, :, 2].astype(np.int16) - page.image[:, :, 0]
    paper = cv2.medianBlur(np.clip(red + 128, 0, 255).astype(np.uint8), 41).astype(np.int16) - 128
    red = (red - paper).astype(np.float32)
    top, (h, w) = page.red_y + PITCH // 4, red.shape
    ys, xs = np.nonzero(cv2.blur(red, (3, 9))[top:, :int(0.45 * w)] > 8)
    if len(ys) < PITCH:
        return []
    best = (0, 0, 0.0)
    for slope in np.arange(-0.1, 0.101, 0.005):
        count = np.bincount(np.maximum(xs - slope * (ys + top) + 200, 0).astype(int))
        best = max(best, (int(count.max()), int(count.argmax()) - 200, float(slope)))
    _, x0, slope = best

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


def _is_bar(labels: np.ndarray, stats: np.ndarray, i: int) -> bool:
    """A long stroke, as drawn over and under the page total: at nearly every x it is only a pen's width high."""
    x, y, w, h, area = stats[i]
    if w < 1.15 * PITCH or h > 1.2 * w or area > 9 * np.hypot(w, h):
        return False
    part = labels[y:y + h, x:x + w] == i
    height = h - part[::-1].argmax(0) - part.argmax(0)
    return float(np.percentile(height, 85)) < 0.2 * PITCH and height.max() < 0.4 * PITCH      # a digit on it: not only a bar


def _is_straight(labels: np.ndarray, stats: np.ndarray, i: int) -> bool:
    """One straight pen stroke in any direction."""
    x, y, w, h, _ = stats[i]
    points = cv2.findNonZero((labels[y:y + h, x:x + w] == i).astype(np.uint8))
    return min(cv2.minAreaRect(points)[1]) < 0.17 * PITCH


def _crop(ink: np.ndarray, mask: np.ndarray, x0: int, y0: int, angle: float = 0.0) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Tight box and gray crop of the masked strokes. mask covers the page from (x0, y0)."""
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


def find_all(page: Page) -> list[Line]:
    """The same with the notes: words below the table on the left, such as a ship mode or CORRECTIONS. All below the table is in reading order."""
    ink = clean_ink(page)
    labels, stats, centre, good = _strokes(ink)
    good[_margin_scraps(page, labels, stats, good)] = False
    lower = _bands(page)
    upper = np.concatenate([[page.red_y + 0.05 * PITCH], lower[:-1]])
    ids = np.flatnonzero(good)
    bar = np.array([bool(good[i]) and _is_bar(labels, stats, i) for i in range(len(stats))])
    good &= centre > page.red_y - 3.7 * PITCH           # the table above the page
    row = np.searchsorted(lower, centre)
    row[centre < upper[0]] = -1
    row[~good] = -2

    _settle_borderline(row, ids, stats, centre, lower)

    big = [i for i in ids if stats[i, 3] > 0.2 * PITCH and row[i] >= 0]
    if not big:
        return _header(ink, labels, stats, good, page.image.shape[0])
    left, right = np.percentile(stats[big, 0], 2), np.percentile(stats[big, 0] + stats[big, 2], 98)
    texts = [[i for i in ids if row[i] == k and not bar[i]] for k in range(len(lower))]
    full = [_full_width(t, stats, left, right) for t in texts]
    cartons = _longest_run(full, [_nearly_empty(t, stats) for t in texts])
    if not cartons:
        return _header(ink, labels, stats, good, page.image.shape[0])

    first, last = cartons[0], cartons[-1]
    later = [k for k in range(last + 1, len(full)) if full[k]]          # lines written again under CORRECTIONS
    out = _header(ink, labels, stats, good & (row < first), int(upper[first]))
    below: list[Line] = []
    tall = [i for i in ids if stats[i, 3] > 1.15 * PITCH and not bar[i]]
    for k in cartons + later:
        y0, y1 = max(0, int(upper[k] - 0.6 * PITCH)), min(ink.shape[0], int(lower[k] + 0.5 * PITCH))
        part = labels[y0:y1]
        mask = ((row == k) & ~bar)[part]
        for i in tall:                      # strokes of two lines that touch: cut them at the ruled line
            if stats[i, 1] < y1 and stats[i, 1] + stats[i, 3] > y0:
                same = part == i
                mask[same] = False
                a, b = max(0, int(upper[k]) - y0), int(lower[k]) - y0
                mask[a:b] |= same[a:b]
        for i in _loose_ends(np.flatnonzero((row == k) & ~bar), stats):
            mask[part == i] = False
        got = _crop(ink, mask, 0, y0)
        if got:
            (out if k <= last else below).append(Line("carton", *got))
    below += _totals(ink, labels, stats, ids, row, bar, last, later)
    return out + sorted(below, key=lambda line: line.box[1] + line.box[3] / 2)


def _settle_borderline(row: np.ndarray, ids: np.ndarray, stats: np.ndarray, centre: np.ndarray, lower: np.ndarray) -> None:
    """Writing often sinks onto the ruled line near the page edge. A stroke close to the border of two bands joins
    the line whose nearest digits are level with it."""
    sure, unsure = [], []
    for i in ids:
        near = np.abs(lower - centre[i]).min() < 0.25 * PITCH and stats[i, 3] < 0.9 * PITCH
        (unsure if near else sure).append(i)
    sure = [i for i in sure if 0.25 * PITCH < stats[i, 3] < 1.1 * PITCH]
    x = stats[:, 0] + stats[:, 2] / 2
    for i in sorted(unsure, key=lambda i: x[i]):
        k = int(np.abs(lower - centre[i]).argmin())
        gap = {}
        for r in (k, k + 1):
            others = [j for j in sure if row[j] == r and abs(x[j] - x[i]) < 2 * PITCH]
            closest = sorted(others, key=lambda j: abs(x[j] - x[i]))[:2]
            if closest:
                gap[r] = abs(centre[i] - np.mean([centre[j] for j in closest]))
        if gap:
            r = min(gap, key=gap.get)
            if gap[r] < 0.6 * PITCH:
                row[i] = r
                if stats[i, 3] > 0.25 * PITCH:
                    sure.append(i)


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


def _nearly_empty(ids: list[int], stats: np.ndarray) -> bool:
    return sum(int(stats[i, 3] > 0.3 * PITCH) for i in ids) <= 1


def _full_width(ids: list[int], stats: np.ndarray, left: float, right: float) -> bool:
    """Carton lines run from the carton number to the weights; headings and totals do not."""
    bins = np.zeros(12, bool)
    for i in ids:
        a, b = ((v - left) / max(1.0, right - left) * 12 for v in (stats[i, 0], stats[i, 0] + stats[i, 2]))
        bins[max(0, int(a)):max(0, int(b)) + 1] = True
    return len(ids) >= 6 and bins.sum() >= 8 and bool(bins[9:].any())


def _header(ink: np.ndarray, labels: np.ndarray, stats: np.ndarray, use: np.ndarray, bottom: int) -> list[Line]:
    """Header lines ignore the ruled lines, so they are found as rows of ink, with their own common slant."""
    ids = [i for i in np.flatnonzero(use) if 0.2 * PITCH < stats[i, 3] < 1.6 * PITCH]
    if not ids:
        return []
    cx, cy = stats[:, 0] + stats[:, 2] / 2, stats[:, 1] + stats[:, 3] / 2
    weight = np.minimum(stats[:, 2], PITCH)
    best, slant, rows = -1.0, 0.0, np.zeros(1)
    for t in np.arange(-0.08, 0.081, 0.01):
        p = np.bincount(np.clip(cy[ids] - t * cx[ids] + 200, 0, bottom + 399).astype(int), weight[ids], bottom + 400)
        p = cv2.GaussianBlur(p.reshape(-1, 1), (1, 0 | 41), 9).ravel()
        if (p ** 2).sum() > best:
            best, slant, rows = float((p ** 2).sum()), float(t), p
    peaks: list[int] = []
    for y in np.argsort(-rows):
        if rows[y] < 0.15 * rows.max():
            break
        if all(abs(y - q) > 0.5 * PITCH for q in peaks):
            peaks.append(int(y))
    peaks.sort()
    if not peaks:
        return []
    near = np.abs((cy - slant * cx + 200)[:, None] - np.array(peaks)).argmin(1)
    out = []
    for k in range(len(peaks)):
        got = _crop(ink, (use & (near == k))[labels], 0, 0)
        if got:
            out.append(Line("header", *got))
    return out


def _totals(ink: np.ndarray, labels: np.ndarray, stats: np.ndarray, ids: np.ndarray, row: np.ndarray, bar: np.ndarray, last: int, later: list[int]) -> list[Line]:
    """The page total below the last carton line, turned level by the slope of the bars drawn around it."""
    below = [i for i in ids if row[i] > last and row[i] not in later and not bar[i] and stats[i, 3] > 0.15 * PITCH]
    if not below:
        return []
    mask = np.isin(labels, below)
    n, group, box, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask.astype(np.uint8), np.ones((PITCH // 7, int(1.1 * PITCH)), np.uint8)))
    angles = []
    for i in ids:
        if bar[i] and row[i] >= last:
            ys, xs = np.nonzero(labels == i)
            angles.append(np.degrees(np.arctan(np.polyfit(xs, ys, 1)[0])))
    angle = float(np.median(angles)) if angles else 0.0
    out = []
    for k in sorted(range(1, n), key=lambda k: box[k, 1]):
        parts = [i for i in below if group[labels == i][0] == k]
        w, h = stats[parts, 2], stats[parts, 3]
        digits = np.count_nonzero((h > 0.2 * PITCH) & (w < 1.5 * h)) + 2 * np.count_nonzero((w > 0.9 * PITCH) & (h > 0.35 * PITCH))
        if digits < 2 or all(_is_straight(labels, stats, i) for i in parts):
            continue                        # a speck or a tick
        got = _crop(ink, mask & (group == k), 0, 0, angle)
        if got:
            out.append(Line("note" if box[k, 0] + box[k, 2] / 2 < 0.3 * ink.shape[1] else "total", *got))
    return out
