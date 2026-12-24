"""Paper without ruled lines: the rows of writing themselves show how the page lies. Nothing on such a page proves that a row was levelled rightly, and a
row joined with the weights of the next one still adds up. So the sheet carries the doubt BLANK, and a person compares every line of it."""
from __future__ import annotations

import cv2
import numpy as np

from .prepare import PITCH, Page, PhotoError, _paper, _terms, improve

INK = 25                # darkness from which on a point counts as writing
ROWS = 5                # fewer rows of writing are no packing list
LEANS = np.arange(-0.06, 0.0601, 0.004)
LOST = ("The rows of writing cannot be told apart. Take the photo again, closer and in good light, and use a white page with lines.")


def straighten_blank(img: np.ndarray) -> Page:
    """Like straighten(), for a page without ruled lines. It has to be photographed upright. Raises PhotoError when no rows of writing are seen."""
    corners = _corners(img)
    if corners is not None:
        img = _cut_out(img, corners)
    flat = _without_edges(improve(img))
    dark = _writing(flat)
    pitch = _distance(dark)
    maps = _level_map(dark, pitch) if pitch else None
    if maps is None:
        raise PhotoError(LOST)
    level = cv2.remap(dark, *maps, cv2.INTER_LINEAR)
    pitch = _distance(level) or pitch
    rows = _rows(level, pitch)
    if len(rows) < ROWS:
        raise PhotoError(LOST)
    gaps = np.diff(rows)
    near = gaps[gaps < 1.5 * pitch]
    usual = float(np.median(near)) if len(near) else pitch
    scale, (h, w) = PITCH / usual, level.shape
    across = np.flatnonzero((level > INK).any(0))
    left, right = max(0, int(across[0] - usual)), min(w, int(across[-1] + usual))
    top, bottom = max(0, int(rows[0] - 1.5 * usual)), min(h, int(rows[-1] + 1.5 * usual))
    size = int((right - left) * scale), int((bottom - top) * scale)
    maps = tuple(cv2.resize(m[top:bottom, left:right], size, interpolation=cv2.INTER_LINEAR) for m in maps)
    image = cv2.remap(flat, *maps, cv2.INTER_CUBIC, borderValue=(245, 245, 245))
    seen = cv2.remap(np.full((h, w), 255, np.uint8), *maps, cv2.INTER_NEAREST, borderValue=0)
    middle = [(y - top) * scale for y in rows]
    rules = []                                                          # where the lines of a notebook would be: between the rows, a little nearer the upper one
    for a, b in zip(middle, [*middle[1:], middle[-1] + PITCH]):
        n = max(1, round((b - a) / PITCH))
        rules += [round(a + (b - a) / n * (k + 0.5) - 0.13 * PITCH) for k in range(n)]
    return Page(image, rules, int(max(0, middle[0] - 0.75 * PITCH)), 0, seen, 0, usual, float(np.median(_paper(img))), (False, False), lined=False)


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
            return np.float32([p[total.argmin()], p[apart.argmax()], p[total.argmax()], p[apart.argmin()]])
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
    out = flat.copy()
    out[cv2.dilate(side[parts].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0] = 245
    return out


def _writing(flat: np.ndarray) -> np.ndarray:
    dark = np.clip(215 - flat[:, :, 2].astype(np.int16), 0, 160).astype(np.uint8)
    h, w = dark.shape
    _, parts, stats, _ = cv2.connectedComponentsWithStats((dark > INK).astype(np.uint8))
    other = (stats[:, 3] > 0.12 * h) | (stats[:, 2] > 0.35 * w) | (stats[:, 4] < 6)
    other[0] = True
    dark[other[parts]] = 0
    return dark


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


def _leaning(dark: np.ndarray, pitch: float) -> np.ndarray:
    """How the rows lean, in many places: x, y, slope, and how clearly it shows."""
    h, w = dark.shape
    wide, high = int(5 * pitch), int(3.2 * pitch)
    ink = cv2.GaussianBlur(dark, (0, 0), pitch * 0.09).astype(np.float32)
    out = []
    for x in range(0, max(1, w - wide + 1), max(8, wide // 3)):
        for y in range(0, max(1, h - high + 1), high // 3):
            part = ink[y:y + high, x:x + wide]
            if part.shape != (high, wide) or (part > 20).mean() < 0.02:
                continue
            sharp = []
            for t in LEANS:
                level = cv2.warpAffine(part, np.float32([[1, 0, 0], [-t, 1, t * wide / 2]]), (wide, high)).mean(1)
                sharp.append(float((np.diff(level) ** 2).sum()))
            k = int(np.argmax(sharp))
            if 0 < k < len(LEANS) - 1:
                out.append((x + wide / 2, y + high / 2, LEANS[k], sharp[k] / (float(np.median(sharp)) + 1e-6) - 1))
    return np.array(out, np.float32).reshape(-1, 4)


def _level_map(dark: np.ndarray, pitch: float) -> tuple[np.ndarray, np.ndarray] | None:
    """The maps for cv2.remap that make every row of writing level."""
    h, w = dark.shape
    found = _leaning(dark, pitch)
    found = found[found[:, 3] > 0.05]
    if len(found) < 6:
        return None
    terms = lambda x, y: _terms(x, y)[..., [0, 1, 2, 3]]
    a = terms(found[:, 0] / w * 2 - 1, found[:, 1] / h * 2 - 1)
    weight = np.minimum(found[:, 3], 1.5)
    keep = weight.copy()
    for _ in range(10):                                                 # places that do not go with the others count less and less
        at = a * keep[:, None]
        c = np.linalg.solve(a.T @ at + np.diag([0.05, 1, 1, 2]), at.T @ found[:, 2])
        keep = weight / (1 + ((a @ c - found[:, 2]) / 0.015) ** 2)
    step = 16
    xs = np.arange(0, w + step, step, np.float32)
    middle = len(xs) // 2
    ys = np.zeros((h // step + 2, len(xs)), np.float32)
    ys[:, middle] = np.arange(ys.shape[0]) * step
    slope = lambda col, y: terms(np.full_like(y, xs[col] / w * 2 - 1), np.clip(y / h * 2 - 1, -1, 1)) @ c
    for i in range(middle + 1, len(xs)):
        ys[:, i] = ys[:, i - 1] + step * slope(i - 1, ys[:, i - 1])
    for i in range(middle - 1, -1, -1):
        ys[:, i] = ys[:, i + 1] - step * slope(i + 1, ys[:, i + 1])
    x, y = np.meshgrid(np.arange(w, dtype=np.float32) / step, np.arange(h, dtype=np.float32) / step)
    return x * step, cv2.remap(ys, x, y, cv2.INTER_LINEAR)


def _rows(level: np.ndarray, pitch: float) -> list[int]:
    p = cv2.blur((level > INK).astype(np.float32), (int(pitch), 1))
    p = cv2.GaussianBlur((p > 0.05).mean(1).astype(np.float32).reshape(-1, 1), (0, 0), pitch * 0.13).ravel()
    out: list[int] = []
    for y in np.argsort(-p):
        if p[y] < 0.06:
            break
        if p[max(0, y - 2):y + 3].max() <= p[y] and all(abs(y - other) > 0.62 * pitch for other in out):
            out.append(int(y))
    return sorted(out)
