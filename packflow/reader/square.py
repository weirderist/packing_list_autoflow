"""A photo of a printed table that was held at an angle, as if it had been taken from straight above.

straighten() makes the rows level and straight() turns the page, but on a photo taken from below the far rows stay narrower than the near ones and the columns run together. On 2 January 2027 a clearly
written sheet lost three of its seven upright lines that way, was taken for a notebook page, and no line of it could be read."""
from __future__ import annotations

import cv2
import numpy as np

SIZE = 1000             # the long side of the picture in which the printed lines are looked for
LEAST = 8               # pieces of printed lines in each direction
NEAR = 0.01             # so far off (about half a degree) a piece still runs to the same point as the others
AGREE = 0.5             # share of the pieces that have to
COLUMNS, TALL = 6, 0.2  # so many upright lines has a table, and so much of the height of the photo is seen of each in all its pieces
WIDER = 2.2             # a picture that grows more than that was not understood


def _pieces(photo: np.ndarray) -> np.ndarray:
    """Straight dark pieces of lines: rows of x, y, x, y in the photo."""
    k = SIZE / max(photo.shape[:2])
    small = cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).min(2)
    dark = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 21, 8)
    found = cv2.HoughLinesP(dark, 1, np.pi / 720, 60, minLineLength=70, maxLineGap=5)
    return np.zeros((0, 4)) if found is None else found.reshape(-1, 4).astype(float) / k


def _columns(upright: np.ndarray, turn: np.ndarray, high: float) -> int:
    """How many upright lines do these pieces make once the photo is flat? A notebook page has its margin lines and straight strokes of the pen, and nobody has to wait for it to be turned."""
    ends = np.concatenate([np.c_[upright[:, k:k + 2], np.ones(len(upright))] @ turn.T for k in (0, 2)], 1)
    x0, y0, x1, y1 = ends[:, 0] / ends[:, 2], ends[:, 1] / ends[:, 2], ends[:, 3] / ends[:, 5], ends[:, 4] / ends[:, 5]
    good = np.abs(x1 - x0) < 2 * NEAR * np.abs(y1 - y0)
    lines: list[list[float]] = []                                       # where it stands, and the parts of its height that are seen
    for x, a, b in sorted(zip(((x0 + x1) / 2)[good], np.minimum(y0, y1)[good], np.maximum(y0, y1)[good])):
        if lines and x - lines[-1][0] < 0.02 * high:
            lines[-1][1:] = [*lines[-1][1:], (a, b)]
        else:
            lines.append([x, (a, b)])
    def seen(parts: list) -> float:
        total, end = 0.0, -1e9
        for a, b in sorted(parts):
            total, end = total + max(0.0, b - max(a, end)), max(end, b)
        return total
    return sum(seen(line[1:]) > TALL * high for line in lines)


def _meet(pieces: np.ndarray, w: int, h: int) -> tuple[np.ndarray, float]:
    """The point in which lines that are parallel on the paper meet on the photo, and the share of these pieces that run to it. (x, y, 0) is infinitely far away."""
    f, c = max(h, w) / 2, np.array([w / 2, h / 2])
    a, b = (np.c_[(pieces[:, k:k + 2] - c) / f, np.ones(len(pieces))] for k in (0, 2))
    lines = np.cross(a, b)
    lines /= np.linalg.norm(lines[:, :2], axis=1)[:, None]
    along, long = (b - a)[:, :2], np.linalg.norm((b - a)[:, :2], axis=1)
    along, middle, weight = along / long[:, None], (a + b) / 2, long.copy()
    for _ in range(25):                                                 # writing has straight strokes too: what does not fit counts less each time
        point = np.linalg.eigh((lines * weight[:, None]).T @ lines)[1][:, 0]
        to = point[:2] - point[2] * middle[:, :2]
        to /= np.linalg.norm(to, axis=1)[:, None] + 1e-12
        off = np.abs(to[:, 0] * along[:, 1] - to[:, 1] * along[:, 0])
        weight = long / (1 + (off / NEAR) ** 2)
    return point, float((off < NEAR).mean())


def square(photo: np.ndarray) -> np.ndarray | None:
    """The photo with the printed lines of the table upright, level and evenly far apart. None when there are not enough printed lines, or they do not agree."""
    h, w = photo.shape[:2]
    pieces = _pieces(photo)
    angle = np.degrees(np.arctan2(pieces[:, 3] - pieces[:, 1], pieces[:, 2] - pieces[:, 0]))
    level, upright = pieces[np.abs(angle) < 30], pieces[np.abs(np.abs(angle) - 90) < 30]
    if min(len(level), len(upright)) < LEAST:
        return None
    (right, some), (down, others) = _meet(level, w, h), _meet(upright, w, h)
    if min(some, others) < AGREE or min(abs(right[0]), abs(down[1])) < 0.5:
        return None
    right, down = right * np.sign(right[0]) / np.linalg.norm(right[:2]), down * np.sign(down[1]) / np.linalg.norm(down[:2])
    f = max(h, w) / 2
    unit = np.array([[1 / f, 0, -w / 2 / f], [0, 1 / f, -h / 2 / f], [0, 0, 1]])
    turn = np.linalg.inv(unit) @ np.linalg.inv(np.c_[right, down, [0.0, 0.0, 1.0]]) @ unit
    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float) @ turn.T
    if corners[:, 2].min() < 0.2 or _columns(upright, turn, max(h, w)) < COLUMNS:
        return None
    corners = corners[:, :2] / corners[:, 2:]
    low, size = corners.min(0), np.ptp(corners, axis=0)
    if (size > WIDER * np.array([w, h])).any():
        return None
    k = min(1.35, 2300 / size.max())                                    # a little larger, or the far rows would lose detail
    shift = np.array([[k, 0, -low[0] * k], [0, k, -low[1] * k], [0, 0, 1]])
    return cv2.warpPerspective(photo, shift @ turn, (int(size[0] * k), int(size[1] * k)), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
