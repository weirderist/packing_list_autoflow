"""Photo -> upright, flat, evenly lit page. Works at about 1600 px so a slow PC with 4 GB can do it."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

LONG_SIDE = 1600
PITCH = 72              # every straightened page is scaled so its ruled lines are this far apart
MIN_PITCH = 24          # ruled lines closer than this (pixels in the photo) leave too few pixels per digit

DARK = 60               # paper darker than this (0..255) has lost the faint strokes
BLURRED = 0.4           # see sharpness(); the 31 sample photos are 0.54 to 0.74
BLURRED_TEXT = "The photo is blurred. Hold the phone still and take it again."


class PhotoError(Exception):
    """The file cannot be used as a photo. The text is shown to the user."""


@dataclass
class Page:
    image: np.ndarray       # upright, flat, evenly lit, BGR, cropped to the page; ruled lines are PITCH apart
    rules: list[int]        # y of each ruled line on `image`; gaps are filled in, so one text line fits between two
    red_y: int              # y of the double red line under the header
    margin_x: int           # x of the red margin line, 0 when not seen
    seen: np.ndarray        # 255 where `image` has photo behind it, 0 where straightening left it empty
    turned: int             # degrees the photo was turned clockwise
    photo_pitch: float      # distance between ruled lines in the photo as it came
    brightness: float       # 0..255, of the paper in the photo
    at_edge: tuple[bool, bool]   # the page reaches the left / right edge of the photo
    lined: bool = True      # False: see blank.py. `image` then shows each row on a line of its own, and these say where it really is:
    shown: np.ndarray | None = None                                     # the page as a person sees it
    places: list[tuple[int, int, int, int]] = field(default_factory=list)       # x, y, width, height of each row there
    unsure: set[int] = field(default_factory=set)                       # rows that another row comes so close to that a word may stand in the wrong one


def load(path: str | Path) -> np.ndarray:
    """Reads a photo as BGR with the phone's rotation mark applied, at most LONG_SIDE on its long side."""
    try:
        with Image.open(path) as f:
            f.draft("RGB", (LONG_SIDE, LONG_SIDE))      # big JPEGs are decoded small, saving memory
            img = np.asarray(ImageOps.exif_transpose(f).convert("RGB"))[:, :, ::-1]
    except Exception as e:
        raise PhotoError("This file is not a photo that can be opened. Send it again as a JPG or PNG.") from e
    if min(img.shape[:2]) < 100:
        raise PhotoError("The photo is too small. Send the original photo, not a small copy.")
    scale = LONG_SIDE / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img)


def _paper(img: np.ndarray) -> np.ndarray:
    """The colour of the empty paper at every pixel: shadows and lamp colour, no writing."""
    small = cv2.resize(img, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(cv2.dilate(small, np.ones((5, 5), np.uint8)), 9)
    return cv2.resize(small, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)


def _share(values: np.ndarray, percent: float) -> float:
    """np.percentile() of whole numbers from 0 to 255."""
    up_to = np.cumsum(np.bincount(values.ravel(), minlength=256))
    at = (int(up_to[-1]) - 1) * (percent / 100)
    a, b = (int(np.searchsorted(up_to, k, "right")) for k in (int(at), min(int(at) + 1, int(up_to[-1]) - 1)))
    return a + (b - a) * (at - int(at))


def improve(img: np.ndarray, paper: np.ndarray | None = None) -> np.ndarray:
    """Evens out shadows and raises the contrast a little; paper becomes near white, ink and print keep their colour. `paper`: _paper(img), when it is known."""
    flat = cv2.divide(img, _paper(img) if paper is None else paper, scale=245)
    soft = cv2.GaussianBlur(flat, (0, 0), 2)
    return cv2.addWeighted(flat, 1.5, soft, -0.5, 0)


def red_print(flat: np.ndarray, least: int = 11) -> np.ndarray:
    """0/255 mask of the notebook's red print on an improved image; `least` is how much redder than green."""
    return red_prints(flat, least)[0]


def red_prints(flat: np.ndarray, *least: int) -> list[np.ndarray]:
    """red_print() for several limits."""
    b, g, r = cv2.split(cv2.blur(flat, (3, 3)))
    redder, sure = cv2.subtract(r, g), cv2.bitwise_and(cv2.compare(cv2.subtract(r, b), 3, cv2.CMP_GT), cv2.compare(r, 120, cv2.CMP_GT))       # below 0 is 0
    return [cv2.bitwise_and(cv2.compare(redder, some, cv2.CMP_GT), sure) for some in least]


def _dark(flat: np.ndarray) -> np.ndarray:
    """How dark each pixel is, red print left out."""
    return 255 - cv2.max(flat[:, :, 2], cv2.max(flat[:, :, 1], flat[:, :, 0]))


def _thin_lines(dark: np.ndarray, length: int = 31) -> np.ndarray:
    """Keeps thin horizontal dark lines (also slightly sloping ones), drops most writing."""
    thin = cv2.morphologyEx(dark, cv2.MORPH_TOPHAT, np.ones((9, 1), np.uint8))
    thin = cv2.dilate(thin, np.ones((3, 1), np.uint8))
    return cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))


def _pitch(lines: np.ndarray) -> float:
    """Distance between ruled lines, from the strongest repeat in many narrow strips. 0 if there is none."""
    h, w = lines.shape
    total = np.zeros(200)
    for x in range(0, w - 40, 40):
        p = lines[:, x:x + 40].mean(1)
        p = cv2.GaussianBlur((p - p.mean()).reshape(-1, 1), (1, 9), 0).ravel()
        f = np.fft.rfft(p, 2 * h)
        c = np.fft.irfft(f * np.conj(f))[:200]
        if c[0] > 0:
            total[:len(c)] += c
    if total[0] <= 0:
        return 0.0
    total /= total[0]
    peaks = [i for i in range(16, 150) if total[i] == total[i - 4:i + 5].max() and total[i] > 0.1]
    if not peaks:
        return 0.0
    best = max(total[i] for i in peaks)
    return float(next(i for i in peaks if total[i] > 0.7 * best))


def _without_table(red: np.ndarray) -> np.ndarray:
    """The red print without broad reddish areas: a brown table next to the page, fingers."""
    return cv2.subtract(red, cv2.dilate(cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8)), np.ones((9, 9), np.uint8)))


def _upside_down(red: np.ndarray, table: np.ndarray, pitch: float) -> bool:
    """True when the red margin is on the right and the red header at the bottom (ruled lines already level)."""
    red = cv2.subtract(red, table)
    wide = np.ones((max(15, int(0.4 * pitch)),) * 2, np.uint8)
    red = cv2.subtract(red, cv2.dilate(cv2.morphologyEx(red, cv2.MORPH_OPEN, wide), np.ones((9, 9), np.uint8)))      # fingers
    v = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((41, 1), np.uint8)).sum(0).astype(float)
    a = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((1, 41), np.uint8)).sum(1).astype(float)
    def lean(p: np.ndarray) -> float:       # -1: all at the start, +1: all at the end
        return float((p * np.linspace(-1, 1, len(p))).sum() / (p.sum() + 1e-6))
    return lean(v) + 1.5 * lean(a) > 0


def _brown_table(img: np.ndarray, pitch: float) -> np.ndarray:
    """0/255 mask of a brown table around the page and of what is next to it, found in the photo as it is: improved, its rim looks like red print."""
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    b, g, r = (c.astype(np.int16) for c in cv2.split(cv2.blur(small, (3, 3))))
    square = lambda n: np.ones((max(3, int(n * pitch / 4)),) * 2, np.uint8)
    warm = (((r - g) * 8 > r) & ((r - b) * 5 > r)).astype(np.uint8) * 255
    warm = cv2.copyMakeBorder(warm, 40, 40, 40, 40, cv2.BORDER_REPLICATE)             # a narrow strip at the edge of the photo goes on outside it
    warm = cv2.dilate(cv2.morphologyEx(warm, cv2.MORPH_OPEN, square(0.4)), square(0.9))[40:-40, 40:-40]
    if warm.mean() > 0.6 * 255:                                                       # the light is brown, not a table
        warm[:] = 0
    return cv2.resize(warm, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)


def _slopes(lines: np.ndarray, pitch: float) -> np.ndarray:
    """Local slope of the ruled lines: rows of x, y, slope, weight, by matching neighbouring strips."""
    h, w = lines.shape
    step, reach = 48, int(max(6, min(pitch * 0.4, 24)))
    win = int(pitch * 3)
    still = lambda sums, squares, a, b: (squares[b] - squares[a]) / (b - a) - ((sums[b] - sums[a]) / (b - a)) ** 2 < 3.99       # surely less than 2 from the usual
    prof = [cv2.GaussianBlur(lines[:, x:x + step].mean(1).astype(np.float32).reshape(-1, 1), (1, 5), 0)
            for x in range(0, w - step + 1, step)]
    out = []
    totals = [(np.r_[0, np.cumsum(p, dtype=float)].tolist(), np.r_[0, np.cumsum(p.astype(float) ** 2)].tolist()) for p in prof]
    for i in range(len(prof) - 1):
        for y in range(reach, h - win - reach, win // 2):
            if still(*totals[i], y, y + win) or still(*totals[i + 1], y - reach, y + win + reach):
                continue
            a, b = prof[i][y:y + win], prof[i + 1][y - reach:y + win + reach]
            if a.std() < 2 or b.std() < 2:
                continue
            m = cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED).ravel()
            k = int(m.argmax())
            if m[k] < 0.6 or k in (0, len(m) - 1):
                continue
            l, r = m[k - 1], m[k + 1]
            sub = 0.5 * (l - r) / (l - 2 * m[k] + r - 1e-9)
            out.append(((i + 1) * step, y + win / 2, (k + sub - reach) / step, m[k] ** 2))
    return np.array(out, np.float32).reshape(-1, 4)


def _terms(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.stack([np.ones_like(x), x, y, x * y, x * x, x ** 3, x * x * y, y * y], -1)


def _flatten_map(lines: np.ndarray, pitch: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Where to fetch each pixel of the flat page from: ruled lines become level, whatever their tilt or bend."""
    h, w = lines.shape
    s = _slopes(lines, pitch)
    if len(s) < 20:
        return None
    A = _terms(s[:, 0] / w * 2 - 1, s[:, 1] / h * 2 - 1)
    keep = s[:, 3].copy()
    for _ in range(8):
        W = A * keep[:, None]
        c = np.linalg.solve(A.T @ W + np.eye(A.shape[1]) * 0.5, W.T @ s[:, 2])
        keep = s[:, 3] / (1 + ((A @ c - s[:, 2]) / 0.015) ** 2)
    # Follow each output row left and right from the middle, adding up the slope.
    step = 16
    xs = np.arange(0, w + step, step, np.float32)
    mid = len(xs) // 2
    ys = np.zeros((h // step + 2, len(xs)), np.float32)
    ys[:, mid] = np.arange(ys.shape[0]) * step
    slope = lambda col, y: _terms(np.full_like(y, xs[col] / w * 2 - 1), np.clip(y / h * 2 - 1, -1, 1)) @ c
    for i in range(mid + 1, len(xs)):
        ys[:, i] = ys[:, i - 1] + step * slope(i - 1, ys[:, i - 1])
    for i in range(mid - 1, -1, -1):
        ys[:, i] = ys[:, i + 1] - step * slope(i + 1, ys[:, i + 1])
    grid = lambda n: np.arange(n, dtype=np.float32) / step
    gx, gy = np.meshgrid(grid(w), grid(h))
    map_y = cv2.remap(ys, gx, gy, cv2.INTER_LINEAR)
    return gx * step, map_y


def _rule_rows(lines: np.ndarray, pitch: float) -> list[int]:
    """y of each ruled line on a flat page."""
    p = (lines > 12).mean(1).astype(np.float32)
    p = cv2.GaussianBlur(p.reshape(-1, 1), (1, 7), 0).ravel()
    out: list[int] = []
    for y in np.argsort(-p):
        if p[y] < 0.12:
            break
        if all(abs(y - o) > 0.6 * pitch for o in out):
            out.append(int(y))
    return sorted(out)


def _fill_gaps(rows: list[int], pitch: float) -> list[int]:
    """Keeps the longest evenly spaced run of ruled lines and adds the ones that were too faint to see."""
    runs: list[list[int]] = []
    for y in rows:
        n = round((y - runs[-1][-1]) / pitch) if runs else 0
        if 1 <= n <= 3 and abs(y - runs[-1][-1] - n * pitch) < 0.25 * n * pitch:
            last = runs[-1][-1]
            runs[-1] += [round(last + (y - last) * k / n) for k in range(1, n + 1)]
        else:
            runs.append([y])
    return max(runs, key=len, default=[])


def _page_sides(lines: np.ndarray, rows: list[int], pitch: float) -> tuple[int, int]:
    """Left and right end of the ruled lines: cuts off the table and the neighbouring page."""
    near, wide, w = max(4, int(pitch * 0.09)), int(pitch * 0.6) | 1, lines.shape[1]

    def share(at: list[int], dark: int) -> np.ndarray:
        """For every x, how many of these rows have a line there."""
        hit = np.array([lines[max(0, y - near):y + near + 1].max(0) > dark for y in at], np.float32).mean(0)
        return cv2.blur(hit.reshape(1, -1), (wide, 1)).ravel()

    on = np.flatnonzero(share(rows, 12) > 0.3)
    if len(on) == 0:
        return 0, w
    # Where the photo is soft the lines are fainter: go on from there while they are still stronger than the space between them.
    faint = share(rows, 8)
    more = (faint > 0.3) & (faint > share([int(y + pitch / 2) for y in rows[:-1]], 8) + 0.2)

    def further(x: int, step: int) -> int:
        end = x
        while 0 <= x < w and abs(x - end) < pitch:
            end = x if more[x] else end
            x += step
        return end

    pad = int(pitch * 0.35)
    return max(0, further(int(on[0]), -1) - pad), min(w, further(int(on[-1]), 1) + pad)


def _red_lines(red: np.ndarray, rules: list[int]) -> tuple[int, int]:
    """(y of the red line under the header, x of the red margin line) on a finished page."""
    red = _without_table(red)
    a = cv2.blur((cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((1, 61), np.uint8)) > 0)[:, :int(red.shape[1] * 0.6)].mean(1).reshape(-1, 1), (1, 15)).ravel()
    a = a[:max(rules[0] + PITCH, int(len(a) * 0.45))]
    a[:PITCH] = 0
    y = int(a.argmax()) if a.max() > 0.08 else rules[0] - PITCH
    v = cv2.blur((cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((41, 1), np.uint8)) > 0).mean(0).reshape(1, -1), (15, 1)).ravel()
    v = v[:len(v) // 3]
    return y, int(v.argmax()) if len(v) and v.max() > 0.02 else 0


def straighten(img: np.ndarray, turn: bool = True) -> Page:
    """Turns the photo the right way up and levels its ruled lines. Raises PhotoError if no ruled page is seen. `turn`: False when it is known already which side is up."""
    lost = PhotoError("The ruled lines of the page cannot be seen. Take the photo again, closer and in good light.")
    paper = _paper(img)
    flat = improve(img, paper)
    dark = _dark(flat)
    strength = [float(_thin_lines(d).mean()) for d in (dark, cv2.rotate(dark, cv2.ROTATE_90_CLOCKWISE))]
    turned = 0 if strength[0] >= strength[1] or not turn else 90
    if turned:
        img, flat, dark = (cv2.rotate(i, cv2.ROTATE_90_CLOCKWISE) for i in (img, flat, dark))
    lines = _thin_lines(dark)
    pitch = _pitch(lines)
    if pitch == 0:
        raise lost
    if turn and _upside_down(red_print(flat), _brown_table(img, pitch), pitch):
        turned += 180
        img, flat, lines = (cv2.rotate(i, cv2.ROTATE_180) for i in (img, flat, lines))
    brightness = _share(_paper(img) if turned else paper, 50)
    h, w = lines.shape
    maps = _flatten_map(lines, pitch)
    if maps is None:
        raise lost
    level = _thin_lines(_dark(cv2.remap(flat, *maps, cv2.INTER_LINEAR, borderValue=(245, 245, 245))), 61)
    rows = _fill_gaps(_rule_rows(level, pitch), pitch)
    if len(rows) < 5:
        raise lost
    # Crop to the page and scale it, fetching straight from the photo so it is resampled only once.
    left, right = _page_sides(level, rows, pitch)
    top, bottom = max(0, int(rows[0] - 6 * pitch)), min(h, int(rows[-1] + pitch))
    scale = PITCH / float(np.median(np.diff(rows)))
    size = (int((right - left) * scale), int((bottom - top) * scale))
    low, end = int(rows[-1] + 0.15 * pitch), min(h, int(rows[-1] + 3 * pitch))
    below = tuple(cv2.resize(m[low:end, left:right], (size[0], int((end - low) * scale)), interpolation=cv2.INTER_LINEAR) for m in maps) if end - low > 0.5 * pitch else None
    maps = tuple(cv2.resize(m[top:bottom, left:right], size, interpolation=cv2.INTER_LINEAR) for m in maps)
    rules = [round((y - top) * scale) for y in rows]
    # Second, finer pass on the page alone: the first one also had to fit the table and the page next to it.
    level = _thin_lines(_dark(cv2.remap(flat, *maps, cv2.INTER_LINEAR, borderValue=(245, 245, 245))), 61)
    fine = _flatten_map(level, PITCH)
    if fine:
        found = _fill_gaps(_rule_rows(cv2.remap(level, *fine, cv2.INTER_LINEAR), PITCH), PITCH)
        if len(found) >= len(rules) - 1:
            maps = tuple(cv2.remap(m, *fine, cv2.INTER_LINEAR, borderValue=-1) for m in maps)
            rules = found
    image = cv2.remap(flat, *maps, cv2.INTER_CUBIC, borderValue=(245, 245, 245))
    seen = cv2.remap(np.full((h, w), 255, np.uint8), *maps, cv2.INTER_NEAREST, borderValue=0)
    red_y, margin_x = _red_lines(red_print(image), rules)
    # The first ruled line is always one line below the red one. When it was too faint to see, two lines of writing would be read as one.
    while (first := next((y for y in rules if y > red_y + 0.45 * PITCH), 0)) > red_y + 1.6 * PITCH:
        rules = sorted([*rules, first - PITCH])
    page = Page(image, rules, red_y, margin_x, seen, turned, pitch, brightness, (left <= 2, right >= w - 2))
    if below:                                                           # what stands under the last line, of which `image` shows only a part: see forms._total_below()
        vars(page)["below"] = cv2.remap(flat, *below, cv2.INTER_CUBIC, borderValue=(245, 245, 245))
    return page


def sharpness(page: Page) -> float:
    """How steep the edges of the pen strokes are at page scale: about 0.5 for a crisp photo, under BLURRED when digits smear."""
    red = cv2.extractChannel(page.image[page.red_y + PITCH // 2:], 2)
    if red.shape[0] < PITCH:
        return 0.0
    step = cv2.absdiff(red[:, 2:], red[:, :-2])         # sideways only, so the ruled lines do not count
    ink = 255 - red[:, 1:-1]                            # 10 more than the darkness below 245
    strong = cv2.compare(ink, _share(ink, 97), cv2.CMP_GT)
    near = cv2.dilate(strong, np.ones((3, 7), np.uint8)) > 0
    return float(np.float32(_share(step[near], 85)) / np.float32(_share(ink[strong > 0], 50) - 10 + 1))


def _very_soft(img: np.ndarray) -> bool:
    """True when a photo has marks but no fine detail at all: too blurred even for the ruled lines to be found."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    a, b = cv2.GaussianBlur(gray, (0, 0), 1.5), cv2.GaussianBlur(gray, (0, 0), 6)
    marks = float(np.std(a - b))
    return marks > 1.5 and float(np.std(gray - a)) < 0.22 * marks


FLAT = 60                                               # pixels; no digit has a flat stroke this long (a line of the page is PITCH = 72 high)


def _cut_rows(page: Page, side: int) -> int:
    """Number of written lines whose ink runs into the left (0) or right (1) edge of the photo."""
    if not page.at_edge[side] or (side == 0 and page.margin_x):
        return 0                                        # the red margin line is in the photo, so nothing left of it is lost
    ink = 245 - page.image[:, :, 2].astype(np.int16)
    ink[(page.seen == 0) | (red_print(page.image) > 0)] = 0
    shadow = np.percentile(ink[page.red_y:], 75, axis=0) > 45           # at the edge of the page, or where an open notebook is folded
    ink[:, shadow] = 0
    hits = 0
    for a, b in zip(page.rules, page.rules[1:]):
        if a < page.red_y:
            continue
        seen = np.flatnonzero(page.seen[(a + b) // 2])
        if len(seen) == 0:
            continue
        strip = ink[a + 9:b - 8, seen[0] + 1:seen[0] + 6] if side == 0 else ink[a + 9:b - 8, seen[-1] - 5:seen[-1]]
        rows = (strip > 90).all(1)
        if 3 <= rows.sum() <= 0.2 * PITCH and not _printed_line(ink[a + 9:b - 8], shadow, rows, seen[0] if side == 0 else seen[-1], 1 if side == 0 else -1):
            hits += 1                                   # a pen stroke; more than that is the edge of the page
    return hits


def _printed_line(ink: np.ndarray, shadow: np.ndarray, rows: np.ndarray, x: int, step: int) -> bool:
    """Do these dark rows at the edge of the photo go on inwards as one flat thin line, for FLAT pixels or as far as the fold of an open notebook?
    Then it is a ruled line of the page beside this one, not writing."""
    start = y = float(np.flatnonzero(rows).mean())
    gaps = 0
    for k in range(6, FLAT):
        if not 0 <= x + step * k < ink.shape[1]:
            return False
        if shadow[x + step * k]:
            return k >= FLAT // 2 and gaps <= 0.1 * k
        top = max(0, round(y) - 3)
        dark = np.flatnonzero(ink[top:round(y) + 4, x + step * k] > 45)
        gaps += not len(dark)
        if len(dark):
            y += 0.3 * (top + dark.mean() - y)
        if abs(y - start) > 0.25 * FLAT:
            return False
    return gaps <= 0.1 * FLAT


def judge(photo: np.ndarray | Page) -> str:
    """"" when the photo is good enough to read, otherwise what is wrong and what to do. Give the Page if it exists already."""
    if isinstance(photo, Page):
        page = photo
    else:
        if max(photo.shape[:2]) < 600:
            return "The photo is too small. Send the original photo, not a small copy."
        if _share(_paper(photo), 50) < DARK:
            return "The photo is too dark. Take it again in good light."
        try:
            page = straighten(photo)
        except PhotoError as e:
            return BLURRED_TEXT if _very_soft(photo) else str(e)
    if page.brightness < DARK:
        return "The photo is too dark. Take it again in good light."
    if page.photo_pitch < MIN_PITCH:
        return "The writing is too small in the photo. Hold the phone closer, so the page fills the photo."
    if sharpness(page) < BLURRED:
        return BLURRED_TEXT
    for side, name in ((1, "right"), (0, "left")):
        if _cut_rows(page, side) >= 3:
            return f"The page is cut off at the {name}. Take the photo again with the whole page in it."
    return ""
