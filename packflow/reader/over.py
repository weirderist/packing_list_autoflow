"""Numbers that were written over: 32 made into 29. What stands there is dense, and readers may see the old number, all of them the same one. Such a number
counts only when another one on the page says the same."""
from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from ..sheet import Sheet
from .parse import LINE, NAMES, TOTAL, parse_line
from .prepare import PITCH
from .recognise import HEIGHT, LIMIT, SCALE, TALL, Text

VOTES = 36.0            # nats: so sure the six readers must be together of weights that were written over, see join._votes. On 40 real sheets 4 such lines, all right
DENSE = 2.5             # times as much ink around a point as usual on the page. Of 45 such places on 40 real sheets, nearly all were written over


def spots(crops: Sequence[np.ndarray]) -> list[list[float]]:
    """For each carton line the places that were written over, as shares of what the readers see of the line."""
    window = max(3, int(0.28 * PITCH)), max(3, int(0.36 * PITCH))
    dense = [cv2.blur((crop < 166).astype(np.float32), window, borderType=cv2.BORDER_CONSTANT).max(0) for crop in crops]
    inked = [d[d > 0.12] for d in dense if (d > 0.12).any()]
    if not inked:
        return [[] for _ in crops]
    usual = float(np.median(np.concatenate(inked)))
    out = []
    for crop, d in zip(crops, dense):
        high = np.flatnonzero(d > DENSE * usual)
        runs = np.split(high, np.flatnonzero(np.diff(high) > 0.2 * PITCH) + 1) if len(high) else []
        h, w = crop.shape
        h = TALL if h > TALL and w > 4 * h else h                       # as in network_input()
        scale = min(SCALE, HEIGHT / h, LIMIT / w)
        wide = (max(8, round(w * scale)) + 8 + 7) // 8 * 8
        out.append([(float(run[int(d[run].argmax())]) * scale + 4) / wide for run in runs])
    return out


def columns(table: np.ndarray, text: Text, places: Sequence[float]) -> set[str] | None:
    """Which values of the line stand at these places. None when the line is not understood."""
    way = parse_line(text.text, "40")[1]
    if way is None:
        return None
    best = table.argmax(1)
    starts = [t for t, c in enumerate(best) if c and (t == 0 or c != best[t - 1])]
    if len(starts) != len(text.text):
        return None
    ends = [next((u for u in range(t, len(best)) if best[u] != best[t]), len(best)) for t in starts]
    middle = np.array([(a + b) / 2 for a, b in zip(starts, ends)])
    out = set()
    for place in places:
        sign = int(np.abs(middle - place * len(best)).argmin())
        out |= {name for name, (a, b) in way.spans.items() if a <= sign < b}
    if "pieces" in out and "total" not in way.spans:                    # no total in this line that could confirm them
        out.add("total")
    return out


def not_proved(over: set[str] | None) -> list[str]:
    """The values, by their names in a doubt, that were written over and that nothing else in the line confirms: 1x29 = 29 confirms the pieces, but not when
    both were written over."""
    if over is None:
        return [NAMES["pieces"], NAMES["gross"], NAMES["net"]]
    alone = []
    if over & {"first", "last"} and "cartons" in over:
        alone += ["first", "cartons"]
    if {"pieces", "total"} <= over:
        alone += ["pieces", "total"]
    if {"gross", "net"} <= over:
        alone += ["gross", "net"]
    if "size" in over:
        alone.append("size")
    return list(dict.fromkeys(NAMES[name] for name in alone))


def doubt(sheet: Sheet, sources: Sequence[int], first: dict[int, tuple], places: dict[int, list[float]]) -> None:
    """Gives the rows of the sheet a doubt where a number was written over and nothing confirms it. `first`: what both small readers saw in the first look
    at each line, `places`: line -> what spots() found there. The page total proves the pieces: one that was read as 59 where 51 was meant would not add up."""
    count = {NAMES["pieces"], NAMES["total"]}
    adds_up = TOTAL not in sheet.doubts and sheet.total == sum(r.total for r in sheet.rows) and not any(count & {*r.doubts} or LINE in r.doubts for r in sheet.rows)
    for row, i in zip(sheet.rows, sources):
        if places.get(i) and i in first:
            seen = [names for table, text in first[i] if (names := columns(table, text, places[i])) is not None]
            proved = {*(count if adds_up else ()), *(NAMES[f] for f in ("gross", "net") if getattr(row, "votes", {}).get(f, 0.0) >= VOTES)}
            row.doubts += [name for name in not_proved(set().union(*seen) if seen else None) if name not in row.doubts and name not in proved]
