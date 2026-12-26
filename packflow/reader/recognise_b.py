"""The second recogniser. It must not repeat the mistakes of recogniser A, so everything but the alphabet is its own.

Net: a small conv front, then two bidirectional LSTMs: it follows a line sign by sign with memory, where A looks at fixed windows.
Input: the line made level and upright, digits brought to one height, faint strokes lifted to full black, plus the middle of the strokes.
Confidence: how much likelier the text is than the same text with that one sign changed, left out, or one more beside it."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .recognise import ALPHABET, Later, Text

HEIGHT = 48             # of the network input
DIGIT = 24              # height a usual digit gets
SCALE = 0.6             # size at which a crop is measured
LIMIT = 1200            # widest input
STEP = 2                # input columns per step of the output
NOTHING = 1e-60         # a chance that changes no result
BLOCK = 16


def shrink(crop: np.ndarray) -> np.ndarray:
    """Gray crop (dark on white) -> ink 0..1 at the working size."""
    h, w = crop.shape
    small = cv2.resize(crop, (max(8, round(w * SCALE)), max(8, round(h * SCALE))), interpolation=cv2.INTER_AREA)
    return 1 - small.astype(np.float32) / 255


def level(ink: np.ndarray) -> np.ndarray:
    """The line with its slope and slant taken out and its digits DIGIT high, HEIGHT x width."""
    h, w = ink.shape
    _, _, stats, centre = cv2.connectedComponentsWithStats((ink > 0.35).astype(np.uint8), connectivity=8)
    tall = [i for i in range(1, len(stats)) if 12 <= stats[i, 3] <= 42 and stats[i, 2] <= 55]
    size, slope, slant = float(DIGIT), 0.0, 0.0
    ys, xs = np.nonzero(ink > 0.35)
    middle, at = (float(np.median(ys)) if len(ys) else h / 2), w / 2
    if tall:
        size = float(np.median(stats[tall, 3]))
        x, y = centre[tall, 0], stats[tall, 1] + stats[tall, 3] / 2
        if len(tall) >= 6 and np.ptp(x) > 150:
            for _ in range(2):                                  # the second time without signs far off the line
                slope, middle = np.polyfit(x - at, y, 1)
                near = np.abs(y - slope * (x - at) - middle) < 6
                if near.sum() < 5:
                    break
                x, y = x[near], y[near]
            slope = float(np.clip(slope, -0.06, 0.06))
        middle = float(np.median(y - slope * (x - at)))
    if len(ys) > 40:                                            # upright digits give the sharpest columns
        best = -1.0
        for s in np.linspace(-0.6, 0.6, 13):
            columns = np.bincount((xs + s * (ys - middle) + h).astype(int)).astype(float)
            score = float((columns ** 2).sum()) * (1 - 0.05 * abs(s))
            if score > best:
                best, slant = score, float(s)
    f = min(float(np.clip(DIGIT / size, 0.75, 1.5)), (LIMIT - 8) / (w + abs(slant) * h))
    width = int(np.ceil((w * f + 8) / 8)) * 8
    m = np.float32([[f * (1 - slant * slope), f * slant, 4 - f * slant * (middle - slope * at)],
                    [-f * slope, f, HEIGHT / 2 - f * (middle - slope * at)]])
    return cv2.warpAffine(ink, m, (width, HEIGHT), flags=cv2.INTER_LINEAR)


def strokes(flat: np.ndarray) -> np.ndarray:
    """2 x HEIGHT x width: ink against the darkest ink near it, and the middle line of the strokes whatever the pen's width."""
    near = cv2.blur(cv2.dilate(flat, np.ones((9, 9), np.uint8)), (9, 9))
    even = np.clip(flat / np.maximum(near, 0.4), 0, 1)
    deep = cv2.distanceTransform((even > 0.45).astype(np.uint8), cv2.DIST_L2, 3)
    ridge = (deep > 0) & (deep >= 0.8 * cv2.dilate(deep, np.ones((3, 3), np.uint8)))
    return np.stack([even, ridge.astype(np.float32)]).astype(np.float32)


def network_input(crop: np.ndarray) -> np.ndarray:
    return strokes(level(shrink(crop)))


def decode(prob: np.ndarray) -> Text:
    """prob: steps x (1 + ALPHABET). The best path gives the text; every sign is then weighed against all other texts one sign away."""
    best = prob.argmax(1)
    code = [int(c) for t, c in enumerate(best) if c and (t == 0 or c != best[t - 1])]
    return Text("".join(ALPHABET[c - 1] for c in code), Later(len(code), lambda: weigh(prob, code))) if code else Text("", [])


def weigh(prob: np.ndarray, code: list[int]) -> list[float]:
    """For each sign: P(text) / (P(text) + P(the texts in which only this sign is different, missing, or has an extra one beside it))."""
    p = prob.astype(np.float64) + 1e-12
    steps, n, classes = len(p), len(code), p.shape[1]
    code_ = np.array(code)
    # ink[t, i]: first i signs done and step t is the last of sign i (1..n); gap[t, i]: first i signs done, then blank. gap[t, 0] = nothing yet.
    # The same is worked out for the line read backwards, both at once.
    hit = np.stack([p[:, code_], p[::-1, code_[::-1]]], 1)
    blank = np.stack([p[:, 0], p[::-1, 0]], 1)[:, :, None]
    joins = np.ones((2, n))                                     # may follow the sign before without a blank
    joins[0, 1:], joins[1, 1:] = code_[1:] != code_[:-1], code_[::-1][1:] != code_[::-1][:-1]
    inks, gaps = np.zeros((steps + 1, 2, n + 1)), np.zeros((steps + 1, 2, n + 1))
    gaps[0, :, 0] = 1
    add, times = np.add, np.multiply
    for old, old_, old1, free, free_, new, after, hit_, blank_ in zip(inks, inks[:, :, :-1], inks[:, :, 1:], gaps, gaps[:, :, :-1], inks[1:, :, 1:], gaps[1:], hit, blank):
        times(old_, joins, new)
        add(new, old1, new)
        add(new, free_, new)
        times(new, hit_, new)
        add(free, old, after)
        times(after, blank_, after)
    ink, gap = inks[:, 0], gaps[:, 0]
    back_ink, back_gap = inks[::-1, 1, ::-1], gaps[::-1, 1, ::-1]       # [t, i]: steps t.. hold the signs i.. ; ink = sign i starts at t
    whole = float(ink[-1, n] + gap[-1, n])
    if whole <= 0:
        return [0.0] * n
    # The sign before (after) a place, 0 at the ends. ink index i is the sign before place i; back_ink index i the sign after place i.
    signs = np.r_[0, code_, 0]
    # back_gap[t, i] counts paths whose step t is a blank (or the end), back_ink[t, i] paths whose step t is sign i.
    tail_ink = np.concatenate([back_ink[:, :n], np.zeros((steps + 1, 1))], 1)

    # P of the signs up to place `before`, any one sign c, the signs from place `after`: places x classes. The first n places put another sign in
    # the place of one, the others put an extra one between two. A sign beside the same one needs a blank between them: c = left and c = right.
    place = np.arange(n)
    before, after = np.r_[place, np.arange(n + 1)], np.r_[place + 1, np.arange(n + 1)]
    left, right = signs[before], signs[after + 1]
    apart = left != right
    comes, goes = gap[:-1, before] + ink[:-1, before], back_gap[1:, after] + tail_ink[1:, after]
    beside_in = np.stack([gap[:-1, before], gap[:-1, before] + ink[:-1, before] * apart], 1)
    beside_out = np.stack([back_gap[1:, after] + tail_ink[1:, after] * apart, back_gap[1:, after]], 1)
    beside_p = np.stack([p[:, left], p[:, right]], 1)
    if whole > 1e-30:                                           # far below the last digit of the result
        for some in (comes, goes, beside_in, beside_out):
            some[some < NOTHING] = 0
    total, total2 = np.zeros((len(before), classes)), np.zeros((2, len(before)))
    # At each step only the places near the sign that is being written count: before them nothing goes on, behind them nothing has come yet.
    # In the order of the line they stand side by side, and BLOCK steps at a time are worked out for those that count.
    line = np.argsort(before + after, kind="stable")
    comes, goes = comes[:, line], goes[:, line]
    here = np.maximum.accumulate(comes > 0) & np.maximum.accumulate((goes > 0)[::-1])[::-1]
    state, summed, part = (np.zeros((len(before), classes)) for _ in range(3))
    for t in range(0, steps, BLOCK):
        some = np.flatnonzero(here[t:t + BLOCK].any(0))
        if not len(some):
            continue
        a, b = some[0], some[-1] + 1
        state_, summed_, part_ = state[a:b], summed[a:b], part[a:b]
        for come, sign, go in zip(comes[t:t + BLOCK, a:b, None], p[t:t + BLOCK], goes[t:t + BLOCK, a:b, None]):
            add(state_, come, state_)
            times(state_, sign, state_)
            times(state_, go, part_)
            add(summed_, part_, summed_)
    total[line] = summed
    state2, part2 = np.zeros((2, len(before))), np.zeros((2, len(before)))
    for come, sign, go in zip(beside_in, beside_p, beside_out):
        add(state2, come, state2)
        times(state2, sign, state2)
        times(state2, go, part2)
        add(total2, part2, total2)
    rows = np.arange(len(before))
    total[rows, left], total[rows, right] = total2
    total[:, 0] = 0
    other, extra = total[:n], total[n:].sum(1)
    other[place, code_] = 0
    # Missing: sign i left out. The paths meet between two steps; the first part ends in ink or blank, the second starts with sign i+1.
    missing = np.zeros(n)
    missing[:-1] = ((gap[:-1, :n - 1] + ink[:-1, :n - 1] * (signs[:n - 1] != signs[2:n + 1])) * tail_ink[:-1, 1:n]).sum(0)
    missing[-1] = ink[-1, n - 1] + gap[-1, n - 1]
    rival = other.sum(1) + missing + np.maximum(extra[:-1], extra[1:])
    return [float(x) for x in whole / (whole + rival)]


class RecogniserB:
    def __init__(self, model: Path):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1                 # several lines are read at the same time (reader.crew)
        options.enable_cpu_mem_arena = False
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

    @staticmethod
    def prepare(crop: np.ndarray) -> np.ndarray:
        """What the network gets to see. Never for two lines at the same time: OpenCV divides such work among the processors, and does not when it is busy with
        another picture, and then the last digits are different."""
        return network_input(crop)[None]

    def run(self, ready: np.ndarray) -> np.ndarray:
        """Steps x (1 + ALPHABET), for what prepare() gives. Several threads may do this at the same time."""
        return self.session.run(None, {"line": ready})[0][0]

    def probabilities(self, crop: np.ndarray) -> np.ndarray:
        return self.run(self.prepare(crop))

    def read(self, crop: np.ndarray) -> Text:
        return decode(self.probabilities(crop))

    @staticmethod
    def text(table: np.ndarray) -> Text:
        return decode(table)
