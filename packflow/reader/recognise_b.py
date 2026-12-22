"""The second recogniser. It must not repeat the mistakes of recogniser A, so everything but the alphabet is its own.

Net: a small conv front, then two bidirectional LSTMs: it follows a line sign by sign with memory, where A looks at fixed windows.
Input: the line made level and upright, digits brought to one height, faint strokes lifted to full black, plus the middle of the strokes.
Confidence: how much likelier the text is than the same text with that one sign changed, left out, or one more beside it."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .recognise import ALPHABET, Text

HEIGHT = 48             # of the network input
DIGIT = 24              # height a usual digit gets
SCALE = 0.6             # size at which a crop is measured
LIMIT = 1200            # widest input
STEP = 2                # input columns per step of the output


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
    return Text("".join(ALPHABET[c - 1] for c in code), weigh(prob, code)) if code else Text("", [])


def weigh(prob: np.ndarray, code: list[int]) -> list[float]:
    """For each sign: P(text) / (P(text) + P(the texts in which only this sign is different, missing, or has an extra one beside it))."""
    p = prob.astype(np.float64) + 1e-12
    steps, n, classes = len(p), len(code), p.shape[1]
    code_ = np.array(code)
    # ink[t, i]: first i signs done and step t is the last of sign i (1..n); gap[t, i]: first i signs done, then blank. gap[t, 0] = nothing yet.
    def forward(p: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ink, gap = np.zeros((steps + 1, n + 1)), np.zeros((steps + 1, n + 1))
        gap[0, 0] = 1
        joins = np.r_[True, c[1:] != c[:-1]]                    # may follow the sign before without a blank
        for t in range(steps):
            ink[t + 1, 1:] = (ink[t, 1:] + gap[t, :-1] + ink[t, :-1] * joins) * p[t, c]
            gap[t + 1] = (gap[t] + ink[t]) * p[t, 0]
        return ink, gap
    ink, gap = forward(p, code_)
    back_ink, back_gap = forward(p[::-1], code_[::-1])
    back_ink, back_gap = back_ink[::-1, ::-1], back_gap[::-1, ::-1]     # [t, i]: steps t.. hold the signs i.. ; ink = sign i starts at t
    whole = float(ink[-1, n] + gap[-1, n])
    if whole <= 0:
        return [0.0] * n
    # The sign before (after) a place, 0 at the ends. ink index i is the sign before place i; back_ink index i the sign after place i.
    signs = np.r_[0, code_, 0]
    every = np.arange(classes)

    def one_more(before: np.ndarray, after: np.ndarray) -> np.ndarray:
        """P of the signs up to place `before`, any one sign c, the signs from place `after`: places x classes."""
        left, right = signs[before], signs[after + 1]
        free_l, free_r = left[:, None] != every, right[:, None] != every
        state, total = np.zeros((len(before), classes)), np.zeros((len(before), classes))
        for t in range(steps):
            state = (state + gap[t, before][:, None] + ink[t, before][:, None] * free_l) * p[t]
            total += state * (back_gap[t + 1, after][:, None] + tail_ink[t + 1, after][:, None] * free_r)
        total[:, 0] = 0
        return total

    # back_gap[t, i] counts paths whose step t is a blank (or the end), back_ink[t, i] paths whose step t is sign i.
    tail_ink = np.concatenate([back_ink[:, :n], np.zeros((steps + 1, 1))], 1)
    place = np.arange(n)
    other = one_more(place, place + 1)
    other[place, code_] = 0
    extra = one_more(np.arange(n + 1), np.arange(n + 1)).sum(1)
    # Missing: sign i left out. The paths meet between two steps; the first part ends in ink or blank, the second starts with sign i+1.
    missing = np.zeros(n)
    for i in range(n):
        if i + 1 < n:
            touch = ink[:-1, i] * (signs[i] != signs[i + 2])
            missing[i] = float(((gap[:-1, i] + touch) * tail_ink[:-1, i + 1]).sum())
        else:
            missing[i] = float(ink[-1, i] + gap[-1, i])
    rival = other.sum(1) + missing + np.maximum(extra[:-1], extra[1:])
    return [float(x) for x in whole / (whole + rival)]


class RecogniserB:
    def __init__(self, model: Path):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.enable_cpu_mem_arena = False
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

    def probabilities(self, crop: np.ndarray) -> np.ndarray:
        """Steps x (1 + ALPHABET)."""
        return self.session.run(None, {"line": network_input(crop)[None]})[0][0]

    def read(self, crop: np.ndarray) -> Text:
        return decode(self.probabilities(crop))

    @staticmethod
    def text(table: np.ndarray) -> Text:
        return decode(table)
