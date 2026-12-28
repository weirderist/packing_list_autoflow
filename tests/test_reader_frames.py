"""Frames that some makers draw around the numbers of small cartons (28 December 2026). Made-up strokes only."""
import cv2
import numpy as np
import pytest

from packflow.reader import lines
from packflow.reader.lines import PEN, PITCH


def ink(frame=(), text="06-06", at=(60, 300), size=1.5, extra=()) -> np.ndarray:
    out = np.zeros((900, 1700), np.uint8)
    cv2.putText(out, text, (at[0] + 22, at[1] + 58), cv2.FONT_HERSHEY_SIMPLEX, size, PEN, 4)
    cv2.putText(out, "44  01x20  20", (420, at[1] + 58), cv2.FONT_HERSHEY_SIMPLEX, size, PEN, 4)
    x, y, w, h = at[0], at[1], 225, 74
    corner = {"left": ((x, y + 3), (x - 6, y + h)), "right": ((x + w, y), (x + w - 4, y + h)), "top": ((x, y), (x + w, y + 3)), "under": ((x - 6, y + h), (x + w, y + h + 2))}
    for side in frame:
        cv2.line(out, *corner[side], PEN, 4)
    for a, b in extra:
        cv2.line(out, a, b, PEN, 4)
    return out


ALL = ("left", "right", "top", "under")


@pytest.mark.parametrize("text", ("06-06", "11 -11", "10-10", "08-08"))
@pytest.mark.parametrize("sides", (ALL, ("right", "top", "under"), ("left", "top", "under")))
def test_a_frame_goes_and_the_digits_stay(sides, text):
    page = ink(sides, text)
    gone = lines._frames(page, 420)
    left = np.where(gone, 0, page)
    plain = ink((), text)
    frame = (page > 0) & (cv2.dilate(plain, np.ones((5, 5), np.uint8)) == 0)
    assert (left[frame] > 0).mean() < 0.1                               # hardly anything is left of the frame
    assert (left[plain > 0] > 0).mean() > 0.95 and (left[:, 420:] == page[:, 420:]).all()


def test_without_a_whole_frame_nothing_goes():
    assert lines._frames(ink(), 420) is None
    assert lines._frames(ink(("top", "under")), 420) is None            # a number between two lines, as over and under a total
    assert lines._frames(ink(("left", "right")), 420) is None
    assert lines._frames(ink(("top", "left")), 420) is None
    assert lines._frames(ink(ALL, text="6"), 420) is None               # one digit between pieces of ruled line
    assert lines._frames((ink(ALL) * 0.3).astype(np.uint8), 420) is None                        # not the pen: what is left of a ruled line


def test_a_frame_further_right_stays():
    """Around the pieces it may mean something else: a person looks."""
    page = ink(ALL, at=(700, 300))
    assert lines._frames(page, 420) is None
