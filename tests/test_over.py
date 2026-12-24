"""Numbers that were written over. The lines are drawn here."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from packflow.reader import over
from packflow.reader.forms import _printed
from packflow.reader.parse import NAMES


def line(text: str, scribbled: str = "") -> np.ndarray:
    """A carton line; what stands in `scribbled` is written over."""
    img = np.full((80, 1150), 255, np.uint8)
    cv2.putText(img, text, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 40, 2, cv2.LINE_AA)
    img = cv2.dilate(img, np.ones((4, 4), np.uint8))                    # as thin as a pen
    if scribbled:
        x = 12 + cv2.getTextSize(text[:text.index(scribbled)], cv2.FONT_HERSHEY_SIMPLEX, 1.3, 2)[0][0]
        wide = cv2.getTextSize(scribbled, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 2)[0][0]
        for k in range(0, wide, 7):                                      # to and fro with the pen, as over a wrong number
            cv2.line(img, (x + k, 32), (x + min(wide, k + 9), 58), 40, 4, cv2.LINE_AA)
    return img


LINES = ["1-3 - 36 - 3x40 = 120 = 9.200 - 8.200", "4 - 38 - 1x12 = 12 = 3.200 - 2.500", "5-6 - 40 - 2x35 = 70 = 8.800 - 7.800", "7 - 42 - 1x30 = 30 = 7.700 - 6.700"]


def test_only_what_was_written_over_is_found():
    assert over.spots([line(t) for t in LINES]) == [[], [], [], []]
    found = over.spots([*(line(t) for t in LINES[:3]), line(LINES[3], "42")])
    assert found[:3] == [[], [], []] and len(found[3]) == 1 and 0.06 < found[3][0] < 0.12
    assert over.spots([]) == [] and over.spots([np.full((60, 300), 255, np.uint8)]) == [[]]


@pytest.mark.parametrize("text, sign, names", [("7-42-1x30=30=7.700-6.700", 2, {"size"}), ("7-42-1x30=30=7.700-6.700", 8, {"pieces"}), ("7-42-1x30=30=7.700-6.700", 11, {"total"}),
                                               ("7-42-1x30-7.700-6.700", 7, {"pieces", "total"})])
def test_the_place_shows_which_number_it_is(text, sign, names):
    table, read = _printed(text)
    assert over.columns(table, read, [(2 * sign + 0.5) / len(table)]) == names


def test_a_line_that_nobody_understands():
    table, read = _printed("STYLE NO")
    assert over.columns(table, read, [0.5]) is None and over.not_proved(None) == [NAMES["pieces"], NAMES["gross"], NAMES["net"]]


@pytest.mark.parametrize("names, doubts", [({"pieces"}, []), ({"total"}, []), ({"pieces", "total"}, ["pieces", "total"]), ({"gross"}, []), ({"gross", "net"}, ["gross", "net"]),
                                           ({"size"}, ["size"]), ({"first"}, []), ({"last", "cartons"}, ["first", "cartons"]), (set(), [])])
def test_another_number_of_the_line_can_confirm_it(names, doubts):
    """1x29 = 29: the total confirms the pieces, but not when both were written over."""
    assert over.not_proved(names) == [NAMES[n] for n in doubts]
