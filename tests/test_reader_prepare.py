"""The photo side of the reader, on notebook pages drawn here. All values are made up."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from packflow.reader import lines, prepare
from packflow.reader.lines import _slope, find_all, find_lines
from packflow.reader.prepare import PITCH, PhotoError, judge, load, straighten

ROWS = ["1-3 - 36 - 3x40 = 120 = 9.200 - 8.200", "4 - 38 - 1x12 = 12 = 3.200 - 2.500", "5-6 - 40 - 2x35 = 70 = 8.800 - 7.800",
        "7 - 42 - 1x30 = 30 = 7.700 - 6.700", "8-9 - 44 - 2x25 = 50 = 6.500 - 5.500", "10 - 46 - 1x18 = 18 = 4.900 - 4.200"]
PEN, RULE, RED = (120, 50, 35), (125, 120, 110), (120, 105, 215)


def page(rows: list[str] = ROWS, left: int = 110) -> np.ndarray:
    """A notebook page, 1200 x 1500, ruled lines 70 apart, red margins, header, carton lines and a total."""
    img = np.full((1500, 1200, 3), 225, np.uint8)
    for y in range(350, 1480, 70):
        cv2.line(img, (0, y), (1199, y), RULE, 2)
    for d in (0, 10):
        cv2.line(img, (0, 280 + d), (1199, 280 + d), RED, 3)
        cv2.line(img, (70 + d, 0), (70 + d, 1499), RED, 3)
    cv2.putText(img, "classmate", (930, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, RED, 2)
    cv2.rectangle(img, (880, 110), (1140, 200), RED, 2)
    write = lambda text, x, y: cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.35, PEN, 4, cv2.LINE_AA)
    for i, text in enumerate(("Style: AB12-TEST", "Order: 990000001", "Colour: Green")):
        write(text, 130, 80 + 70 * i)
    for i, text in enumerate(rows):
        write(text, left, 414 + 70 * i)
    write("300", 620, 414 + 70 * len(rows) + 60)
    return img


def shaded(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    light = np.linspace(1.0, 0.55, w)[None, :, None] * np.linspace(1.0, 0.8, h)[:, None, None]
    return (img * light).astype(np.uint8)


def tilted(img: np.ndarray, degrees: float) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1), (w, h), borderValue=(200, 200, 200))


def kinds(img: np.ndarray) -> list[str]:
    return [line.kind for line in find_lines(straighten(img))]


@pytest.mark.parametrize("quarter", [0, 1, 2, 3])
def test_any_side_up(quarter):
    img = np.ascontiguousarray(np.rot90(page(), quarter))       # counter-clockwise
    assert straighten(img).turned == 90 * quarter
    assert kinds(img).count("carton") == len(ROWS)


@pytest.mark.parametrize("quarter", [0, 1, 2, 3])
@pytest.mark.parametrize("table", [(0, 40, 45, 60), (30, 12, 0, 90), (20, 160, 25, 35)])
def test_a_brown_table_around_the_page_does_not_turn_it(table, quarter):
    top, bottom, left, right = table
    img = cv2.copyMakeBorder(page(), top, bottom, left, right, cv2.BORDER_CONSTANT, value=(70, 95, 130))
    img = np.clip(img + np.random.default_rng(1).normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    assert straighten(np.ascontiguousarray(np.rot90(img, quarter))).turned == 90 * quarter


@pytest.mark.parametrize("degrees", [-4, 3])
def test_tilt_is_removed(degrees):
    p = straighten(tilted(page(), degrees))
    gray = p.image.min(axis=2)
    for y in p.rules[3:-3]:                     # each ruled line stays on its row from left to right
        found = [y - 12 + int(gray[y - 12:y + 13, x:x + 60].mean(1).argmin()) for x in (60, p.image.shape[1] - 160)]
        assert abs(found[0] - found[1]) <= 6
    assert np.allclose(np.diff([y for y in p.rules if y > p.red_y + PITCH / 2]), PITCH, atol=5)


def test_bent_page():
    img = page()
    y, x = np.mgrid[0:1500, 0:1200].astype(np.float32)
    bent = cv2.remap(img, x, y + 25 * np.sin(x / 1200 * np.pi), cv2.INTER_LINEAR, borderValue=(225, 225, 225))
    assert kinds(bent).count("carton") == len(ROWS)


def test_lines_in_reading_order_in_shadow():
    p = straighten(shaded(page()))
    lines = find_lines(p)
    assert [x.kind for x in lines] == ["header"] * 3 + ["carton"] * len(ROWS) + ["total"]
    tops = [x.box[1] for x in lines]
    assert tops == sorted(tops)
    for line in lines[3:-1]:
        assert line.crop.dtype == np.uint8 and line.crop.ndim == 2
        assert line.crop.shape[0] < 1.3 * PITCH and line.crop.shape[1] > 9 * PITCH
        assert np.median(line.crop) == 255 and line.crop.min() < 110


def test_red_print_and_ruled_lines_are_gone():
    rows = list(ROWS)
    line = [x for x in find_lines(straighten(page(rows))) if x.kind == "carton"][1]
    longest = max(int(np.diff(np.flatnonzero(np.r_[True, r > 200, True])).max()) for r in line.crop)
    assert longest < 0.8 * PITCH            # no dark run longer than a dash
    assert line.box[0] > 75                 # does not start at the red margin


def test_heading_below_the_red_line_is_not_a_carton_line():
    assert kinds(page(["Ship : Sea", ""] + ROWS)).count("carton") == len(ROWS)


def test_good_page_passes():
    assert judge(page()) == ""
    assert judge(shaded(page())) == ""


def test_poor_photos_are_named():
    assert "blurred" in judge(cv2.GaussianBlur(page(), (0, 0), 5))
    assert "dark" in judge((page() * 0.18).astype(np.uint8))
    assert "small" in judge(cv2.resize(page(), (320, 400), interpolation=cv2.INTER_AREA))
    assert "small" in judge(cv2.copyMakeBorder(cv2.resize(page(), (360, 450), interpolation=cv2.INTER_AREA),
                                               400, 400, 500, 500, cv2.BORDER_CONSTANT, value=(90, 90, 90)))
    assert "ruled lines" in judge(np.full((1200, 1000, 3), 200, np.uint8))


def test_cut_off_at_the_right():
    assert "cut off at the right" in judge(page()[:, :770])


def open_notebook(shown: int) -> np.ndarray:
    """The page with its fold and the first `shown` pixels of the page beside it, whose ruled lines stand half a line lower."""
    fold = np.full((1500, 60, 3), 90, np.uint8)
    beside = np.full((1500, 400, 3), 225, np.uint8)
    for y in range(385, 1480, 70):
        cv2.line(beside, (0, y), (399, y - 8), RULE, 3)
    return np.hstack([page(), fold, beside[:, :shown]])


def test_the_lines_of_the_page_beside_it_are_not_cut_off_writing():     # 28 Dec 2026: a whole page was sent back, "cut off at the right"
    for shown in (45, 90, 160):
        assert judge(open_notebook(shown)) == "", shown


def test_writing_that_is_cut_off_is_still_found():
    for width in (560, 580, 600, 640, 660, 680, 780):       # through a digit on three lines or more
        assert "cut off at the right" in judge(page()[:, :width]), width


def test_load(tmp_path):
    from PIL import Image
    path = tmp_path / "a.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6                        # the phone's mark for "turn 90 degrees clockwise"
    Image.fromarray(np.ascontiguousarray(np.rot90(page()))[:, :, ::-1]).save(path, exif=exif)
    img = load(path)
    assert img.shape == (1500, 1200, 3) and straighten(img).turned == 0
    Image.new("RGB", (4000, 3000)).save(path)
    assert max(load(path).shape) == prepare.LONG_SIDE
    path.write_bytes(b"not a photo")
    with pytest.raises(PhotoError):
        load(path)
    Image.new("RGB", (1, 1)).save(path)
    with pytest.raises(PhotoError, match="too small"):
        load(path)


def slanted_total(touch: bool, fold: bool = False) -> np.ndarray:
    """A total that climbs, below a bar that climbs with it. `touch`: the last carton line has a tail that runs into the bar."""
    img = page()
    y = 414 + 70 * len(ROWS)
    cv2.rectangle(img, (600, y + 5), (760, y + 65), (225, 225, 225), -1)            # not the usual level total
    cv2.line(img, (500, y + 40), (800, y - 45), PEN, 4, cv2.LINE_AA)
    if touch:
        cv2.line(img, (730, y - 75), (725, y - 24), PEN, 4, cv2.LINE_AA)
    text = np.zeros((300, 300), np.uint8)
    cv2.putText(text, "428", (90, 165), cv2.FONT_HERSHEY_SIMPLEX, 1.35, 255, 4, cv2.LINE_AA)
    text = cv2.warpAffine(text, cv2.getRotationMatrix2D((150, 150), 16, 1), (300, 300))
    part = img[y - 90:y + 210, 540:840]
    part[text > 100] = PEN
    if fold:
        cv2.line(img, (1196, 1330), (1193, 1420), PEN, 4)
        cv2.line(img, (1160, 1335), (1199, 1325), PEN, 4)
    return img


@pytest.mark.parametrize("touch, fold", [(False, False), (True, False), (True, True)])
def test_a_slanted_total_is_turned_level_without_the_bar(touch, fold):
    """An office's photo: the bar over the total touched the tail of the last line, was not seen as a bar, and 428 was read as 2."""
    totals = [line for line in find_all(straighten(slanted_total(touch, fold)), lines.LOOKS[2]) if line.kind == "total"]
    assert len(totals) == 1
    dark = totals[0].crop < 128
    n, _, box, middle = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    digits = [k for k in range(1, n) if box[k, 4] > 40]
    assert len(digits) == 3 and np.ptp(middle[digits, 1]) < 0.15 * dark.shape[0]      # three digits side by side, and nothing else


def test_the_digits_show_how_a_total_climbs():
    """Level bits of the notebook's lines around a climbing total, and a bar that climbs another way, do not decide."""
    digits = lambda climb: np.array([[600 + 45 * k, 1000 - climb * k, 30, 42, 300] for k in range(4)])
    assert _slope(digits(12), [0.0, 0.5, -13.0]) == -13.0                   # like the bar beside it
    assert _slope(digits(0), [-20.0, 0.4]) == 0.0 or abs(_slope(digits(0), [-20.0, 0.4])) < 1
    assert -18 < _slope(digits(12), []) < -12                               # no bar: like the digits alone
    assert _slope(digits(12)[:2], [-9.0]) == -9.0 and _slope(digits(12)[:2], []) == 0.0       # two digits show nothing


def test_a_last_carton_line_with_wide_gaps_stays_one():
    """Its columns stood so far apart that it was taken for the total."""
    img = page()
    y = 414 + 70 * (len(ROWS) - 1)
    img[y - 50:y + 8, 100:1190] = 225
    cv2.line(img, (0, 350 + 70 * len(ROWS)), (1199, 350 + 70 * len(ROWS)), RULE, 2)
    for x, text in ((112, "9"), (230, "42"), (380, "1x7"), (520, "7"), (610, "2.1"), (725, "1.4")):
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, PEN, 4, cv2.LINE_AA)
    assert [line.kind for line in find_lines(straighten(img))].count("carton") == len(ROWS)


def test_a_total_with_scraps_beside_it_is_no_carton_line():
    """"TOTAL = 558" with the shadow of the page behind it: strokes from edge to edge made it carton 31, and the total was missing."""
    img = page()
    y = 414 + 70 * len(ROWS)
    img[y - 60:y + 90, 100:1190] = 225                                  # without the total that page() writes
    cv2.line(img, (0, 350 + 70 * len(ROWS)), (1199, 350 + 70 * len(ROWS)), RULE, 2)
    cv2.line(img, (0, 350 + 70 * (len(ROWS) + 1)), (1199, 350 + 70 * (len(ROWS) + 1)), RULE, 2)
    cv2.putText(img, "TOTAL = 300", (330, y), cv2.FONT_HERSHEY_SIMPLEX, 1.35, PEN, 4, cv2.LINE_AA)
    for x in (100, 180, 800, 900, 980, 1060, 1120):
        cv2.line(img, (x, y - 14), (x + 9, y - 22), PEN, 4)
    found = [line for line in find_lines(straighten(img)) if line.kind in ("carton", "total")]
    assert [line.kind for line in found] == ["carton"] * len(ROWS) + ["total"]


def test_a_line_written_again_below_the_total_is_found_whole():
    img = page()
    y = 414 + 70 * (len(ROWS) + 2)
    for text in ("CORRECTIONS", "4 - 38 - 1x12 = 12 = 3.300 - 2.600"):
        cv2.putText(img, text, (110, y), cv2.FONT_HERSHEY_SIMPLEX, 1.35, PEN, 4, cv2.LINE_AA)
        y += 70
    found = find_all(straighten(img))
    assert [line.kind for line in found][-3:] == ["total", "note", "carton"] and [line.kind for line in found].count("carton") == len(ROWS) + 1
    assert abs(found[-1].box[2] - found[4].box[2]) < 0.5 * PITCH         # as wide as the line it replaces


def test_scraps_of_the_margin_line_are_no_digit_but_a_one_on_it_is(monkeypatch):
    img = page([r if r[0] != "1" else "1" + r[1:] for r in ROWS], left=130)
    for i in range(len(ROWS)):
        cv2.line(img, (75, 385 + 70 * i), (75, 408 + 70 * i), (75, 60, 125), 4)              # dark red, as print fades in a photo
    cv2.line(img, (76, 384), (76, 412), PEN, 5)                                              # a real 1 on the margin line of the first row
    lefts = lambda: [line.box[0] for line in find_lines(straighten(img)) if line.kind == "carton"]
    cleaned = lefts()
    monkeypatch.setattr(lines, "_margin_scraps", lambda *_: [])
    before = lefts()
    assert min(cleaned[1:]) - max(before[1:]) > 0.3 * PITCH              # the scraps were in front of the numbers
    assert abs(cleaned[0] - before[0]) < 0.1 * PITCH                     # the pen stroke stays


def test_a_page_that_is_soft_on_the_right_is_not_cut():
    img = page()
    soft = cv2.addWeighted(cv2.GaussianBlur(img, (0, 0), 4), 0.55, np.full_like(img, 225), 0.45, 0)
    img[:, 700:] = soft[:, 700:]
    assert straighten(img).image.shape[1] > 0.95 * straighten(page()).image.shape[1]


def test_a_first_ruled_line_that_was_not_found_does_not_join_two_lines(monkeypatch):
    img = page([])
    for i, text in enumerate(ROWS):                                      # the writing starts right below the red line
        cv2.putText(img, text, (110, 344 + 70 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.35, PEN, 4, cv2.LINE_AA)
    real = prepare._fill_gaps
    monkeypatch.setattr(prepare, "_fill_gaps", lambda rows, pitch: real(rows, pitch)[2:])         # without the red line and the first ruled line
    found = [line for line in find_lines(straighten(img)) if line.kind == "carton"]
    assert len(found) == len(ROWS) and max(line.box[3] for line in found) < 1.1 * PITCH


def below_the_table(*texts: str, first: int = 0) -> np.ndarray:
    """A page whose row between the last carton line and the total is written on too."""
    img = page()
    for i, text in enumerate(texts):
        cv2.putText(img, text, (110, 414 + 70 * (len(ROWS) + first + i)), cv2.FONT_HERSHEY_SIMPLEX, 1.35, PEN, 4, cv2.LINE_AA)
    return img


def missed(img: np.ndarray) -> int:
    shared: dict = {}
    find_all(straighten(img), lines.LOOKS[0], shared)
    return len(shared["missed"])


def test_a_last_line_that_was_not_found_leaves_its_ink(monkeypatch):
    """No carton number follows the last line: 496 was read as 406, and just these 90 pieces stood in the line that was missing."""
    assert missed(page()) == 0
    assert missed(below_the_table("11 - 48 - 1x10 = 10 = 3.100 - 2.400")) == 0           # found: it is a line of the table
    faded = below_the_table("11 - 48 - 1x10 = 10")                                       # its right half cannot be seen
    assert kinds(faded).count("carton") == len(ROWS) and missed(faded) == 1
    real = lines._longest_run

    def without_the_last(full, empty):
        found = real(full, empty)
        full[found[-1]] = False
        return found[:-1]
    monkeypatch.setattr(lines, "_longest_run", without_the_last)
    img = page()
    assert kinds(img).count("carton") == len(ROWS) - 1 and missed(img) == 1


def test_what_belongs_below_the_table_is_no_missed_line():
    assert missed(below_the_table("SEA")) == 0                                           # too short for a carton line
    assert missed(below_the_table("CORRECTIONS", "4 - 38 - 1x12 = 12 = 3.300 - 2.600", first=2)) == 0


@pytest.mark.parametrize("texts, one", [(("TOTAL CARTONS 10",), False), (("SHIP MODE : SEA",), False), (("11 - 48 - 1x10",), True), (("11 - 48", "1x10"), True),
                                        (("3.100",), True)])
def test_a_missed_line_is_told_from_words_below_the_table(texts, one):
    from packflow.reader import _missed_line
    from packflow.reader.recognise import Text
    found = [lines.Line("note", (100 + 300 * i, 710, 280, 40), np.zeros((1, 1))) for i in range(len(texts))]
    assert _missed_line([(700.0, 770.0)], found, {i: ((None, Text(t, ())), (None, Text(t, ()))) for i, t in enumerate(texts)}) == one
    assert not _missed_line([], found, {})


@pytest.mark.parametrize("x, h, taken", [(790, 44, True), (724, 44, False)])
def test_a_tick_beside_the_total_is_no_digit(x, h, taken):
    """Whoever checked the page ticked the total: 419 / was read as 4191. A stroke as near as a digit stays."""
    img = page()
    y = 414 + 70 * len(ROWS) + 60
    cv2.line(img, (x, y), (x + 22, y - h), PEN, 4, cv2.LINE_AA)
    cv2.line(img, (x + 22, y - h), (x + 25, y - h + 8), PEN, 4, cv2.LINE_AA)                 # with a small hook
    widths = [[line.box[2] for line in find_all(straighten(i)) if line.kind == "total"] for i in (page(), img)]
    assert len(widths[0]) == len(widths[1]) == 1 and (abs(widths[0][0] - widths[1][0]) < 4) == taken


@pytest.mark.parametrize("climb", [-38, -20, 0, 25])
def test_a_climbing_total_whose_digits_hang_together_is_turned_level(climb):
    """The bar under 1049 touched its digits, so there were no three digits to measure the slope by, and the number stayed as steep as it was."""
    from packflow.reader.lines import _slope_of_ink
    img = np.zeros((300, 300), np.uint8)
    cv2.putText(img, "1049", (90, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 1, 3)
    cv2.line(img, (85, 163), (215, 163), 1, 3)
    img = cv2.warpAffine(img, cv2.getRotationMatrix2D((150, 150), -climb, 1), (300, 300), flags=cv2.INTER_NEAREST)
    assert abs(_slope_of_ink(img > 0) - climb) <= 5


def test_the_number_that_the_lines_make_is_the_page_total_whatever_stands_behind_it():
    from packflow.reader import _missed_line
    from packflow.reader.recognise import Text
    row = [lines.Line("total", (60, 710, 300, 40), np.zeros((1, 1)))]
    both = lambda one, two: {0: ((None, Text(one, ())), (None, Text(two, ())))}
    place = [(700.0, 770.0)]
    assert not _missed_line(place, row, both("306 R4", "306 8409"), 306)
    assert _missed_line(place, row, both("306 R4", "306 8409"), 296) and _missed_line(place, row, both("306 R4", "806 8409"), 306)
    assert _missed_line(place, row, both("3061 R4", "3061 8409"), 306)
    assert not _missed_line(place, row, both("306 CA", "306209"), 306) and _missed_line(place, row, both("306209", "306209"), 306)


def test_a_word_near_the_edge_is_not_lost_because_of_a_crumb_beside_it():
    """AIR below the table, and a rest of a ruled line between it and the edge: both together looked like writing of the next page (29 December 2026)."""
    y = 414 + 70 * len(ROWS) + 200
    for crumb in (False, True):
        img = page()
        cv2.putText(img, "AIR", (1004, y), cv2.FONT_HERSHEY_SIMPLEX, 1.35, PEN, 4, cv2.LINE_AA)
        if crumb:
            cv2.line(img, (1130, y + 2), (1199, y + 2), PEN, 9)
        found = find_all(straighten(img))
        assert [line.kind for line in found].count("total") + [line.kind for line in found].count("note") == 2, crumb
    img = page()
    cv2.putText(img, "558", (1150, y), cv2.FONT_HERSHEY_SIMPLEX, 1.35, PEN, 4, cv2.LINE_AA)                 # cut off by the edge: that is the next page
    assert kinds(img) == kinds(page())
