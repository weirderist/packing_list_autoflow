"""Two readings of one page become one Sheet, and the whole way from a photo with made-up recognisers."""
import importlib
from dataclasses import replace

import cv2
import pytest

from packflow import reader
from packflow.checks import check
from packflow.reader.join import STEADY, join
from packflow.reader.parse import FIELDS, Ink, Written, parse
from packflow.reader.recognise import decode
from packflow.sheet import Row
from tests.test_reader_decode import table
from tests.test_reader_prepare import ROWS as DRAWN, page as drawn

TEXTS = [("header", "STYLE: T10S10-ABC-DEMO-100"), ("header", "ORDER: 990000001"), ("header", "ART: 100200"), ("header", "COL: BLUE"), ("header", "SHIP: SEA"),
         ("carton", "1-4-36/38-4X30-120=8.400-9.400"), ("carton", '5-"-1X10=10=2.800-3.500'), ("total", "130")]


def read(change=(), weak=None, sure=0.95):
    """A reading; `change` replaces texts by position, `weak` = (line, sign) that is hard to read."""
    out = []
    for i, (kind, text) in enumerate(TEXTS):
        text = dict(change).get(i, text)
        out.append(Written(kind, text, tuple(0.3 if weak == (i, k) else sure for k in range(len(text)))))
    return parse(out)


def unclear(sheet):
    return sheet.doubts + [d for r in sheet.rows for d in r.doubts]


def test_two_equal_readings_pass():
    sheet = join([read(), read(sure=0.85)])
    assert not unclear(sheet) and check(sheet) == []


def test_other_signs_for_the_same_values_are_equal():
    assert not unclear(join([read(), read({5: "1 TO 4 36/38 4X030=120=8.4-9.400", 6: "5 11 1X10=10=2800-3500"})]))


@pytest.mark.parametrize("change, doubt", [
    ({1: "ORDER: 990000007"}, "order number"), ({2: "ART: 100207"}, "article number"), ({4: "SHIP: AIR"}, "ship mode"), ({7: "180"}, "page total"),
    ({7: ""}, "page total"), ({3: "COL: ORANGE"}, "colour"), ({0: "STYLE: W99X44-QQQ-OTHER-777"}, "style"),
    ({5: "1-4-36/38-4X30-120=8.700-9.700"}, "gross weight"), ({5: "1-4-38/40-4X30-120=8.400-9.400"}, "size"),
    ({5: "1-4-36/38-4X20-80=8.400-9.400"}, "pieces"), ({5: "SCRIBBLE"}, "line")])
def test_disagreement_is_a_doubt_whoever_comes_first(change, doubt):
    assert doubt in unclear(join([read(), read(change)]))
    assert doubt in unclear(join([read(change), read()]))


def test_small_difference_in_words_keeps_the_surer_one():
    other = read({3: "COL: BLUF"}, sure=0.99)
    sheet = join([read(), other])
    assert sheet.colour == "BLUF" and not sheet.doubts


@pytest.mark.parametrize("weak, doubt", [((1, 8), "order number"), ((5, 0), "carton numbers"), ((5, 5), "size"), ((5, 10), "number of cartons"),
                                         ((5, 13), "pieces"), ((5, 15), "line total"), ((5, 20), "net weight"), ((5, 26), "gross weight"), ((7, 1), "page total")])
def test_one_weak_sign_in_either_reading_is_a_doubt(weak, doubt):
    assert unclear(join([read(weak=weak), read()])) == [doubt]
    assert unclear(join([read(), read(weak=weak)])) == [doubt]


def test_readings_without_confidence_are_doubts():
    bare = parse([Written(kind, text) for kind, text in TEXTS])
    assert "order number" in unclear(join([read(), bare]))


def looks(*twins):
    """One reader's looks at the page: it reads the same every time, but is not always equally sure of a digit that stands in both weights."""
    out = [read() for _ in twins]
    for page, twin in zip(out, twins):
        page.ink = [Ink({f: 9.0 for f in FIELDS}, twin=twin if k == 0 else 12.0) for k in range(2)]
    return out


@pytest.mark.parametrize("one, two, doubt", [
    ((9, 9, 9), (9, 9, 9), False), ((9, 8, 2), (9, 9, 9), False),               # one poor look of three does not matter
    ((9, 2, 3), (9, 9, 9), True), ((9, 9, 9), (3, 9, 4), True),                 # one good look of three is not enough
    ((9, 9, 9), (9, 4, 4), False), ((9, 9, 9), (9, 2, 2), True),                # the same look twice counts once: a sure one and one that is not
])
def test_a_digit_in_both_weights_is_clear_in_most_looks(one, two, doubt):
    """9.9 - 8.9 was 9.7 - 8.7: one look was sure, the others were not, and nothing on the page speaks against it."""
    assert 2 < STEADY < 9
    sheet = join([page for pair in zip(looks(*one), looks(*two)) for page in pair])
    assert any("gross" in d or "net" in d for d in sheet.rows[0].doubts) == doubt
    assert not sheet.rows[1].doubts


@pytest.mark.parametrize("line, total, doubt", [
    ("1-4-38/40-4X30-120=8.400-9.400", "130", "size"), ("1-4-36/38-4X30-120=8.400-9.400", "130", ""),
    ("1-4-36/38-4X20-80=8.400-9.400", "130", ""),                               # the page total proves the 30
    ("1-4-36/38-4X20-80=8.400-9.400", "140", "pieces"),                         # and here nothing does
])
def test_one_look_that_saw_something_else(line, total, doubt):
    """Three looks agree and are sure; the last one of the second reader read another value, and was not sure of it."""
    out = [read({7: total}), read({7: total}), read({7: total}), read({5: line, 7: total})]
    for page in out:
        page.ink = [Ink({f: 9.0 if page is not out[3] else 1.0 for f in FIELDS}, twin=12.0, one=12.0) for _ in range(2)]
        page.totals = {int(total): 0.0}                                         # each reader is sure of the page total
    assert join(out).rows[0].doubts == ([doubt] if doubt else [])


def test_pieces_that_do_not_fit_the_weight_are_marked_too():
    """51 pieces were read as 59 by both readers. The weights were right, and only they were marked: a person would have found nothing wrong."""
    pieces = [45, 47, 59, 49, 43, 41]                                           # the third line weighs as much as 51
    weigh = lambda n: 51 if n == 59 else n
    lines = [f"{k + 1}-38-1X{n}-{n}={weigh(n) * 0.2:.1f}00-{weigh(n) * 0.2 + 1:.1f}00" for k, n in enumerate(pieces)]
    total = sum(pieces)
    texts = [*TEXTS[:5], *(("carton", t) for t in lines), ("total", str(total))]
    out = [parse([Written(kind, t, (0.99,) * len(t)) for kind, t in texts]) for _ in range(2)]
    for page in out:
        assert not any(r.doubts for r in page.sheet.rows), page.sheet.rows
        page.ink = [Ink({f: 9.0 for f in FIELDS}, twin=12.0, one=12.0) for _ in lines]
        page.totals = {total: 0.0}
    sheet = join(out)
    rows = sheet.rows
    assert {"gross weight", "net weight"} <= set(rows[2].doubts)
    assert any(p.row == 2 and p.code in ("piece_weight", "unclear") for p in check(sheet))
    assert not any(r.doubts for k, r in enumerate(rows) if k != 2)


def test_the_box_size_needs_both_readings():
    line = lambda text: parse([Written(kind, t, (0.95,) * len(t)) for kind, t in [("header", text), *TEXTS]])
    assert join([line("BOX: 40x30x40, 40x30x20")] * 2).box == "40x30x40, 40x30x20" and not unclear(join([line("BOX: 40x30x40, 40x30x20")] * 2))
    assert "box size" in unclear(join([line("BOX: 40x30x40, 40x30x20"), line("BOX: 40x30x40, 40x30x30")])) and "box size" in unclear(join([line("BOX: 40x30x40"), read()]))


def test_one_reading_alone_never_passes_outside_development():
    sheet = join([read()])
    assert sheet.doubts and all(r.doubts for r in sheet.rows) and check(sheet)
    assert check(join([read()], development=True)) == []


def test_a_correction_only_one_reading_saw():
    lines = [Written(kind, text, (0.95,) * len(text)) for kind, text in TEXTS]
    fix = "1-4-36/38-4X30-120=8.500-9.500"
    a, b = (parse(lines + [Written("total", "CORRECTIONS", (0.9,) * 11), Written("total", t, (0.95,) * len(t))]) for t in (fix, "SCRIBBLE"))
    assert not unclear(join([a, a])) and join([a, a]).rows[0].net == 8500
    assert unclear(join([a, b])) and unclear(join([b, a]))


# --- an unclear order number and the ERP's own list

STYLE, OTHER = "T10S10-ABC-DEMO-100", "W99X44-QQQ-OTHER-777"
LISTED = {"990000001": [STYLE], "990000007": [OTHER], "980000001": [STYLE], "123456700": [STYLE]}


def seen_as(orders, end=9.0, style=STYLE):
    """A reading whose ink allows these order numbers, with their costs; nothing is sure."""
    page = read({0: f"STYLE: {style}"}, weak=(1, 8))
    page.orders, page.orders_end = dict(orders), end
    return page


def order_of(a, b, orders=LISTED):
    sheet = join([a, b], orders=orders)
    return "" if "order number" in sheet.doubts else sheet.order


def test_the_erp_settles_an_unclear_order_number():
    a, b = seen_as({"990000004": 0.2, "990000001": 1.9}), seen_as({"990000001": 0.4, "990000009": 0.6})         # neither 4 nor 9 is an order
    assert order_of(a, b) == order_of(b, a) == "990000001"
    assert order_of(a, b, None) == order_of(a, b, {}) == ""


@pytest.mark.parametrize("a, b", [
    (seen_as({"990000001": 0.4, "990000007": 0.9}), seen_as({"990000001": 0.4})),               # two orders of the ERP look alike here
    (seen_as({"990000001": 0.4}), seen_as({"980000001": 0.4})),                                 # the readers find different orders
    (seen_as({"990000001": 0.4}), seen_as({"990000004": 0.4})),                                 # one of them finds none
    (seen_as({"990000001": 7.5}), seen_as({"990000001": 0.4})),                                 # it is hardly what stands there
    (seen_as({"990000001": 0.4}, end=2.0), seen_as({"990000001": 0.4})),                        # not everything was looked at
    (seen_as({"990000007": 0.4}), seen_as({"990000007": 0.4})),                                 # the style on the sheet belongs to another order
    (seen_as({}), seen_as({}))])
def test_the_erp_does_not_settle_what_is_not_proven(a, b):
    assert order_of(a, b) == order_of(b, a) == ""


def test_a_clear_order_number_is_never_replaced():
    a, b = read(), read()
    a.orders = b.orders = {"990000001": 0.0, "123456700": 3.5}
    assert order_of(a, b, {"123456700": [STYLE]}) == "990000001"


# --- from a photo

class Fake:
    """Knows the drawn page by the order in which the lines come."""
    def __init__(self, texts):
        self.texts, self.calls = texts, 0

    def look(self, crop, kind="carton"):
        text = self.texts[self.calls % len(self.texts)]
        self.calls += 1
        return table(text), decode(table(text))


@pytest.fixture
def photo(tmp_path, monkeypatch):
    monkeypatch.setenv("PACKFLOW_HOME", str(tmp_path / "home"))
    file = tmp_path / "photo.png"
    file.write_bytes(cv2.imencode(".png", drawn())[1].tobytes())
    return file


def test_read_photo(photo, monkeypatch):
    texts = ["STYLE: AB12-TEST", "ORDER: 990000001", "COLOUR: GREEN", *(r.upper() for r in DRAWN), "300"]
    monkeypatch.setattr(reader, "_models", [Fake(texts), Fake(texts)])
    got = reader.read_photo(photo)
    assert got.retake is None and check(got.sheet) == [], got.sheet
    picture = cv2.imread(str(got.page))
    assert got.page.parent == photo.parent / "home" / "Read" and len(got.row_boxes) == len(DRAWN)
    tops = [y for _, y, _, _ in got.row_boxes]
    assert tops == sorted(tops) and all(x >= 0 and x + w <= picture.shape[1] and y + h <= picture.shape[0] for x, y, w, h in got.row_boxes)


def test_a_line_that_was_not_found_is_asked(photo, monkeypatch):
    """The last line fades on its right half: it is no carton line then, and the page total is read as what the other lines add up to."""
    img = drawn()
    cv2.putText(img, "11 - 48 - 1x10 = 10", (110, 414 + 70 * len(DRAWN)), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (120, 50, 35), 4, cv2.LINE_AA)
    photo.write_bytes(cv2.imencode(".png", img)[1].tobytes())
    texts = ["STYLE: AB12-TEST", "ORDER: 990000001", "COLOUR: GREEN", *(r.upper() for r in DRAWN), "11-48-1X10-10", "300"]
    monkeypatch.setattr(reader, "_models", [Fake(texts), Fake(texts)])
    sheet = reader.read_photo(photo).sheet
    assert sheet.doubts[-1] == "lines below carton 10" and "page total" in sheet.doubts and len(sheet.rows) == len(DRAWN)
    assert [p.code for p in check(sheet)][:2] == ["unclear", "unclear"]


def test_not_a_photo(photo, monkeypatch):
    monkeypatch.setattr(reader, "_models", [Fake([""])])
    photo.write_bytes(b"no picture")
    got = reader.read_photo(photo)
    assert got.sheet is None and "not a photo" in got.retake


def test_missing_models_are_named(photo, monkeypatch):
    monkeypatch.setattr(reader, "_models", None)
    monkeypatch.setattr(importlib.import_module("packflow.reader.recognise"), "load_recognisers", lambda: [], raising=False)
    with pytest.raises(reader.ReaderError, match="missing"):
        reader.read_photo(photo)


def test_a_reader_uses_its_heading_training_only_for_the_heading(tmp_path):
    from packflow.reader.recognise import Reader

    class Model:
        def __init__(self, file):
            self.name = file.name

        def probabilities(self, crop):
            return self.name

        text = staticmethod(str)

    one = Reader(Model, tmp_path / "reader_a.onnx")
    assert {one.read(None, kind) for kind in ("header", "note", "carton", "total")} == {"reader_a.onnx"}
    (tmp_path / "reader_a_heading.onnx").write_bytes(b"")
    two = Reader(Model, tmp_path / "reader_a.onnx")
    assert [two.read(None, kind) for kind in ("header", "note", "carton", "total")] == ["reader_a_heading.onnx"] * 2 + ["reader_a.onnx"] * 2


def test_the_bigger_pair_of_readers_is_used_only_when_it_is_whole(tmp_path, monkeypatch):
    from packflow.reader import recognise, recognise_b
    for kind in (recognise.Recogniser, recognise_b.RecogniserB):
        monkeypatch.setattr(kind, "__init__", lambda self, model: setattr(self, "file", model.name))
    files = lambda: [r.lines.file for r in recognise.load_recognisers(tmp_path)]
    for name in ("reader_a.onnx", "reader_b.onnx", "reader_a2.onnx"):
        (tmp_path / name).write_bytes(b"")
    assert files() == ["reader_a.onnx", "reader_b.onnx"]
    (tmp_path / "reader_b2.onnx").write_bytes(b"")
    assert files() == ["reader_a.onnx", "reader_b.onnx", "reader_a2.onnx", "reader_b2.onnx"]


def test_the_look_that_saw_both_boxes_is_shown():
    """The small box stood beside SEA, and one reader saw only the big one: the person had to type the other. It stays a question."""
    one, two = {4: "BOX: 40x30x40"}, {4: "BOX: 40x30x40, 40x30x20"}
    sheet = join([read(one, sure=0.4), read(two, sure=0.4), read(one, sure=0.4), read(two, sure=0.4), read(one, sure=0.4), read(one, sure=0.4)])
    assert sheet.box == "40x30x40, 40x30x20" and "box size" in sheet.doubts
    odd = {4: "BOX: 40x30x40, 47x39x21"}
    assert join([read(one, sure=0.4), read(odd, sure=0.4), read(one, sure=0.4), read(one, sure=0.4)]).box == "40x30x40"         # never a size that nobody uses


def test_cartons_counted_by_box_need_both_readers():
    said, other, none = ({4: f"BOX: 40x30x40{n}"} for n in (" = 4", " = 9", ""))
    assert join([read(said), read(said)]).by_box == {"40x30x40": 4}
    for one, two in ((said, none), (said, other), (none, none)):        # a number that only one of them saw proves nothing, and is no question either
        sheet = join([read(one), read(two)])
        assert sheet.by_box == {} and sheet.box == "40x30x40" and "box size" not in sheet.doubts
    many = {4: "BOX: 40x30x40 = 188"}                                   # more cartons than were read: the count stays, a line may be missing
    assert join([read(many), read(many)]).by_box == {"40x30x40": 188}


def test_two_box_sizes_with_no_gap_behind_the_count_need_the_other_reader():
    """26 Dec: "40x30x40=25  40x30x20=4". One reader saw no gap there, "=2540x30x20", which may be two things. The other saw all of it."""
    close, clear, other = "BOX 40x30x40=2540x30x20=4", "BOX 40x30x40=25 40x30x20=4", "BOX 40x30x40=25 60x30x20=4"
    sheet = join([read({4: close}), read({4: clear})])
    assert sheet.box == "40x30x40, 40x30x20" and "box size" not in sheet.doubts and sheet.by_box == {"40x30x20": 4}
    for second in (other, "BOX 40x30x40=25 40x3", "BOX 40x30x40"):
        assert "box size" in join([read({4: close}), read({4: second})]).doubts, second
    assert "box size" in join([read({4: "BOX 40x30x40=1860x30x20=4"}), read({4: clear})]).doubts


def ship_looks(*pairs):
    """Readings of several looks; each is what the first and what the second reader see on the line of the ship mode: a text, and how sure its last three letters are."""
    out = []
    for n, pair in enumerate(pairs):
        for text, sure in pair:
            page = [Written(kind, t, (0.95,) * len(t)) for kind, t in TEXTS]
            page[4] = Written("header", text, tuple(0.5 + n / 1000 for _ in text[:-3]) + (sure,) * 3)
            out.append(parse(page))
    return out


SLIPS, CLEAR = ("SHION NT:SEA", 0.9), ("SHIPMENT:- SEA", 0.9)


def test_the_ship_mode_counts_when_only_its_label_is_hard_to_read():
    """A maker wrote "SHIPMENT:- SEA": one reader never saw the label right, the other was not sure of the colon, and both saw SEA in every look."""
    sheet = join(ship_looks((SLIPS, CLEAR), (("SHIANE NT SEA", 0.9), ("SHIPMENT : SEA", 0.9))))
    assert sheet.ship == "SEA" and not sheet.doubts
    air = join(ship_looks((("SHIPMENT BY:AIR", 0.9), ("SHION NT:AIR", 0.9)), (("SHIP:AIR", 0.9), ("SHIP: AIR", 0.9))))
    assert air.ship == "AIR" and not air.doubts


def test_the_ship_mode_counts_when_a_reader_saw_it_clearly_once_and_three_times_in_all():
    """26 Dec: "SHIP - SEA" was asked. One reader saw SEA with 0.76, 1.0 and 0.69 beside a label that it could not read well, the other saw it clearly each time."""
    slip = lambda sure, word="SEA": (f"SHION NT:{word}", sure)
    assert not join(ship_looks((slip(0.76), CLEAR), (slip(0.95), CLEAR), (slip(0.69), CLEAR))).doubts
    for third in (slip(0.4), slip(0.4, "AIR")):
        assert "ship mode" in join(ship_looks((slip(0.76), CLEAR), (slip(0.95), CLEAR), (third, CLEAR))).doubts
    assert "ship mode" in join(ship_looks(*[(slip(0.76), CLEAR)] * 3)).doubts


@pytest.mark.parametrize("second", [
    None,                                                       # only one look
    ("same", "same"),                                           # the same look given again
    (("SHION NT:SEA", 0.7), CLEAR),                             # one reader is not sure of the letters a second time
    (("SHION NT:AIR", 0.3), CLEAR), (SLIPS, ("SHIPMENT : AIR", 0.3)),           # somebody saw the other word, however faintly
    (("SHION NT:AEA", 0.4), CLEAR), (("SHION NT", 0.4), CLEAR), (("SHION NT:SIR", 0.4), CLEAR),       # as near to the other word
    (("SHIRT NO:SEA", 0.9), CLEAR)])                            # not the label of the ship mode
def test_the_ship_mode_is_asked_when_anything_speaks_against_it(second):
    if second == ("same", "same"):
        readings = ship_looks((SLIPS, CLEAR)) * 2
    else:
        readings = ship_looks((SLIPS, CLEAR), *([second] if second else []))
    assert "ship mode" in join(readings).doubts


@pytest.mark.parametrize("text", ["SHIPMENT : A1R SEA", "SHIPMENT : 5EA AIR", "SHIPMENT:AIRSEA", "SHIPMENT : AIR SEA", "SHIP : SEAAIR", "SHIP MODE A1R/SEA", "SHIPMENT : SEA A1R", "SHIPMENT : 5E4 AIR"])
def test_both_words_on_the_line_are_asked_because_one_of_them_is_circled(text):
    """The last word won when the first was read a little wrong and taken for the end of the label."""
    assert "ship mode" in join(ship_looks(((text, 0.95), (text, 0.95)), ((text, 0.95), (text, 0.95)))).doubts


def test_the_cartons_counted_on_the_paper_tell_of_a_lost_line():
    """Nine big cartons on the paper, four were read, and the total was misread so that it fits: the count must not be dropped because it is larger than the last carton."""
    from packflow.checks import check
    page = {4: "BOX: 40x30x40 = 9, 40x30x20 = 1"}
    assert [p.text for p in check(join([read(page), read(page)]))] == ["The paper says 9 cartons of 40x30x40 and 1 carton of 40x30x20, but by the weights there are 4 and 1. "
                                                                      "Is a line missing? If not, compare gross and net of every line"]


def test_a_printed_label_that_one_reader_cannot_read():
    """"SHIP - SEA" with the first word in small print: one reader saw only SEA there, in every look."""
    small, plain = ("00P  SEA", 0.95), ("SHIP: SEA", 0.95)
    assert join(ship_looks(*[(small, plain)] * 4)).ship == "SEA" and "ship mode" not in join(ship_looks(*[(small, plain)] * 4)).doubts
    assert "ship mode" in join(ship_looks(*[(small, plain)] * 3)).doubts and join(ship_looks(*[(small, small)] * 5)).ship == ""
    assert "ship mode" in join(ship_looks(*[(small, plain)] * 4, (("00P  AIR", 0.3), plain))).doubts


def test_another_air_on_the_page_keeps_the_question():
    readings = ship_looks((SLIPS, CLEAR), (("SHIANE NT SEA", 0.9), CLEAR))
    air = parse([*(Written(kind, t, (0.95,) * len(t)) for kind, t in TEXTS[:4]), Written("header", "BY AIR", (0.4,) * 6), Written("header", *[CLEAR[0], (0.9,) * 14]),
                 *(Written(kind, t, (0.95,) * len(t)) for kind, t in TEXTS[5:])])
    assert "ship mode" in join([*readings, air, air]).doubts


@pytest.mark.parametrize("pieces, net, gross, asked", [(23, "6.400", "7.100", True), (17, "4.800", "5.500", False), (20, "5.600", "6.300", False), (23, "6.400", "7.400", False)])
def test_a_heavy_small_carton_is_asked(pieces, net, gross, asked):
    """7.4 / 6.4 read as 7.1 / 6.4 by all four readers: one digit makes the full carton a small one, and every rule still fits."""
    line, total = f"6-38-1X{pieces}-{pieces}={net}-{gross}", 130 + pieces
    pages = [parse([Written(k, t, (0.95,) * len(t)) for k, t in [*TEXTS[:7], ("carton", line), ("total", str(total))]]) for _ in range(2)]
    for page in pages:
        page.ink = [Ink({f: 9.0 for f in FIELDS}, twin=12.0, one=12.0) for _ in range(3)]
        page.totals = {total: 0.0}
    sheet = join(pages)
    assert ("gross weight" in sheet.rows[2].doubts) == asked and not sheet.rows[0].doubts and not sheet.rows[1].doubts


# --- what is suggested where a person is asked anyway (26 Dec: a sheet from an office)

def _asked(*changes):
    """Ten lines with 20 pieces a carton and boxes of 1 kg; `changes`: line -> other values and doubts."""
    from packflow.reader.join import _suggested
    rows = [Row(i + 1, i + 1, str(36 + 2 * (i // 2)), 1, 20, 20, 8000 + 100 * (i // 2), 7000 + 100 * (i // 2), []) for i in range(10)]
    for k, values in changes:
        rows[k] = replace(rows[k], **values)
    _suggested(rows)
    return rows


def test_a_carton_number_between_its_neighbours_is_suggested_and_still_asked():
    row = _asked((7, dict(first=85, last=85, doubts=["carton numbers"])))[7]
    assert (row.first, row.last, row.doubts) == (8, 8, ["carton numbers"])
    row = _asked((7, dict(first=85, last=85, doubts=[])))[7]                                        # nobody would be asked: nothing is changed
    assert (row.first, row.last) == (85, 85)
    row = _asked((7, dict(first=6, last=8, cartons=0, doubts=["line"])))[7]                         # "6-8" with 1 x 20 = 20, between 7 and 9
    assert (row.first, row.last, row.cartons, row.doubts) == (8, 8, 1, ["line"])
    row = _asked((7, dict(first=6, last=8, cartons=0, pieces=9, doubts=["line"])))[7]
    assert (row.first, row.last, row.cartons) == (6, 8, 0)                                          # 1 x 9 is not 20
    rows = _asked((7, dict(first=85, last=85, doubts=["carton numbers"])), (8, dict(first=10, last=10)))
    assert (rows[7].first, rows[7].last) == (85, 85)                                                # the line below does not follow


# --- 0.9.10: what the rest of the page proves, and what it never replaces

def _pages(lines, total, second=None, **ink):
    """Two readers, one look each: `second` = what the other reader saw in some lines."""
    out = []
    for change in ({}, second or {}):
        texts = [*TEXTS[:5], *(("carton", change.get(k, t)) for k, t in enumerate(lines)), ("total", str(total))]
        page = parse([Written(kind, t, (0.99,) * len(t)) for kind, t in texts])
        page.ink = [Ink({f: 9.0 for f in FIELDS}, **{"twin": 12.0, "one": 12.0, "steady": 12.0, **ink}) for _ in lines]
        page.totals = {total: 0.0}
        out.append(page)
    return out


RESTS = [*(f"{k + 1}-38-1X{n}-{n}={n * 0.2:.1f}00-{n * 0.2 + 1:.1f}00" for k, n in enumerate([45, 47, 49, 43, 41])), "6-38-1X25-25=5.800-6.800"]          # 25 pieces weigh 5.0 elsewhere


def test_an_unusual_weight_is_asked_although_the_page_total_fits():
    """A real sheet: 32 pieces struck out, 29 written above, and the total left as it was. The pieces and the total agreed on 32, and only the weight told."""
    assert {"gross weight", "net weight"} <= {*join(_pages(RESTS, 250)).rows[5].doubts} and not any(r.doubts for r in join(_pages(RESTS, 250)).rows[:5])


def _many(lines, total, times=4, change=None):
    out = []
    for n in range(times):
        pages = _pages(lines, total, (change or {}).get(n))
        pages[0].pair = pages[1].pair = n % 2
        out += pages
    return out


def test_an_unusual_weight_goes_in_when_no_look_of_either_reader_shows_anything_else():
    """26 Dec, 10 of 47 questions about weights on 51 real sheets: rest cartons that weigh what stands there. Where 32 pieces were struck out for 29, some looks saw the 29."""
    assert not join(_many(RESTS, 250)).rows[5].doubts
    assert join(_many(RESTS, 250, times=3)).rows[5].doubts                                          # too few looks
    assert join(_many(RESTS, 251)).rows[5].doubts                                                   # the page total does not stand behind the pieces
    for line in ("6-38-1X22-22=5.800-6.800", "6-38-1X25-25=5.300-6.300", "6-38-1X25-25=5.800-6.500"):
        assert join(_many(RESTS, 250, change={2: {5: line}})).rows[5].doubts, line                  # one look of eight
    pages = _many(RESTS, 250)
    for page in pages[::2]:
        page.ink[5].twin = 6.0                                                                      # a digit that could be another one, for one reader
    assert join(pages).rows[5].doubts


def test_a_clear_weight_proves_the_other_one_by_the_box():
    """26 Dec, 5 questions on 40 real sheets: 11.300 was clear, one look had a doubt about the 10.300 beside it, and nobody saw the 10.600 of the small box."""
    def pages(other=None, said=None):
        out = _many(RESTS[:5], 225, change={3: {2: other}} if other else None)
        for page in out[::2]:
            page.ink[2].margins["net"] = 1.0
            page.ink[2].said = {("net", said)} if said else set()
        return out
    assert not join(pages()).rows[2].doubts
    assert join(pages("3-38-1X49-49=10.100-10.800")).rows[2].doubts and join(pages(said=9300)).rows[2].doubts
    both = pages()
    for page in both[::2]:
        page.ink[2].margins["gross"] = 1.0
    assert join(both).rows[2].doubts


FRONT = ["1-5-1X45-45=9.000-10.000", "2-5-1X47-47=9.400-10.400", "3-6-1X49-49=9.800-10.800", "4-6-1X43-43=8.600-9.600", "5-7-1X41-41=8.200-9.200", "6-7-1X40-40=8.000-9.000"]


def test_a_look_that_divided_the_digits_in_another_way_says_nothing_about_number_and_size():
    """26 Dec, children's sizes, "12-127 01x32": 2 looks of 14 saw 1 to 2 and size 12 there, and 12 of 13 lines were asked. The numbers go on from line to line and the pieces are proven."""
    lines = [t.replace("-5-1X", "-42-1X").replace("-6-1X", "-44-1X").replace("-7-1X", "-46-1X") for t in FRONT]
    other = lines[2].replace("3-44", "13-48")
    assert not any(r.doubts for r in join(_many(lines, 265, change={2: {2: other}})).rows)
    size = lines[2].replace("-44-", "-46-")                                                         # the right number and another size
    assert join(_many(lines, 265, change={2: {2: size}})).rows[2].doubts == ["size"]
    assert join(_many(lines, 264, change={2: {2: other}})).rows[2].doubts                           # the pieces are not proven: a line may be missing
    gap = [*lines[:3], *(t.replace(t[0], str(int(t[0]) + 1), 1) for t in lines[3:])]
    assert join(_many(gap, 265, change={2: {2: gap[2].replace("3-44", "13-48")}})).rows[2].doubts   # it does not go on to the line below


def test_what_is_no_size_is_no_question():
    lines = [t.replace("-5-1X", "-42/44-1X").replace("-6-1X", "-46/48-1X").replace("-7-1X", "-50/52-1X") for t in FRONT]
    for other, asked in (("47/48", False), ("36/38", False), ("46/56", False), ("50/52", True), ("42/44", True)):
        assert (join(_many(lines, 265, change={2: {2: lines[2].replace("46/48", other)}})).rows[2].doubts == ["size"]) == asked, other


def test_the_page_total_proves_no_pieces_that_do_not_go_with_the_weight():
    """The same sheet: one reader was not sure of the 32, the total said 32, and nobody asked about the line any more."""
    for net, asked in ((5.0, False), (6.4, True)):                                                                   # 25 pieces weigh 5.0 elsewhere
        pages = _pages([*RESTS[:5], f"6-38-1X25-25={net:.3f}-{net + 1:.3f}"], 250)
        pages[1].ink[5].margins.update(pieces=0.5, total=0.5)                                                        # it saw the number, and not clearly
        pages[1].sheet.rows[5].doubts = ["pieces", "line total"]
        assert bool(join(pages).rows[5].doubts) == asked
        pages[1].ink[5] = Ink({}, unknown=["pieces", "line total"])                                                  # it did not see it: then nothing on the page takes its place
        assert join(pages).rows[5].doubts


def _another(clear, thin=False, other=(9800, 8800), row=2):
    """45 pieces with 9.2 and 8.2 kg like every other line. Each reader could also take the weights for `other`, by so many nats."""
    lines = [f"{k + 1}-38-1X45-45=8.200-9.200" for k in range(6)]
    pages = _pages(lines, 270)
    for page in pages:
        page.ink[row] = Ink({f: 9.0 for f in FIELDS}, twin=12.0 if thin else clear, one=clear if thin else 12.0, steady=12.0, others={other: (clear, thin)})
    return join(pages).rows[row].doubts


def test_the_other_lines_never_argue_an_unclear_digit_away():
    """8.200 or 8.800, 26 Dec: 600 g more do not go with 45 pieces. For a day that made the 8 less likely. But some weights really do not go with their pieces, and 7 of 22 wrong
    pages of a safety test came in that way."""
    assert _another(12.0) == []
    for other in ((9800, 8800), (9300, 8300)):
        assert set(_another(3.0, other=other)) == {"gross weight", "net weight"}
    assert _another(1.0) and _another(4.0, thin=True, other=(9500, 8500))                                            # the ink has to say something too


def test_a_lost_zero_is_asked_only_where_the_other_box_is_possible():
    lines = [f"{k + 1}-38-1X45-45=9.100-10.100" for k in range(5)]
    heavy, light = [*lines, "6-38-1X45-45=9.000-10.000"], [*lines, "6-38-1X25-25=5.000-6.000"]
    assert join(_pages(heavy, 270, short=True)).rows[5].doubts == []                                                # nobody packs 9.3 kg into the small box
    assert {"gross weight", "net weight"} <= {*join(_pages(light, 250, short=True)).rows[5].doubts}                  # 5.3 kg could be in it


def test_the_rest_of_the_page_never_takes_the_place_of_the_second_reader():
    """The total and the lines around say 45 pieces and carton 3. Only one of the two readers saw that."""
    lines = [f"{k + 1}-38-1X{45 + k}-{45 + k}={9 + k / 10:.1f}00-{10 + k / 10:.1f}00" for k in range(6)]
    total = sum(45 + k for k in range(6))
    assert not any(r.doubts for r in join(_pages(lines, total)).rows)
    assert join(_pages(lines, total, {2: lines[2].replace("47", "41")})).rows[2].doubts
    assert join(_pages(lines, total, {2: lines[2].replace("3-38", "8-38", 1)})).rows[2].doubts
