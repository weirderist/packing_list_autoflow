"""Two readings of one page become one Sheet, and the whole way from a photo with made-up recognisers."""
import importlib

import cv2
import pytest

from packflow import reader
from packflow.checks import check
from packflow.reader.join import join
from packflow.reader.parse import Written, parse
from packflow.reader.recognise import decode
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
