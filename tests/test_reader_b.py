"""The second recogniser without its trained model: what goes into the net and how its answer is read. Made-up data only."""
import itertools

import cv2
import numpy as np
import pytest

from packflow.reader import recognise_b as b
from packflow.reader.recognise import ALPHABET

CLASSES = len(ALPHABET) + 1


def drawn(text="7-44-1x25", scale=1.6, slope=0.0, slant=0.0, dark=0):
    img = np.full((130, 700), 255, np.uint8)
    cv2.putText(img, text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, scale, dark, 4, cv2.LINE_AA)
    m = np.float32([[1, -slant, slant * 65], [slope, 1, -slope * 350]])
    return cv2.warpAffine(img, m, (700, 130), borderValue=255)


def steps(*signs, blank=0.0):
    """Probabilities per step from {sign: share}; the rest is spread over everything."""
    out = np.full((len(signs), CLASSES), 1e-4)
    for t, some in enumerate(signs):
        for c, share in some.items():
            out[t, ALPHABET.index(c) + 1 if c else 0] = share
    return out / out.sum(1, keepdims=True)


def height_and_middle(flat):
    ys = np.flatnonzero((flat > 0.4).any(1))
    return ys[-1] - ys[0] + 1, (ys[0] + ys[-1]) / 2


@pytest.mark.parametrize("scale", [1.3, 1.6, 2.0])
def test_digits_get_one_height_whatever_the_writing_size(scale):
    tall, middle = height_and_middle(b.level(b.shrink(drawn("444444444", scale))))
    assert abs(tall - b.DIGIT) <= 4 and abs(middle - b.HEIGHT / 2) <= 2


def test_slope_and_slant_are_taken_out():
    plain = b.level(b.shrink(drawn("1411411411411")))
    bent = b.level(b.shrink(drawn("1411411411411", slope=0.05, slant=0.3)))
    assert abs(height_and_middle(plain)[0] - height_and_middle(bent)[0]) <= 4
    sharp = lambda flat: float((flat.sum(0) ** 2).sum() / flat.sum() ** 2)
    assert sharp(bent) > 0.8 * sharp(plain)


def test_faint_writing_looks_like_dark_writing():
    dark, faint = b.network_input(drawn()), b.network_input(drawn(dark=110))
    assert dark.shape == faint.shape and np.abs(dark[0] - faint[0]).mean() < 0.02


@pytest.mark.parametrize("crop", [np.full((60, 100), 255, np.uint8), np.zeros((9, 9), np.uint8), np.full((150, 3000), 255, np.uint8)])
def test_odd_crops_do_no_harm(crop):
    x = b.network_input(crop)
    assert x.shape[:2] == (2, b.HEIGHT) and x.shape[2] % 8 == 0 and x.shape[2] <= b.LIMIT and np.isfinite(x).all()


def test_text_and_repeats():
    got = b.decode(steps({"1": .99}, {"1": .99}, {"": .99}, {"1": .99}, {"7": .99}))
    assert got.text == "117" and len(got.confidence) == 3 and min(got.confidence) > 0.9
    assert b.decode(steps({"": .99}, {"": .99})).text == ""


def test_a_close_second_digit_lowers_only_its_own_sign():
    got = b.decode(steps({"4": .99}, {"": .99}, {"1": .55, "7": .44}, {"": .99}, {"8": .99}))
    assert got.text == "418"
    assert got.confidence[1] < 0.6 and got.confidence[0] > 0.9 and got.confidence[2] > 0.9


def test_a_sign_nearly_missing_or_nearly_doubled_is_not_sure():
    assert b.decode(steps({"4": .99}, {"0": .55, "": .44}, {"": .99}, {"8": .99})).confidence[1] < 0.6
    assert b.decode(steps({"4": .99}, {"0": .99}, {"0": .55, "": .44}, {"0": .99}, {"8": .99})).confidence[1] < 0.6


def test_confidence_equals_counting_every_path():
    """The quick way against the slow one: all paths of four steps over three signs."""
    rng = np.random.default_rng(5)
    prob = np.zeros((5, 4))
    prob[:] = rng.dirichlet(np.ones(4), 5)
    chance = {}
    for path in itertools.product(range(4), repeat=5):
        text = tuple(c for t, c in enumerate(path) if c and (t == 0 or c != path[t - 1]))
        chance[text] = chance.get(text, 0) + np.prod([prob[t, c] for t, c in enumerate(path)])
    for text in [(1, 2), (1, 1), (3, 1, 2), (2,)]:
        for i, got in enumerate(b.weigh(prob, list(text))):
            other = sum(chance.get(text[:i] + (c,) + text[i + 1:], 0) for c in (1, 2, 3) if c != text[i])
            extra = [sum(chance.get(text[:k] + (c,) + text[k:], 0) for c in (1, 2, 3)) for k in (i, i + 1)]
            want = chance[text] / (chance[text] + other + chance.get(text[:i] + text[i + 1:], 0) + max(extra))
            assert got == pytest.approx(want, rel=1e-6)


def test_errors_are_put_at_the_digit_they_belong_to():
    from tools.train_reader_b import against
    places = against("4711", "4117", (.9, .8, .7, .6))
    assert len(places) == 9 and places[1] == ("4", .9)
    assert [p[0] for p in against("123", "123", (1, 1, 1))] == ["", "1", "", "2", "", "3", ""]
    assert against("123", "13", (.9, .5))[3] == ("", .5)                    # left out: as sure as the signs beside it
    assert against("13", "183", (.9, .4, .9))[2] == ("8", .4)               # one too many


def test_only_a_wrong_line_that_the_checks_miss_counts_as_let_through():
    from packflow.sheet import Row, Sheet
    from tools.train_reader_b import passes
    page = Sheet("W11S11-ABC-DEFGH-111", "139999999", "111111", "RED", "", 62,
                 [Row(1, 1, "44", 1, 31, 31, 9500, 8500), Row(2, 2, "46", 1, 31, 31, 9500, 8500)])
    assert not passes(page, 1, "2-46-1x31-31-9.500 8.500")                  # right
    assert not passes(page, 1, "2-46-1x37-31-9.500 8.500")                  # the product shows it
    assert passes(page, 1, "2-48-1x31-31-9.500 8.500")                      # only the ERP's size list could show it


def test_how_sure_each_sign_is_is_only_worked_out_when_asked(monkeypatch):
    """It took a fifth of the reading time, and nobody looks at it when the page fits as a whole."""
    asked, weigh = [], b.weigh
    monkeypatch.setattr(b, "weigh", lambda prob, code: asked.append(1) or weigh(prob, code))
    got = b.decode(steps({"1": .99}, {"": .99}, {"7": .99}))
    assert got.text == "17" and len(got.confidence) == 2 and bool(got.confidence) and not asked
    assert min(got.confidence) > 0.9 and list(got.confidence[:1]) == [got.confidence[0]] and len(asked) == 1
