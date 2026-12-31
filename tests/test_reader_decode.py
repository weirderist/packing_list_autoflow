"""From probability tables to a page that obeys the rules. All values are made up."""
import itertools
import math
import re
from dataclasses import replace

import numpy as np
import pytest

from packflow.checks import check
from packflow.reader import decode as D
from packflow.reader.join import join
from packflow.reader.parse import Written
from packflow.reader.recognise import ALPHABET, decode

HEADER = ["STYLE NO:T10S10-ABC-DEMO-100", "ORDER NO:990000001", "AR.NO:100200"]
ROWS = ["1-4-36/38-4x30-120-9.400 8.400", "5-\"-1x10-10-3.500 2.800", "6-7-40/42-2x29-58-9.600 8.600", "8-\"-1x15-15-5.150 4.450".replace("50", "00"),
        "9-44/46-1x28-28-9.800 8.800", "10-48/50-1x27-27-10.000 9.000"]
TOTAL = 120 + 10 + 58 + 15 + 28 + 27


def table(text, other=None):
    """A sure reading of the text. `other`: position -> {sign: probability}; the sign that is written keeps the rest."""
    p = np.full((2 * len(text) + 1, len(ALPHABET) + 1), 1e-7)
    p[::2, 0] = 1
    for i, sign in enumerate(text):
        chances = dict((other or {}).get(i, {}))
        chances.setdefault(sign, 1 - sum(chances.values()))
        for c, q in chances.items():
            p[2 * i + 1, ALPHABET.index(c) + 1] = q
    return p / p.sum(1, keepdims=True)


def read(rows=ROWS, total=str(TOTAL), other=None, header=HEADER, after=(), limits=D.LIMITS):
    """`other`: line of the page (the total is "total") -> what table() takes."""
    other = other or {}
    lines = [("header", t, None) for t in header] + [("carton", t, other.get(i)) for i, t in enumerate(rows)]
    lines += [("total", total, other.get("total"))] + [("total", t, None) for t in after]
    tables = [table(t, o) for _, t, o in lines]
    best = [decode(p) for p in tables]
    return D.decode_page([Written(kind, b.text, tuple(b.confidence)) for (kind, _, _), b in zip(lines, best)], tables, limits)


def fields(row):
    return row.first, row.last, row.size, row.cartons, row.pieces, row.total, row.gross, row.net


def at(text, part, k=0):
    """Position of the k-th sign of the first place where `part` stands."""
    return text.index(part) + k


def test_texts_have_their_true_probability():
    """The search against counting every path of a small table."""
    rng = np.random.default_rng(1)
    small = rng.dirichlet(np.ones(4) * 0.6, 6)
    p = np.zeros((6, len(D.SIGNS)))
    use = [0, 1, 2, 3]
    p[:, use] = small
    want = {}
    for path in itertools.product(use, repeat=6):
        text = "".join(D.SIGNS[c] for t, c in enumerate(path) if c and (t == 0 or c != path[t - 1]))
        want[text] = want.get(text, 0) + math.prod(small[t, c] for t, c in enumerate(path))
    found, whole = D.texts(p, depth=60, width=10 ** 6)
    assert whole == 60 and set(found) == set(want)
    low = -math.log(max(want.values()))
    total = -math.log(sum(want.values()))
    shift = found[max(want, key=want.get)] - low
    assert abs(total) < 1e-9 and all(abs(found[t] + math.log(q) - shift) < 1e-6 for t, q in want.items())


def test_a_clear_page():
    got = read()
    sheet = join([got, got])
    assert check(sheet) == [] and sheet.order == "990000001" and sheet.total == TOTAL and got.sources == [3, 4, 5, 6, 7, 8]
    assert fields(sheet.rows[0]) == (1, 4, "36/38", 4, 30, 120, 9400, 8400)
    assert [r.size for r in sheet.rows] == ["36/38", "36/38", "40/42", "40/42", "44/46", "48/50"]


@pytest.mark.parametrize("line, part, k, wrong", [(0, "30-", 0, "8"), (0, "120", 1, "7"), (0, "1-4", 2, "9"), (2, "2x29", 0, "7"), ("total", str(TOTAL), 0, "7"),
                                                  (4, "9-44", 0, "4")])
def test_the_sums_decide_a_digit_that_two_shapes_fit(line, part, k, wrong):
    text = str(TOTAL) if line == "total" else ROWS[line]
    got = read(other={line: {at(text, part, k): {wrong: 0.55}}})        # the best text alone is wrong
    assert check(got.sheet) == [] and got.sheet.rows == read().sheet.rows


@pytest.mark.parametrize("line, part, k, wrong", [(0, "30-", 0, "8"), (0, "120", 1, "7"), ("total", str(TOTAL), 0, "7")])
def test_what_the_ink_hardly_shows_is_never_chosen(line, part, k, wrong):
    text = str(TOTAL) if line == "total" else ROWS[line]
    assert check(read(other={line: {at(text, part, k): {wrong: 0.98}}}).sheet)


@pytest.mark.parametrize("line, new, code", [(0, "1-4-36/38-4x30-130-9.400 8.400", "product"), (0, "1-4-36/38-4x30-120-9.400 8.900", "weights"),
                                             (4, "8-44/46-1x28-28-9.800 8.800", "carton_order"), (4, "9-44/46-1x23-23-9.800 8.800", "total"),
                                             (0, "1-5-36/38-4x30-120-9.400 8.400", "carton_count")])
def test_a_slip_of_the_writer_is_refused_and_named(line, new, code):
    rows = [new if i == line else t for i, t in enumerate(ROWS)]
    sheet = read(rows).sheet
    assert code in {p.code for p in check(sheet)}
    assert sheet.total == TOTAL                                         # as written, nothing repaired


def test_a_wrong_page_total_is_refused():
    assert "total" in {p.code for p in check(read(total=str(TOTAL + 10)).sheet)}


def test_two_pages_that_both_fit():
    """4x30=120 or 4x20=80: every digit may be either, and so may the page total. The rules fit both, so neither counts."""
    a, b = ROWS[0], str(TOTAL)
    other = {0: {at(a, "30-"): {"2": 0.4}, at(a, "120"): {" ": 0.4}, at(a, "120", 1): {"8": 0.4}}, "total": {0: {"2": 0.4}, 1: {"1": 0.4}}}
    assert TOTAL - 40 == 218 and str(TOTAL) == "258"
    got = read(other=other)
    names = {d for r in got.sheet.rows for d in r.doubts} | {*got.sheet.doubts}
    assert {"pieces", "line total", "page total"} <= names and got.sheet.rows[0].doubts and not got.sheet.rows[1].doubts, (a, b)


def test_both_weights_misread_alike():
    """9.400 8.400 or 9.700 8.700: the box fits both ways."""
    a = ROWS[0]
    got = read(other={0: {at(a, "9.400", 2): {"7": 0.3}, at(a, "8.400", 2): {"7": 0.3}}})
    assert got.sheet.rows[0].doubts == ["gross weight", "net weight"]


def test_a_small_box_that_is_too_heavy():
    """8.400 read as 8.700 beside 9.400 would be a small box, but nobody packs 30 pieces and 8.7 kg into it."""
    assert "net weight" in read([ROWS[0].replace("8.400", "8.700"), *ROWS[1:]]).sheet.rows[0].doubts


def two_sizes(row, size, other, chance):
    """What table() takes when every sign in which the two sizes differ could be the other one."""
    return {at(row, size, k): {b: chance} for k, (a, b) in enumerate(zip(size, other)) if a != b}


def test_a_size_needs_the_ink_itself():
    assert read(other={5: two_sizes(ROWS[5], "48/50", "46/48", 0.4)}).sheet.rows[5].doubts == ["size"]
    assert read(other={5: two_sizes(ROWS[5], "48/50", "46/48", 0.1)}).sheet.rows[5].doubts == []


def test_a_size_that_no_maker_uses():
    """40/42 whose 0 looks a little more like a 1 is 40/42, and is asked about. 41/42 as clear as can be is asked about too."""
    row = ROWS[2]
    got = read(other={2: {at(row, "40/42", 1): {"1": 0.6}}}).sheet.rows[2]
    assert (got.size, got.doubts) == ("40/42", [])
    got = read(other={2: {at(row, "40/42", 1): {"1": 0.9}}}).sheet.rows
    assert got[2].size == "40/42" and got[2].doubts == got[3].doubts == ["size"]
    got = read([*ROWS[:2], row.replace("40/42", "41/42"), *ROWS[3:]]).sheet.rows
    assert got[2].size == "41/42" and got[2].doubts == got[3].doubts == ["size"]
    for size in ("38", "44/46", "18/19", "134/136"):
        assert D._usual(size)
    for size in ("41", "41/42", "40/48", "44/42", "40/43", "38/40/42", ""):
        assert not D._usual(size)


def test_a_size_that_breaks_the_even_steps_and_a_weight_that_does_not_follow_from_the_pieces():
    ink = two_sizes(ROWS[4], "44/46", "46/48", 0.05)
    assert read(other={4: ink}).sheet.rows[4].doubts == []
    rows = [*ROWS[:4], ROWS[4].replace("44/46", "46/48"), ROWS[5]]
    assert "size" in read(rows, other={4: two_sizes(rows[4], "46/48", "44/46", 0.05)}).sheet.rows[4].doubts
    assert read(rows).sheet.rows[4].doubts == []                        # as clear as ink can be: this maker left a size out
    rows = [*ROWS[:4], ROWS[4].replace("9.800 8.800", "7.800 6.800"), ROWS[5]]
    assert "net weight" in read(rows).sheet.rows[4].doubts


def test_lines_that_are_missing_or_not_carton_lines():
    assert check(read(ROWS[:2] + ROWS[3:]).sheet) and check(read(ROWS[:-1]).sheet) and check(read([*ROWS[:2], "NOTHING", *ROWS[2:]]).sheet)
    assert check(read([]).sheet) and check(read(total="").sheet)


def test_corrections_are_left_to_the_parser():
    rows = [ROWS[0].replace("4x30-120", "4x31-124"), *ROWS[1:]]
    got = read(rows, after=["CORRECTIONS", ROWS[0]])
    assert got.sheet.rows[0].pieces == 30 and got.sources[0] == 3 + len(ROWS) + 2 or check(got.sheet)


def test_the_order_number():
    line = HEADER[1]
    for chance, sure in ((0.001, True), (0.2, False)):
        lines = [("header", t) for t in HEADER] + [("carton", t) for t in ROWS] + [("total", str(TOTAL))]
        tables = [table(t, {len(line) - 1: {"7": chance}} if t == line else None) for _, t in lines]
        got = D.decode_page([Written(k, t, (1.0,) * len(t)) for k, t in lines], tables)
        assert got.sheet.order == "990000001" and ("order number" in got.sheet.doubts) != sure


def test_a_refused_page_never_looks_clean():
    """Even when the best texts alone would pass, a page the search does not accept carries a doubt."""
    strict = D.Limits(line=-1.0)
    assert check(read(limits=strict).sheet)


@pytest.mark.parametrize("written", ["1 TO 4", "1TO4", "1T4", "1 T 4", "1TO 4"])
def test_a_range_written_with_to(written):
    """Gaps are dashes in the decoder; "1 TO 4" with its gaps was no range at all, which lost most pages of one writer."""
    got = read([ROWS[0].replace("1-4", written), *ROWS[1:]])
    assert check(join([got, got])) == [] and fields(got.sheet.rows[0]) == (1, 4, "36/38", 4, 30, 120, 9400, 8400)


def test_two_digit_cartons_with_to():
    rows = ["1 TO 9-36/38-9x30-270-9.400 8.400", "10 TO 12-40/42-3x29-87-9.600 8.600"]
    got = read(rows, total="357")
    assert [fields(r)[:2] for r in got.sheet.rows] == [(1, 9), (10, 12)] and got.sheet.rows[1].doubts == []


HEAVY = ["1-4-36/38-4x30-120-9.600 8.400", "5-\"-1x10-10-3.700 2.800", "6-7-40/42-2x29-58-9.800 8.600", "8-44/46-1x28-28-10.000 8.800"]


def test_the_second_pair_of_boxes():
    got = read(HEAVY, total="216")
    assert [r.gross - r.net for r in got.sheet.rows] == [1200, 900, 1200, 1200] and not any(r.doubts for r in got.sheet.rows)


THIRD = ["1-4-36/38-4x30-120-9.500 8.400", "5-\"-1x10-10-3.700 2.800", "6-7-40/42-2x29-58-9.700 8.600", "8-44/46-1x28-28-9.900 8.800"]


def test_the_third_pair_of_boxes():
    """A small carton of 0.900 kg goes with full ones of 1.200 and of 1.100 kg, but never with both on one page."""
    got = read(THIRD, total="216")
    assert [r.gross - r.net for r in got.sheet.rows] == [1100, 900, 1100, 1100] and not any(r.doubts for r in got.sheet.rows)
    assert D.explain(*written([*THIRD[:3], HEAVY[3]], "216")) is None
    assert D.explain(*written([THIRD[1].replace("5-\"", "1-36/38")], "10")) is not None


def test_boxes_of_two_pairs_on_one_page_are_refused():
    assert D.explain(*written([*HEAVY[:3], HEAVY[3].replace("10.000", "9.800")], "216")) is None
    assert D.explain(*written(HEAVY, "216")) is not None


@pytest.mark.parametrize("total", ["TOTAL = 258", "TOTAL=258", "TOTAL 258"])
def test_the_word_total_before_the_page_total(total):
    got = read(total=total)
    assert got.sheet.total == TOTAL == 258 and check(join([got, got])) == []


def written(rows, total):
    tables = [table(t) for t in [*rows, total]]
    return [Written("carton" if i < len(rows) else "total", decode(p).text, ()) for i, p in enumerate(tables)], tables


def test_a_page_that_does_not_fit_keeps_its_clear_lines():
    """One line nobody can read: the others stay clear, the page is never accepted."""
    rows = [*ROWS[:2], "6-7-4/2-x-5-9.6", *ROWS[3:]]
    got = read(rows)
    assert [bool(r.doubts) for r in got.sheet.rows] == [False, False, True, True, False, False] and check(join([got, got]))      # below it a ditto mark


def test_sizes_may_jump_where_a_line_is_missing():
    """36/38, a line nobody can read, 44/46, 48/50, 52/54: two steps at once across the gap is as it should be, half a step is not."""
    rows = ["1-36/38-1x30-30-9.400 8.400", "2-40/42-1x-9", "3-44/46-1x28-28-9.800 8.800", "4-48/50-1x27-27-10.000 9.000", "5-52/54-1x25-25-9.900 8.900"]
    assert [r.doubts for r in read(rows, total="139").sheet.rows][2:] == [[], [], []]
    assert read(rows, total="139", other={2: two_sizes(rows[2], "44/46", "42/44", 0.05)}).sheet.rows[2].doubts == []
    rows[2] = rows[2].replace("44/46", "42/44")
    assert "size" in read(rows, total="139", other={2: two_sizes(rows[2], "42/44", "44/46", 0.05)}).sheet.rows[2].doubts


def test_a_ditto_mark_below_a_line_that_was_not_read_has_no_size():
    rows = [*ROWS[:2], "6-7-4/8-x-5-9.6", *ROWS[3:]]
    assert read(rows).sheet.rows[3].doubts == ["size"]


def test_a_ditto_mark_stands_for_the_size_of_a_line_with_a_slip():
    """The line total and the box are wrong on the paper, the size is not: only that line is asked about."""
    rows = ["1-36/38-1x30-30-9.400 8.400", "2-3-40/42-2x29-85-9.300 8.000", '4-"-1x28-28-9.200 8.200', '5-"-1x27-27-9.000 8.000', "6-44/46-1x25-25-9.000 8.000"]
    got = read(rows, total="168")
    assert [bool(r.doubts) or r.first == 2 for r in got.sheet.rows] == [False, True, False, False, False] and [r.size for r in got.sheet.rows[2:4]] == ["40/42"] * 2
    both = join([got, got])
    assert [r.doubts for r in both.rows[2:4]] == [[], []] and check(both)


def test_the_size_of_a_line_with_a_slip_must_be_clear_too():
    rows = ["1-36/38-1x30-30-9.400 8.400", "2-3-40/42-2x29-85-9.300 8.000", '4-"-1x28-28-9.200 8.200', "5-44/46-1x25-25-9.000 8.000"]
    got = read(rows, total="141", other={1: two_sizes(rows[1], "40/42", "38/40", 0.45)})
    assert got.sheet.rows[2].doubts == ["size"]


def test_a_tick_before_a_number_that_nothing_proves():
    """The line above cannot be read, and a tick stands before the 4 or the paper says 14: it is asked about."""
    rows = ["1-36/38-1x30-30-9.400 8.400", "2-3-4/2-x-29", "14-40/42-1x28-28-9.200 8.200", "15-44/46-1x25-25-9.000 8.000"]
    got = read(rows, total="141")
    assert "carton numbers" in join([got, got]).rows[2].doubts


def test_the_carton_numbers_around_it_decide_a_carton_number():
    """The 3 looks more like an 8, and the page total cannot be read: the neighbours still know."""
    rows = ["1-2-36/38-2x30-60-9.400 8.400", "3-40/42-1x29-29-9.600 8.600", "4-44/46-1x28-28-9.800 8.800"]
    got = read(rows, total="1", other={1: {0: {"8": 0.7}}})
    assert got.sheet.rows[1].first == 3 and "carton numbers" not in got.sheet.rows[1].doubts and check(join([got, got]))


def test_eleven_is_not_one_to_one():
    assert D._numbers("11") == ((11, 11),) and D._numbers("1-4") == ((1, 4),) and set(D._numbers("14")) == {(14, 14), (1, 4)}


def test_a_page_too_far_from_its_ink_is_never_clean():
    """Every line fits, but too many signs had to be bent for it."""
    other = {i: {at(t, t[-5:]): {"7": 0.9}} for i, t in enumerate(ROWS)}
    got = read(other=other, limits=D.Limits(page=1.0))
    assert check(got.sheet) and check(join([got, got]))


def test_lines_without_a_total_keep_the_reading_they_have():
    rows = ["1-36/38-1x30-9.400 8.400", "2-40/42-1x29-9.600 8.600", "3-44/46-1x28-9.800 8.800"]
    got = read(rows, total="87")
    assert [r.pieces for r in got.sheet.rows] == [30, 29, 28] and not any(r.doubts for r in got.sheet.rows)


def test_every_ditto_mark_below_an_unread_line_is_in_doubt():
    """36/38, a line nobody can read (it said 40/42), then two ditto marks: neither may become 36/38."""
    rows = ["1-36/38-1x30-30-9.400 8.400", "2-4/2-x-9", '3-"-1x28-28-9.200 8.200', '4-"-1x27-27-9.000 8.000', "5-44/46-1x25-25-9.000 8.000", '6-"-1x24-24-8.700 7.700']
    got = read(rows, total="163").sheet.rows
    assert got[2].doubts == got[3].doubts == ["size"] and "36/38" not in (got[2].size, got[3].size) and got[4].size == got[5].size == "44/46"


# --- weights: no sum protects them

def test_a_repair_that_both_readers_make_is_a_slip_of_the_writer():
    """The paper says 9.700 and 8.400. One reader may misread a digit; when both see the same wrong digit, it stands there."""
    text = ROWS[0].replace("9.400", "9.700")
    both = {0: {at(text, "9.700", 2): {"4": 0.25}}}
    page = lambda other=None: read([text, *ROWS[1:]], other=other)
    right = read()
    assert page(both).sheet.rows[0].gross == 9400                                               # each of them alone would mend it
    assert join([page(both), right]).rows[0].doubts == []                                       # the other one reads 9.400 on the paper
    assert join([page(both), page(both)]).rows[0].doubts == ["gross weight", "net weight"]      # nobody knows which of the two is wrong
    other = {"total": {0: {str(TOTAL)[0]: 0.25}}}
    wrong = lambda: read(total="7" + str(TOTAL)[1:], other=other)
    assert wrong().sheet.total == TOTAL and "page total" not in join([wrong(), right]).doubts and "page total" in join([wrong(), wrong()]).doubts



def test_one_lucky_look_does_not_hide_a_slip_of_the_writer():
    """The paper says 9.700. Each reader has one look that sees it and one that takes it for the 9.400 that would fit: it is still written there."""
    text = ROWS[0].replace("9.400", "9.700")
    slip = lambda digit="7", less="4": read([ROWS[0].replace("9.400", f"9.{digit}00"), *ROWS[1:]], other={0: {at(text, "9.700", 2): {less: 0.25}}})
    lucky = read()
    assert slip().sheet.rows[0].gross == slip("8").sheet.rows[0].gross == 9400
    assert join([slip(), slip(), lucky, lucky]).rows[0].doubts == ["gross weight", "net weight"]
    assert join([slip(), lucky, lucky, lucky]).rows[0].doubts == []                             # only one of the two readers saw it
    assert join([slip(), slip("8"), lucky, lucky]).rows[0].doubts == ["gross weight", "net weight"]     # they differ, but two looks saw something that does not fit


def test_a_size_that_one_look_read_otherwise_is_asked():
    """A 44 that looked like 55 to one look was made to fit as 42, and nobody was asked. The other looks were clear, but nothing on a page proves a size."""
    text = ROWS[4].replace("44/46", "44/47")                                                    # no maker has a size 44/47
    look = lambda chance: read([*ROWS[:4], text, *ROWS[5:]], other={4: {at(text, "44/47", 4): {"6": chance}}})
    clear = read()
    assert look(0.07).sheet.rows[4].size == look(0.3).sheet.rows[4].size == "44/46"
    for order in ([look(0.07), clear, clear, clear], [clear, clear, clear, look(0.07)]):
        assert [r.doubts for r in join(order).rows] == [[], [], [], [], ["size"], []]
    assert not any(r.doubts for r in join([look(0.3), clear, clear, clear]).rows)               # that look saw both, nearly alike


def test_what_two_readers_agree_on_counts_and_not_the_first_look():
    """Both saw 9.400 and 8.400, but 30 or 38 pieces. The very first look showed 9.430 and 8.430: only the pieces were asked, and the wrong weights went in."""
    other = lambda: read([ROWS[0].replace("4x30-120", "4x38-152"), *ROWS[1:]], total=str(TOTAL + 32))
    odd = read([ROWS[0].replace("9.400 8.400", "9.430 8.430"), *ROWS[1:]])
    assert odd.sheet.rows[0].gross == 9430
    row = join([odd, other(), read(), read(), other(), read()]).rows[0]
    assert (row.gross, row.net) == (9400, 8400) and {"pieces", "line total"} <= {*row.doubts}


def test_another_carton_number_on_the_paper_is_asked():
    """14 to 22 = 11 cartons: the count and the lines around it prove 12 to 22, but both readers saw what is written there. One look in four is enough."""
    first, rest = ROWS[1].split("-", 1)
    slip = lambda digit: read([ROWS[0], f"{first[:-1]}{digit}-{rest}", *ROWS[2:]])
    other = [d for d in "123456789" if d != first.strip()[-1]][-2:]
    lucky, true = read(), int(first)
    assert lucky.sheet.rows[1].first == true
    asked = lambda *pages: "carton numbers" in join(list(pages)).rows[1].doubts
    assert asked(slip(other[0]), slip(other[0]), lucky, lucky)
    assert not asked(slip(other[0]), lucky, lucky, lucky)                                       # only one of the two readers saw it
    assert not asked(lucky, lucky, lucky, lucky)
    stroke = read([ROWS[0], "1" + ROWS[1], *ROWS[2:]])                                          # 15 for 5: a stroke in front of the number
    assert stroke.sheet.rows[1].first in (true, 10 + true) and not asked(stroke, stroke, lucky, lucky)


WEIGHTS = [(30, 8400), (10, 2800), (29, 8600), (15, 4400), (28, 8800), (27, 9000)]


def rows_of(weights):
    return [D.Row(i + 1, i + 1, size, 1, p, p, n + 1000, n) for i, (size, (p, n)) in enumerate(zip(("36", "36", "40", "40", "44", "48"), weights))]


def test_a_weight_is_compared_with_all_other_lines():
    usual = D.against_the_others(rows_of(WEIGHTS))
    assert max(usual) < 2
    for shift in (-900, 900):
        found = D.against_the_others(rows_of([*WEIGHTS[:2], (29, 8600 + shift), *WEIGHTS[3:]]))
        assert found[2] == max(found) > D.ODD
    assert D.against_the_others(rows_of(WEIGHTS[:2])) == [0, 0] and D.against_the_others([]) == []


def test_ink_can_only_be_so_clear():
    """What is written as clearly as possible is not asked again for being strange: the checks name it."""
    assert D._need("net", D.LIMITS, strange=2.9, box=5.5) == D.CLEAR <= D.DEPTH


def test_a_strange_weight_needs_more_than_a_clear_misreading():
    """Both readers once took a 4 for a 1 in gross and net of a line, with 8.0 to 8.6: the box still fits, only the other lines tell."""
    assert min(D._need("net", D.LIMITS, strange=t) for t in (2.6, 2.7, 3.0)) > 8.2
    assert D._need("net", D.LIMITS, strange=0.5) < 5.2


def test_the_carton_must_suit_its_weight():
    row = lambda net, box: D.Row(1, 1, "40", 1, 20, 20, net + box, net)
    usual = [row(3100, 700), row(9300, 1000), row(4600, 700), row(5700, 1000)]
    assert max(D.against_its_box(usual)) < 0.2
    small, full = D.against_its_box([*usual, row(6400, 700), row(3000, 1000)])[-2:]         # 7.4 read as 7.1, 3.7 read as 4.0
    assert small > 5 and full > 5
    assert 0.5 < D.against_its_box([*usual, row(5150, 700)])[-1] < 1                        # in between nobody knows: only the ink
    assert D.against_its_box([row(3000, 1000), row(9000, 1000)]) == [0, 0] and D.against_its_box([]) == []      # some makers use the full carton only


def test_a_strange_weight_needs_clearer_ink():
    assert D._need("net", D.LIMITS) == D.LIMITS.weight and D._need("net", D.LIMITS, strange=2.0) == D.LIMITS.weight + 2 and D._need("gross", D.LIMITS, box=1.5) == D.LIMITS.weight + 1.5
    assert D._need("pieces", D.LIMITS, strange=2.0) == D.LIMITS.margin and D._need("size", D.LIMITS, strange=2.0) == D.LIMITS.size


@pytest.mark.parametrize("count, asked", [("10", False), ("10 CTN", False), ("11", True), ("70", True)])
def test_the_number_of_cartons_below_the_table_may_stand_alone(count, asked):
    """26 Dec: "29" stood there without a word, the last carton was 29, and the number of cartons was asked."""
    texts = [("header", t) for t in HEADER] + [("carton", t) for t in ROWS] + [("total", str(TOTAL)), ("count", count)]
    tables = [table(t) for _, t in texts]
    page = D.decode_page([Written(kind, b.text, tuple(b.confidence)) for (kind, _), b in zip(texts, (decode(p) for p in tables))], tables)
    assert ("number of cartons" in page.sheet.doubts) == asked and page.sheet.total == TOTAL


def test_a_line_with_countless_readings_blurs_only_itself():
    """Line 3 can be read in more ways than the search keeps. The other lines are as clear as without it."""
    text = ROWS[2]
    blur = {2: {i: {c: 0.05 for c in "0123456789" if c != sign} for i, sign in enumerate(text) if sign.isdigit()}}
    clear, got = read().sheet, read(other=blur).sheet
    assert [fields(r) for r in got.rows] == [fields(r) for r in clear.rows]
    assert not any(r.doubts for i, r in enumerate(got.rows) if i != 2)


def test_eleven_pieces_may_look_like_a_ditto_mark():
    """Two upright strokes after the x are 11 when the line total beside them says so. Two such marks alone prove nothing."""
    page = lambda text: read(ROWS[:4] + [text] + ROWS[5:], total=str(TOTAL - 28 + 11)).sheet
    for text in ('9-44/46-1x"-11-4.300 3.600', '9-44/46-1x11-"-4.300 3.600'):
        got = page(text)
        assert check(got) == [] and fields(got.rows[4]) == (9, 9, "44/46", 1, 11, 11, 4300, 3600)
    assert check(page('9-44/46-1x"-"-4.300 3.600'))


def in_both_weights(text, digit, other, nats):
    """The tenths of both weights are `digit`, and in both `other` is the given number of nats behind."""
    a, b = (i for i, c in enumerate(text) if c == "." )
    assert text[a + 1] == text[b + 1] == digit
    return {i: {other: math.exp(-nats)} for i in (a + 1, b + 1)}


@pytest.mark.parametrize("whole", [True, False])
@pytest.mark.parametrize("digit, other, nats, doubt", [("1", "4", 7.4, True), ("1", "4", 8.6, True), ("1", "4", 9.6, False), ("1", "7", 7.4, True), ("1", "2", 6.0, False), ("3", "8", 4.0, True), ("3", "8", 6.0, False)])
def test_a_digit_repeated_in_both_weights_is_one_doubt(whole, digit, other, nats, doubt):
    """A thin 4 looks like a 1 in gross and in net: written by one hand, this is one proof and not two. The same on a page that does not fit as a whole."""
    text = f"9-44/46-1x26-26-9.{digit}00 8.{digit}00"
    got = read(ROWS[:4] + [text] + ROWS[5:], total=str(TOTAL - 2 if whole else TOTAL + 10), other={4: in_both_weights(text, digit, other, nats)}).sheet
    assert fields(got.rows[4])[6:] == (9000 + 100 * int(digit), 8000 + 100 * int(digit))
    assert ({"gross weight", "net weight"} <= set(got.rows[4].doubts)) == doubt and not any(r.doubts for i, r in enumerate(got.rows) if i != 4)


def test_a_box_that_does_not_suit_its_weight_is_a_doubt_on_a_page_that_does_not_fit():
    """7.4 / 6.4 read as 7.1 / 6.4: the 4 that looks like a 1 also turns the big box into the small one. No small box is that heavy."""
    text = "9-44/46-1x20-20-7.100 6.400"
    got = read(ROWS[:4] + [text] + ROWS[5:], total=str(TOTAL + 10), other={4: {at(text, "7.1", 2): {"4": math.exp(-7.4)}}}).sheet
    assert "gross weight" in got.rows[4].doubts and not any(r.doubts for i, r in enumerate(got.rows) if i != 4)


@pytest.mark.parametrize("mark", ["W", "WS", "NO"])
def test_a_line_that_starts_with_a_sign_no_number_can_have_does_not_stop_the_reader(mark):
    """A page of another supplier: words stood where the carton number belongs."""
    line = f"{mark}  {ROWS[0]}"
    assert isinstance(D.choices(table(line)), object)
    assert D._without_tick({}) == {}


SPOILT = [*ROWS[:4], "60-0 44/46 1x28 28 9.800 8.800", ROWS[5]]


def test_a_line_whose_carton_number_is_spoilt_keeps_the_rest_and_is_asked():
    """A 9 or 10 that no reader can read as a number: everything behind it was lost, and with it the proof by the page total."""
    got = read(SPOILT)
    sheet = join([got] * 4)
    assert fields(sheet.rows[4]) == (9, 9, "44/46", 1, 28, 28, 9800, 8800) and "carton numbers" in sheet.rows[4].doubts and sheet.total == TOTAL
    assert [bool(r.doubts) for r in sheet.rows] == [False] * 4 + [True, False]


def test_a_spoilt_number_is_not_counted_on_when_the_next_line_does_not_follow():
    rows = [*SPOILT[:5], ROWS[5].replace("10-", "12-", 1)]
    assert join([read(rows)] * 4).rows[4].doubts


@pytest.mark.parametrize("behind", [" R4", " 8409", " NC4", " PCS"])
def test_a_scribble_behind_the_page_total_is_a_word(behind):
    """"258 Pcs" in a hurried hand. The lines of the page say that it is 258; they never bend to it."""
    got = read(total=f"{TOTAL}{behind}")
    assert got.sheet.total == TOTAL                                     # what looks like another number in every look stays a question
    assert {p.text for p in check(join([got] * 4))} <= ({"The page total could not be read clearly"} if behind == " 8409" else set())
    assert "total" in {p.code for p in check(read(total=f"{TOTAL + 10}{behind}").sheet)} or read(total=f"{TOTAL + 10}{behind}").sheet.doubts


# --- SEA or AIR, when one reader cannot read the small print

def sign_line(text, faint=None):
    """The line as a reader sees it that is not sure of any sign. `faint`: what it makes of the last three signs instead, with the chance that the right one keeps."""
    word, keeps = faint or ("", 0.0)
    return table(text[:-3] + (word or text[-3:]), {len(text) - 3 + i: {right: keeps} for i, right in enumerate(text[-3:])} if word else None)


def heading_page(ship, tables_=None):
    lines = [("header", t) for t in (*HEADER, ship)] + [("carton", t) for t in ROWS] + [("total", str(TOTAL))]
    tables = [table(t) for _, t in lines]
    if tables_ is not None:
        tables[len(HEADER)] = tables_
    best = [decode(p) for p in tables]
    return D.decode_page([Written(kind, b.text, tuple(b.confidence)) for (kind, _), b in zip(lines, best)], tables)


@pytest.mark.parametrize("word, other", [("SEA", "AIR"), ("AIR", "SEA")])
def test_the_end_of_a_line_leans_to_one_of_the_two_words(word, other):
    side = 1 if word == "SEA" else -1
    assert side * D._leaning(table("SHIP:" + word)) > 20 and side * D._leaning(table("SHP " + word + ".")) > 14
    assert side * D._leaning(sign_line("SHP:" + word, ("NOR", 0.05))) > 7 and abs(D._leaning(table("NOVEMBER"))) < 15
    assert D._leaning(table("X" * 60)) == D._leaning(table("X" * 60))             # no error on a line without any of the letters


@pytest.mark.parametrize("word, other", [("SEA", "AIR"), ("AIR", "SEA")])
def test_a_ship_mode_that_only_one_reader_can_read(word, other):
    """29 December 2026: every sheet of one maker says "SHP:SEA"; one reader saw it in every look, the other made "NOR" of it."""
    sure = [heading_page("SHP:" + word, sign_line("SHP:" + word)) for _ in range(4)]
    for k, page in enumerate(sure):                                             # four looks, not the same one four times
        page.modes = [replace(m, ink=(*m.ink, 0.01 * k)) for m in page.modes]
        page.leaning = {i: v + 0.01 * k for i, v in page.leaning.items()}
    at_line = sure[0].modes[0].line
    assert at_line == len(HEADER) and sure[0].modes[0].word == word

    def weak(*sides):
        pages = [heading_page("SHP:" + word, table("NO" + "R" * (k + 1))) for k in range(4)]
        for page, v in zip(pages, sides):
            page.modes, page.leaning, page.sheet.ship = [], {at_line: v * (1 if word == "SEA" else -1)}, ""
        return pages

    def ship(one, two):
        sheet = join([p for pair in zip(one, two) for p in pair])
        return "" if "ship mode" in sheet.doubts else sheet.ship

    good = weak(9.0, 12.0, -2.0, 14.0)
    assert ship(sure, good) == ship(good, sure) == word
    assert ship(sure, weak(9.0, 12.0, 0.5, 2.0)) == ""                          # only two looks say so
    assert ship(sure, weak(9.0, 12.0, -4.0, 14.0)) == ""                        # and one look says the other word
    assert ship(good, good) == ""                                               # nobody read the word itself


@pytest.mark.parametrize("word", ["SEA", "AIR"])
def test_a_ship_mode_that_both_read_clearly_once(word):
    """A sheet without any question about its lines is looked at twice only, and in the second look one reader lost the line."""
    side = 1 if word == "SEA" else -1

    def looks(one=20.0, two=20.0, sure=0.9, again=None):
        out = []
        for lean, again_ in ((one, again), (two, None)):
            page, empty = heading_page("SHIP:" + word), heading_page("SHIP:" + word)
            page.modes = [replace(m, sure=sure, ink=(sure, lean)) for m in page.modes]
            page.leaning = {len(HEADER): side * lean}
            page.head["ship"] = 0.7                                             # a letter of the label is not clear, so the usual rule asks
            empty.modes, empty.sheet.ship, empty.leaning = [], "", {} if again_ is None else {len(HEADER): side * again_}
            out.append([page, empty])
        sheet = join([p for pair in zip(*out) for p in pair])
        return "" if "ship mode" in sheet.doubts else sheet.ship

    assert looks() == word
    assert looks(two=9.0) == "" and looks(sure=0.7) == "" and looks(again=-5.0) == ""


def test_sizes_that_go_up_in_ones_may_be_odd():
    """31 December 2026, a list with the sizes 18 to 25: every line with an odd one was asked, although all were read right."""
    rows = [f"{k}-{size}-1x{30 - k}-{30 - k}-9.{k}00 8.{k}00" for k, size in enumerate(("18", "19", "19", "20", "21", "22"), 1)]
    got = read(rows, total=str(sum(range(24, 30))))
    assert [r.size for r in got.sheet.rows] == ["18", "19", "19", "20", "21", "22"] and not any("size" in r.doubts for r in got.sheet.rows)
    lone = [r.replace("-19-", "-20-", 1) if k == 1 else r for k, r in enumerate(rows)]
    lone = [r.replace(a, b) for r, (a, b) in zip(lone, (("-18-", "-36-"), ("-20-", "-38-"), ("-19-", "-39-"), ("-20-", "-40-"), ("-21-", "-42-"), ("-22-", "-44-")))]
    assert "size" in read(lone, total=str(sum(range(24, 30)))).sheet.rows[2].doubts                              # 36, 38, 39, 40: the 39 is as strange as ever
    assert D.one_by_one(["18", "19", "", "20", "21", "21"]) and not D.one_by_one(["18", "20", "22", "24", "26"]) and not D.one_by_one(["18", "19", "20", "22", "23"])


# --- the pieces before the cartons: two notebook pages of the offices, 28 and 31 December 2026

def turned_round(row):
    """"1-4-36/38-4x30-120" as such a writer puts it: "1-4-36/38-30x4-120"."""
    return re.sub(r"(\d+)x(\d+)", r"\2x\1", row)


def test_a_page_with_the_pieces_before_the_cartons():
    usual, turned = read(), read([turned_round(r) for r in ROWS])
    assert [fields(r) for r in turned.sheet.rows] == [fields(r) for r in usual.sheet.rows] and check(join([usual, usual])) == []
    asked = check(join([turned, turned]))                               # read, but a person compares such a page once: its own safety test was missed
    assert [(p.row, p.text) for p in asked] == [(None, "This page has the pieces before the cartons, like 20x3. Compare the whole sheet with the photo once")]
    assert "pieces first" in join([usual, usual, turned, usual]).doubts                                 # also when only one look has seen it


def test_a_slip_on_such_a_page_is_named_as_on_any_other():
    rows = [turned_round(r) for r in ROWS]
    rows[2] = rows[2].replace("29x2-58", "29x2-56")
    got = read(rows)
    assert fields(got.sheet.rows[2])[:6] == (6, 7, "40/42", 2, 29, 56) and [p.row for p in check(join([got, got])) if p.row is not None] == [2]


def test_a_line_without_a_size_on_such_a_page_is_asked():
    """"7   21x1 = 21" below size 44: the size of the line above, but nobody has written it."""
    rows = ["1-36-30x1-30-9.400 8.400", "2 10x1-10-3.500 2.800", "3-4-40-29x2-58-9.600 8.600", "5-7-42-28x3-84-9.800 8.800", "8-44-27x1-27-10.000 9.000"]
    got = join([read(rows, total="209")] * 2)
    assert [(r.first, r.last, r.size, r.cartons, r.pieces) for r in got.rows] == [(1, 1, "36", 1, 30), (2, 2, "36", 1, 10), (3, 4, "40", 2, 29), (5, 7, "42", 3, 28), (8, 8, "44", 1, 27)]
    assert [r.doubts for r in got.rows if r.first != 2] == [[]] * 4 and "size" in got.rows[1].doubts


def test_the_usual_way_is_never_turned_round():
    lines = lambda rows: [Written("carton", r) for r in rows]
    assert not D.pieces_first(lines(ROWS)) and D.pieces_first(lines([turned_round(r) for r in ROWS]))
    assert not D.pieces_first(lines([turned_round(ROWS[0]), *ROWS[1:]])) and not D.pieces_first(lines([turned_round(ROWS[0]), "5-x-9.6"]))        # one line is no habit
    assert not D.pieces_first(lines([turned_round(r) for r in ROWS[:4]] + ROWS[4:]))                       # both ways on one page
    assert not D.pieces_first(lines(["1-2-36-2x2-4-3.400 2.400", "3-5-38-3x3-9-5.100 4.100", "6-9-40-4x4-16-6.100 5.100", "10-11-42-2x2-4-3.400 2.400"]))        # says nothing


def test_one_line_the_other_way_round_is_asked():
    rows = [turned_round(r) for r in ROWS]
    rows[4] = ROWS[4]                                                   # 9-44/46-1x28: here it would be 1 piece in each of 28 cartons
    assert check(join([read(rows)] * 2))
