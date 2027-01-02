"""Two readings of one page become one Sheet, and the whole way from a photo with made-up recognisers."""
import importlib
from dataclasses import replace

import cv2
import numpy as np
import pytest

from packflow import reader
from packflow.checks import check, ship_of
from packflow.reader.join import STEADY, _all_four, _by_the_numbers_around, _in_its_step, _of_the_table, join
from packflow.reader.parse import FIELDS, Ink, Written, parse, perhaps_air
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


@pytest.mark.parametrize("which, doubt", [((), False), ((2,), False), ((0, 2), True), ((1, 3), True), ((0, 1), True)])
def test_another_weight_in_the_ink_of_two_looks_is_asked(which, doubt):
    """The paper said gross 4.500 and net 3.400. That fits no box, so the program made 4.100 of it, although one of the readers had seen the 4.500 again and again."""
    out = [read() for _ in range(4)]
    for k, page in enumerate(out):
        page.ink = [Ink({f: 9.0 for f in FIELDS}, twin=12.0, one=12.0, said={("gross", 9700)} if k in which and row == 0 else set()) for row in range(2)]
    rows = join(out).rows
    assert ({"gross weight", "net weight"} <= {*rows[0].doubts}) == doubt and bool(rows[0].doubts) == doubt and not rows[1].doubts


def sized(sizes):
    """Which lines of a page with these sizes are asked about their size, when every look is sure of everything."""
    texts = [*TEXTS[:5], *(("carton", f"{k + 1}-{size}-1X{30 - k}-{30 - k}={8400 - 200 * k}-{9400 - 200 * k}") for k, size in enumerate(sizes)), ("total", str(sum(30 - k for k in range(len(sizes)))))]
    out = [parse([Written(kind, t, (0.99,) * len(t)) for kind, t in texts]) for _ in range(2)]
    for page in out:
        page.ink = [Ink({f: 9.0 for f in FIELDS}, twin=12.0, one=12.0) for _ in sizes]
        page.totals = {int(texts[-1][1]): 0.0}
    return [k for k, r in enumerate(join(out).rows) if "size" in r.doubts]


def test_a_two_that_every_look_takes_for_an_eight():
    """After 36, 38, 40 stood a 42. All looks of both readers were sure of 48, and nothing else on the page says that it is wrong."""
    assert sized(["34", "36", "38", "40", "48"]) == [4]
    assert sized(["34", "36", "38", "40", "42"]) == [] and sized(["34", "36", "38", "38", "40"]) == []
    assert sized(["34", "36", "38", "40", "46"]) == []                    # a size is left out, and no 2 or 8 is in question


def printed(sizes=("36", "38", "40", "42"), pieces=None, ink=None, other=None, looks=4, table=True, weigh=lambda k: 8400 - 200 * k):
    """What is asked on each line of our own printed table: its two readers look first, then the two big ones. `ink`: {look: what is another way in the ink of line 2};
    `other`: {look: (net, gross) that it sees in line 2}. Every look is only half sure of the weights."""
    out = []
    for n in range(looks):
        w = lambda k: other[n] if other and n in other and k == 1 else (weigh(k), weigh(k) + 1000)
        q = pieces or [30 - k for k in range(len(sizes))]
        page = parse([Written(kind, t, (0.99,) * len(t)) for kind, t in [*TEXTS[:5], *(("carton", f"{k + 1}-{s}-1X{q[k]}-{q[k]}={w(k)[0]}-{w(k)[1]}") for k, s in enumerate(sizes)), ("total", str(sum(q)))]])
        page.pair, page.totals = n // 2, {sum(q): 0.0}
        page.ink = [Ink(**{**dict(margins={**dict.fromkeys(FIELDS, 9.0), "gross": 1.5, "net": 1.5}, twin=5.5, one=5.5), **((ink or {}).get(n, {}) if k == 1 else {})}) for k in range(len(sizes))]
        out.append(page)
    return [sorted(r.doubts) for r in join(out, table=table).rows]


WEIGHTS = ["gross weight", "net weight"]


def test_weights_of_the_printed_table_that_all_four_readers_see():
    assert printed() == [[]] * 4 and printed(table=False) == [WEIGHTS] * 4 and printed(looks=2) == [WEIGHTS] * 4          # not on any other paper, and not after two readers


@pytest.mark.parametrize("ink", [dict(twin=4.5), dict(one=4.5), dict(margins={**dict.fromkeys(FIELDS, 9.0), "net": 0.9}), dict(said={("gross", 9700)}), dict(margins={})])
@pytest.mark.parametrize("look", range(4))
def test_one_of_the_four_that_is_not_sure_of_a_weight_leaves_the_question(ink, look):
    assert [bool({*WEIGHTS} & {*asked}) for asked in printed(ink={look: ink})] == [False, True, False, False]


@pytest.mark.parametrize("sure, one_of_them, asked", [(10.0, 4.5, False), (12.0, 4.5, False), (99.0, 2.0, True), (8.0, 4.5, True), (7.0, 4.9, True)])
@pytest.mark.parametrize("look", range(4))
def test_one_reader_who_is_not_quite_sure_is_outvoted_when_the_other_three_are(look, sure, one_of_them, asked):
    """The least sure of the four decided alone, and one question in five was for nothing."""
    seen = {n: dict(twin=one_of_them if n == look else sure, one=99.0) for n in range(4)}
    assert [bool({*WEIGHTS} & {*line}) for line in printed(ink=seen)] == [False, asked, False, False]


@pytest.mark.parametrize("strange, box, asked", [(0.0, 0.0, False), (1.5, 0.0, False), (3.3, 0.0, True), (0.0, 5.5, True)])
def test_the_four_cannot_outvote_a_weight_that_is_strange(strange, box, asked):
    assert _all_four([4.9, 10.0, 10.0, 10.0], strange, box) != asked
    assert not _all_four([99.0] * 4, 3.3, 0.0) and not _all_four([99.0] * 4, 0.0, 5.5)


def test_the_four_cannot_outvote_a_box_that_no_other_line_has():
    """The writer meant 7.500 and 6.800, and wrote 7.800. All readers see that, it is a box, and only the other lines have none of that kind."""
    seen = {n: dict(twin=4.5 if n == 0 else 10.0, one=99.0) for n in range(4)}
    light = lambda k: 3400 - 100 * k                                    # a small box is no wonder here
    assert printed(ink=seen, weigh=light)[1] == [] and printed(ink=seen, weigh=light, other={n: (3300, 4000) for n in range(4)})[1] == WEIGHTS


@pytest.mark.parametrize("look", range(4))
def test_a_weight_that_one_look_read_otherwise_is_asked(look):
    """Three readers saw 12.600 and one 12.400, which stood on the paper."""
    assert printed(other={look: (8500, 9500)}, ink={n: dict(margins=dict.fromkeys(FIELDS, 9.0), twin=12.0, one=12.0) for n in range(4)})[1] == WEIGHTS


def test_a_weight_that_all_four_see_but_that_does_not_go_with_its_pieces_is_asked():
    """One writer leaves his 8 open at the top. All four readers took 4.800 and 3.800 for 4.400 and 3.400, clearly enough for every other rule, and 7 pieces weigh 3.800 on this page."""
    sizes, pieces = ("36", "38", "40", "42", "44", "46"), [12, 7, 12, 11, 12, 11]
    all_see = lambda net: {n: (net, net + 1000) for n in range(4)}
    net = lambda q: [round(q * 540 / 100) * 100]
    ask = lambda other: [k for k, asked in enumerate(printed(sizes, pieces, other=all_see(other), weigh=lambda k: net(pieces[k])[0])) if {*WEIGHTS} & {*asked}]
    assert ask(3800) == [] and ask(3400) == [1]


def test_a_size_that_a_reader_of_the_table_saw_otherwise_is_asked():
    said = dict(said={("size", "40")}, cost=0.3)
    assert printed(ink={0: said})[1] == printed(ink={1: said})[1] == ["size"] and printed(ink={2: said}) == [[]] * 4      # the big readers have not learned this table


@pytest.mark.parametrize("other, asked", [("48", False), ("88", False), ("37", False), ("28", False), ("36", True), ("40", True)])
def test_a_size_that_cannot_stand_between_the_lines_above_and_below_is_no_doubt(other, asked):
    """An 88 that one look saw between 36 and 40: the line was asked, and the 38 had been read right (five sheets of 2 January 2027). Sizes never go down a page."""
    assert printed(ink={0: dict(said={("size", other)}, cost=0.3)}) == [[], ["size"] if asked else [], [], []]


def test_a_size_beside_one_that_is_open_or_out_of_step_stays_a_question():
    line = lambda k, size, n=1, pieces=10, doubts=(): Row(k, k + n - 1, size, n, pieces + k, n * (pieces + k), 6400, 5400, [*doubts])
    def asked(rows, seen=()):
        page = lambda pair: type("P", (), dict(pair=pair, sheet=type("S", (), dict(rows=rows)), ink=[type("I", (), dict(said=set()))] * len(rows)))
        return _in_its_step(rows, [page(0)], [page(0)])
    ask = ["size"]
    assert asked([line(1, "36"), line(2, "38", doubts=ask), line(3, "40")]) == [1]
    assert asked([line(1, "36", doubts=ask), line(2, "38", doubts=ask), line(3, "40")]) == []        # two open ones beside each other: 36 to 40 is no step
    assert asked([line(1, "36"), line(2, "38"), line(3, "80", doubts=ask)]) == []                     # a 50 that every look took for an 80
    assert asked([line(1, "36"), line(2, "39", doubts=ask), line(3, "42")]) == []                     # an odd one
    assert asked([line(1, "36"), line(2, "38"), line(3, "38", n=3, doubts=ask), line(6, "40")]) == [] # written twice for many cartons: a 40 read as 38 looks like that
    assert asked([line(1, "36"), line(2, "38", doubts=[*ask, "line"]), line(3, "40")]) == []


def test_sizes_of_the_printed_table_that_leave_the_steps_are_asked():
    ask = lambda *sizes, **more: [k for k, asked in enumerate(printed(sizes, **more)) if "size" in asked]
    assert ask("36", "36", "38", "40", "42") == ask("44/46", "48/50") == []
    for sizes in (("104", "110", "110", "116"), ("S", "M", "L"), ("", "")):                     # sizes for children, letters, and what nobody could read: checks.py asks for that one
        rows = [Row(k + 1, k + 1, size, 1, 20 - k * bool(size), 20 - k * bool(size), 8400, 7400) for k, size in enumerate(sizes)]
        _of_the_table(rows, [], [], {})
        assert not any(r.doubts for r in rows)
    assert ask("36", "38", "20", "42", "44") == [1, 2, 3] and ask("36", "38", "40", "48") == [2, 3]
    assert ask("36", "38", "40", "40", pieces=[14, 14, 13, 13]) == [2, 3]                       # the last one was a 42 that every look took for a 40: one size with the same pieces is one line
    assert ask("36", "38", "40", "40", pieces=[14, 14, 13, 5]) == []


@pytest.mark.parametrize("cartons, asked", [((10, 1), []), ((1, 1), []), ((10, 11), [0, 1]), ((1, 8), [0, 1])])
def test_a_size_is_repeated_only_for_the_carton_with_the_rest(cartons, asked):
    """10 x 12 of size 40, and then 10 x 11 of size "40", which was a 42. The next line was the rest carton of the 42 and read rightly, so no step was missing."""
    rows, at = [], 1
    for size, n, pieces in (("40", cartons[0], 12), ("40", cartons[1], 11), ("42", 1, 4)):
        rows.append(Row(at, at + n - 1, size, n, pieces, n * pieces, 6400, 5400))
        at += n
    _of_the_table(rows, [], [], {})
    assert [k for k, r in enumerate(rows) if "size" in r.doubts] == asked


@pytest.mark.parametrize("never, whole_line, asked", [((0,), False, True), ((1,), False, True), ((0, 1), False, True), ((2,), False, False), ((2, 3), False, False),
                                                      ((0,), True, False), ((1,), True, False), ((0, 1), True, True)])       # one of them may miss a whole line: three others read it
@pytest.mark.parametrize("change, name", [(dict(gross=0, net=0), "gross weight"), (dict(size=""), "size")])
def test_what_a_reader_of_the_printed_table_never_saw_is_asked(never, whole_line, asked, change, name):
    """Somebody wrote 12.000 and 10.000. No carton weighs that, so both readers of the table left it open, and the two big ones took it for 11.000 and 10.000, clearly."""
    line = Row(1, 3, "42", 3, 20, 60, 11000, 10000)
    looks = []
    for n in range(4):
        page = read()
        page.pair, page.sheet.rows = n // 2, [replace(line, **change) if n in never else replace(line)]
        page.ink = [Ink(dict.fromkeys(FIELDS, 9.0), twin=9.0, one=9.0) if n not in never else Ink({}, unknown=["line" if whole_line else name])]
        looks.append(page)
    rows = [replace(line)]
    _of_the_table(rows, looks[::2], looks[1::2], {})
    assert (name in rows[0].doubts) == asked


def test_a_double_size_among_single_ones_is_asked():
    """Somebody crossed out 36 and wrote 38 beside it: 36/38 for the readers, and it went in."""
    ask = lambda *sizes: [k for k, asked in enumerate(printed(sizes)) if "size" in asked]
    assert ask("36", "36/38", "40", "42") == [1] and ask("36/38", "40/42", "44/46") == []


@pytest.mark.parametrize("seen, mended, asked", [
    ((588, 588, 588, 588), (), False), ((588, 568, 588, 588), (), False), ((568, 588, 568, 588), (), True), ((588, 568, 588, 568), (), True),
    ((588, 588, 588, 588), (0, 2), True), ((588, 588, 588, 588), (1, 3), True), ((588, 588, 588, 588), (0,), False)])   # a reader that never saw the 588 without the help of the lines
@pytest.mark.parametrize("clear", [True, False])
def test_a_page_total_that_a_reader_of_the_printed_table_never_saw_by_itself_is_asked(seen, mended, asked, clear):
    """The lines came to 191 and somebody wrote 181 below. One reader saw the 181, the other one bent it until it fitted."""
    def pages(weak):
        out = []
        for n, total in enumerate(seen):
            page = parse([Written(kind, t, (0.99,) * len(t)) for kind, t in [*TEXTS[:5], ("carton", "1-10-36-10X30-300=8.000-9.000"), ("carton", "11-22-38-12X24-288=7.000-8.000"), ("total", str(total))]])
            page.pair, page.totals, page.mended_total = n // 2, {total: 0.0, **({588: 3.0} if total != 588 else {})}, n in mended
            if n in mended:
                page.totals = {568: 0.0, 588: 2.0}
            page.ink = [Ink({**dict.fromkeys(FIELDS, 9.0), **({"gross": 0.1} if weak and k == 0 else {})}, twin=12.0, one=12.0) for k in range(2)]
            out.append(page)
        return out
    assert ("page total" in join(pages(not clear), table=True).doubts) == asked
    assert not join(pages(False)).doubts                                # notebook pages stay as their safety test found them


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
    (seen_as({"990000001": 7.5}, end=30.0), seen_as({"990000001": 0.4}, end=30.0)),             # also when nothing else is near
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


def test_the_ship_mode_counts_when_one_reader_is_always_one_letter_off():
    """28 Dec: "SHIP : SEA" was the only question of a sheet. One reader saw SEA clearly in every look, the other SEO."""
    plain = lambda word: (f"SHIP: {word}", 0.95)
    for word, off in (("SEA", "SEO"), ("SEA", "SE0"), ("AIR", "A1R"), ("AIR", "AIP")):
        for turn in (1, -1):
            sheet = join(ship_looks(*[((plain(off), plain(word))[::turn])] * 4))
            assert sheet.ship == word and "ship mode" not in sheet.doubts, (word, off, turn)
    asked = lambda *pairs: "ship mode" in join(ship_looks(*pairs)).doubts
    four = [(plain("SEO"), plain("SEA"))] * 4
    assert not asked(*four[:3]) and asked(*four[:2])                                                               # too few looks
    assert asked(*four, (plain("AIR"), plain("SEA"))) and asked(*four, (plain("SIR"), plain("SEA")))      # somebody saw the other word, or something between the two
    assert asked(*four, (plain("SEO"), plain("SEO")))                                       # nobody is sure every time
    assert asked(*[(plain("SEO"), ("SHIP: SEA", 0.4))] * 4)
    assert asked(*[(("SHION NT: SEO", 0.95), plain("SEA"))] * 4)                            # the label has to be read as well
    new = [(plain(off), plain("SEA")) for off in ("8ED", "SED", "8EA")]                     # a new hand, 28 Dec: one look may be two letters off
    assert not asked(*new) and asked(*new, (plain("5ED"), plain("SEA"))) and asked(*new[:2]) and asked(new[0], new[1], (plain("SIA"), plain("SEA")), (plain("AID"), plain("SEA")))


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


FRONT = ["1-5-1X45-45=9.000-10.000", "2-5-1X47-47=9.400-10.400", "3-6-1X49-49=9.800-10.800", "4-6-1X43-43=8.600-9.600", "5-7-1X41-41=8.200-9.200", "6-7-1X40-40=8.000-9.000"]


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


def test_the_rest_of_the_page_never_takes_the_place_of_the_second_reader():
    """The total and the lines around say 45 pieces and carton 3. Only one of the two readers saw that."""
    lines = [f"{k + 1}-38-1X{45 + k}-{45 + k}={9 + k / 10:.1f}00-{10 + k / 10:.1f}00" for k in range(6)]
    total = sum(45 + k for k in range(6))
    assert not any(r.doubts for r in join(_pages(lines, total)).rows)
    assert join(_pages(lines, total, {2: lines[2].replace("47", "41")})).rows[2].doubts
    assert join(_pages(lines, total, {2: lines[2].replace("3-38", "8-38", 1)})).rows[2].doubts


# --- the cartons count themselves (28 December 2026)

def counted(rows=None, total=100, others=None, looks=6):
    """_counted() for lines (first, last, size, cartons, pieces, doubts) that both readers see alike, but for `others`: {(reader, look, line): (first, last, size)}"""
    from copy import deepcopy
    from types import SimpleNamespace as Made
    from packflow.reader import decode, join as module
    from packflow.sheet import Row
    rows = rows or [(1, 1, "36", 1, 20, []), (2, 4, "38", 3, 20, ["carton numbers", "size"]), (5, 5, "40", 1, 20, ["carton numbers"])]
    made = [Row(a, b, size, n, each, n * each, 9000, 8000, list(doubts)) for a, b, size, n, each, doubts in rows]
    before = deepcopy(made)

    def look(reader, number):
        seen = deepcopy(made)
        for (who, which, line), (a, b, size) in (others or {}).items():
            if (who, which) == (reader, number):
                seen[line].first, seen[line].last, seen[line].size = a, b, size
        return Made(sheet=Made(rows=seen), ink=[Made(margins=dict.fromkeys(("first", "size"), 9.0), asks=set(), mended=set(), assumed=set(), said=set()) for _ in seen])
    module._counted(made, total, *([look(reader, n) for n in range(looks)] for reader in range(2)), limits_of=decode.LIMITS)
    assert [(r.first, r.last, r.size, r.cartons, r.pieces) for r in made] == [(r.first, r.last, r.size, r.cartons, r.pieces) for r in before]           # no value ever changes
    return [r.doubts for r in made]


def test_carton_numbers_that_the_counts_and_the_page_total_prove_are_not_asked():
    """25 of 25 carton numbers that were asked on real sheets had been read right: "15-15 8" was 15-58 for one of the readers."""
    assert counted() == [[], ["size"], []]                                                  # every look read the size: it is asked for another reason, because it is unusual on this page
    assert counted(others={(1, 0, 1): (24, 38, "8")}) == [[], [], []]                       # a look that mixed up the numbers says nothing about the size


def test_what_the_counts_do_not_prove_is_still_asked():
    asked = [[], ["carton numbers", "size"], ["carton numbers"]]
    assert counted(total=120) == asked                                                      # a line may be missing
    assert counted([(1, 1, "36", 1, 20, []), (2, 4, "38", 3, 20, asked[1]), (6, 6, "40", 1, 20, asked[2])]) == asked            # the numbers have a gap
    assert counted([(2, 2, "36", 1, 20, []), (3, 5, "38", 3, 20, asked[1]), (6, 6, "40", 1, 20, asked[2])]) == asked
    for doubt in ("line", "number of cartons"):
        assert counted([(1, 1, "36", 1, 20, [doubt]), (2, 4, "38", 3, 20, asked[1]), (5, 5, "40", 1, 20, asked[2])]) == [[doubt], *asked[1:]]
    weights = ["pieces", "gross weight", "net weight"]
    assert counted([(1, 1, "36", 1, 20, weights), (2, 4, "38", 3, 20, asked[1]), (5, 5, "40", 1, 20, asked[2])]) == [weights, ["size"], []]            # never a word about pieces or weights
    assert counted(others={(1, 0, 1): (2, 4, "36")}) == [[], ["size"], []]                  # right numbers and another size: that is a question
    assert counted(others={(1, n, 1): (24, 38, "8") for n in range(4)}) == [[], ["size"], []]                          # too few looks are left


def test_both_readers_must_have_seen_the_carton_number_once():
    never = {(1, n, 1): (24, 38, "38") for n in range(6)}
    assert counted(others=never) == [[], ["carton numbers", "size"], []]
    assert counted(others={k: v for k, v in never.items() if k[1]}) == [[], ["size"], []]


def test_another_number_that_both_readers_saw_may_be_what_the_maker_wrote():
    assert counted(others={(0, 1, 1): (14, 22, "38"), (1, 3, 1): (14, 22, "38")}) == [[], ["carton numbers", "size"], []]


def test_one_slip_of_the_writer_is_asked_and_no_other_line():
    """"03-06" and "06 x 38": the numbers go on with 7, the page total has all 228 pieces."""
    lines = [(1, 1, "36", 1, 20, ["carton numbers"]), (2, 4, "38", 5, 10, ["carton numbers"]), (5, 5, "40", 1, 30, ["carton numbers"])]
    assert counted(lines) == [[], ["carton numbers"], []]
    assert counted([lines[0], lines[1], (5, 7, "40", 1, 30, ["carton numbers"])]) == [["carton numbers"]] * 3                   # two slips: something else is wrong


# --- a carton number between two clear ones

def between(*lines, asked=()):
    """(first, last, cartons) of each line, 20 pieces in every carton; `asked`: {line: its doubts}."""
    rows = [Row(a, b, "40", n, 20, 20 * n, 7000, 6000, list(dict(asked).get(k, []))) for k, (a, b, n) in enumerate(lines)]
    _by_the_numbers_around(rows, (), between=True)
    return [(r.first, r.last) for r in rows], [r.doubts for r in rows]


def test_a_carton_number_between_two_clear_lines_is_known():
    """29 Dec 2026: every look took the 40 for 49, and three lines were asked: 38 to 39, 49, and 41 to 42."""
    assert between((38, 39, 2), (49, 49, 1), (41, 42, 2)) == ([(38, 39), (40, 40), (41, 42)], [[], [], []])
    assert between((19, 19, 1), (20, 33, 4), (24, 24, 1)) == ([(19, 19), (20, 23), (24, 24)], [[], [], []])
    assert between((1, 2, 2), (3, 3, 1), (4, 4, 1), asked={1: ["carton numbers"]}.items())[1] == [[], [], []]
    assert between((1, 2, 2), (3, 3, 1), (4, 4, 1), asked={1: ["carton numbers", "size"]}.items())[1] == [[], ["size"], []]      # it says nothing about the size


def test_a_carton_number_stays_a_question_when_the_lines_around_do_not_prove_it():
    asked = ["carton numbers"]
    unclear = lambda **k: {int(n[1:]): v for n, v in k.items()}.items()
    assert between((1, 2, 2), (9, 9, 1), (5, 5, 1)) == ([(1, 2), (9, 9), (5, 5)], [[], [], []])                                # room for two cartons: a line is missing, checks.py asks
    assert between((1, 2, 2), (3, 3, 1), (4, 4, 1), asked=unclear(k0=asked, k1=asked))[1] == [asked, asked, []]                 # the line above is not clear
    assert between((1, 2, 2), (3, 3, 1), (4, 4, 1), asked=unclear(k1=asked, k2=asked))[1] == [[], asked, asked]                 # the line below is not clear
    assert between((8, 8, 1), (2, 2, 1), (3, 3, 1)) == ([(8, 8), (2, 2), (3, 3)], [[], [], []])                                 # the first line has nothing above it
    assert between((1, 1, 1), (2, 2, 1), (8, 8, 1)) == ([(1, 1), (2, 2), (8, 8)], [[], [], []])                                 # the last one nothing below


# --- a page that says neither SEA nor AIR (the owner, 29 December 2026: it goes by sea)

def saying(*looks, below=()):
    """The joined sheet when each of these looks has this line in place of the ship mode ("" is no line at all), and `below` stands under the table."""
    out = []
    for text in looks:
        page = [Written(kind, t, (0.95,) * len(t)) for kind, t in TEXTS]
        page[4:5] = [Written("header", text, (0.95,) * len(text))] if text else []
        out.append(parse(page + [Written("note", t, (0.95,) * len(t)) for t in below]))
    return join(out)


def test_a_page_that_says_nothing_about_the_ship_mode_is_no_question():
    sheet = saying("", "")
    assert sheet.ship == "" and "ship mode" not in sheet.doubts and ship_of(sheet) == "SEA"
    assert ship_of(saying("SHIPMENT : AIR", "SHIPMENT : AIR")) == "AIR" and ship_of(saying("SHIPMENT : SEA", "SHIPMENT : SEA")) == "SEA"


@pytest.mark.parametrize("seen", ["AIR", "A1R", "BY AIR", "BYAIR", "AIK", "4IR", "HAIR", "SHIP", "SHIP : AI", "SHIPMENT : NOR", "SHIPMENT : ALP"])
def test_whoever_wrote_air_is_asked_when_only_one_look_shows_a_trace_of_it(seen):
    for looks in ((seen, ""), ("", seen), ("", "", "", seen)):
        sheet = saying(*looks)
        assert "ship mode" in sheet.doubts and ship_of(sheet) in ("", "AIR"), looks


def test_a_word_below_the_table_that_could_be_air_is_asked():
    assert ship_of(saying("", "", below=["CORR BY SK"])) == "SEA"
    for word in ("A1K", "ALR", "BY AIR."):
        sheet = saying("", "", below=[word])
        assert ship_of(sheet) == "AIR" or "ship mode" in sheet.doubts, word


def test_what_is_no_trace_of_air():
    said = lambda *texts: perhaps_air([Written("header", t) for t in texts])
    assert not said("AR NO : 100200", "STYLE NO : T10S54-ABC-ROSE-551", "ORDER NO : 414114117", "COLOUR : BLUE", "BOX : 40x30x40 = 41", "SHIP : SEA", "TOTAL 411")
    assert not said("STYLE NO : ABC-AIF-551") and not perhaps_air([Written("total", "A1"), Written("total", "41 1")])          # a part of a style, and a total
    assert said("COLOUR : BLUE", "AIR") and said("FA1R") and not perhaps_air([Written("carton", "AIR")])


def test_a_small_word_between_two_lines_of_the_heading_is_a_line_of_its_own():
    """AIR alone below a long colour had too little ink for a line, and nobody read it (29 December 2026)."""
    from packflow.reader.lines import _small_words
    from packflow.reader.prepare import PITCH
    def words(*strokes, peaks=(100, 100 + 2 * PITCH)):
        """(x, width, height, level) of each stroke, in PITCH; the level from the first line."""
        s = [(x * PITCH, 0, w * PITCH, h * PITCH, 0) for x, w, h, _ in strokes]
        return _small_words(np.array([100 + y * PITCH for *_, y in strokes]), np.array(s), list(peaks))
    air = [(1.0, 0.4, 0.5, 1.0), (1.5, 0.1, 0.5, 1.0), (1.8, 0.4, 0.5, 1.05)]
    assert len(words(*air)) == 1 and abs(words(*air)[0] - 100 - PITCH) < 0.1 * PITCH
    assert words((1.0, 0.4, 0.5, 1.0)) == [] == words((1.0, 0.4, 0.1, 1.0), (1.5, 0.4, 0.1, 1.0))       # one letter; dust
    assert words(*[(x, w, h, 0.4) for x, w, h, _ in air]) == []                                        # a part of the line above


def test_words_of_a_colour_that_are_right_are_not_put_right():
    """31 December 2026, an office: OLD ROSE - GRAPE - PRINTED became GOLD ROSE-STRIPE PRINTED, because OLD and GRAPE were not among the words of colours."""
    from packflow.reader.join import _colour_words
    assert _colour_words("OLD ROSE-GRAPE-PRINTED") == ("OLD ROSE-GRAPE-PRINTED", 4, 0)
    assert _colour_words("LOLUE")[0] == _colour_words("BLVEX")[0] == "BLUE"


def test_a_nine_in_sight_of_two_sevens():
    """31 December 2026, the safety test of our blank: 8.900 / 7.900 went in as 8.700 / 7.700, and nearly every time a look had the 9 in sight."""
    from packflow.reader.join import _perhaps_nine
    from packflow.reader.parse import Ink
    row = lambda gross, net: Row(1, 1, "38", 1, 20, 20, gross, net)
    clear, near, far = Ink({}, pairs={(8700, 7700): 0.0}), Ink({}, pairs={(8700, 7700): 0.0, (8900, 7700): 5.5}), Ink({}, pairs={(8700, 7700): 0.0, (8900, 7700): 8.5, (8800, 7700): 3.0})
    assert _perhaps_nine(row(8700, 7700), [clear, clear, near]) and not _perhaps_nine(row(8700, 7700), [clear, far])
    assert not _perhaps_nine(row(8900, 7900), [near]) and not _perhaps_nine(row(8700, 8000), [near])
