"""A page read in several looks. All values are made up."""
import numpy as np
import pytest

from packflow.checks import check
from packflow.reader.lines import LOOKS, Line, same_lines, shown
from packflow.reader.recognise import decode
from packflow.reader.stages import STAGES, in_stages
from tests.test_reader_decode import HEADER, ROWS, TOTAL, at, table

KINDS = ["header"] * len(HEADER) + ["carton"] * len(ROWS) + ["total"]
TEXTS = [*HEADER, *ROWS, str(TOTAL)]
ROW = len(HEADER)                                   # the first carton line


def seen(text, other=None):
    prob = table(text, other)
    return prob, decode(prob)


def see(changes=(), asked=None):
    """`changes`: (look, pair, line) -> what the first and what the second reader see there, as (text, other) or None for "not found". Everything else
    is read without a doubt."""
    def looked(look, pair, which):
        if asked is not None:
            asked.append((look, pair, sorted(which)))
        out = {}
        for i in which:
            change = dict(changes).get((look, pair, i), ((TEXTS[i], None), (TEXTS[i], None)))
            if change is not None:
                out[i] = tuple(seen(*c) for c in change)
        return out
    return looked


def everywhere(line, first, second, looks=range(len(LOOKS)), pairs=(0, 1)):
    return {(look, pair, line): (first, second) for look in looks for pair in pairs}


LINES = list(range(ROW, len(KINDS)))                # every carton line and the page total


def test_on_a_clear_page_the_big_readers_see_every_line_once_and_only_the_heading_is_looked_at_again():
    asked = []
    sheet, sources = in_stages(KINDS, see(asked=asked), 2)
    assert check(sheet) == [] and asked == [(0, 0, list(range(len(KINDS)))), (0, 1, LINES), (2, 0, [0, 1, 2]), (1, 0, [0, 1, 2])] and sources == list(range(ROW, ROW + len(ROWS)))


def test_only_the_unclear_line_is_looked_at_again():
    line, asked = ROW + 5, []
    weak = (ROWS[5], {at(ROWS[5], "10.000", 3): {"7": 0.2}, at(ROWS[5], "9.000", 2): {"7": 0.2}})             # 10.000 9.000 or 10.700 9.700
    sheet, _ = in_stages(KINDS, see({(0, 0, line): (weak, weak)}, asked), 2)
    assert check(sheet) == [] and asked[1:] == [(0, 1, LINES), (2, 0, [0, 1, 2]), (1, 0, [0, 1, 2])]          # the big readers settle it at once


def test_the_bigger_readers_take_turns_with_the_small_ones_when_they_are_there():
    line, weak = ROW + 5, (ROWS[5], {at(ROWS[5], "10.000", 3): {"7": 0.3}, at(ROWS[5], "9.000", 2): {"7": 0.3}})
    changes = everywhere(line, weak, weak, pairs=(0,))
    assert "gross weight" in in_stages(KINDS, see(changes), 1)[0].rows[5].doubts
    asked = []
    assert check(in_stages(KINDS, see(changes, asked), 2)[0]) == [] and [pair for _, pair, _ in asked] == [0, 1, 0, 0]


def test_two_readers_of_one_kind_are_no_proof():
    """The first kind sees 28 in all looks and sizes, the second 23, which the page total refutes: a person decides."""
    line = ROW + 4
    other = (ROWS[4].replace("28", "23"), None)
    sheet, _ = in_stages(KINDS, see(everywhere(line, (ROWS[4], None), other)), 2)
    assert sheet.rows[4].doubts and check(sheet)


def test_what_another_look_contradicts_is_asked():
    """Both readers are sure of 1.0 kg less in the other looks."""
    line, weak = ROW + 5, (ROWS[5], {at(ROWS[5], "10.000", 3): {"7": 0.3}, at(ROWS[5], "9.000", 2): {"7": 0.3}})
    less = (ROWS[5].replace("10.000 9.000", "9.400 8.400"), None)
    changes = {**everywhere(line, less, less), (0, 0, line): (weak, weak), (2, 0, line): ((ROWS[5], None), (ROWS[5], None))}
    changes[0, 0, line] = less, (ROWS[5], None)
    assert in_stages(KINDS, see(changes), 2)[0].rows[5].doubts


def test_a_line_that_another_look_does_not_find():
    line, weak = ROW + 5, (ROWS[5], {at(ROWS[5], "10.000", 3): {"7": 0.2}, at(ROWS[5], "9.000", 2): {"7": 0.2}})
    sheet, _ = in_stages(KINDS, see({(0, 0, line): (weak, weak), (2, 0, line): None}), 1)
    assert check(sheet) == []


def test_an_unclear_order_number_is_looked_at_again():
    weak = (HEADER[1], {at(HEADER[1], "990000001", 1): {"4": 0.4}})
    asked = []
    sheet, _ = in_stages(KINDS, see({(0, 0, 1): (weak, weak)}, asked), 1)
    assert sheet.order == "990000001" and check(sheet) == [] and set(asked[1][2]) == {0, 1, 2}
    always = everywhere(1, weak, weak, pairs=(0,))
    assert "order number" in in_stages(KINDS, see(always), 1)[0].doubts


def test_two_looks_that_show_different_order_numbers():
    other = (HEADER[1].replace("990000001", "940000001"), None)
    weak = (HEADER[1], {at(HEADER[1], "990000001", 1): {"4": 0.4}})
    changes = {**everywhere(1, weak, weak, pairs=(0,)), (1, 0, 1): ((HEADER[1], None), (HEADER[1], None)), (2, 0, 1): (other, other)}
    assert "order number" in in_stages(KINDS, see(changes), 1)[0].doubts or in_stages(KINDS, see(changes), 1)[0].order == "940000001"


def test_an_order_number_that_is_clear_but_wrong_in_the_first_look():
    """A 7 that both readers took for a 1. Two other looks showed the 7."""
    true, wrong = "ORDER NO:990000701", "ORDER NO:990000101"
    changes = {(look, 0, 1): ((wrong if look == 0 else true, None),) * 2 for look in range(len(LOOKS))}
    assert "order number" in in_stages(KINDS, see(changes), 1)[0].doubts
    style = TEXTS[0].partition(":")[2]
    settled = in_stages(KINDS, see(changes), 1, orders={"990000701": [style], "123456789": [style]})[0]
    assert settled.order == "990000701" and "order number" not in settled.doubts
    assert "order number" in in_stages(KINDS, see(changes), 1, orders={"990000701": [style], "990000101": [style]})[0].doubts


def test_one_reader_that_clearly_sees_another_order_number_is_enough_for_a_doubt():
    other = (("ORDER NO:990000101", None), (TEXTS[1], None))
    assert "order number" in in_stages(KINDS, see({(1, 0, 1): other}), 1)[0].doubts


def test_a_heading_line_in_the_first_row_of_the_table():
    kinds, texts = ["header"] * 3 + ["carton"] + KINDS[3:], [*HEADER, "COLOUR: DARK BLUE PRINTED", *ROWS, str(TOTAL)]

    def looked(look, pair, which):
        return {i: (seen(texts[i]), seen(texts[i])) for i in which}
    sheet, sources = in_stages(kinds, looked, 1)
    assert check(sheet) == [] and len(sheet.rows) == len(ROWS) and sources[0] == 4


def test_pieces_that_the_page_total_does_not_prove_have_to_be_clearer():
    """1x28-28 or 1x78-78: 2.8 nats for each reader are enough when the total says 258, not when it could be 308 as well."""
    line = ROW + 4
    weak = (ROWS[4], {at(ROWS[4], "28-28"): {"7": 0.2}, at(ROWS[4], "28-28", 3): {"7": 0.2}})
    changes = everywhere(line, weak, weak)
    assert in_stages(KINDS, see(changes), 1)[0].rows[4].doubts == []
    unread = str(TOTAL), {0: {"3": 0.45}, 1: {"0": 0.45}}
    changes.update(everywhere(len(KINDS) - 1, unread, unread))
    assert "pieces" in in_stages(KINDS, see(changes), 1)[0].rows[4].doubts


def test_a_person_gets_the_reading_that_adds_up():
    """One reader takes 6-7 for 6-9, and two cartons do not fit that: the table shows 6-7, with a doubt. The first reader does not
    know what the ditto mark below it stands for."""
    line, wrong = ROW + 2, (ROWS[2].replace("6-7", "6-9"), None)
    unread = ("8-4/2-x", None)                                             # nobody can read the line below: then nothing proves the 7
    sheet, _ = in_stages(KINDS, see({**everywhere(line, wrong, (ROWS[2], None)), **everywhere(line + 1, unread, unread)}), 2)
    assert (sheet.rows[2].first, sheet.rows[2].last) == (6, 7) and "carton numbers" in sheet.rows[2].doubts
    assert "line" in sheet.rows[3].doubts and {2, 3} <= {p.row for p in check(sheet) if p.row is not None}
    sheet, _ = in_stages(KINDS, see(everywhere(line, wrong, (ROWS[2], None))), 2)
    assert (sheet.rows[2].first, sheet.rows[2].last) == (6, 7) and sheet.rows[2].doubts == []       # since 29 Dec 2026: a clear 5 above and a clear 8 below leave only 6 to 7 for two cartons
    assert sheet.rows[3].doubts == ["size"] and {p.row for p in check(sheet) if p.row is not None} == {3}


# --- the pictures

@pytest.mark.parametrize("look", LOOKS[3:])
def test_a_line_shown_in_another_way_keeps_its_height_and_its_ink(look):
    crop = np.full((48, 400), 255, np.uint8)
    crop[10:40, 200:206] = 0
    other = shown(crop, look)
    ink = (other < 128).sum() / (crop < 128).sum()
    assert other.shape[0] == 48 and other.shape != crop.shape and 0.7 < ink < 1.3 and look.cut == LOOKS[0]
    if look.lean:
        columns = [np.flatnonzero(other[y] < 128).mean() for y in (14, 35)]
        assert (columns[0] < columns[1]) == (look.lean > 0) and other[:, 0].min() == 255


def test_the_first_looks_show_the_line_as_it_is():
    crop = np.zeros((48, 100), np.uint8)
    assert all(shown(crop, look) is crop and look.cut == look for look in LOOKS[:3])


def test_the_same_lines_in_another_look():
    line = lambda kind, y: Line(kind, (0, y, 100, 40), np.zeros((4, 4), np.uint8))
    first = [line("header", 0), line("carton", 50), line("carton", 100), line("total", 150)]
    other = [line("header", 2), line("carton", 104), line("total", 149)]
    assert same_lines(first, other) == [other[0], None, other[1], other[2]]


def test_a_slow_pc_stops_looking_and_leaves_the_line_open(monkeypatch):
    from packflow.reader import stages
    line, asked = ROW + 5, []
    weak = (ROWS[5], {at(ROWS[5], "10.000", 3): {"7": 0.2}, at(ROWS[5], "9.000", 2): {"7": 0.2}})             # 10.000 9.000 or 10.700 9.700
    monkeypatch.setattr(stages, "LONGEST", -1.0)
    sheet, _ = in_stages(KINDS, see({(0, 0, line): (weak, weak), (0, 1, line): (weak, weak)}, asked), 2)
    assert asked[1:] == [(0, 1, LINES), (2, 0, [0, 1, 2]), (1, 0, [0, 1, 2])] and {p.row for p in check(sheet)} == {5}


def test_the_names_of_the_columns_written_above_the_table_change_nothing():
    """The makers are told not to write them, and some will. The readers join words and misread letters, each in its own way."""
    row, kinds = ROW, [*KINDS[:ROW], "carton", *KINDS[ROW:]]
    numbers, words = ("CA TORNO 5120 CATOX1010ST0 T01 9X05519", "COLEOM NO: SZE CQMOMSXPICRSTOEQL"), ("CAT0RN 5EE CORT", "CARTOU NO- SIZE CAUTOUS X PIECESTOTAL GROSSKS NETKS")

    def looked(look, pair, which):
        texts = {i: (numbers if kind == "carton" else words) if i == row else (TEXTS[i - (i > row)],) * 2 for i, kind in which.items()}
        assert look == 0 or row not in which                           # known once and for all
        return {i: tuple(seen(t) for t in two) for i, two in texts.items()}
    sheet, sources = in_stages(kinds, looked, 2)
    assert check(sheet) == [] and sheet.doubts == [] and len(sheet.rows) == len(ROWS) and sources[0] == row + 1


def test_when_time_is_up_only_the_heading_is_still_looked_at():
    line, weak = ROW + 5, (ROWS[5], {at(ROWS[5], "10.000", 3): {"7": 0.3}, at(ROWS[5], "9.000", 2): {"7": 0.3}})
    asked = []
    sheet, _ = in_stages(KINDS, see(everywhere(line, weak, weak), asked), 2, longest=0)
    assert asked[1:] == [(0, 1, LINES), (2, 0, [0, 1, 2]), (1, 0, [0, 1, 2])] and sheet.rows[5].doubts


def test_what_the_big_readers_see_otherwise_is_a_doubt_also_on_a_line_that_was_clear():
    """Nobody looks at the whole sheet any more: a line that the small readers misread in the same way has to be noticed by the big ones."""
    line = ROW + 5
    less = (ROWS[5].replace("10.000 9.000", "9.400 8.400"), None)
    assert in_stages(KINDS, see(), 2)[0].rows[5].doubts == []
    assert in_stages(KINDS, see({(0, 1, line): (less, less)}), 2)[0].rows[5].doubts


def test_the_word_total_far_from_its_number_does_not_spoil_the_total(monkeypatch):
    """"TOTAL ->" stood so far to the left of the number that it was read as a second total, 70790."""
    monkeypatch.setitem(globals(), "TEXTS", [*TEXTS, "70790"])
    sheet, _ = in_stages([*KINDS, "total"], see(), 2)
    assert check(sheet) == [] and sheet.total == TOTAL
    monkeypatch.setitem(globals(), "TEXTS", [*HEADER, *ROWS, "70790"])
    assert check(in_stages(KINDS, see(), 2)[0]) != []                  # alone it stays, and a person is asked


def test_the_upper_half_of_the_table_is_no_heading():
    """A faint row cut the table in two, and only the 6 lines below it were left of 14. Read as two readers saw them, with their slips; the numbers of the heading are made up."""
    from packflow.reader.parse import Written
    from packflow.reader.stages import in_the_heading
    head = [("OLN-990000001:", "OTT:990000001"), ("AU10020B-S", "ET-100200"), ("SLN K36S89-ABC-DEMO-551-N", "STY - K36S89-ABC-DEMO-551-"), ("OTY-850", "OTYL - 8507"), ("40x30x40 = 15", "40x30x40-15"), ("28-12-2026", "28.12.2026")]
    lost = [("1-2-36-3202=B4-6.3-7.3", "1-2-36-322=64-6.3-7.3"), ("3-5-38-34x3=102-6.9-7.9", "35-38-34x3=102-68-7.9"), ("6-8-4O-40x3=120-8.5-9.5", "6-8-40-40x3=120-8.5-9.5"), ("C917X1=17-3.7-4.47", "17O1=17-3-7-4.4"),
            ("14-16-44-41Y3=103-9.3-10.37", "14-16-44-11x3=123-9.3-10.3"), ("CY21381-13-3.0-3.7 T", "131=133.0-3.7")]
    rest = [("18-20-46-37x3=101-8.9-9.9",) * 2] * 2
    def found(rows):
        kinds = ["header"] * (len(rows) - 2) + ["carton"] * 2
        return in_the_heading(kinds, [[Written(kind, row[k], ()) for kind, row in zip(kinds, rows)] for k in (0, 1)])
    assert found(head + lost + rest) == list(range(len(head), len(head) + len(lost))) and found(head + rest) == [] and found(head + lost[:2] + rest) == []
