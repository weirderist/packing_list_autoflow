"""A weight that is not clear is settled by all clues together (28 December 2026). Up to 300 g off with the right box does no harm; another box or another kilo does. Made-up lines only."""
from types import SimpleNamespace as Made

import pytest

from packflow.reader import join as J
from packflow.sheet import Row

ASKED = ["gross weight", "net weight"]


def page(open_=ASKED, true=(9400, 8400), pieces=28, small=False):
    """Six lines of about 300 g a piece; the third one is asked."""
    each = {0: 28, 1: 30, 3: 26, 4: 32, 5: 24}
    rows = [Row(k + 1, k + 1, f"{36 + 2 * k}", 1, n, n, n * 300 + 1000, n * 300, []) for k, n in each.items()]
    if small:
        rows[-1].gross -= 300
    rows.insert(2, Row(3, 3, "40", 1, pieces, pieces, *true, [*open_]))
    return rows


def looks(rows, a, b, end=9.0, read=None, times=6, kinds=2):
    """What both readers think of the third line: {(gross, net): nats}. `read`: what each took it for in the end."""
    out = []
    for who, pairs in enumerate((a, b)):
        family = []
        for n in range(times):
            seen = [Made(gross=r.gross, net=r.net) for r in rows]
            seen[2].gross, seen[2].net = (read or {}).get(who, min(pairs, key=pairs.get))
            family.append(Made(pair=n % kinds, sheet=Made(rows=seen), ink=[Made(pairs=pairs if k == 2 else {}, end=end) for k in range(len(rows))]))
        out.append(family)
    return out


def settle(a, b, **more):
    keep = {k: more.pop(k) for k in ("open_", "true", "pieces", "small") if k in more}
    rows = page(**keep)
    J._weighed(rows, *looks(rows, a, b, **more))
    assert all(not r.doubts and r.net == r.pieces * 300 for k, r in enumerate(rows) if k != 2)        # never a word about the other lines
    return (rows[2].gross, rows[2].net), rows[2].doubts


CLEARLY = {(9400, 8400): 0.0}


def test_a_weight_that_both_readers_see_and_that_fits_its_line_is_not_asked():
    assert settle(CLEARLY, CLEARLY) == ((9400, 8400), [])


def test_a_tenth_more_or_less_is_no_question_any_more():
    """8.4 or 8.3: the owner does not mind which, the box and the kilo are the same."""
    pair, doubts = settle({(9400, 8400): 0.0, (9300, 8300): 0.5}, {(9400, 8400): 0.4, (9300, 8300): 0.0})
    assert doubts == [] and pair in ((9400, 8400), (9300, 8300))


@pytest.mark.parametrize("other", ((8400, 7400), (10400, 9400), (9100, 8400), (9900, 8900)))
def test_another_kilo_another_box_and_half_a_kilo_are_still_asked(other):
    assert settle({(9400, 8400): 0.0, other: 0.3}, {(9400, 8400): 0.3, other: 0.0}, small=True)[1] == ASKED


def test_what_only_one_reader_saw_is_asked():
    assert settle(CLEARLY, {(5400, 4400): 0.0})[1] == ASKED
    assert settle(CLEARLY, CLEARLY, read={1: (5400, 4400)})[1] == ASKED
    assert settle(CLEARLY, CLEARLY, kinds=1)[1] == ASKED                                    # not all four readers


def test_one_of_the_four_readers_that_takes_it_for_another_kilo_leaves_the_question():
    rows = page()
    first, second = looks(rows, CLEARLY, CLEARLY)
    for p in second:
        if p.pair == 1:
            p.ink[2].pairs = {(8400, 7400): 0.0, (9400, 8400): 1.0}
    J._weighed(rows, first, second)
    assert rows[2].doubts == ASKED


def test_another_kilo_that_both_kinds_of_reader_saw_once_is_asked():
    rows = page()
    first, second = looks(rows, CLEARLY, CLEARLY)
    first[1].sheet.rows[2].gross, first[1].sheet.rows[2].net = 8400, 7400
    J._weighed(rows, first, second)
    assert rows[2].doubts == []                                                             # one kind of reader alone
    rows = page()
    second[3].sheet.rows[2].gross, second[3].sheet.rows[2].net = 8400, 7400
    J._weighed(rows, first, second)
    assert rows[2].doubts == ASKED


def test_too_few_looks_settle_nothing():
    assert settle(CLEARLY, CLEARLY, times=5)[1] == ASKED


def test_a_weight_that_is_strange_for_its_pieces_is_asked_although_both_see_it():
    assert settle(CLEARLY, CLEARLY, pieces=12)[1] == ASKED                                  # 8.400 for 12 pieces of about 300 g: absurd, whatever the ink says


def test_a_light_line_that_every_look_reads_alike_is_not_asked():
    """Light bags, or another cloth in one line: strange beside the others, but it stands so on the paper."""
    assert settle(CLEARLY, CLEARLY, pieces=24)[1] == [] == settle(CLEARLY, CLEARLY, pieces=32)[1]
    rows = page(pieces=24)
    first, second = looks(rows, CLEARLY, CLEARLY)
    first[1].sheet.rows[2].gross, first[1].sheet.rows[2].net = 8400, 7400                   # one look saw something else
    J._weighed(rows, first, second)
    assert rows[2].doubts == ASKED
    assert settle({(9400, 8400): 0.0, (8400, 7400): 4.0}, {(9400, 8400): 0.0, (8400, 7400): 4.0}, pieces=24)[1] == ASKED     # the ink is not that clear


def test_open_pieces_keep_the_question():
    """Without sure pieces nothing can be foretold."""
    for name in ("pieces", "line total", "number of cartons", "line"):
        assert settle(CLEARLY, CLEARLY, open_=[*ASKED, name])[1] == [*ASKED, name]
    assert settle(CLEARLY, CLEARLY, open_=[*ASKED, "size"])[1] == ["size"]                  # the order in the ERP can prove that one


def test_a_page_without_a_clear_line_settles_nothing():
    rows = page()
    for r in rows:
        r.doubts = [*ASKED]
    J._weighed(rows, *looks(rows, CLEARLY, CLEARLY))
    assert all(r.doubts == ASKED for r in rows)


# --- the page total proves the pieces

def summed(total=100, others=None, open_=("pieces", "line total"), slip=0, mended=(), looks=6):
    rows = [Row(1, 1, "36", 1, 20, 20, 9000, 8000, []), Row(2, 4, "38", 3, 20, 60 + slip, 9000, 8000, [*open_]), Row(5, 5, "40", 1, 20, 20, 9000, 8000, ["gross weight"])]

    def look(reader, number):
        seen = [Made(pieces=r.pieces, total=r.total) for r in rows]
        if (reader, number) in (others or {}):
            seen[1].pieces, seen[1].total = others[reader, number]
        return Made(sheet=Made(rows=seen), ink=[Made(margins={"pieces": 9.0}, mended=set(mended), asks=set()) for _ in rows])
    proven = J._summed(rows, total, *([look(reader, n) for n in range(looks)] for reader in range(2)), [2])
    assert (1 in proven) == (not {"pieces", "line total"} & {*rows[1].doubts}) and 0 not in proven           # nobody had asked about the first line
    assert rows[2].doubts == ["gross weight"] and (rows[1].pieces, rows[1].total) == (20, 60 + slip)      # no value changes, and it says nothing about a weight
    return rows[1].doubts


def test_the_page_total_proves_the_pieces_when_every_line_adds_up():
    asked = ["pieces", "line total"]
    assert summed() == [] and summed(others={(0, 1): (26, 78)}) == []
    assert summed(total=118) == asked                                                       # it does not add up
    assert summed(slip=1, total=101) == asked                                               # 3 x 20 is not 61
    assert summed(open_=[*asked, "number of cartons"]) == [*asked, "number of cartons"]
    assert summed(open_=[*asked, "size"]) == ["size"]
    assert summed(others={(0, 1): (26, 78), (1, 4): (26, 78)}) == asked                     # both kinds of reader saw 26 too
    assert summed(others={(1, n): (26, 78) for n in range(6)}) == asked                     # one of them never saw 20
    assert summed(mended=("pieces",)) == asked                                              # nobody read it, it was only made to fit
