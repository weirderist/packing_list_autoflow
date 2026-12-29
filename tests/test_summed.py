"""The page total proves the pieces of a line."""
from types import SimpleNamespace as Made

from packflow.reader import join as J
from packflow.sheet import Row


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
