"""How a page is read: every line once, then only what is still unclear, again: cut out of the photo or shown in another way, or by two other readers.

Most of what stays unclear is a faint stroke or a smudge that another look shows better. A look costs time but no storage. join() puts together what
all looks found: a value counts only when two readers that do not know of each other saw it."""
from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace

import numpy as np

from ..checks import check
from ..sheet import Sheet
from .decode import above_the_table, decode_page, small_sizes
from .join import Orders, join, row_sources
from .parse import HEAD, HEADER, LINES, TOTAL, TWO_X, Parsed, Written, beside_the_total, is_columns, is_heading, settle
from .recognise import Text

STAGES = [(look, pair) for look in (0, 2, 1, 3, 4, 5, 6) for pair in (0, 1, 2)]   # which of lines.LOOKS, and which two readers: the small ones, the big ones, then the third pair
# In turns, because a slow PC does not get to the end: 419 clear lines instead of 399 on 40 sheets when there was a third of the time.
HEADING = 3          # the heading is always read in this many looks: no sum shows a wrong digit in the order number, only another look does
WEIGHTS = re.compile(r"\d{1,2}[.,\- ]\d{1,3}\D{1,3}\d{1,2}[.,\- ]\d{1,3}(?:\D{0,3}\d?)?$")
LONGEST = 15.0       # seconds for one page on a slow PC: after that only the heading is still looked at, and what is unclear stays unclear
Seen = "tuple[np.ndarray, Text]"                                  # what one reader makes of a line: its table, and the most probable text
See = "Callable[[int, int, Mapping[int, str]], Mapping[int, tuple[Seen, Seen]]]"


def in_stages(kinds: Sequence[str], see: See, pairs: int = 1, development: bool = False, orders: Orders | None = None,
              stages: Sequence[tuple[int, int]] = STAGES, longest: float | None = None, table: bool = False) -> tuple[Sheet, list[int]]:
    """`kinds`: what each line of the first look is. `see(look, pair, {line: kind})` gives what both readers of a pair make of these lines; a line that
    is not found in that look is left out. `table`: our own printed table, see join(). Returns the sheet, and which line each of its rows comes from."""
    *_, (_, _, pages) = each_stage(kinds, see, pairs, development, orders, stages, longest, table)
    return join(pages, development=development, orders=orders, table=table, last=True), row_sources(pages)


def each_stage(kinds: Sequence[str], see: See, pairs: int = 1, development: bool = False, orders: Orders | None = None,
               stages: Sequence[tuple[int, int]] = STAGES, longest: float | None = None, table: bool = False) -> Iterator[tuple[int, Sheet, list[Parsed]]]:
    """in_stages() step by step: the pair of readers that was asked last, the sheet as it is known then, and all readings so far."""
    kinds = list(kinds)
    lines, tables, known, pages = ([None] * len(kinds), [None] * len(kinds)), ([None] * len(kinds), [None] * len(kinds)), ({}, {}), []

    def look_at(look: int, pair: int, which: Sequence[int]) -> bool:
        found = see(look, pair, {i: kinds[i] for i in which if kinds[i] != "names"})
        for i, both in found.items():
            if kinds[i] == "header" and any(is_columns(text.text) for _, text in both):
                kinds[i] = "names"                                  # the names of the columns say nothing, however else they are read
            if kinds[i] == "total" and kinds.count("total") > 1 and all(beside_the_total(text.text) for _, text in both):
                kinds[i] = "names"                                  # the number beside the word is the total
                if all(len(text.text.strip()) > 4 for _, text in both) and kinds[i + 1:i + 2] == ["total"]:
                    for j in range(i + 2, len(kinds)):              # and what stands below them is none: "40x30x40 - 44 box"
                        if kinds[j] == "total":
                            kinds[j] = "note"
            for k, (table, text) in enumerate(both):
                lines[k][i], tables[k][i] = Written(kinds[i], text.text, text.confidence) if kinds[i] != "names" else Written("names", ""), table
        return bool(found)

    end, headings, proven = time.monotonic() + (LONGEST if longest is None else longest), 0, False
    for look, pair in stages:
        if pair >= pairs:
            continue
        if not pages:
            which = list(range(len(kinds)))
        elif pair == 1 and not proven:                              # the big readers see every line once, also the clear ones: what they read otherwise is a doubt
            which, proven = [i for i, kind in enumerate(kinds) if kind != "header"], True
        else:
            which = unclear(sheet, row_sources(pages), lines[0], heading=pair == 0) if time.monotonic() < end else []
        if pages and pair == 0 and headings < HEADING:
            which = sorted({*which, *(i for i, kind in enumerate(kinds) if kind == "header")})
        if not which:
            if headings >= HEADING:
                break
            continue                                                # the small readers still have to look at the heading
        if not look_at(look, pair, which):
            continue
        headings += pair == 0
        if not pages:
            for i in (i for i, kind in enumerate(kinds) if kind != "header"):       # the last line of the heading may stand in the table's first row
                if kinds[i] != "carton" or not any(is_heading(known_[i].text) or TWO_X.search(known_[i].text.upper()) for known_ in lines):
                    break
                kinds[i] = "header"
                look_at(look, pair, [i])
            for i in in_the_heading(kinds, lines):
                kinds[i] = "carton"
                look_at(look, pair, [i])
            starts = [min(small_sizes(settle([line for line in some if line])), default=0) for some in lines]
            if starts[0] == starts[1] and all(line for some in lines for line in some):
                for i in (i for i in range(starts[0]) if kinds[i] == "carton"):          # above carton 01-01 is the heading, however far down it goes
                    kinds[i] = "header"
                    look_at(look, pair, [i])
            above = [above_the_table(lines[k], tables[k]) for k in (0, 1)]
            for i in above[0] if above[0] == above[1] else ():
                kinds[i] = "names"
                lines[0][i] = lines[1][i] = Written("names", "")
        pages += [decode_page(lines[k], tables[k], known=known[k]) for k in (0, 1)]
        if len(pages) == 2 and (counts := cartons_below(kinds, lines, pages)):
            for i in counts:
                kinds[i] = "count"
                for k in (0, 1):
                    lines[k][i] = replace(lines[k][i], kind="count")
            pages = [decode_page(lines[k], tables[k], known=known[k]) for k in (0, 1)]
        pages[-2].pair = pages[-1].pair = pair
        sheet = join(pages, development=development, orders=orders, table=table)
        yield pair, sheet, list(pages)


def in_the_heading(kinds: Sequence[str], lines: Sequence[Sequence[Written | None]]) -> list[int]:
    """Lines of the table that were taken for the heading. Between them and the rest stood a row that was hard to see, the circled carton 17: of 14 lines only the 6 below it were left, and the
    sheet was entered so (28 December 2026). Three lines that look like carton lines to both readers are no heading; what stands between them and the table belongs to it too. They need not be read rightly."""
    end = next((i for i, kind in enumerate(kinds) if kind == "carton"), 0)
    whole = [i for i in range(end) if kinds[i] == "header" and all(some[i] and _like_a_carton_line(some[i].text) for some in lines)]
    return [i for i in range(whole[0], end) if kinds[i] == "header"] if len(whole) >= 3 else []


def _like_a_carton_line(text: str) -> bool:
    """Nearly only numbers, at least five of them, and two weights at the end."""
    signs = re.sub(r"[^A-Z0-9]", "", text.upper().replace("O", "0"))
    return len(re.findall(r"\d+", text)) >= 5 and 4 * sum(c.isdigit() for c in signs) >= 3 * len(signs) and bool(WEIGHTS.search(text))


def cartons_below(kinds: Sequence[str], lines: Sequence[Sequence[Written]], pages: Sequence[Parsed]) -> list[int]:
    """Below the table stand two numbers, 18 and 422: the cartons and the pieces. The one that both readers read exactly as the last carton number is the cartons."""
    last = {p.sheet.rows[-1].last for p in pages if p.sheet.rows}
    totals = [i for i, kind in enumerate(kinds) if kind == "total"]
    if len(last) != 1 or len(totals) != 2:
        return []
    out = [i for i in totals if all(some[i] and re.sub(r"[ .\-=]", "", some[i].text) == str(min(last)) for some in lines)]
    return out if len(out) == 1 else []


def unclear(sheet: Sheet, sources: Sequence[int], lines: Sequence[Written], heading: bool = True) -> list[int]:
    """The lines worth another look: those of the rows with a problem, the page total when it is not clear, and the heading when something in it is not.
    Only the small readers have learned headings."""
    top = [i for i, line in enumerate(lines) if line.kind == "header"] if heading and set(sheet.doubts) & {HEADER, *HEAD.values()} else []
    if LINES in sheet.doubts or not sources:
        return top + [i for i, line in enumerate(lines) if line.kind != "header"]
    problems = check(sheet)
    out = top + [sources[row] for row in sorted({p.row for p in problems if p.row is not None})]
    if TOTAL in sheet.doubts or sheet.total is None or any(p.code == "total" and p.row is None for p in problems):
        out += [i for i, line in enumerate(lines) if line.kind == "total" and i not in out]
    return out
