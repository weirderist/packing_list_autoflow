"""What the ERP knows before anything is typed: its orders, and the packing lists that are already in it. No browser here."""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from .checks import ORDER
from .sheet import Sheet, same_style

PIECES = ("pieces", "number of cartons", "carton numbers", "line total", "line")       # doubts about a line that make its pieces unsure


HIDDEN = "The list of packing lists in the ERP does not go up to today, so this program cannot see which orders are entered already. Nothing was entered. Press Resume to try again"
STRANGE_LIST = "The list of packing lists in the ERP looks different from what this program knows, so it cannot see which orders are entered already. Nothing was entered. Press Update; until there is a new version, enter by hand"


@dataclass(frozen=True)
class Entry:
    """A packing list in the ERP."""
    no: str
    style: str
    pieces: int
    supplier: str = field(default="", compare=False, repr=False)

    def __str__(self) -> str:
        return f"{self.no}, {self.pieces} pieces"


@dataclass
class Known:
    orders: dict[str, list[str]] = field(default_factory=dict)           # order number -> styles
    entries: dict[str, list[Entry]] = field(default_factory=dict)        # order number -> packing lists


def sure_number(sheet: Sheet) -> bool:
    return bool(ORDER.fullmatch(sheet.order)) and "order number" not in sheet.doubts


def sure_pieces(sheet: Sheet) -> set[int]:
    """The page total and the sum of the lines, each only when it is clear."""
    out = {sheet.total} if sheet.total and "page total" not in sheet.doubts else set()
    if sheet.rows and not any(d in PIECES for r in sheet.rows for d in r.doubts) and not {"carton lines", "corrections"} & set(sheet.doubts):
        out.add(sum(r.total for r in sheet.rows))
    return out


def another_delivery(sheet: Sheet, other: Sheet) -> bool:
    """Two sheets of one order and colour that are clearly not the same packing list: quite another number of pieces, or the other ship mode."""
    mine, theirs = sure_pieces(sheet), sure_pieces(other)
    if mine and theirs and not any(_near(a, b) for a in mine for b in theirs):
        return True
    return bool(sheet.ship and other.ship) and sheet.ship != other.ship and not any("ship mode" in s.doubts for s in (sheet, other))


def _near(pieces: int, mine: int) -> bool:
    return abs(pieces - mine) <= max(3, mine // 10)


def compare(sheet: Sheet, entries: Iterable[Entry], exact: bool = False) -> tuple[bool, str]:
    """Is one of these entries of the order the sheet itself? And what to tell the person. The office often takes a few pieces out before it types a
    sheet. Quite another number of pieces may be a second packing list, and another style a wrong order number: these a person must see."""
    entries, mine = list(entries), sure_pieces(sheet)
    fits = [e for e in entries if not e.style or "style" in sheet.doubts or same_style(sheet.style, e.style, exact)]
    if not fits:
        return False, f"Order {sheet.order} is already in the ERP ({entries[0].no}), but with the style {entries[0].style}. Compare the order number with the paper"
    own = [e for e in fits if not mine or any(_near(e.pieces, n) for n in mine)]
    if not own:
        return False, (f"Order {sheet.order} is already in the ERP ({fits[0]}), but this sheet has {_all(mine)} pieces. "
                       "If it is another delivery, press Enter as new packing list")
    best = min(own, key=lambda e: min((abs(e.pieces - n) for n in mine), default=0))
    also = f". This sheet has {_all(mine)}" if mine and best.pieces not in mine else ""
    return True, f"Order {sheet.order} is already in the ERP: {best}{also}"


NAMED = re.compile(r"is already in the ERP:? \(?([^\s,()]+), \d+ pieces")


def is_there(state: str, text: str) -> bool:
    """Was a sheet stopped only because its order has a packing list already? Then a person can say that it is another one. Not for the same photo, nor for another style."""
    return state == "already" and not text.startswith("The same photo") or state == "skipped" and bool(NAMED.search(text))


def _all(numbers: set[int]) -> str:
    return " or ".join(map(str, sorted(numbers)))


def style_of(reference: str) -> str:
    """"WITT-T10-ABC", what stands behind the number in the ERP's drop-down: the buyer comes first."""
    return reference.partition("-")[2].strip() or reference


def by_style(order: str, orders: Mapping[str, list[str]]) -> bool:
    """Must the style match exactly? The usual number has 9 digits and stands for one style."""
    return len(order) != 9 or len(orders.get(order, ())) > 1


def twins(sheet: Sheet, orders: Mapping[str, list[str]]) -> str:
    """What a person must confirm because the number alone does not tell the order. Numbers without 9 digits come in rows of the same style, like 100010, 100020 and
    100030: a wrong digit is another real order. And some numbers stand for several styles. "": nothing to ask."""
    styles = [style_of(s) for s in orders.get(sheet.order, ())]
    if len(styles) > 1:
        return f"Order {sheet.order} has several styles in the ERP: {', '.join(styles)}. Does the paper say {sheet.style}?" if any(same_style(sheet.style, s, True) for s in styles) else ""
    if len(sheet.order) == 9 or not styles:
        return ""
    near = sorted((no for no, styles in orders.items() if no != sheet.order and len(no) != 9 and any(same_style(a, b, True) for a in orders[sheet.order] for b in styles)),
                  key=lambda no: (abs(len(no) - len(sheet.order)) + sum(a != b for a, b in zip(no, sheet.order)), no))
    more = f" and {len(near) - 4} more" if len(near) > 4 else ""
    return f"Order {sheet.order}: the ERP has the same style in {', '.join(near[:4])}{more} too. Does the paper say {sheet.order}?" if near else ""


def neighbour(sheet: Sheet, orders: Mapping[str, list[str]]) -> str:
    """The question about the number of a usual order when something else does not fit. One order in three has a neighbour that differs by one digit and whose style passes
    too, and orders of one style often have like quantities: so when a quantity or the colour is odd, the number may be misread. "": there is no such neighbour."""
    near = sorted(no for no, styles in orders.items() if len(no) == len(sheet.order) and sum(a != b for a, b in zip(no, sheet.order)) == 1 and any(same_style(sheet.style, style_of(s)) for s in styles))
    more = f" and {len(near) - 4} more" if len(near) > 4 else ""
    return f"Order {sheet.order}: the ERP has the same style in {', '.join(near[:4])}{more} too. Does the paper say {sheet.order}?" if near else ""


def not_found(sheet: Sheet, orders: Mapping[str, list[str]]) -> str:
    """The number is never put right by itself, but an order that differs by one or two digits and has the same style is worth a hint."""
    lost = lambda long, short: len(long) == len(short) + 1 and any(long[:i] + long[i + 1:] == short for i in range(len(long)))          # one digit left out
    near = [no for no, styles in orders.items() if (len(no) == len(sheet.order) and 0 < sum(a != b for a, b in zip(no, sheet.order)) <= 2 or lost(no, sheet.order) or lost(sheet.order, no))
            and any(same_style(sheet.style, s) for s in styles)]
    hint = f" Order {near[0]} has this style: is that the number on the paper?" if len(near) == 1 else ""
    return (f"Order {sheet.order} is not in the ERP.{hint} If the number is right, the order has not been made in the ERP yet. "
            "The program looks again at every start and enters the sheet as soon as the order is there.")
