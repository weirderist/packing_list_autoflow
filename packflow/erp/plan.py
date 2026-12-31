"""What must stand in the ERP for a sheet. No browser here, so every rule can be tested on its own."""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from decimal import Decimal
from difflib import SequenceMatcher
from itertools import product

from ..checks import box_for, same_colour
from ..sheet import ALSO, Row, Sheet, colour_key, colour_words, same_style

def size_key(text: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", text))


def orders_of(references: list[str]) -> dict[str, list[str]]:
    """The ERP's drop-down of references ("123456789-T10-ABC-...") as order number -> styles. Most numbers have 9 digits, some 6 or 10, and a few stand for several styles."""
    out: dict[str, list[str]] = {}
    for text in references:
        if m := re.match(r"(\d+)\W+(.*)", text.strip()):
            out.setdefault(m[1], []).append(m[2])
    return out


NOT_ORDERED = "is not in this order"         # nobody can confirm this one: the ERP has no line for it


def quantity_problems(sheet: Sheet, ordered: dict[tuple[int, ...], int], percent: int, part: bool = False) -> list[str]:
    """Packed against ordered, size by size. A few pieces are always allowed, or small sizes could never pass. `part`: one of several deliveries of the order, so less is
    nothing to ask about."""
    packed: dict[tuple[int, ...], int] = {}
    for r in sheet.rows:
        packed[size_key(r.size)] = packed.get(size_key(r.size), 0) + r.total
    out = []
    for key in packed.keys() | ordered.keys():
        name, have, want = "/".join(map(str, key)), packed.get(key, 0), ordered.get(key)
        if want is None:
            out.append(f"Size {name} {NOT_ORDERED}")
        elif (have - want if part else abs(have - want)) > max(2, math.ceil(want * percent / 100)):
            out.append(f"Size {name}: {have} packed, {want} ordered")
    return sorted(out)


OTHER_NAMES = re.compile(r"The ERP has other names for the sizes of order (\d+): (.+)\. Is that right\?")


def other_names(sheet: Sheet, names: Sequence[str]) -> tuple[dict[tuple[int, ...], str], str]:
    """The paper says 18/19 and the ERP calls that size something else: which one is which, and the question for a person; ({}, "") when that is not plain, and no question when each name is the first number of the size on the paper. Only when none of the
    sizes on the paper is in the order and it has just as many sizes: each name holds the size of the paper ("EU 18/19 (3-6M)"), or else in the order in which the ERP lists them. `names`: as the
    ERP lists them (29 December 2026: a sheet that was right in every value could not be entered, not even with Enter anyway)."""
    mine = list(dict.fromkeys(size_key(r.size) for r in sheet.rows))
    keys = [size_key(name) for name in names]
    if () in mine or () in keys or len(set(keys)) != len(keys) or len(mine) != len(keys) or {*mine} & {*keys}:
        return {}, ""
    digits = lambda key: "".join(map(str, key))
    holds = lambda key, one: any(key[i:i + len(one)] == one for i in range(len(key))) or digits(key) == digits(one) or len(one) == 2 and key == one[:1]
    fits = [[name for name, key in zip(names, keys) if holds(key, one)] for one in mine]
    if any(fits):
        if not all(len(some) == 1 for some in fits) or len({some[0] for some in fits}) != len(mine):
            return {}, ""
        found = {one: some[0] for one, some in zip(mine, fits)}
    elif mine == sorted(mine):
        found = dict(zip(mine, names))
    else:
        return {}, ""
    if all(key == one[:1] and len(one) == 2 for one, key in zip(mine, (size_key(found[m]) for m in mine))):       # 18 for 18/19, in every size: nothing to ask (29 December 2026)
        return found, ""
    return found, f"The ERP has other names for the sizes of order {sheet.order}: {', '.join(f'{chr(47).join(map(str, one))} = {name}' for one, name in found.items())}. Is that right?"


def sizes_proven(sheet: Sheet, ordered: dict[tuple[int, ...], int], percent: int) -> bool:
    """The size of a line could not be read clearly. The order proves it when every size is packed as it was ordered, and when that is no longer so with
    the line under any other size of the order, not even with twice the difference allowed: the true packing may lie just outside. A line with few pieces
    proves nothing: then a person is asked."""
    unclear = [i for i, r in enumerate(sheet.rows) if "size" in r.doubts]
    if quantity_problems(sheet, ordered, percent) or len(ordered) ** len(unclear) > 5000:
        return False
    own = tuple(size_key(sheet.rows[i].size) for i in unclear)
    for sizes in product(ordered, repeat=len(unclear)):
        rows = list(sheet.rows)
        for i, size in zip(unclear, sizes):
            rows[i] = replace(rows[i], size="/".join(map(str, size)))
        if sizes != own and not quantity_problems(replace(sheet, rows=rows), ordered, 2 * percent):
            return False
    return True


def order_proven(sheet: Sheet, ordered: dict[tuple[int, ...], int], percent: int) -> bool:
    """The order number could not be read clearly, and only one order of the ERP comes near it. It is that one when the order has at least three sizes and every one of them is packed as it was
    ordered. Never with more than 10 % difference, whatever the office allows itself."""
    return len(ordered) >= 3 and not quantity_problems(sheet, ordered, min(percent, 10))


def our_colour(sheet: Sheet, colours: list[str]) -> tuple[str, str]:
    """An order may have several colours; a packing list has one. Returns the ERP's name for it and "", or "" and what is wrong."""
    mine = [c for c in colours if colour_key(c) == colour_key(sheet.colour)]
    if len(mine) == 1:
        return mine[0], ""
    says = f"The sheet says {sheet.colour}" if sheet.colour else "The sheet does not say a colour"
    names = " or ".join(f'"{c}"' for c in colours)
    return "", f"This order has the colours {names} in the ERP. {says}. Write one of them, exactly like that"


def only_colour(sheet: Sheet, colours: list[str], ordered: Mapping[str, dict[tuple[int, ...], int]]) -> Sheet:
    """The sheet with the colour as the ERP writes it, when only one of its colours has the same words, in any order, or twice. And when the ERP has one colour for the order, but under two names
    that differ only in a dot, what the sheet says about it is not needed, as with any order of one colour. (31 December 2026: the
    sheet said "lt grey / ecru", the ERP LIGHT GREY/ECRU with and without a dot, and five attempts of an office ended with "Write the colour as the ERP has it".) Which of the two: colour_twice(); here the one with the nearest
    number of pieces, for its question."""
    names: dict[str, list[str]] = {}
    for c in colours:
        names.setdefault(colour_key(c), []).append(c)
    if colour_key(sheet.colour) in names:
        return sheet
    said = colour_words(sheet.colour)
    if len(said) % 2 == 0 and said[:len(said) // 2] == said[len(said) // 2:]:                    # both names of it, one after the other
        said = said[:len(said) // 2]
    same = [some for some in names.values() if said and sorted(colour_words(some[0])) == sorted(said)] if len(names) > 1 else [*names.values()]
    if len(same) != 1:
        return sheet
    packed = sum(r.total for r in sheet.rows)
    near = min(same[0], key=lambda c: abs(sum(ordered.get(c, {}).values()) - packed))
    return replace(sheet, colour=near, doubts=[d for d in sheet.doubts if d != "colour" or len(names) > 1])


def colour_twice(sheet: Sheet, colours: list[str], ordered: dict[str, dict[tuple[int, ...], int]], percent: int) -> tuple[str, str]:
    """The ERP has the colour of the sheet under two names that differ only in a dot or a space (30 December 2026: "GREY/SAND" and "GREY/SAND."; whatever a person typed, the sheet could not
    be entered). Which of them it is, and what to ask. Nothing is asked when the pieces of every size prove one of them and not the other. ("", ""): no such pair.
    `ordered`: size -> pieces, for every colour of the order."""
    alike = [c for c in colours if colour_key(c) == colour_key(sheet.colour)]
    if len(alike) < 2:
        return "", ""
    proven = [c for c in alike if order_proven(sheet, ordered.get(c, {}), percent)]
    if len(proven) == 1 and "colour" not in sheet.doubts:
        return proven[0], ""
    mine = proven[0] if len(proven) == 1 else sheet.colour if sheet.colour in alike else min(alike, key=lambda c: abs(sum(ordered.get(c, {}).values()) - sum(r.total for r in sheet.rows)))
    if mine != sheet.colour:
        return mine, same_colour(sheet, mine)
    names = " and ".join(f'"{c}" with {sum(ordered.get(c, {}).values())} pieces' for c in alike)
    return mine, f"Order {sheet.order} has this colour {'twice' if len(alike) == 2 else f'{len(alike)} times'} in the ERP: {names}. To choose the other one, write it exactly like that. Is it {sheet.colour}?"


def colour_proven(sheet: Sheet, name: str, ordered: Mapping[str, dict[tuple[int, ...], int]], percent: int) -> bool:
    """Every size is packed as it was ordered in this colour and in no other one of the order: then a name that is nearly the same needs no question."""
    if any(d in ("size", "pieces", "line") for r in sheet.rows for d in r.doubts):
        return False
    return {colour_key(c) for c, of in ordered.items() if order_proven(sheet, of, percent)} == {colour_key(name)}


def nearest_colour(sheet: Sheet, colours: list[str], ordered: Mapping[str, dict[tuple[int, ...], int]] | None = None, percent: int = 0) -> str:
    """The one colour of the order that the sheet most likely means, to ask a person about; "" when none is close or two are. Words that all colours of the order have say nothing: in
    HORTENSIA-SAND-PRINTED and OCHRE-SAND-PRINTED only the first one counts. When the name does not tell, the pieces do, if every size is packed as it was ordered in one colour only (`ordered`:
    colour -> size -> pieces)."""
    words = {c: [ALSO.get(word, word) for word in re.findall(r"[A-Z0-9]+", c.upper())] for c in colours}
    shared = set.intersection(*map(set, words.values())) if len(words) > 1 else set()
    alike = lambda a, b: SequenceMatcher(None, a, b, autojunk=False).ratio()
    mine = [ALSO.get(word, word) for word in re.findall(r"[A-Z0-9]+", sheet.colour.upper())]
    for word in sorted(shared):
        near = max(mine, key=lambda m: alike(m, word), default="")
        if near and alike(near, word) >= 0.6:
            mine.remove(near)
    text = "".join(mine)
    scores = sorted(((alike(text, "".join(w for w in words[c] if w not in shared) or colour_key(c)), c) for c in colours), reverse=True) if text else []
    if scores and scores[0][0] >= 0.4 and (len(scores) == 1 or scores[0][0] - scores[1][0] >= 0.15):
        return scores[0][1]
    proven = [c for c in colours if order_proven(sheet, (ordered or {}).get(c, {}), percent)]
    return proven[0] if sheet.colour and len(proven) == 1 and "size" not in {d for r in sheet.rows for d in r.doubts} else ""


def other_colour(sheet: Sheet, name: str) -> bool:
    """The sheet clearly says another colour than the only one that the ERP has for the order. Another spelling of the same one is not meant."""
    return bool(sheet.colour) and "colour" not in sheet.doubts and SequenceMatcher(None, colour_key(name), colour_key(sheet.colour), autojunk=False).ratio() < 0.5


def colour_questions(sheet: Sheet, colours: list[str], entries: list[str]) -> list[str]:
    """What only a person can answer when an order has several colours. `entries`: packing lists in the ERP whose colour we do not know."""
    mine = colour_key(sheet.colour)
    near = [c for c in colours if colour_key(c) != mine and SequenceMatcher(None, colour_key(c), mine, autojunk=False).ratio() >= 0.75]
    out = [f"Order {sheet.order} also has the colour {c} in the ERP. Is it really {sheet.colour}?" for c in near]
    return out + [f"Order {sheet.order} is already in the ERP: {e}. Is that another colour than {sheet.colour}?" for e in entries]


@dataclass(frozen=True)
class Line:
    """One grid line, by column heading (spaces removed, lower case)."""
    size: tuple[int, ...]
    cells: dict[str, Decimal]


# The number of cartons comes first: changing it makes the ERP renumber the lines below.
TYPED = ("noctn", "ctnfrom", "ctnto", "pcs/ctn", "nwkgs/ctn", "gwkgs/ctn", "length", "width", "height")


def lines_for(sheet: Sheet) -> list[Line]:
    return [_line(row, *box_for(sheet, row)) for row in sheet.rows]


def _line(row: Row, length: int, width: int, height: int) -> Line:
    values = (row.cartons, row.first, row.last, row.pieces, Decimal(row.net) / 1000, Decimal(row.gross) / 1000, length, width, height)
    cells = {k: Decimal(v) for k, v in zip(TYPED, values)}
    return Line(size_key(row.size), {**cells, "ttlpcs": Decimal(row.total)})


# What the ERP page sends when SAVE is pressed, and our name for each value.
SENT = {"CtnFrom": "ctnfrom", "CtnTo": "ctnto", "PcsPerCtn": "pcs/ctn", "NoofCtn": "noctn", "NetWt": "nwkgs/ctn", "GrossWt": "gwkgs/ctn",
        "CtnLength": "length", "CtnWidth": "width", "CtnHeight": "height", "OfferedQty": "ttlpcs"}


def wrong_in_request(sheet: Sheet, job: str, ids: dict[tuple[int, ...], list[str]], sent: dict) -> str:
    """The last look before the ERP gets it: "" when the request says exactly what the sheet says.
    `ids`: the ERP's own numbers of our colour and of each size."""
    if sent["JobPackID"] != 0 or sent["Job_ord_No"].strip() != job or not sent["Mode_Of_ShipmentID"]:
        return "the order or the ship mode is not the right one"
    rows, want = zip(*sorted(((row, line.cells) for row, line in zip(sheet.rows, lines_for(sheet))), key=lambda pair: pair[0].first))
    have = sorted(sent["JobPackDet"], key=lambda d: d["CtnFrom"])
    if len(have) != len(want):
        return f"{len(have)} carton lines instead of {len(want)}"
    for row, w, h in zip(rows, want, have):
        if [str(h["ComboID"]), str(h["SizeID"])] != ids[size_key(row.size)]:
            return f"carton {w['ctnfrom']}: the colour or the size is not the right one"
        for theirs, ours in SENT.items():
            if Decimal(str(h[theirs])) != w[ours]:
                return f"carton {w['ctnfrom']}: {theirs} is {h[theirs]} instead of {w[ours]}"
    return ""


def totals_for(sheet: Sheet) -> dict[str, Decimal]:
    return {
        "TTL Pcs": Decimal(sum(r.total for r in sheet.rows)),
        "Nt Wt": Decimal(sum(r.net * r.cartons for r in sheet.rows)) / 1000,
        "G Wt": Decimal(sum(r.gross * r.cartons for r in sheet.rows)) / 1000,
        "TTL Ctn": Decimal(sum(r.cartons for r in sheet.rows)),
    }
