"""What must stand in the ERP for a sheet. No browser here, so every rule can be tested on its own."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal
from difflib import SequenceMatcher

from ..checks import box_of, cartons_of, kg
from ..sheet import Row, Sheet

_LOOKALIKE = str.maketrans("SOIZBG", "501286")


def size_key(text: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", text))


def same_style(sheet_style: str, erp_style: str) -> bool:
    """Handwriting mixes up S and 5, O and 0. The order number has already matched, so this only confirms it."""
    def plain(s: str) -> str:
        s = re.sub(r"(\s*\([^)]*\))+\s*$", "", s.upper().strip())      # "(155)(CMIA)" at the end is the ERP's own note
        return re.sub(r"[^A-Z0-9]", "", s).translate(_LOOKALIKE)
    a, b = plain(sheet_style), plain(erp_style)
    return bool(a and b) and SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.7


def quantity_problems(sheet: Sheet, ordered: dict[tuple[int, ...], int], percent: int) -> list[str]:
    """Packed against ordered, size by size. A few pieces are always allowed, or small sizes could never pass."""
    packed: dict[tuple[int, ...], int] = {}
    for r in sheet.rows:
        packed[size_key(r.size)] = packed.get(size_key(r.size), 0) + r.total
    out = []
    for key in packed.keys() | ordered.keys():
        name, have, want = "/".join(map(str, key)), packed.get(key, 0), ordered.get(key)
        if want is None:
            out.append(f"Size {name} is not in this order")
        elif abs(have - want) > max(2, math.ceil(want * percent / 100)):
            out.append(f"Size {name}: {have} packed, {want} ordered")
    return sorted(out)


@dataclass(frozen=True)
class Line:
    """One grid line, by column heading (spaces removed, lower case)."""
    size: tuple[int, ...]
    cells: dict[str, Decimal]


# The number of cartons comes first: changing it makes the ERP renumber the lines below.
TYPED = ("noctn", "ctnfrom", "ctnto", "pcs/ctn", "nwkgs/ctn", "gwkgs/ctn", "length", "width", "height")


def line_for(row: Row) -> Line:
    length, width, height = box_of(row)
    values = (row.cartons, row.first, row.last, row.pieces, Decimal(row.net) / 1000, Decimal(row.gross) / 1000, length, width, height)
    cells = {k: Decimal(v) for k, v in zip(TYPED, values)}
    return Line(size_key(row.size), cells | {"ttlpcs": Decimal(row.total)})


HEAVIEST = 12000       # grams per carton; the ERP refuses more and sets the weight to 0


def too_heavy(sheet: Sheet) -> list[str]:
    return [f"{cartons_of(r)}: gross {kg(r.gross)}. The ERP accepts at most {kg(HEAVIEST)}" for r in sheet.rows if r.gross > HEAVIEST]


# What the ERP page sends when SAVE is pressed, and our name for each value.
SENT = {"CtnFrom": "ctnfrom", "CtnTo": "ctnto", "PcsPerCtn": "pcs/ctn", "NoofCtn": "noctn", "NetWt": "nwkgs/ctn", "GrossWt": "gwkgs/ctn",
        "CtnLength": "length", "CtnWidth": "width", "CtnHeight": "height", "OfferedQty": "ttlpcs"}


def wrong_in_request(sheet: Sheet, job: str, sent: dict) -> str:
    """The last look before the ERP gets it: "" when the request says exactly what the sheet says."""
    if sent["JobPackID"] != 0 or sent["Job_ord_No"].strip() != job or not sent["Mode_Of_ShipmentID"]:
        return "the order or the ship mode is not the right one"
    want = [line_for(r).cells for r in sheet.rows]
    have = sorted(sent["JobPackDet"], key=lambda d: d["CtnFrom"])
    if len(have) != len(want):
        return f"{len(have)} carton lines instead of {len(want)}"
    for w, h in zip(want, have):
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
