"""One handwritten packing list, as data. Weights are whole grams per carton, so no rounding ever happens."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher


@dataclass
class Row:
    first: int            # first carton number
    last: int             # last carton number (same as first for one carton)
    size: str             # "44" or "44/46"; ditto marks are already replaced
    cartons: int
    pieces: int           # pieces in each carton
    total: int            # cartons x pieces, as written on the page
    gross: int            # grams, one carton
    net: int              # grams, one carton
    doubts: list[str] = field(default_factory=list)   # names of values the reader is unsure about
    firm: bool = False    # every look saw exactly these two weights: what the paper says, also when it is unusual for the pieces


@dataclass
class Sheet:
    style: str = ""
    order: str = ""
    article: str = ""
    colour: str = ""
    ship: str = ""        # "SEA", "AIR" or "" when the page does not say
    total: int | None = None
    rows: list[Row] = field(default_factory=list)
    doubts: list[str] = field(default_factory=list)
    box: str = ""         # "40x30x40, 40x30x20": the full carton and the small one, or "" when the page does not say
    by_box: dict[str, int] = field(default_factory=dict)       # "40x30x40" -> how many cartons of that size, when the page says it


BLANK = "paper without lines"       # a doubt about every line of the sheet, see reader/blank.py
PRINTED = "printed form"             # the same, see reader/forms.py
MISSED = "lines below carton "       # and its number: writing below the table that may be a carton line which was not found


@dataclass(frozen=True)
class Problem:
    code: str
    text: str             # shown to the maker: what is wrong and where
    row: int | None = None   # position in Sheet.rows


def colour_key(text: str) -> str:
    """Two spellings of one colour are the same: "Red - Navy" is "RED NAVY"."""
    return "".join(c for c in text.upper() if c.isalnum())


_LOOKALIKE = str.maketrans("SOIZBG", "501286")


def _plain(style: str) -> str:
    style = re.sub(r"(\s*\([^)]*\))+\s*$", "", style.upper().strip())      # "(155)(CMIA)" at the end is the ERP's own note
    return re.sub(r"[^A-Z0-9]", "", style).translate(_LOOKALIKE)


def same_style(sheet_style: str, erp_style: str, exact: bool = False) -> bool:
    """Handwriting mixes up S and 5, O and 0. The order number has already matched, so this only confirms it. `exact`: every sign counts,
    for orders whose number does not have 9 digits (their neighbours are real orders too, with styles like 13500100 and 13500200) and for numbers that stand for several styles."""
    a, b = _plain(sheet_style), _plain(erp_style)
    return bool(a and b) and (a == b if exact else SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.7)
