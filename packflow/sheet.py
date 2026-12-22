"""One handwritten packing list, as data. Weights are whole grams per carton, so no rounding ever happens."""
from __future__ import annotations

from dataclasses import dataclass, field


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


@dataclass(frozen=True)
class Problem:
    code: str
    text: str             # shown to the maker: what is wrong and where
    row: int | None = None   # position in Sheet.rows


def colour_key(text: str) -> str:
    """Two spellings of one colour are the same: "Red - Navy" is "RED NAVY"."""
    return "".join(c for c in text.upper() if c.isalnum())
