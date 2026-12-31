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
TURNED = "pieces first"               # the same: a page that writes the pieces before the cartons, see reader/decode.py
MISSED = "lines below carton "       # and its number: writing below the table that may be a carton line which was not found


@dataclass(frozen=True)
class Problem:
    code: str
    text: str             # shown to the maker: what is wrong and where
    row: int | None = None   # position in Sheet.rows


# What the names of colours are made of. Words of real orders, other languages too: a word that stands here is never changed.
WORDS = ("BLACK WHITE BLUE NAVY RED GREEN GREY GRAY YELLOW ORANGE PINK PURPLE BROWN BEIGE CREAM IVORY OLIVE KHAKI MAROON WINE LAVENDER LILAC MINT AQUA TURQUOISE TEAL ROYAL SKY LIGHT DARK MELANGE "
         "DENIM INDIGO STONE SAND CAMEL TAUPE MOCHA COFFEE CHOCOLATE RUST CORAL PEACH MUSTARD GOLD SILVER CHARCOAL ANTHRACITE PETROL BORDEAUX BURGUNDY FUCHSIA MAGENTA VIOLET ROSE LIME NATURAL ECRU "
         "OFF MULTI PRINT PRINTED STRIPE STRIPED CHECK FLORAL").split()
MORE_WORDS = ("CHAMPAGNE BLEU OCHRE JADE MOTTLED CHALKY PATTERNED TOPAZ DUSKY DUSTY PALE DOTS EUCALYPTUS APRICOT ERICA FLAMINGO MARL OLD NEW LEOPARD LEMON SLATE HEATHER GRAPE PRIMROSE SUN COLOURED MARINE "
              "OCEAN PISTACHIO SPOTTED NUDE ORCHID MALLOW SESAME REED CHECKED SMOKY BABY CORNFLOWER JEANS GRAPHICS STRAWBERRY APPLE SEA NATURE RUSSET TERRACOTTA FIG HORTENSIA ICE MOSSY MOSS HOT DEEP WARM "
              "COOL ULTRAMARINE EMERALD BERRY CHERRY PLUM MAUVE SALMON NOUGAT HONEY VANILLA CARAMEL COGNAC TOBACCO COPPER BRONZE CEMENT ASH SMOKE GRAPHITE MULTICOLOUR").split()


def _apart(a: str, b: str) -> int:
    """How many letters must be changed, added or left out to make one word of the other."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def right_colour(text: str) -> str:
    """The colour with each misread word put right, CHAMTAGNE DRINTED to CHAMPAGNE PRINTED, where only one word that colours are made of is near. Everything else stays as it was read."""
    known = {*WORDS, *MORE_WORDS}
    def right(m: re.Match) -> str:
        word = m[0]
        if word in known or len(word) < 4 or re.match(r"\d+X", word):      # 2XWHITE is a pack of two
            return word
        plain = word.translate(str.maketrans("01586", "OISBG"))
        near = sorted((_apart(plain, w), w) for w in known if abs(len(w) - len(plain)) <= 2)
        least = 1 if len(plain) < 6 else 2 if len(plain) < 9 else 3
        return near[0][1] if near and near[0][0] <= least and (len(near) == 1 or near[1][0] > near[0][0]) else word
    return re.sub(r"[A-Z0-9]+", right, text.upper()) if text else text


# Short and other ways to write one word, as the offices and the ERP itself use them side by side: "lt. grey" and LIGHT GREY, DK.RED and DARK RED, PRINT and PRINTED (31 December 2026).
ALSO = {"LT": "LIGHT", "LGT": "LIGHT", "LITE": "LIGHT", "DK": "DARK", "DRK": "DARK", "GRAY": "GREY", "GRY": "GREY", "BLK": "BLACK", "WHT": "WHITE", "NVY": "NAVY", "YLW": "YELLOW", "GRN": "GREEN",
        "BRN": "BROWN", "PNK": "PINK", "MEL": "MELANGE", "PRINT": "PRINTED", "PRINTS": "PRINTED", "PRT": "PRINTED", "PRTD": "PRINTED", "STRIPE": "STRIPED", "STRIPES": "STRIPED", "STR": "STRIPED",
        "DOT": "DOTS", "DOTTED": "DOTS", "TURQ": "TURQUOISE", "TURQUIOSE": "TURQUOISE", "MOTTED": "MOTTLED"}
_TOGETHER = re.compile(r"(LT|LIGHT|DK|DARK)([A-Z]{3,})")


def colour_words(text: str) -> list[str]:
    """The words of a colour, each in one spelling, whatever stands between them: "Lt.Grey/Ecru." is LIGHT, GREY, ECRU."""
    out = []
    for word in re.findall(r"[A-Z]+|\d+", text.upper()):
        if (m := _TOGETHER.fullmatch(word)) and (ALSO.get(m[2], m[2]) in WORDS or m[2] in MORE_WORDS):        # LTGREY
            out.append(ALSO.get(m[1], m[1]))
            word = m[2]
        out.append(ALSO.get(word, word))
    return out


def colour_key(text: str) -> str:
    """Two spellings of one colour are the same: "Red - Navy" is "RED NAVY", and "LT.GREY" is "Light Grey"."""
    return "".join(colour_words(text))


_LOOKALIKE = str.maketrans("SOIZBG", "501286")


def _plain(style: str) -> str:
    style = re.sub(r"(\s*\([^)]*\))+\s*$", "", style.upper().strip())      # "(155)(CMIA)" at the end is the ERP's own note
    return re.sub(r"[^A-Z0-9]", "", style).translate(_LOOKALIKE)


def same_style(sheet_style: str, erp_style: str, exact: bool = False) -> bool:
    """Handwriting mixes up S and 5, O and 0. The order number has already matched, so this only confirms it. `exact`: every sign counts,
    for orders whose number does not have 9 digits (their neighbours are real orders too, with styles like 13500100 and 13500200) and for numbers that stand for several styles."""
    a, b = _plain(sheet_style), _plain(erp_style)
    return bool(a and b) and (a == b if exact else SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.7)
