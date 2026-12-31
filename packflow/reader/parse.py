"""Text of the written lines -> Sheet. No images here.

A line is split into its fields in every way the text allows; the page's own arithmetic decides which way is right. Digits are
never changed. When no way or more than one way fits, the field's name goes into `doubts`, and checks.check() refuses the sheet.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache

from ..checks import PAIRS, box_sizes, box_text
from ..sheet import Row, Sheet

# What the maker is told: "The ... could not be read clearly".
NAMES = {"first": "carton numbers", "last": "carton numbers", "size": "size", "cartons": "number of cartons", "pieces": "pieces",
         "total": "line total", "gross": "gross weight", "net": "net weight"}
BOX_LIKE = re.compile(r"([1-9][05]){3}")         # 604040 can be 60x40x40 without its crosses
BOX_NO_X = re.compile(r"[1-9][05]\d?[1-9][05]\d?[1-9][05]")         # 60130140 is 60x30x40 with its crosses read as 1
HEAD = {"style": "style", "order": "order number", "article": "article number", "colour": "colour", "ship": "ship mode", "box": "box size"}
NEARLY = "size, but a sign of the carton number is lost"        # in Ink.assumed: good enough when the other reader has seen the size with nothing lost
LINE, LINES, TOTAL, HEADER, CORRECTIONS = "line", "carton lines", "page total", "heading", "corrections"

Span = "tuple[int, int]"


@dataclass(frozen=True)
class Written:
    """One line as a recogniser read it. An empty confidence means that it is not known."""
    kind: str                               # "header", "carton", "total" or "note", as lines.py says; settle() knows more kinds
    text: str
    confidence: Sequence[float] = ()


@dataclass
class Parsed:
    sheet: Sheet
    sources: list[int] = field(default_factory=list)                # for each row the position of its line in the page's lines
    sure: list[Mapping[str, float]] = field(default_factory=list)      # for each row: field -> lowest confidence of its signs
    head: dict[str, float] = field(default_factory=dict)            # the same for the header fields and the page total
    mended: list[set[str]] = field(default_factory=list)            # for each row: fields where decode.py chose something else than the most probable text says
    mended_total: bool = False
    orders: dict[str, float] = field(default_factory=dict)          # every order number that the ink allows -> its cost in nats
    orders_end: float = 0.0                                         # what was not looked at costs at least this
    ink: list["Ink"] = field(default_factory=list)                  # for each row what decode.py knows about it: join() judges two readers together
    totals: dict[int, float] = field(default_factory=dict)          # every page total that the ink allows -> its cost in nats
    boxes: list[tuple[str, int]] = field(default_factory=list)      # the usual box sizes that a line of the heading shows by its digits, and how many of these are wrong
    modes: list["Mode"] = field(default_factory=list)               # what stands behind "SHIP :", and every other SEA or AIR
    air: bool = False                                               # something on the page could be the word AIR, read with one slip
    leaning: dict[int, float] = field(default_factory=dict)         # for each short line of the heading: how many nats its end looks more like SEA than like AIR
    pair: int = 0                                                   # which pair of readers it comes from


@dataclass(frozen=True)
class Mode:
    """SEA or AIR as one reader saw it in one look."""
    word: str                                                       # the last three signs of the entry
    sure: float                                                     # of its three letters; 0 without the label before it
    ink: tuple[float, ...]                                          # tells one look from the same look given again
    named: bool = False                                             # the label before it was read without a slip
    line: int = -1                                                  # which line of the page, when a label stands before it


@dataclass
class Ink:
    """How clearly one reader saw the values of a row, in nats."""
    margins: dict[str, float]                                       # field -> how much dearer the best other value is; empty: not read
    twin: float = math.inf                                          # the clearer sign of a digit that stands in both weights and could be another one in both
    one: float = math.inf                                           # the same for a 1 that could be a 4 or a 7
    bare: bool = False                                              # no line total is written
    cost: float = 0.0                                               # how far the values are from what the ink says
    mended: set[str] = field(default_factory=set)                   # fields where the rules won over the most probable text
    said: set[tuple] = field(default_factory=set)                   # (field, value): what that text said there
    unknown: list[str] = field(default_factory=list)                # what this reading does not know: another one may
    asks: list[str] = field(default_factory=list)                   # what the paper itself leaves open: no reading can know it
    steady: float = math.inf                                        # `twin` in the middle one of several looks, not in the clearest
    assumed: list[str] = field(default_factory=list)                # what this reader did not see and what was counted on from the line above
    short: bool = False                                             # the weights are written like 9.00 beside 10.000: a digit may be lost there
    pairs: dict[tuple[int, int], float] = field(default_factory=dict)      # every gross and net that the ink of the line allows -> how much dearer than the cheapest, in nats
    end: float = 0.0                                                # any other pair costs at least this
    others: dict[tuple, tuple] | None = None                        # the digits behind `twin` and `one`, each other pair of weights -> (nats, whether a thin 4 or 7 was taken for a 1). None: not known


@dataclass(frozen=True)
class _Way:
    """One way to understand a carton line."""
    values: tuple                           # first, last, size, cartons, pieces, total, gross, net
    gross_first: bool | None
    literal: bool                           # every sign stands where it belongs, nothing was filled in
    placed: bool                            # the same without looking at the weights
    spans: dict[str, Span] = field(compare=False, hash=False)
    special: str = ""                       # see _after


FIELDS = ("first", "last", "size", "cartons", "pieces", "total", "gross", "net")
GAP = re.compile(r"[ \-=.,:~]*")
TO, CIRCLED = re.compile(r"T ?[O0](?=[ ]*\d)|T(?=[ ]*\d)"), re.compile(r"\( ?[X\d]? ?\)")
LEAD, DIGITS, TWO_NUMBERS, DASHED = re.compile(r"[ X.,:\-]*"), re.compile(r"\d+"), re.compile(r"(\d+)([ \-~,.:=]+)(\d+)"), re.compile(r"[\-~,]")
ONE_SIZE, TWO_SIZES = re.compile(r"[1-9]\d"), re.compile(r"([1-9]\d) ?/ ?([1-9]\d)")
NO_SLASH = re.compile(r"([1-9]\d)(?:1|/1|1/| ?[ .,:\-1] ?)?([1-9]\d)")          # the slash is missing or looks like something else
LAST_NUMBER, BEFORE_NUMBER, SPACED_NUMBER = re.compile(r"(\d+) *$"), re.compile(r"[ .\-]*"), re.compile(r"\d(?:[ .]?\d)*")


def _plain(text: str) -> str:
    """Same length, so positions stay valid: O is 0, I is 1, `to` is ~, circled marks are gone."""
    t = text.upper()
    t = t if len(t) == len(text) else text
    t = t.replace("×", "X").replace("*", "X").replace("+", "~")
    if "T" in t:
        t = TO.sub(lambda m: "~".ljust(len(m[0])), t)
    t = t.replace("O", "0").replace("I", "1")
    return CIRCLED.sub(lambda m: " " * len(m[0]), t) if "(" in t else t


# --- the part before the x: carton numbers, size, count

def _cartons(t: str, a: int, b: int) -> Iterator[tuple[int, int, bool, Span, Span]]:
    m = LEAD.match(t, a, b)
    a = m.end()
    if m := DIGITS.fullmatch(t, a, b):
        if b - a <= 4 and not (b - a == 4 and t[a:a + 2] == t[a + 2:b] and t[a] != "0"):       # 1313 is 13-13
            yield int(m[0]), int(m[0]), True, (a, b), (a, b)
        for k in range(a + 1, b):
            yield int(t[a:k]), int(t[k:b]), False, (a, k), (k, b)
    elif m := TWO_NUMBERS.fullmatch(t, a, b):
        yield int(m[1]), int(m[3]), bool(DASHED.search(m[2])), m.span(1), m.span(3)


def in_order(first: int, last: int, sa: Span, sb: Span) -> bool:
    """Whether two numbers can be the first and the last carton. Some makers write a single carton twice, 13-13. Without anything between them two
    equal digits are one number: 11 is not 1-1."""
    return sa == sb or last > first or last == first and (sb[0] > sa[1] or first >= 10)


def _size(t: str, a: int, b: int, above: str) -> tuple[str, bool] | None:
    s = t[a:b].strip(" -=.,:~")
    if s == '"' or s == '""':
        return above, True
    if s in ("11", "1 1", "U", "N", "//", "/ /", "''", "1/", "/1"):       # a ditto mark; no size is 11
        return above, False
    if ONE_SIZE.fullmatch(s):
        return (s, True) if s != "10" else None
    if m := TWO_SIZES.fullmatch(s):
        return (f"{m[1]}/{m[2]}", True) if int(m[1]) < int(m[2]) else None
    if m := NO_SLASH.fullmatch(s):
        return (f"{m[1]}/{m[2]}", False) if int(m[2]) - int(m[1]) in (1, 2) else None
    return None


def _before(t: str, end: int, above: str, one: int | None) -> Iterator[tuple[dict, bool, dict[str, Span]]]:
    """`one` is where a sign stands that is read as "1x"; then the count is 1 and `end` is that place."""
    counts: list[tuple[int, int, int, bool]] = []
    if one is not None:
        counts.append((1, end, end + 1, False))
    elif m := LAST_NUMBER.search(t, 0, end):
        a, b = m.span(1)
        counts += [(int(t[i:b]), i, b, i == a) for i in range(max(a, b - 3), b) if t[i] != "0" or i == a]
    for count, i, b, apart in counts:
        for p in range(1, i):
            if not t[p - 1].isdigit():
                continue
            size = _size(t, p, i, above)
            if size is None:
                continue
            for first, last, plain, sa, sb in _cartons(t, 0, p):
                if first < 1 or not in_order(first, last, sa, sb):
                    continue
                spans = {"first": sa, "last": sb, "size": (p, i), "cartons": (i, b)}
                yield (dict(first=first, last=last, size=size[0], cartons=count),
                       apart and plain and size[1] and not t[p].isdigit(), spans)


# --- the part after the x: pieces, total, two weights

@dataclass(frozen=True)
class _Weight:
    grams: int
    decimals: int
    sure: bool          # False for two digits without a dot: 93 is 9.3 only beside 8.3, and 10 is more likely 10.000 cut off
    lost: frozenset[int] = frozenset()      # what it may be instead when a sign, and not a last zero, is missing


DOTTED = re.compile(r"(\d{1,2}) ?[.,:] ?(\d{1,3})( ?0+)?"), re.compile(r"(\d{1,2})[ \-=.,:]+(\d{1,3})")      # or the dot looks like a dash or a gap
NO_DOT = re.compile(r"\d{2,5}")


def _gram(whole: str, part: str) -> int:
    return int(whole) * 1000 + int(part.ljust(3, "0"))


def _with_one_more(digits: str) -> list[str]:
    return [digits[:i] + d + digits[i:] for i in range(len(digits) + 1) for d in "0123456789"]


@lru_cache(1 << 14)
def _grams(s: str) -> tuple[_Weight, ...]:
    """Every weight a piece of text can mean. The same few texts come again and again, so the answers are kept."""
    s = s.strip(" -=")
    for pattern in DOTTED:
        if m := pattern.fullmatch(s):
            whole, part = m[1], m[2]
            lost = {_gram(whole, more) for more in _with_one_more(part)} if len(part) < 3 else ()
            return (_Weight(_gram(whole, part), len(part), True, frozenset(g for g in lost if g % 100 == 0)),)
    if NO_DOT.fullmatch(s):                                         # no dot at all
        lost = {_gram(more[:-3], more[-3:]) for more in _with_one_more(s) if 4 <= len(more) <= 5}
        lost = frozenset(g for g in lost if g % 100 == 0)
        return tuple(_Weight(_gram(s[:k], s[k:]), len(s) - k, len(s) > 2, lost if len(s) - k < 3 else frozenset())
                     for k in (1, 2) if 1 <= len(s) - k <= 3 and int(s[:k]) > 0)
    return ()


def _kilos(s: str) -> tuple[_Weight, ...]:
    """11 beside 10: whole kilograms, without a dot."""
    s = s.strip(" -=")
    return (_Weight(int(s) * 1000, 0, False),) if re.fullmatch(r"[1-9]|1[0-2]", s) else ()


def _complete(one: _Weight, two: _Weight) -> bool:
    """5.00 beside 6.000 may be 5.000 with its last zero cut off, or 5.300 with the 3 lost: both fit a box, so neither counts."""
    if one.decimals == two.decimals == 1:
        return True
    boxes = {box for pair in PAIRS if abs(one.grams - two.grams) in pair for box in pair} or WEIGHS        # one page uses one pair of boxes
    return not any(g != a.grams and abs(g - b.grams) in boxes for a, b in ((one, two), (two, one)) for g in a.lost)


WEIGHS = {box for pair in PAIRS for box in pair}     # what an empty carton can weigh, in grams
WEIGHT = r"\d{1,2} ?[.,:] ?\d{1,3}(?!\d)"
SPACE, SPACE_DIGIT, STRAY = re.compile(r"[ \-=~]*"), re.compile(r"[ \-=~]*\d"), re.compile(r" [ \-]*[\dX][ \-.]*$")
TWO_WEIGHTS = re.compile(rf"[ \-=~]*({WEIGHT})(?: *[\-=~]+ *| +)({WEIGHT})(?: [ \-]*[\dX])?[ \-.]*")


def _weights(t: str, a: int, short: bool = False) -> tuple[int, int, bool, Span, Span] | None:
    """First and second weight in grams. Without clear dots only a split that fits a known box counts. `short`: take 10.000 beside 9.00, and 11 beside 10, as they stand;
    whoever asks for that has to make sure that no digit was lost."""
    if not (w := _weights_of(t[a:], short)):
        return None
    one, two, clear, (b, c), (d, e) = w
    return one, two, clear, (a + b, a + c), (a + d, a + e)


@lru_cache(1 << 14)
def _weights_of(t: str, short: bool = False) -> tuple[int, int, bool, Span, Span] | None:
    a = 0
    if m := TWO_WEIGHTS.fullmatch(t, a):
        one, two = *_grams(m[1]), *_grams(m[2])
        return (one.grams, two.grams, True, m.span(1), m.span(2)) if short or _complete(one, two) else None
    a = SPACE.match(t, a).end()
    found = {}
    ends = {len(t.rstrip(" -.=")), len(STRAY.sub("", t))}
    for end in ends:
        for k in range(a + 1, end):
            if not t[k - 1].isdigit() or not SPACE_DIGIT.match(t, k, end):
                continue
            for one in _grams(t[a:k]) + (_kilos(t[a:k]) if short else ()):
                for two in _grams(t[k:end]) + (_kilos(t[k:end]) if short else ()):
                    dots = one.sure and two.sure or one.decimals == two.decimals
                    if dots and abs(one.grams - two.grams) in WEIGHS and (short or _complete(one, two)):
                        found[one.grams, two.grams] = (a, k), (k, end)
    if len(found) != 1:
        return None
    (values, spans), = found.items()
    return *values, False, *spans


def short_weights(text: str, gross: int, net: int) -> bool:
    """Whether these weights stand in the text in a way in which a digit may be lost: 10.000 beside 9.00 may be 9.300 without its 3."""
    if gross % 1000 and net % 1000:
        return False
    t = _plain(text)
    for m in re.finditer(r"(?<=\d)[ \-=]+(?=\d)", t):
        if (w := _weights_of(t[m.end():], True)) and {*w[:2]} == {gross, net}:
            return _weights_of(t[m.end():]) is None
    return True


def _after(t: str, x: int, count: int) -> Iterator[tuple[dict, bool, bool, dict[str, Span], str]]:
    """Yields the values, whether pieces and total stand apart, whether count x pieces = total, the places, and what is
    special: "glued" when pieces and total were cut out of one number, "alone" when a single carton has no total."""
    start = BEFORE_NUMBER.match(t, x).end()
    whole = SPACED_NUMBER.match(t, start)
    if not whole:
        return
    for b in range(start + 1, min(whole.end(), start + 5) + 1):
        if not t[b - 1].isdigit() or not (pieces := int(re.sub(r"\D", "", t[start:b]))):
            continue
        c = GAP.match(t, b).end()
        rest = SPACED_NUMBER.match(t, c)
        if not rest:
            continue
        for d in range(c + 1, min(rest.end(), c + 7) + 1):
            if not t[d - 1].isdigit():
                continue
            total = int(re.sub(r"\D", "", t[c:d]))
            literal = t[start:b].isdigit() and t[c:d].isdigit() and c > b and not t[d:d + 1].isdigit() and bool(
                re.search(r"[ \-=]", t[b:c]))
            fits = count * pieces == total
            if fits or literal:
                w = _weights(t, d)
                values = dict(pieces=pieces, total=total, gross=max(w[:2]) if w else 0, net=min(w[:2]) if w else 0)
                spans = {"pieces": (start, b), "total": (c, d)}
                if w:
                    spans.update({"gross": w[3], "net": w[4]} if w[0] >= w[1] else {"gross": w[4], "net": w[3]})
                values["clear"] = bool(w) and w[2]
                values["gross_first"] = None if not w or w[0] == w[1] else w[0] > w[1]
                yield values, literal, fits, spans, "glued" if c == b else ""
    if count == 1 and (m := re.compile(r"[ .\-]*(\d{1,3})(?=[ \-=])").match(t, x)) and (w := _weights(t, m.end(1))) and int(m[1]):
        gross, net = (3, 4) if w[0] >= w[1] else (4, 3)
        yield (dict(pieces=int(m[1]), total=int(m[1]), gross=max(w[:2]), net=min(w[:2]), clear=w[2], gross_first=None if w[0] == w[1] else w[0] > w[1]),
               True, True, {"pieces": m.span(1), "total": m.span(1), "gross": w[gross], "net": w[net]}, "alone")


@lru_cache(4096)
def _ways(text: str, above: str) -> tuple[list[_Way], list[_Way]]:
    """(ways that agree with the arithmetic, ways where every sign is in place but the numbers disagree)."""
    t = _plain(text)
    good, off = {}, {}
    places = [(m.start(1), m.end(1), None) for m in re.finditer(r"(?<=\d) *(X)(?=[ .\-]*\d)", t)]
    places += [(m.start(), m.end(), m.start()) for m in re.finditer(r"N(?=X? *\d)", t)]       # "1x" written in one stroke
    for left_end, right_start, one in places:
        left_text = t[:left_end]
        if one is not None and t[right_start:right_start + 1] == "X":
            right_start += 1
        for left, plain, spans in _before(t, len(left_text), above, one):
            count_fits = left["last"] - left["first"] + 1 == left["cartons"]
            if not count_fits and not plain:
                continue
            for right, placed, product_fits, more, special in _after(t, right_start, left["cartons"]):
                values = {**left, **right}
                placed &= plain
                way = _Way(tuple(values[f] for f in FIELDS), right["gross_first"], placed and right["clear"], placed, {**spans, **more}, special)
                if count_fits and product_fits:
                    if way not in good:
                        good[way] = way
                elif placed and right["clear"]:
                    off[way] = way
    return list(good.values()), list(off.values())


def parse_line(text: str, above: str = "", expected: int = 1) -> tuple[Row, _Way | None]:
    """One carton line. `above` is the size a ditto mark stands for, `expected` the carton number to name when none is read."""
    good, off = _ways(text, above)
    ways = good or off
    if any(w.special == "alone" for w in ways):         # "1x22-7.500": 22 pieces, not 2 and 2; but "1x22-22-7.500" has its total
        kept = "" if any(not w.special and w.placed for w in ways) else "alone"
        ways = [w for w in ways if w.special == kept]
    whole = [w for w in ways if w.values[-1]]
    placed = [w for w in ways if w.placed]
    if whole and all(w in whole for w in placed):
        ways = whole
    elif placed and not whole:
        ways = placed                                   # only the weights are unclear
    if not ways:
        return Row(expected, expected, "", 0, 0, 0, 0, 0, [LINE]), None
    values = {w.values for w in ways}
    first = next(iter(w for w in ways if w.literal), ways[0])
    row = Row(*first.values)
    for i, name in enumerate(FIELDS):
        if len({v[i] for v in values}) > 1:
            _doubt(row.doubts, NAMES[name])
    if not row.net or not row.gross:
        _doubt(row.doubts, NAMES["gross"])
        _doubt(row.doubts, NAMES["net"])
    if not row.size:
        _doubt(row.doubts, NAMES["size"])
    if first.special == "glued":
        _doubt(row.doubts, NAMES["pieces"])
        _doubt(row.doubts, NAMES["total"])
    return row, first


def _doubt(doubts: list[str], name: str) -> None:
    if name not in doubts:
        doubts.append(name)


# --- what each line is. The makers have a format (docs/packing-list-format.html) and mix it with their habits: nobody is to be asked about those.

TWO_X = re.compile(r"\d ?[X×*] ?\d+ ?[X×*] ?\d")           # a box size; no carton line has two x between numbers
UNITS = re.compile(r"(?<![A-Z])(?:KGS?|PCS|PIECES|CTNS?|CARTONS?)\b\.?")        # words beside the numbers of a carton line
# Words around the page total, and what they count. "" counts nothing by itself.
COUNTED = {**dict.fromkeys(("TOTAL", "TTL", "TOT", "GRAND", "GRANDTOTAL"), ""), **dict.fromkeys(("NO", "NOS", "OF"), "of"),
           **dict.fromkeys(("PCS", "PC", "PIECES", "QTY", "QUANTITY", "TOTALPCS", "TOTALPIECES", "TOTALQTY", "TTLPCS"), "pieces"),
           **dict.fromkeys(("CARTON", "CARTONS", "CTN", "CTNS", "BOX", "BOXES", "TOTALCARTONS", "TOTALCTN", "TOTALCTNS", "TTLCTN", "TTLCTNS"), "cartons")}
COUNT = re.compile(r"\W*(?P<word>.*?[A-Z])?[ .:\-=/]*(?P<number>[\dOI](?:[ .,]?[\dOI])*)[ .:\-=/]*(?P<tail>[A-Z][A-Z01]+)?\W*")
# The names of the columns, and which column each names. "" names none by itself.
COLUMNS = {**dict.fromkeys(("CARTON", "CARTONS", "CTN", "CTNS", "BOX", "BOXES"), "carton"), **dict.fromkeys(("SIZE", "SIZES"), "size"),
           **dict.fromkeys(("PCS", "PIECES", "QTY", "QUANTITY"), "pieces"), **dict.fromkeys(("TOTAL", "TTL"), "total"), **dict.fromkeys(("GROSS", "GRWT", "GW"), "gross"),
           **dict.fromkeys(("NET", "NTWT", "NW"), "net"), **dict.fromkeys(("NO", "NOS", "KG", "KGS", "WT", "WEIGHT", "PER", "EACH", "GR", "NT", "X"), "")}
LETTERS = str.maketrans("0158", "OISB")


def _word(token: str, known: Iterable[str]) -> str:
    """The known word this is, with one slip in a long one. A sign too many is no slip: it may be a digit of the number behind the word."""
    token = token.translate(LETTERS)
    if token in known:
        return token
    near = [w for w in known if len(w) >= 5 and len(token) <= len(w) and distance(token, w) == 1]
    return near[0] if near else ""


@lru_cache(4096)
def _counted(text: str) -> tuple[str, int | None]:
    """"TOTAL = 391" is ("pieces", 391), "TOTAL CARTONS 15" is ("cartons", 15). ("", None): neither."""
    m = COUNT.fullmatch(text.upper().strip())
    if not m:
        return "", None
    words = [_word(w, COUNTED) for w in re.findall(r"[A-Z0-9]+", f"{m['word'] or ''} {m['tail'] or ''}")]
    kinds = {COUNTED.get(w) for w in words} - {""}
    if "" in words or kinds not in (set(), {"pieces"}, {"cartons"}, {"of", "pieces"}, {"of", "cartons"}):
        return "", None
    n = int(re.sub(r"\D", "", m["number"].replace("O", "0").replace("I", "1")))
    return "cartons" if "cartons" in kinds else "pieces", n or None


@lru_cache(4096)
def is_columns(text: str) -> bool:
    """The names of the columns above the table: at least three of them, and little else. They are often read with slips and without the gaps between
    them: "CARTOU NO- SIZE CAUTOUS x PIECESTOTAL". A number that stands by itself is a value, so that line is something else."""
    text = text.upper()
    if re.search(r"(?<![A-Z\d])\d{2,}(?![A-Z\d])|(?<!\d)\d{4}", text):
        return False
    signs = re.sub(r"[^A-Z]", "", text.translate(LETTERS))
    best: list[tuple[int, frozenset[str]]] = [(0, frozenset())]             # up to each sign: how many signs belong to names, and of which columns
    for end in range(1, len(signs) + 1):
        ways = [best[end - 1]]
        for word, column in COLUMNS.items():
            slips = 2 if len(word) >= 6 else 1 if len(word) >= 4 else 0
            for start in range(max(0, end - len(word) - (slips > 0)), end - len(word) + (slips > 0) + 1):
                if 0 <= start < end and (wrong := distance(signs[start:end], word)) <= slips:
                    covered, columns = best[start]
                    ways.append((covered + end - start - wrong, columns | ({column} - {""})))
        best.append(max(ways, key=lambda way: (way[0], len(way[1]))))
    covered, columns = best[-1]
    return len(columns) >= 3 and covered >= 0.7 * len(signs)


def spare(kind: str, text: str) -> list[Span]:
    """Words in a line that only name what the numbers are: they count as a gap."""
    if kind in ("carton", "correction"):
        return [m.span() for m in UNITS.finditer(text.upper())]
    if kind == "total" and (m := re.fullmatch(r"\W*\d[\d ]*\d( +[A-Z][A-Z0-9]{1,6}\W*)", text.upper())) and min(distance(re.sub(r"\W", "", m[1]).translate(MODE_LIKE), mode) for mode in ("SEA", "AIR")) > 1:       # "2060 Pack", read as "2060 P900"
        return [m.span(1)]
    return []


def _corrects(text: str) -> int:
    """Where the line starts that stands behind the word CORRECTIONS, or 0."""
    m = re.match(r"\W*(C[A-Z01]{6,11})[ .:\-=]+(?=\d)", text.upper())
    return m.end() if m and _is_corrections(m[1]) else 0


# "1-5-38x5x40-200-11.500 10.300": an arrow that was written over looked like an x, the line was taken for the size of a box, and it was gone for every look (an office, 31 December 2026)
ENDS_IN_WEIGHTS = re.compile(r"\d{2,}\D+\d{1,2} ?[.,] ?\d{3}\D+\d{1,2} ?[.,]? ?\d{3}\D*$")


def is_box_size(text: str) -> bool:
    return bool(TWO_X.search(text.upper())) and not ENDS_IN_WEIGHTS.search(text)


def settle(lines: Iterable[Written]) -> list[Written]:
    """The same lines, each with the kind that its text shows. New kinds: "ship" (only SEA or AIR), "word" (CORRECTIONS), "correction" (a carton line
    that replaces one of the table), "count" (the number of cartons). Doing it twice changes nothing."""
    out, correcting = [], False
    for line in lines:
        kind, text = line.kind, line.text
        if kind != "header":
            if is_box_size(text):
                kind = "header"
            elif is_columns(text):
                kind = "note"
            elif _mode(text):                           # written below the table
                kind = "ship"
            elif _is_corrections(text):
                kind, correcting = "word", True
            elif at := _corrects(text):
                kind, correcting, text = "correction", True, " " * at + text[at:]
            elif kind == "correction" or correcting and (kind == "carton" or kind != "count" and re.search(r"\d *[X×*N] *\d", text.upper())):
                kind, correcting = "correction", True
            elif kind in ("note", "total") and _counted(text)[0] == "cartons":
                kind = "count"
            elif kind == "note" and _counted(text)[1] and re.search("[A-Z]", text.upper()):
                kind = "total"
        for a, b in spare(kind, text):
            text = text[:a] + " " * (b - a) + text[b:]
        out.append(line if (kind, text) == (line.kind, line.text) else replace(line, kind=kind, text=text))
    return out


def is_heading(text: str) -> bool:
    """A line at the top of the table that says something in words: the last line of the heading was written into the table's first row."""
    return sum(c.isalpha() and c not in "XTO" for c in text.upper()) >= 5 or bool(_label(text)[0])       # "A NO : 608702" has few letters


# --- header and total

LABELS = {"style": ("STYLENO", "STYLE", "STYLENAME", "STYLENUMBER"), "order": ("ORDERNO", "ORDER", "ORDNO", "ORD", "ORDERNUMBER"),
          "article": ("ARTICLENO", "ARTICLE", "ARTNO", "ARNO", "ART", "ANO", "ARTICLENUMBER"),
          "colour": ("COLOUR", "COLOR", "COL", "CLR", "COLOURNAME", "COLORNAME"), "ship": ("SHIPMODE", "SHIPMENT", "SHIPPEDBY", "SHIP", "SHIPMENTMODE", "SHIPMENTBY", "MODE", "MODEOFSHIPMENT"),
          "box": ("BOXSIZE", "CARTONSIZE", "CTNSIZE", "BOX", "BOXES", "BOXNO")}
# Lines at the top that say nothing about the packing. "PAGE 2" is not one of them: a list on two pages must stop.
HARMLESS = re.compile(r"\W*(?:DATE|DT|BUYER|SUPPLIER|PACKING ?LIST)\b")
# "A/N - 100200", "S/N - T10S10-ABC-DEMO-100" in a notebook: the readers take the slash for an I, an L or a T. "O/N" needs no rule, nothing else has 9 digits.
SHORT_LABEL = re.compile(r"\W*(?:(A[ILT1/]?N)(?=[ .:\-=]+\d{3} ?\d{3}\W*$)|(S[ILT1/]?N)(?=[ .:\-=]+[A-Z\d]))[ .:\-=]+")
# "Qty - 1001" and "Season - 155" below it: the quantity of the order, which the ERP knows, and nothing that is entered.
QUANTITY_OR_SEASON = re.compile(r"\W*([A-Z0-9]{3,7}?)[ .:\-=]+\d{2,5}\W*")
STYLE_LIKE = re.compile(r"(?:[A-Z\d]{1,3}[ .\-=]*)?[A-Z]\d\d[A-Z]\d\d[ .\-]+(?:[A-Z]\d?[\dO][ .\-]*)?[A-Z][A-Z .\-]*[ .\-]*\d{2,4}[A-Z]?")         # no colour looks like this
BOX_COUNT = re.compile(r"(\d\d ?[X×*] ?\d\d ?[X×*] ?\d\d) ?[=\-:.] ?(\d{1,3})(?!\d| ?[X×*])")       # 40x30x40 = 12: so many cartons of that size
BOX_NAMED = re.compile(r"(\d\d ?[X×*] ?\d\d ?[X×*] ?\d\d ?[=\-:.] ?\d{1,3}) ?B ?0? ?[X×*]?(?:ES)?(?=[^A-Z\d]|$)")       # = 18 BOX
# "= 18 Box" read as 1880 or 1860: no page has a thousand cartons of one size. The size stays, the count is not known.
BOX_NO_COUNT = re.compile(r"(\d\d ?[X×*] ?\d\d ?[X×*] ?\d\d ?[=\-:.]) ?\d{4,}(?= ?\d\d ?[X×*]|[^\dX×*]|$)(?! ?[X×*])")
BOX_COUNTS = re.compile(r"(\d\d ?[X×*] ?\d\d ?[X×*] ?\d\d) ?[=:] ?\d{1,3} ?(?=\d\d ?[X×*] ?\d\d ?[X×*] ?\d\d(?!\d)|$)")       # 40x30x40=2540x30x20=4: 25 cartons, and the next size follows at once
BOX_SIGNS = re.compile(r"[\dOI]{2} ?[X×*T]? ?[\dOI]{2} ?[X×*T] ?[\dOI]{2}")
BOX_WORDS = re.compile(r"\b(?:FULL|BIG|LARGE|SMALL|HALF|AND|CTN|CARTON)\b")
DATE = re.compile(r"\D{0,8}(?:0?[1-9]|[12]\d|3[01])[-./ ]{1,3}(?:0?[1-9]|1[0-2])[-./ ]{1,3}(?:20)?\d\d\W*")
MODE_LIKE = str.maketrans("5814", "SSIA")
MODES = {"SEA": "SEA", "BYSEA": "SEA", "AIR": "AIR", "BYAIR": "AIR"}


def near_mode(word: str) -> str:
    """SEA for SEAA: the dot behind it was read as a letter. The two words have no letter in the same place, so one sign too many cannot make one out of the other."""
    for mode in ("SEA", "AIR"):
        if len(word) == 4 and (word[:3] == mode and word[3] in "AILJCOD" or word[1:] == mode and word[0] in "ILJT"):
            return mode
    return word


def _mode(text: str) -> str:
    """SEA or AIR when a line below the table says only that."""
    word = re.sub(r"[^A-Z0-9]", "", text.upper()).translate(str.maketrans("8514", "SSIA"))
    return MODES.get(re.sub(r"^SHIP(?:MODE|MENT)?", "", word), "")


def modes(lines: Iterable[Written]) -> list[Mode]:
    """Every place that speaks of the ship mode. The label may be read badly ("SHION NT:SEA" is SHIPMENT), the word itself not."""
    out = []
    for at_line, line in ((i, entry) for i, whole in enumerate(lines) if whole.kind not in ("carton", "correction") for entry in (entries(whole) if whole.kind == "header" else [whole])):
        text = line.text.upper()
        signs = [i for i, c in enumerate(text) if c.isalnum()]
        word = "".join(text[i] for i in signs[-3:])
        name, at = _label(text)
        labelled = line.kind == "header" and name == "ship"
        if labelled and word not in MODES and len(value := [i for i in signs if i >= at]) == 4 and (mode := near_mode("".join(text[i] for i in value))) in MODES:
            word, start = mode, value[0] if text[value[0]] == mode[0] else value[1]
            signs = [i for i in signs if i < start + 3]
        if labelled:
            label = re.sub("BY$", "", "".join(text[i] for i in signs[:-3])).replace("0", "O").replace("1", "I")
            # "SHIPMENT : A1R SEA": both words stand there and one of them is circled. The first is no part of the label.
            before = [m for m in MODES.values() if distance(label[-3:].translate(MODE_LIKE), m) <= 1]
            out += [Mode(m, 0.0, ()) for m in before]
            known = word in MODES and not before and any(distance(label, name) <= 3 * len(name) // 8 for name in LABELS["ship"])
            out.append(Mode(word, min(line.confidence[i] for i in signs[-3:]) if known and len(line.confidence) == len(text) else 0.0, tuple(line.confidence), label in LABELS["ship"] and not before, at_line))
        spoken = [_mode(text)] if line.kind == "ship" else re.findall(r"(?<![A-Z])(?:SEA|AIR)(?![A-Z])", text)
        out += [Mode(other, 0.0, tuple(line.confidence)) for other in spoken if not (labelled and other == word)]
    return out


def perhaps_air(lines: Iterable[Written]) -> bool:
    """Could AIR stand anywhere outside the carton lines, with one sign misread? A page that says nothing goes by sea (the owner, 29 December 2026), so whoever wrote AIR must not be overlooked."""
    for line in (entry for whole in lines if whole.kind not in ("carton", "correction") for entry in (entries(whole) if whole.kind == "header" else [whole])):
        words = re.findall(r"[A-Z0-9]+", line.text.upper()) if line.kind != "header" or _label(line.text)[0] != "style" else []        # ABC-AIF-551 is a part of a style
        for word in words:
            like = word.translate(MODE_LIKE)
            if like.endswith("AIR") or re.search("[A-Z]", word) and word != "AR" and (len(word) in (3, 4) or len(word) == 2 == len("".join(words)) and word.isalpha()) and distance(like, "AIR") <= 1:
                return True
    return False


@lru_cache(1 << 14)
def distance(a: str, b: str) -> int:
    row = [*range(len(b) + 1)]
    for x in a:
        row = _next_row(row, x, b)
    return row[-1]


def _next_row(row: list[int], x: str, b: str) -> list[int]:
    """How far the beginnings of `b` are from a word that now has the sign x more."""
    left = row[0] + 1
    new, last = [left], row[0]
    for y, up in zip(b, row[1:]):
        if x != y:
            last += 1
        if left < last:
            last = left + 1 if left + 1 < last else last
        if up + 1 < last:
            last = up + 1
        new.append(last)
        left, last = last, up
    return new


@lru_cache(4096)
def _label(text: str) -> tuple[str, int]:
    """Which header field a line is, and where its value starts. ("", 0) when it has no label we know."""
    t = text.upper()
    best = (9.0, "", 0)
    rows = [(name, word, 2 if len(word) > 5 else 1 if len(word) > 3 else 0, [*range(len(word) + 1)]) for name, words in LABELS.items() for word in words]
    for end in range(1, min(len(t), 16) + 1):                           # distance() of the text up to here from every word, one sign more each time
        sign = t[end - 1]
        if "A" <= sign <= "Z" or "0" <= sign <= "9":
            sign = "O" if sign == "0" else "I" if sign == "1" else sign
            rows = [(name, word, slips, row) for name, word, slips, old in rows if min(row := _next_row(old, sign, word)) <= slips]       # it never comes nearer again
        if end < 2 or not sign.isalnum():
            continue
        after = t[end:].lstrip(" ")[:1]
        for name, word, slips, row in rows:
            if row[-1] > slips:
                continue
            # A label that stops in the middle of a word is the worst fit: "COLUR: RED" is COLOUR with a slip, not COL and "UR: RED". So is "COLUR RED".
            rank = row[-1] + (0 if after == ":" else 0.4 if t[end:end + 1] in " .-=" else 1.5 if t[end].isalpha() else 0.8) - len(word) / 100
            best = min(best, (rank, name, end))
    return best[1], best[2]


def _like_a_style(value: str) -> bool:
    """T10S54-ABC-ROSE-551 with some signs misread: letters and numbers in turn. Not a page number, box size, ship mode or order number."""
    letters, digits = len(re.sub(r"[^A-WYZ]", "", value)), re.sub(r"\D", "", value)
    return (letters >= 5 and 5 <= len(digits) <= 11 and not re.search(r"\d{6}|\d ?[X×*] ?\d|PAGE|\bPG?\b|(?<!\d)[1-9][05](?:\D{1,3}[1-9][05]){2}(?!\d)", value)
            and len(re.findall(r"[A-Z]+[^A-Z]*\d+", value)) >= 2 and not re.search(r"\b(?:SEA|AIR|CARTONS?|CTNS?|PCS|PIECES|BOX(?:ES)?|TOTAL|ORDER|SHIP)\b", value))


@lru_cache(4096)
def parts(text: str) -> tuple[Span, ...]:
    """"COLOUR : BLUE  AR NO : 100200" is two entries in one line. A new one starts at a label with what belongs behind it."""
    t = text.upper()
    cuts, start = [0], _label(t)[1]
    for m in re.finditer(r"(?<=[ ,;/])[A-Z]", t):
        a = m.start()
        name, end = _label(t[a:])
        behind = t[a + end:]
        if a > start and (HARMLESS.match(t, a) or name and (
                re.match(r"[ .]*[:=]", behind) or re.match({"order": r"[ .\-]*\d{4}", "article": r"[ .\-]*\d{4}", "box": r"[ .\-]*\d\d ?[X×*]",
                                                           "ship": r"[ .\-]*(?:BY ?)?(?:SEA|AIR)\b"}.get(name, r"(?!)"), behind))):
            cuts.append(a)
            start = a + end
    if _label(t)[0] == "ship" and len(cuts) == 1 and (m := re.search(r"(?<=\s)\d\d ?[X×*] ?\d\d ?[X×*] ?\d\d(?!\d)", t)):       # "SHIP : SEA    40x30x20 = 5"
        cuts.append(m.start())
    return tuple(zip(cuts, [*cuts[1:], len(text)]))


def entries(line: Written) -> list[Written]:
    """The entries of a header line, each as a line of its own."""
    known = len(line.confidence) == len(line.text)
    return [replace(line, text=line.text[a:b], confidence=line.confidence[a:b] if known else line.confidence) for a, b in parts(line.text)]


def _box_line(value: str) -> str:
    value = BOX_WORDS.sub(" ", value).replace("O", "0").replace("I", "1")
    value = re.sub(r"(?<=\d) ?T ?(?=\d\d(?!\d))", "X", value)                                                    # 40x30T20
    value = BOX_NO_COUNT.sub(r"\1 ", BOX_NAMED.sub(r"\1", value))
    value = re.sub(r"(?<!\d)\d(?=\d\d ?[X×*] ?\d\d ?[X×*] ?\d\d(?!\d))", "", value)                               # ",40x30x20" read as 140x30x20: no side has three digits
    return re.sub(r"(?<!\d)([1-9]\d)([1-9]\d) ?(?=[X×*] ?\d\d(?!\d| ?[X×*]))", r"\1X\2", value)               # 4030x40: no side of a carton has four digits


def _boxes_in(value: str) -> list[tuple[int, int, int]] | None:
    return box_sizes(BOX_COUNT.sub(r"\1 ", _box_line(value)))


def usual_boxes(lines: Iterable[Written]) -> list[tuple[str, int]]:
    """Both usual boxes in one line, told by their twelve digits although the signs between them cannot be read: "3000:4Ox30:40,40x30x 20". One digit may be wrong or too many."""
    out, big, small = [], "403040", "403020"
    for line in (entry for whole in lines if whole.kind == "header" for entry in entries(whole)):
        digits = re.sub(r"\D", "", BOX_COUNTS.sub(r"\1 ", line.text.upper().replace("O", "0")))         # one reader alone cannot tell where the count ends, see join
        if 11 <= len(digits) <= 18:
            cost, text = min((distance(digits[i:], a + b), box_text(box_sizes(f"{a[:2]}x{a[2:4]}x{a[4:]}, {b[:2]}x{b[2:4]}x{b[4:]}"))) for a, b in ((big, small), (small, big)) for i in range(len(digits) - 10))
            if cost <= 1:
                out.append((text, cost))
    return out


def _by_box(values: Iterable[str]) -> dict[str, int]:
    """How many cartons of each size the page says: "40x30x40 = 15"."""
    found: dict[str, set[int]] = {}
    for size, n in (m for value in values for m in BOX_COUNT.findall(_box_line(value))):
        found.setdefault(box_text(box_sizes(size) or []), set()).add(int(n))
    return {size: n.pop() for size, n in found.items() if size and len(n) == 1}


def _quantity_or_season(text: str) -> bool:
    m = QUANTITY_OR_SEASON.fullmatch(text.upper())
    word = m[1].replace("0", "O").replace("5", "S") if m else ""
    return bool(m) and min(distance(word, "QTY"), distance(word, "OTY"), distance(word, "SEASON") - 1) <= 1


def _header(lines: list[tuple[int, Written]], sheet: Sheet, head: dict[str, float]) -> None:
    seen: dict[str, list[tuple[str, float]]] = {}
    loose, top = [], []
    for line in (entry for _, whole in lines for entry in entries(whole)):
        name, at = _label(line.text)
        if not name and (m := SHORT_LABEL.match(line.text.upper())):
            name, at = "article" if m[1] else "style", m.end()
        value = line.text[at:].upper().strip(" :.-=,/")
        sure = _sure(line, (at, len(line.text)))
        if is_columns(line.text):
            continue
        below = "order" in seen and len({"article", "box", "colour"} & {*seen}) >= 1       # far down in the heading: the names of the columns, badly read, "Carton No" as "COLON"
        if below and (name in ("colour", "style") and name in seen or name == "colour" and re.search(r"\d\D?\d", value) or not name and "style" in seen and STYLE_LIKE.fullmatch(value)):
            continue
        if name == "article" and re.fullmatch(r"\d{9}", value.replace(" ", "")):         # "OR.NO" read as "AR.NO": articles have 6 digits, orders 9
            name = "order"
            _doubt(sheet.doubts, HEAD["order"])
        if name:
            seen.setdefault(name, []).append((value, sure if name != "box" else _sure_of_boxes(line, at)))
        elif TWO_X.search(value) and _boxes_in(re.sub(r"^[^\d:]{0,14}[ :.\-=]*(?=\d)", "", value)):       # nothing else has two x between numbers
            seen.setdefault("box", []).append((re.sub(r"^[^\d:]{0,14}[ :.\-=]*(?=\d)", "", value), sure))
        elif _mode(line.text):
            seen.setdefault("ship", []).append((_mode(line.text), sure))
        elif STYLE_LIKE.fullmatch(value):
            seen.setdefault("style", []).append((value, sure))
        elif m := re.search(r"(?<!\d)(\d{9})[ ./:,\-]*$", line.text):               # nothing else has 9 digits, so how clear the label is does not matter
            seen.setdefault("order", []).append((m[1], _sure(line, m.span(1))))
        elif (m := re.fullmatch(r"[A-Z]{0,2}[ .:\-]*(\d{6})", value)) and not BOX_LIKE.fullmatch(m[1]):       # only "No" before it
            seen.setdefault("article", []).append((m[1], sure))
        elif len(re.sub(r"[^A-Z0-9]", "", line.text.upper())) > 1 and not HARMLESS.match(line.text.upper()) and not DATE.fullmatch(line.text) and not _quantity_or_season(line.text):
            loose.append((value, sure))
            if not seen:
                top.append(loose[-1])
    # "ORDER NO: 990000001    COL: RED" in one line: nothing else on the page has 9 digits.
    nine = {m[0]: _sure(line, m.span()) for _, line in lines for m in re.finditer(r"(?<!\d)\d{9}(?!\d)", line.text)}
    if len(nine) == 1 and not any(re.fullmatch(r"\d{9}", re.sub(r"[ .,:\-]", "", v)) for v, _ in seen.get("order", ())):
        seen["order"] = [*nine.items()]
    # "O.NO 100010" is the order, but the reader also takes "A.NO" of the article for it. So only when the article stands elsewhere and no other order does.
    short = [(x, m[1]) for x in loose if (m := re.fullmatch(r"[O0]\W*N[O0]?\W*(\d[\d ]{3,14})", x[0]))]
    if "order" not in seen and "article" in seen and len(short) == 1:
        loose.remove(short[0][0])
        seen["order"] = [(short[0][1], short[0][0][1])]
        _doubt(sheet.doubts, HEAD["order"])
    # What stands above the style and the order is a name, a date or a scrap of the page before. Not when it may be a box size: that would be missed.
    if {"style", "order", "colour"} <= {*seen}:
        loose = [x for x in loose if x not in top or re.search(r"(?<!\d)\d\d\D{1,3}\d\d(?!\d)", x[0].replace("O", "0"))]
    # A colour without a label is common; anything else without a label might be a ship mode or an order that was not understood.
    if "colour" not in seen and len(loose) == 1 and ":" not in loose[0][0] and not re.search(r"\d", loose[0][0]) and (
            len(loose[0][0]) > 3 or len(loose[0][0]) == 3 and min(distance(loose[0][0], mode) for mode in ("SEA", "AIR")) > 1):
        seen["colour"] = [loose.pop()]
    # "Style" stands on a line of its own above "No: 13500100": some buyers have styles of 7 or 8 digits.
    numbers = [(x, m[1]) for x in loose if (m := re.fullmatch(r"(?:[A-Z0-9]{1,2}[ .:\-]+)?(\d{7,8})", x[0]))]
    order = re.sub(r"\D", "", seen["order"][0][0]) if "order" in seen else ""
    if order and len(order) != 9 and not any(v for v, _ in seen.get("style", ())) and len(numbers) == 1 and not BOX_NO_X.fullmatch(numbers[0][1]):
        loose.remove(numbers[0][0])
        seen["style"] = [(numbers[0][1], numbers[0][0][1])]
        _doubt(sheet.doubts, HEAD["style"])
    # A line that looks like a style, whose label cannot be read. The style is only taken with a doubt: the ERP step compares it with the style of the
    # order, so anything else stops the sheet there.
    styles = [x for x in loose if _like_a_style(x[0]) and not re.search("S[I1][Z2]E|[T7][O0][T7]?AL|TTL", x[0])]        # not the names of the columns, badly read
    if "style" not in seen and len(styles) == 1:
        loose.remove(styles[0])
        seen["style"] = [(re.sub(r"^[^:]{2,10}:", "", styles[0][0]).strip(" .-"), styles[0][1])]
        _doubt(sheet.doubts, HEAD["style"])
    # A line that was not understood is the article number or the colour with an unreadable label, when only those are missing. This is
    # only safe once the box size was read from another line: a box line taken for something else would mean the usual box in the ERP.
    unread = []
    for value, _ in loose[:] if "box" in seen else []:
        letters, digits = len(re.sub(r"[^A-Z]", "", value)), len(re.sub(r"\D", "", value))
        if re.search(r"\d ?[X×*] ?\d|PAGE|\bPG?\b", value) or BOX_LIKE.search(re.sub(r"\D", "", value)) or value.rpartition(":")[2].strip() in MODES:
            continue
        name = "article" if 5 <= digits <= 7 and letters <= 6 else "colour" if digits <= 1 and letters > 3 else ""
        if name and name not in seen and name not in unread:
            unread.append(name)
            loose = [x for x in loose if x[0] != value]
            if name == "colour":
                sheet.colour = value.rpartition(":")[2].strip()
            _doubt(sheet.doubts, HEAD[name])
    if loose:
        _doubt(sheet.doubts, HEADER)
    for name, found in seen.items():
        value, sure = found[0]
        clear = len(found) == 1
        if name in ("order", "article"):
            if name == "article":                       # a word behind the number is a remark
                found = [(re.sub(r"^(\d{6}) +\(?[A-Z][A-Z ]+\)?$", r"\1", v), s) for v, s in found]
            found = [(re.sub(r"^[^0-9]{0,2}N[O0][ .:,\-]+(?=\d{4})", "", v), s) for v, s in found]                  # "ORDO NO-100010": the label was taken as "ORDO"
            values = {re.sub(r"[ .,:\-]", "", v).replace("O", "0").replace("I", "1") for v, _ in found}
            value = min(values)
            clear = len(values) == 1 and bool(re.fullmatch(r"\d{9}" if name == "order" else r"\d{6}", value))
            sure = min(s for _, s in found)
        elif name == "style":
            value = re.sub(r"[ .,:\-=]+", "-", value)
            clear &= len(value) >= 8
        elif name == "ship":
            word = near_mode(re.sub(r"[^A-Z0-9]", "", value).replace("8", "S").replace("5", "S").replace("1", "I"))
            clear &= word in MODES
            value = MODES.get(word, "")
        elif name == "box":                             # one line for each box, or both in one
            boxes, sheet.by_box = [_boxes_in(v) for v, _ in found], _by_box(v for v, _ in found)
            clear = all(boxes)
            boxes = list(dict.fromkeys(b for some in boxes for b in some or ()))
            clear &= len(boxes) <= 2
            value, sure = box_text(boxes[:2]), min(s for _, s in found)
        else:
            clear &= not re.search(r":|\d\D?\d\D?\d\D?\d", value)                 # something else stands behind the colour
            value = re.sub(r" ?- ?", "-", re.sub(r" +", " ", value))
        setattr(sheet, name, value)
        head[name] = sure
        if not clear:
            _doubt(sheet.doubts, HEAD[name])
    for name in ("style", "order"):
        if name not in seen:
            _doubt(sheet.doubts, HEAD[name])


def _total(text: str) -> int | None:
    kind, n = _counted(text)
    return n if kind == "pieces" else None


def is_total_word(text: str) -> bool:
    """The word TOTAL, standing far away from its number: it is often read as 70790. No page has that many pieces."""
    word = re.sub(r"[^A-Z0-9]", "", text.upper()).translate(str.maketrans("709", "TOA"))
    return len(word) in (5, 6) and distance(word, "TOTAL") <= 1


TOTAL_LIKE = ("T71LIJ", "O0QDCU", "T71LIJ", "A9R4NHXO0", "L1IC6")        # what the five letters look like to the readers


def beside_the_total(text: str) -> bool:
    """One of several things below the table that is no number for sure: the word TOTAL, however badly it is read ("10 1x1-", "LOLRL"), or a scribble like "." or "5".
    Page totals have 2 to 4 digits."""
    word = re.sub(r"[^A-Z0-9]", "", text.upper())
    return len(word) <= 1 or is_total_word(text) or len(word) == 5 and sum(c in like for c, like in zip(word, TOTAL_LIKE)) >= 4


def _is_corrections(text: str) -> bool:
    word = re.sub(r"[^A-Z0-9]", "", text.upper())
    return min(distance(word, "CORRECTIONS"), distance(word, "CORRECTION")) <= 3


def _sure_of_boxes(line: Written, at: int) -> float:
    """How sure the signs of the sizes are. What stands behind them, "= 18 Box", is no part of a size."""
    signs = [i for m in BOX_SIGNS.finditer(line.text.upper(), at) for i in range(*m.span()) if line.text[i] != " "]
    return min(line.confidence[i] for i in signs) if signs and len(line.confidence) == len(line.text) else _sure(line, (at, len(line.text)))


def _sure(line: Written, span: Span) -> float:
    if not line.confidence:
        return 0.0
    if len(line.confidence) != len(line.text):
        return float(min(line.confidence))
    return float(min((c for c, sign in zip(line.confidence[slice(*span)], line.text[slice(*span)]) if sign not in " -="), default=0.0))


class Soon(Mapping):
    """A dict that is only worked out when somebody asks for something in it."""

    def __init__(self, work: Callable[[], dict]):
        self.work, self.made = work, None

    def _all(self) -> dict:
        if self.made is None:
            self.made, self.work = self.work(), None
        return self.made

    def __getitem__(self, name):
        return self._all()[name]

    def __iter__(self):
        return iter(self._all())

    def __len__(self) -> int:
        return len(self._all())

    def __reduce__(self):
        return dict, (self._all(),)


def _sure_of_all(line: Written, spans: dict[str, Span]) -> Mapping[str, float]:
    """How sure each value of a carton line is. Mostly nobody asks: another reading has the line, and how sure each sign is takes long to work out (recognise.Later)."""
    all_ = lambda: {name: _sure(line, span) for name, span in spans.items()}
    return Soon(all_) if getattr(line.confidence, "work", None) else all_()


# --- the whole page

def parse(lines: list[Written]) -> Parsed:
    """All lines of a page in reading order."""
    out = Parsed(Sheet())
    sheet = out.sheet
    lines = settle(lines)
    _header([(i, w) for i, w in enumerate(lines) if w.kind == "header"], sheet, out.head)
    out.modes = modes(lines)
    out.air = perhaps_air(lines)
    out.boxes = usual_boxes(lines)
    gross_first: list[bool | None] = []
    alone: list[bool] = []                              # single cartons: without their total?
    without: list[Row] = []
    totals: list[tuple[int | None, float]] = []
    corrected: dict[int, int] = {}                      # row -> line that replaced it
    announced = False                                   # the word CORRECTIONS
    counts: list[int | None] = []                       # the number of cartons, when the page says it
    below: list[tuple[str, float]] = []                 # ship modes
    for i, line in enumerate(lines):
        if line.kind == "ship":
            below.append((_mode(line.text), _sure(line, (0, len(line.text)))))
            continue
        correcting = line.kind == "correction"
        announced |= line.kind in ("word", "correction")
        if line.kind == "count":
            counts.append(_counted(line.text)[1])
        if line.kind not in ("carton", "correction", "total"):
            continue
        if line.kind == "total" and (m := re.search(r"(?<=\d)[ .,:\-=/]+([A-Z0-9][A-Z0-9 .:]*)$", line.text.upper())) and _mode(m[1]):
            below.append((_mode(m[1]), _sure(line, m.span(1))))                         # "130 SEA" in one line
            line = Written(line.kind, line.text[:m.start()], line.confidence[:m.start()])
        if line.kind == "total":
            number = COUNT.fullmatch(line.text.upper())                 # the letters of the word TOTAL may be unclear, its digits not
            totals.append((_total(line.text), _sure(line, number.span("number") if number else (0, len(line.text)))))
            continue
        above = "" if correcting or not sheet.rows else sheet.rows[-1].size
        row, way = parse_line(line.text, above, sheet.rows[-1].last + 1 if sheet.rows else 1)
        sure = _sure_of_all(line, way.spans) if way else {}
        if way and not correcting and sheet.rows and way.spans and _is_ditto(line.text, way.spans["size"]):
            if NAMES["size"] in sheet.rows[-1].doubts or LINE in sheet.rows[-1].doubts:
                _doubt(row.doubts, NAMES["size"])
        if totals and not correcting and way and any((r.first, r.last) == (row.first, row.last) for r in sheet.rows):
            _doubt(sheet.doubts, CORRECTIONS)           # a carton written again below the total, without the word
            continue
        if way and row.cartons == 1:
            alone.append(way.special == "alone")
            without += [row] if alone[-1] else []
        if not correcting:
            sheet.rows.append(row)
            out.sources.append(i)
            out.sure.append(sure)
            gross_first.append(way.gross_first if way else None)
            continue
        same = [k for k, r in enumerate(sheet.rows) if way and (r.first, r.last) == (row.first, row.last)]
        unclear = {LINE, NAMES["first"]}
        if len(same) != 1 or same[0] in corrected or unclear & {*row.doubts, *sheet.rows[same[0]].doubts}:
            _doubt(sheet.doubts, CORRECTIONS)
            continue
        k = same[0]
        old = sheet.rows[k]
        for j in range(k + 1, len(sheet.rows)):         # ditto marks below a line whose size was changed
            if not _is_ditto(lines[out.sources[j]].text, None):
                break
            if old.size != row.size:
                _doubt(sheet.rows[j].doubts, NAMES["size"])
        corrected[k] = i
        sheet.rows[k], out.sources[k], out.sure[k], gross_first[k] = row, i, sure, way.gross_first
    if announced and not corrected:
        _doubt(sheet.doubts, CORRECTIONS)
    if sheet.rows and any(n != sheet.rows[-1].last for n in counts):
        _doubt(sheet.doubts, NAMES["cartons"])
    if below:
        if len({mode for mode, _ in below} | ({sheet.ship} if sheet.ship else set())) > 1:
            _doubt(sheet.doubts, HEAD["ship"])          # the page says both
        out.head["ship"] = min([s for _, s in below] + ([out.head["ship"]] if sheet.ship else []))
        sheet.ship = below[-1][0]

    # Some writers leave the total of a single carton out; the page total still proves the pieces. On other pages a digit was lost.
    if 2 * sum(alone) <= len(alone) or len(alone) < 3:
        for row in without:
            _doubt(row.doubts, NAMES["pieces"])
            _doubt(row.doubts, NAMES["total"])

    # One writer keeps one order of the weights: a line the other way round has a wrong digit somewhere.
    known = [g for g in gross_first if g is not None]
    for row, g in zip(sheet.rows, gross_first):
        if g is not None and 2 * known.count(g) <= len(known) and len(set(known)) > 1:
            _doubt(row.doubts, NAMES["gross"])
            _doubt(row.doubts, NAMES["net"])
            row.turned = True                                           # see join._not_turned()

    if totals:
        sheet.total, out.head["total"] = totals[-1][0], min(s for _, s in totals)
        if len({t for t, _ in totals}) > 1 or sheet.total is None:
            _doubt(sheet.doubts, TOTAL)
    return out


def _is_ditto(text: str, span: Span | None) -> bool:
    if span is not None:
        return not re.search(r"[2-9]", text[slice(*span)])
    ways = [w for group in _ways(text, "DITTO") for w in group]
    return any(w.values[2] == "DITTO" for w in ways)
