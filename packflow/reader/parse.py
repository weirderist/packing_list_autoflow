"""Text of the written lines -> Sheet. No images here.

A line is split into its fields in every way the text allows; the page's own arithmetic decides which way is right. Digits are
never changed. When no way or more than one way fits, the field's name goes into `doubts`, and checks.check() refuses the sheet.
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from functools import lru_cache

from ..checks import BOXES, box_sizes, box_text
from ..sheet import Row, Sheet

# What the maker is told: "The ... could not be read clearly".
NAMES = {"first": "carton numbers", "last": "carton numbers", "size": "size", "cartons": "number of cartons", "pieces": "pieces",
         "total": "line total", "gross": "gross weight", "net": "net weight"}
BOX_LIKE = re.compile(r"([1-9][05]){3}")         # 604040 can be 60x40x40 without its crosses
HEAD = {"style": "style", "order": "order number", "article": "article number", "colour": "colour", "ship": "ship mode", "box": "box size"}
LINE, LINES, TOTAL, HEADER, CORRECTIONS = "line", "carton lines", "page total", "heading", "corrections"

Span = tuple[int, int]


@dataclass(frozen=True)
class Written:
    """One line as a recogniser read it. An empty confidence means that it is not known."""
    kind: str                               # "header", "carton", "total" or "note", as lines.py says
    text: str
    confidence: tuple[float, ...] = ()


@dataclass
class Parsed:
    sheet: Sheet
    sources: list[int] = field(default_factory=list)                # for each row the position of its line in the page's lines
    sure: list[dict[str, float]] = field(default_factory=list)      # for each row: field -> lowest confidence of its signs
    head: dict[str, float] = field(default_factory=dict)            # the same for the header fields and the page total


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
GAP = r"[ \-=.,:~]*"


def _plain(text: str) -> str:
    """Same length, so positions stay valid: O is 0, I is 1, `to` is ~, circled marks are gone."""
    t = text.upper()
    t = t if len(t) == len(text) else text
    t = t.replace("×", "X").replace("*", "X").replace("+", "~")
    t = re.sub(r"T ?[O0](?=[ ]*\d)|T(?=[ ]*\d)", lambda m: "~".ljust(len(m[0])), t)
    t = t.replace("O", "0").replace("I", "1")
    return re.sub(r"\( ?[X\d]? ?\)", lambda m: " " * len(m[0]), t)


# --- the part before the x: carton numbers, size, count

def _cartons(t: str, a: int, b: int) -> Iterator[tuple[int, int, bool, Span, Span]]:
    m = re.compile(r"[ X.,:\-]*").match(t, a, b)
    a = m.end()
    if m := re.compile(r"\d+").fullmatch(t, a, b):
        if b - a <= 4:
            yield int(m[0]), int(m[0]), True, (a, b), (a, b)
        for k in range(a + 1, b):
            yield int(t[a:k]), int(t[k:b]), False, (a, k), (k, b)
    elif m := re.compile(r"(\d+)([ \-~,.:=]+)(\d+)").fullmatch(t, a, b):
        yield int(m[1]), int(m[3]), bool(re.search(r"[\-~,]", m[2])), m.span(1), m.span(3)


def _size(t: str, a: int, b: int, above: str) -> tuple[str, bool] | None:
    s = t[a:b].strip(" -=.,:~")
    if s == '"' or s == '""':
        return above, True
    if s in ("11", "1 1", "U", "N", "//", "/ /", "''", "1/", "/1"):       # a ditto mark; no size is 11
        return above, False
    if re.fullmatch(r"[1-9]\d", s):
        return (s, True) if s != "10" else None
    if m := re.fullmatch(r"([1-9]\d) ?/ ?([1-9]\d)", s):
        return (f"{m[1]}/{m[2]}", True) if int(m[1]) < int(m[2]) else None
    if m := re.fullmatch(r"([1-9]\d)(?:1|/1|1/| ?[ .,:\-1] ?)?([1-9]\d)", s):       # the slash is missing or looks like something else
        return (f"{m[1]}/{m[2]}", False) if int(m[2]) - int(m[1]) in (1, 2) else None
    return None


def _before(t: str, end: int, above: str, one: int | None) -> Iterator[tuple[dict, bool, dict[str, Span]]]:
    """`one` is where a sign stands that is read as "1x"; then the count is 1 and `end` is that place."""
    counts: list[tuple[int, int, int, bool]] = []
    if one is not None:
        counts.append((1, end, end + 1, False))
    elif m := re.compile(r"(\d+) *$").search(t, 0, end):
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
                if first < 1 or (sa != sb and last <= first):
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


def _gram(whole: str, part: str) -> int:
    return int(whole) * 1000 + int(part.ljust(3, "0"))


def _with_one_more(digits: str) -> list[str]:
    return [digits[:i] + d + digits[i:] for i in range(len(digits) + 1) for d in "0123456789"]


@lru_cache(1 << 14)
def _grams(s: str) -> tuple[_Weight, ...]:
    """Every weight a piece of text can mean. The same few texts come again and again, so the answers are kept."""
    s = s.strip(" -=")
    for pattern in (r"(\d{1,2}) ?[.,:] ?(\d{1,3})( ?0+)?", r"(\d{1,2})[ \-=.,:]+(\d{1,3})"):      # or the dot looks like a dash or a gap
        if m := re.fullmatch(pattern, s):
            whole, part = m[1], m[2]
            lost = {_gram(whole, more) for more in _with_one_more(part)} if len(part) < 3 else ()
            return (_Weight(_gram(whole, part), len(part), True, frozenset(g for g in lost if g % 100 == 0)),)
    if re.fullmatch(r"\d{2,5}", s):                                         # no dot at all
        lost = {_gram(more[:-3], more[-3:]) for more in _with_one_more(s) if 4 <= len(more) <= 5}
        lost = frozenset(g for g in lost if g % 100 == 0)
        return tuple(_Weight(_gram(s[:k], s[k:]), len(s) - k, len(s) > 2, lost if len(s) - k < 3 else frozenset())
                     for k in (1, 2) if 1 <= len(s) - k <= 3 and int(s[:k]) > 0)
    return ()


def _complete(one: _Weight, two: _Weight) -> bool:
    """5.00 beside 6.000 may be 5.000 with its last zero cut off, or 5.300 with the 3 lost: both fit a box, so neither counts."""
    if one.decimals == two.decimals == 1:
        return True
    return not any(g != a.grams and abs(g - b.grams) in BOXES for a, b in ((one, two), (two, one)) for g in a.lost)


WEIGHT = r"\d{1,2} ?[.,:] ?\d{1,3}(?!\d)"
SPACE, SPACE_DIGIT, STRAY = re.compile(r"[ \-=~]*"), re.compile(r"[ \-=~]*\d"), re.compile(r" [ \-]*[\dX][ \-.]*$")
TWO_WEIGHTS = re.compile(rf"[ \-=~]*({WEIGHT})(?: *[\-=~]+ *| +)({WEIGHT})(?: [ \-]*[\dX])?[ \-.]*")


def _weights(t: str, a: int) -> tuple[int, int, bool, Span, Span] | None:
    """First and second weight in grams. Without clear dots only a split that fits a known box counts."""
    if not (w := _weights_of(t[a:])):
        return None
    one, two, clear, (b, c), (d, e) = w
    return one, two, clear, (a + b, a + c), (a + d, a + e)


@lru_cache(1 << 14)
def _weights_of(t: str) -> tuple[int, int, bool, Span, Span] | None:
    a = 0
    if m := TWO_WEIGHTS.fullmatch(t, a):
        one, two = *_grams(m[1]), *_grams(m[2])
        return (one.grams, two.grams, True, m.span(1), m.span(2)) if _complete(one, two) else None
    a = SPACE.match(t, a).end()
    found = {}
    ends = {len(t.rstrip(" -.=")), len(STRAY.sub("", t))}
    for end in ends:
        for k in range(a + 1, end):
            if not t[k - 1].isdigit() or not SPACE_DIGIT.match(t, k, end):
                continue
            for one in _grams(t[a:k]):
                for two in _grams(t[k:end]):
                    dots = one.sure and two.sure or one.decimals == two.decimals
                    if dots and abs(one.grams - two.grams) in BOXES and _complete(one, two):
                        found[one.grams, two.grams] = (a, k), (k, end)
    if len(found) != 1:
        return None
    (values, spans), = found.items()
    return *values, False, *spans


def _after(t: str, x: int, count: int) -> Iterator[tuple[dict, bool, bool, dict[str, Span], str]]:
    """Yields the values, whether pieces and total stand apart, whether count x pieces = total, the places, and what is
    special: "glued" when pieces and total were cut out of one number, "alone" when a single carton has no total."""
    start = re.compile(r"[ .\-]*").match(t, x).end()
    number = re.compile(r"\d(?:[ .]?\d)*")
    whole = number.match(t, start)
    if not whole:
        return
    for b in range(start + 1, min(whole.end(), start + 5) + 1):
        if not t[b - 1].isdigit() or not (pieces := int(re.sub(r"\D", "", t[start:b]))):
            continue
        c = re.compile(GAP).match(t, b).end()
        rest = number.match(t, c)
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
                    spans |= {"gross": w[3], "net": w[4]} if w[0] >= w[1] else {"gross": w[4], "net": w[3]}
                values["clear"] = bool(w) and w[2]
                values["gross_first"] = None if not w or w[0] == w[1] else w[0] > w[1]
                yield values, literal, fits, spans, "glued" if c == b else ""
    if count == 1 and (m := re.compile(r"[ .\-]*(\d{1,3})(?=[ \-=])").match(t, x)) and (w := _weights(t, m.end(1))) and int(m[1]):
        gross, net = (3, 4) if w[0] >= w[1] else (4, 3)
        yield (dict(pieces=int(m[1]), total=int(m[1]), gross=max(w[:2]), net=min(w[:2]), clear=w[2], gross_first=None if w[0] == w[1] else w[0] > w[1]),
               True, True, {"pieces": m.span(1), "total": m.span(1), "gross": w[gross], "net": w[net]}, "alone")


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
                values = left | right
                placed &= plain
                way = _Way(tuple(values[f] for f in FIELDS), right["gross_first"], placed and right["clear"], placed, spans | more, special)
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


# --- header and total

LABELS = {"style": ("STYLENO", "STYLE"), "order": ("ORDERNO", "ORDER", "ORDNO", "ORD"), "article": ("ARTICLENO", "ARTICLE", "ARTNO", "ARNO", "ART", "ANO"),
          "colour": ("COLOUR", "COLOR", "COL", "CLR"), "ship": ("SHIPMODE", "SHIPMENT", "SHIPPEDBY", "SHIP"), "box": ("BOXSIZE", "CARTONSIZE", "CTNSIZE", "BOX")}
# Lines at the top that say nothing about the packing. "PAGE 2" is not one of them: a list on two pages must stop.
HARMLESS = re.compile(r"\W*(?:DATE|DT|BUYER|SUPPLIER|PACKING ?LIST)\b")
DATE = re.compile(r"\D{0,8}(?:0?[1-9]|[12]\d|3[01])[-./ ]{1,3}(?:0?[1-9]|1[0-2])[-./ ]{1,3}(?:20)?\d\d\W*")
MODES = {"SEA": "SEA", "BYSEA": "SEA", "AIR": "AIR", "BYAIR": "AIR"}


def _mode(text: str) -> str:
    """SEA or AIR when a line below the table says only that."""
    word = re.sub(r"[^A-Z0-9]", "", text.upper()).translate(str.maketrans("8514", "SSIA"))
    return MODES.get(re.sub(r"^SHIP(?:MODE)?", "", word), "")


@lru_cache(1 << 14)
def distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def _label(text: str) -> tuple[str, int]:
    """Which header field a line is, and where its value starts. ("", 0) when it has no label we know."""
    t = text.upper()
    best = (9.0, "", 0)
    for end in range(2, min(len(t), 16) + 1):
        if not t[end - 1].isalnum():
            continue
        key = re.sub(r"[^A-Z0-9]", "", t[:end]).replace("0", "O").replace("1", "I")
        after = t[end:].lstrip(" ")[:1]
        for name, words in LABELS.items():
            for word in words:
                d = distance(key, word)
                if d > (2 if len(word) > 5 else 1 if len(word) > 3 else 0):
                    continue
                # A label that stops in the middle of a word is the worst fit: "COLUR: RED" is COLOUR with a slip, not COL and "UR: RED".
                rank = d + (0 if after == ":" else 0.4 if t[end:end + 1] in " .-=" else 1.2 if t[end].isalpha() else 0.8) - len(word) / 100
                best = min(best, (rank, name, end))
    return best[1], best[2]


def _header(lines: list[tuple[int, Written]], sheet: Sheet, head: dict[str, float]) -> None:
    seen: dict[str, list[tuple[str, float]]] = {}
    loose = []
    for _, line in lines:
        name, at = _label(line.text)
        value = line.text[at:].upper().strip(" :.-=,/")
        sure = _sure(line, (at, len(line.text)))
        if name:
            seen.setdefault(name, []).append((value, sure))
        elif m := re.search(r"(?<!\d)(\d{9})[ ./:,\-]*$", line.text):
            seen.setdefault("order", []).append((m[1], sure))
        elif (m := re.fullmatch(r"[A-Z]{0,2}[ .:\-]*(\d{6})", value)) and not BOX_LIKE.fullmatch(m[1]):       # only "No" before it
            seen.setdefault("article", []).append((m[1], sure))
        elif len(re.sub(r"[^A-Z0-9]", "", line.text.upper())) > 1 and not HARMLESS.match(line.text.upper()) and not DATE.fullmatch(line.text):
            loose.append((value, sure))
    # A colour without a label is common; anything else without a label might be a ship mode or an order that was not understood.
    if "colour" not in seen and len(loose) == 1 and ":" not in loose[0][0] and not re.search(r"\d", loose[0][0]) and (
            loose[0][0] not in MODES and len(loose[0][0]) > 3):
        seen["colour"] = [loose.pop()]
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
            values = {re.sub(r"[ .,:\-]", "", v).replace("O", "0").replace("I", "1") for v, _ in found}
            value = min(values)
            clear = len(values) == 1 and bool(re.fullmatch(r"\d{9}" if name == "order" else r"\d{6}", value))
            sure = min(s for _, s in found)
        elif name == "style":
            value = re.sub(r"[ .,:\-=]+", "-", value)
            clear &= len(value) >= 8
        elif name == "ship":
            word = re.sub(r"[^A-Z0-9]", "", value).replace("8", "S").replace("5", "S").replace("1", "I")
            clear &= word in MODES
            value = MODES.get(word, "")
        elif name == "box":
            boxes = box_sizes(value.replace("O", "0").replace("I", "1"))
            clear &= bool(boxes)
            value = box_text(boxes or [])
        else:
            value = re.sub(r" ?- ?", "-", re.sub(r" +", " ", value))
        setattr(sheet, name, value)
        head[name] = sure
        if not clear:
            _doubt(sheet.doubts, HEAD[name])
    for name in ("style", "order"):
        if name not in seen:
            _doubt(sheet.doubts, HEAD[name])


def _total(text: str) -> int | None:
    t = re.sub(r"^\W*(?:T[O0]TAL|TTL)|PCS\W*$|PIECES\W*$", "", text.upper().strip())
    t = re.sub(r"[ .,:\-=/]+", "", t).replace("O", "0").replace("I", "1") if re.fullmatch(r"[ .:\-=/]*[\dOI](?:[ .,]?[\dOI])*[ .:\-=/]*", t) else ""
    return int(t) if t.isdigit() and int(t) else None


def _is_corrections(text: str) -> bool:
    word = re.sub(r"[^A-Z0-9]", "", text.upper())
    return min(distance(word, "CORRECTIONS"), distance(word, "CORRECTION")) <= 3


def _sure(line: Written, span: Span) -> float:
    if not line.confidence:
        return 0.0
    if len(line.confidence) != len(line.text):
        return float(min(line.confidence))
    return float(min((c for c, sign in zip(line.confidence[slice(*span)], line.text[slice(*span)]) if sign not in " -="), default=0.0))


# --- the whole page

def parse(lines: list[Written]) -> Parsed:
    """All lines of a page in reading order."""
    out = Parsed(Sheet())
    sheet = out.sheet
    # The line with the box sizes is as wide as a carton line. No carton line has two x between numbers.
    lines = [replace(w, kind="header") if w.kind == "carton" and re.search(r"\d ?[X×*] ?\d+ ?[X×*] ?\d", w.text.upper()) else w for w in lines]
    _header([(i, w) for i, w in enumerate(lines) if w.kind == "header"], sheet, out.head)
    gross_first: list[bool | None] = []
    alone: list[bool] = []                              # single cartons: without their total?
    without: list[Row] = []
    totals: list[tuple[int | None, float]] = []
    corrected: dict[int, int] = {}                      # row -> line that replaced it
    correcting = False
    below: list[tuple[str, float]] = []                 # ship modes
    for i, line in enumerate(lines):
        if line.kind == "header":
            continue
        if mode := _mode(line.text):                    # written below the table
            below.append((mode, _sure(line, (0, len(line.text)))))
            continue
        if _is_corrections(line.text):
            correcting = True
            continue
        if line.kind == "note":
            continue
        if line.kind == "total" and (m := re.search(r"(?<=\d)[ .,:\-=/]+([A-Z0-9][A-Z0-9 .:]*)$", line.text.upper())) and _mode(m[1]):
            below.append((_mode(m[1]), _sure(line, m.span(1))))                         # "130 SEA" in one line
            line = Written(line.kind, line.text[:m.start()], line.confidence[:m.start()])
        if line.kind == "total" and not (correcting and re.search(r"\d *[X×*N] *\d", line.text.upper())):
            totals.append((_total(line.text), _sure(line, (0, len(line.text)))))
            continue
        above = "" if correcting or not sheet.rows else sheet.rows[-1].size
        row, way = parse_line(line.text, above, sheet.rows[-1].last + 1 if sheet.rows else 1)
        sure = {name: _sure(line, span) for name, span in way.spans.items()} if way else {}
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
    if correcting and not corrected:
        _doubt(sheet.doubts, CORRECTIONS)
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
