"""A person puts right what the reader could not read or the writer got wrong. The page sends the whole table as text; the rules are the same as
for a sheet that was read. A person can answer for what can be seen by looking into the carton. For a sum, a carton number or a box that breaks a rule there is
only "Enter anyway": one click, no question, as long as everything that the ERP needs is there (owner, 26 Dec 2026)."""
from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType

from . import checks
from .known import sure_number, twins
from .sheet import BLANK, PRINTED, TURNED, Problem, Row, Sheet
from .store import to_sheet

TOP = ("order", "style", "article", "colour", "ship", "box")
ABOUT_LINES = ("carton lines", "second reading", "corrections", BLANK, PRINTED, TURNED)  # doubts that concern every line
ERP_KNOWS = {"style": "style", "colour": "colour", "article number": "article"}   # doubts of the heading that the ERP answers -> the value they are about
UNREAD_COLOUR = "The colour on the sheet could not be read clearly"     # what the ERP part says when the order has several colours
ROWS = 300


def _to_ask(record: dict, sheet: Sheet) -> list[str]:
    """The unclear entries of the heading that only a person can settle. The order number leads to the style in the ERP, and to the colour when there is one:
    checks.check() does not ask about them either. Without 9 digits in the number the style must match exactly, so it is asked."""
    needed = {"style": not sheet.style or len(sheet.order) != 9, "colour": any(UNREAD_COLOUR in p["text"] for p in record.get("problems") or ()), "article number": False}
    needed[checks.SHIP_DOUBT] = bool(sheet.ship)                        # without a value the person has to choose one, and that says enough
    return [d for d in sheet.doubts if d not in ABOUT_LINES and d != checks.ONE_ORDER and needed.get(d, True)]


def sizes_for_erp(record: dict) -> set[int]:
    """Lines of which only the size is open, on a sheet that has another question too. Nobody has to answer these: once the others are answered the sheet goes to the ERP, and its order
    proves the sizes (plan.sizes_proven) or not. Only then a person is asked, and also when nothing else is open: then the ERP has said that it does not prove them."""
    sheet = to_sheet(record) if record["sheet"] else Sheet()
    sizes = {i for i, r in enumerate(sheet.rows) if r.doubts == ["size"] and checks.size_numbers(r.size)}
    if not sizes or whole(record) or not sure_number(sheet):
        return set()
    other = any(p["row"] not in sizes for p in record["problems"]) or _to_ask(record, sheet) or any(r.doubts for i, r in enumerate(sheet.rows) if i not in sizes)
    return sizes if other else set()


def order_for_erp(record: dict) -> bool:
    """The same for the order number, when only one order of the ERP comes near it: once the other questions are answered, the pieces of that order prove it (plan.order_proven) or not."""
    sheet = to_sheet(record) if record["sheet"] else Sheet()
    if not {checks.ORDER_DOUBT, checks.ONE_ORDER} <= {*sheet.doubts} or whole(record):
        return False
    return any(p["text"] != checks.ORDER_OPEN for p in record["problems"]) or any(r.doubts for r in sheet.rows) or _to_ask(record, sheet) != [checks.ORDER_DOUBT]


def as_form(record: dict) -> dict:
    """What the reader found, as text for the page. An unclear line has to be ticked by the person before it counts."""
    if not record["sheet"]:
        return {"rows": [], "total": "", "unclear": [], "confirmed": [], "seen": False, "every": "", **dict.fromkeys(TOP, "")}
    sheet = to_sheet(record)
    # A printed form needs no tick on each line: its unclear lines are asked, then the whole table is compared once, see whole().
    every = "" if not ({*ABOUT_LINES} - {PRINTED, TURNED}) & {*sheet.doubts} else "blank" if BLANK in sheet.doubts else "unsure"
    kg = lambda grams: checks.kg(grams) if grams else ""
    later = sizes_for_erp(record)
    rows = [{"first": str(r.first), "last": str(r.last), "size": r.size, "pieces": str(r.pieces or ""), "net": kg(r.net), "gross": kg(r.gross),
             "doubts": [] if i in later else r.doubts, "unclear": bool(every or r.doubts) and i not in later, "seen": False, "line": i} for i, r in enumerate(sheet.rows)]
    return {**({k: getattr(sheet, k) for k in TOP}), "ship": checks.ship_of(sheet), "total": "" if sheet.total is None else str(sheet.total), "rows": rows,
                                                  "unclear": [d for d in _to_ask(record, sheet) if d != checks.ORDER_DOUBT or not order_for_erp(record)], "seen": False, "every": every,
                                                  "confirmed": record["confirmed"]}


def judge(record: dict, form: dict, orders: Mapping[str, list[str]] = MappingProxyType({})) -> tuple[Sheet | None, dict]:
    """The sheet, or None while something is wrong, and what the page shows: problems, line totals and sums. `orders`: what the ERP knows."""
    anyway = form.get("anyway") is True
    if anyway:                                                          # one click for everything: what is in the table is entered when it is complete
        form = {**form, "seen": True, "rows": [{**row, "seen": True} for row in form["rows"]]}
    sheet, problems = _read(form)
    said = {str(t) for t in form.get("confirmed", [])}
    if record["sheet"]:
        old = to_sheet(record)
        sheet.by_box = _renamed(old.by_box, sheet.box)
        # Nobody was asked about these. They stay unclear for the ERP part, which asks when the order has several colours.
        asked = {str(d) for d in form.get("unclear") or []} if form.get("seen") else set()
        sheet.doubts = [d for d in old.doubts if d in ERP_KNOWS and d not in asked and getattr(sheet, ERP_KNOWS[d]) == _text(vars(old), ERP_KNOWS[d])]
    same = _same_colour(record, sheet)
    if anyway:
        said |= {p.text for p in same}
    if same and same[0].text in said:                                                       # yes: from here on it is the ERP's spelling
        sheet.colour, sheet.doubts = checks.SAME_COLOUR.fullmatch(same[0].text)[2], [d for d in sheet.doubts if d != "colour"]
    before = {(r.first, r.last, r.gross, r.net): r.firm for r in old.rows} if record["sheet"] else {}
    for r in sheet.rows:                                                                    # a weight that a person typed is asked when it is unusual: it may be a slip of the keys
        r.firm = before.get((r.first, r.last, r.gross, r.net), False)
    by_weight = ""
    # Also when the person typed one of the usual boxes: with 40x30x40 for cartons of 1.000 and 0.700 kg "Enter anyway" was refused three times, although only one size fits the other weight (2 January 2027)
    usual = {*(checks.box_sizes(sheet.box) or [])} <= {*checks.BOXES.values()}
    if not problems and anyway and record["sheet"] and (usual or sheet.box == old.box and "box size" in old.doubts) and (by_weight := checks.box_by_weight(sheet)):
        sheet.box = by_weight
    if not problems:
        problems = same + checks.check(sheet)
        if not sheet.ship:
            problems.insert(0, Problem("ship", "Choose Sea or Air"))
        problems += checks.too_heavy(sheet) + _twins(record, sheet, orders) + _against_paper(record, form, sheet) + _asked_by_erp(record, sheet)
    if form.get("unclear") and not form.get("seen"):
        problems.insert(0, Problem("look", "Compare the top of the page with the paper, then tick it"))
    for i, row in enumerate(form["rows"]):
        if row.get("unclear") and not row.get("seen"):
            problems.append(Problem("look" if row.get("doubts") else "compare", f"{_name(row, i)}: compare this line with the paper, then tick it", i))
    if anyway:
        said |= {checks.answer_to(p, sheet) for p in problems if checks.IN_ERP not in p.text}
    left = checks.unanswered(problems, said, sheet)
    if not left and (never := checks.impossible(sheet)):
        problems, left = problems + never, never
    answer = {id(p): checks.answer_to(p, sheet) for p in problems}
    shown = [{"code": p.code, "text": p.text, "row": p.row, "confirm": p.code in checks.CONFIRM, "confirmed": p not in left, "answer": answer[id(p)]} for p in problems]
    rows = sheet.rows
    if not left and not anyway:
        for i in sizes_for_erp(record):                                 # nobody was asked about these
            for row, typed in zip(rows, form["rows"]):
                if typed.get("line") == i and row.size == old.rows[i].size:
                    row.doubts = ["size"]
    if not left and record["sheet"] and sheet.order == old.order and order_for_erp(record):               # nor about this one, and that holds for "Enter anyway" too
        sheet.doubts += [checks.ORDER_DOUBT, checks.ONE_ORDER]
    sums = {"cartons": sum(r.cartons for r in rows), "pieces": sum(r.total for r in rows),
            "net": checks.kg(sum(r.net * r.cartons for r in rows)), "gross": checks.kg(sum(r.gross * r.cartons for r in rows))}
    lines = [f"{r.cartons} x {r.pieces} = {r.total}" if r.cartons > 0 and r.pieces else "" for r in rows]
    return None if left else sheet, {"ok": not left, "problems": shown, "sums": sums, "lines": lines,
                                     "confirmed": [t for t in record["confirmed"] if t.startswith(checks.NEW_LIST)] + [t for t in answer.values() if t and t in said] + [checks.FORCED + f"box size {by_weight}, as the weights say"] * bool(by_weight and not left) + [checks.NO_QUESTIONS] * (anyway and not left), "anyway": _anyway(sheet, left), "whole": whole(record),
                                     "colour": sheet.colour if same and same[0].text in said else ""}


def _renamed(by_box: dict[str, int], box: str) -> dict[str, int]:
    """How many cartons of each size the paper says, after a person has put a size right. The reader saw 60x30x44, the person wrote 60x30x40, and the question about 17 cartons of 60x30x44 stayed,
    whatever they answered (30 December 2026)."""
    sizes, out = [checks.box_text([size]) for size in checks.box_sizes(box) or []], {}
    for size, n in by_box.items():
        off = sorted((sum(x != y for x, y in zip(size, new)), new) for new in sizes if new not in by_box and len(new) == len(size))
        nearest = size not in sizes and off and off[0][0] <= 2 and (len(off) == 1 or off[0][0] < off[1][0])
        out[off[0][1] if nearest else size] = n
    return out


def whole(record: dict) -> bool:
    """Does a person compare the whole sheet once, after the questions? Only when the sheet is weak as a whole: something is unclear about every line, or so many lines
    were open that the clear ones are worth less too. Else the sheet goes to the ERP after the last answer."""
    if not record["sheet"] or record["by_hand"]:
        return True                                                     # typed by a person, or corrected before: they see what they send
    sheet = to_sheet(record)
    asked = {i for i, r in enumerate(sheet.rows) if r.doubts} | {p["row"] for p in record["problems"] if p["row"] is not None}
    if any(p["code"] == "box_count" for p in record["problems"]):       # the paper counts other boxes than the lines: a line may be missing
        return True
    return bool({*ABOUT_LINES} & {*sheet.doubts}) or checks.too_many(len(asked), len(sheet.rows))


def _anyway(sheet: Sheet, left: list[Problem]) -> dict:
    """What "Enter anyway" would say: `first`, what the ERP needs and the table does not have, and `over`, the rules of this program that are overruled. Nothing else is asked (owner, 26 Dec 2026),
    except whether an entry that is already in the ERP is this packing list."""
    own = lambda p: checks.IN_ERP in p.text
    over = [p for p in left if checks.answer_to(p, sheet) and not own(p)]
    first = [p.text for p in left if p not in over and p.code not in ("look", "compare")]
    if not any(p.code == "typed" for p in left):
        first += [p.text for p in checks.impossible(sheet) if p.text not in first]
    boxes = [f"Boxes in the ERP: {checks.boxes_as_text(sheet)}"] if over else []
    return {"first": first, "over": [p.text for p in over] + boxes, "answers": [checks.answer_to(p, sheet) for p in over]}


def _against_paper(record: dict, form: dict, sheet: Sheet) -> list[Problem]:
    """The table shows no line totals of the paper, so a line that contradicted itself there stays a question until its numbers change."""
    if record["by_hand"] or not record["sheet"]:
        return []
    old, out = to_sheet(record).rows, []
    for i, (row, new) in enumerate(zip(form["rows"], sheet.rows)):
        line = _line(row, len(old))
        if line is not None and (old[line].first, old[line].last, old[line].pieces) == (new.first, new.last, new.pieces):
            out += [Problem("paper", p["text"], i) for p in record["problems"] if p["row"] == line and p["code"] in ("product", "carton_count")]
    return out


def _line(row: dict, lines: int) -> int | None:
    """Which line of the photo this row came from."""
    line = row.get("line")
    return line if type(line) is int and 0 <= line < lines else None


def boxes(record: dict, form: dict) -> list:
    """Where the corrected lines are in the photo. A line that the person added has no place."""
    known = [_line(row, len(record["boxes"])) for row in form["rows"]]
    return [None if line is None else record["boxes"][line] for line in known]


def _same_colour(record: dict, sheet: Sheet) -> list[Problem]:
    """The ERP part found a colour that is spelled nearly like the one on the sheet. The question stays, also after the yes, until another colour is typed."""
    for text in dict.fromkeys([*record["confirmed"], *(p["text"] for p in record["problems"])]):
        if (m := checks.SAME_COLOUR.fullmatch(text)) and (m[1], m[3]) == (sheet.colour, sheet.order):
            return [Problem("same_colour", text)]
    return []


def _twins(record: dict, sheet: Sheet, orders: Mapping[str, list[str]]) -> list[Problem]:
    """Other orders of the same style. What the ERP part asked comes first: its list is the newest, and only an answer to exactly that text lets the sheet pass."""
    asked = [t for t in [*(p["text"] for p in record["problems"]), twins(sheet, orders), *record["confirmed"]] if (m := checks.TWIN.fullmatch(t)) and m[1] == sheet.order and t.endswith((f"say {sheet.order}?", f"say {sheet.style}?"))]
    return [Problem("order_twin", asked[0])] if asked else []


def _asked_by_erp(record: dict, sheet: Sheet) -> list[Problem]:
    """What the ERP part found: other pieces ordered than packed, or an entry that may be another colour. It stays a question until it is
    answered or the numbers that it is about change. An answer given before stays too, or the ERP part would ask it again."""
    out = []
    for text in dict.fromkeys([*record["confirmed"], *(p["text"] for p in record["problems"] if p["code"] in ("quantity", "colour"))]):
        if found := re.match(r"Size (\S+): (\d+) packed", text):
            if sum(r.total for r in sheet.rows if checks.size_numbers(r.size) == checks.size_numbers(found[1])) == int(found[2]):
                out.append(Problem("quantity", text))
        elif text.startswith(f"All packing lists of order {sheet.order} together: "):
            if sum(r.total for r in sheet.rows) == sum(r.total for r in to_sheet(record).rows):       # else the ERP part counts again
                out.append(Problem("quantity", text))
        elif text.startswith(f"The ERP has other names for the sizes of order {sheet.order}: "):
            if re.findall(r"[:,] (\S+) = ", text) == list(dict.fromkeys("/".join(map(str, checks.size_numbers(r.size))) for r in sheet.rows)):
                out.append(Problem("quantity", text))
        elif text.startswith(f"Order {sheet.order} ") and text.endswith(f" {sheet.colour}?"):
            out.append(Problem("colour", text))
    return out


def _name(row: dict, i: int) -> str:
    first, last = _text(row, "first"), _text(row, "last")
    return f"Line {i + 1}" if not first else f"Carton {first}" if last in ("", first) else f"Cartons {first} to {last}"


def _text(form: dict, key: str) -> str:
    return re.sub(r"\s+", " ", str(form.get(key) or "")).strip()[:80]


def _read(form: dict) -> tuple[Sheet, list[Problem]]:
    """The typed text as values. What cannot be a value is a problem of its own, and the other rules wait until it is put right."""
    wrong: list[Problem] = []
    if not isinstance(form.get("rows"), list) or len(form["rows"]) > ROWS:
        raise ValueError("rows")
    sheet = Sheet(**{k: _text(form, k) for k in TOP})
    sheet.order, sheet.ship = sheet.order.replace(" ", ""), sheet.ship.upper() if sheet.ship.upper() in ("SEA", "AIR") else ""
    if sheet.box:
        boxes = checks.box_sizes(sheet.box)
        if boxes is None:
            wrong.append(Problem("typed", "Box size: write length x width x height, for example 40x30x40, 40x30x20"))
        sheet.box = checks.box_text(boxes or [])
    total = _text(form, "total")
    sheet.total = int(total) if re.fullmatch(r"\d{1,6}", total, re.ASCII) else None
    if total and sheet.total is None:
        wrong.append(Problem("typed", "Page total: write a whole number"))
    size = ""
    for i, row in enumerate(form["rows"]):
        name = _name(row, i)
        bad = lambda what: wrong.append(Problem("typed", f"{name}: {what}", i))

        def number(key: str, what: str) -> int:
            text = _text(row, key)
            if not re.fullmatch(r"\d{1,4}", text, re.ASCII) or int(text) == 0:
                bad(f"write the {what}" if not text else f"the {what} must be a whole number")
                return 0
            return int(text)

        def grams(key: str) -> int:
            text = _text(row, key).replace(",", ".")
            if not re.fullmatch(r"\d{1,2}(\.\d{1,3})?", text, re.ASCII):
                bad(f"write the {key} weight" if not text else f"write the {key} weight in kg, for example 9.300")
                return 0
            whole, _, part = text.partition(".")
            if not (weight := int(whole) * 1000 + int(part.ljust(3, "0"))):
                bad(f"write the {key} weight in kg, for example 9.300")
            return weight

        first = number("first", "carton number")
        last = number("last", "last carton number") if _text(row, "last") else first
        if last < first:
            bad("the last carton number is smaller than the first")
        pieces, net, gross = number("pieces", "pieces in each carton"), grams("net"), grams("gross")
        written = _text(row, "size").replace(" ", "")
        size = size if written in ('"', "''") else written
        if not re.fullmatch(r"\d{1,3}(/\d{1,3})?", size, re.ASCII):
            bad("write the size, for example 44 or 44/46")
        cartons = max(last - first + 1, 0)
        sheet.rows.append(Row(first, last, size, cartons, pieces, cartons * pieces, gross, net))
    return sheet, wrong
