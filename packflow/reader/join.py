"""Two independent readings of one page -> one Sheet. What they do not agree on, or are not sure of, is a doubt."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy

from ..sheet import Row, Sheet, same_style
from .parse import FIELDS, HEAD, LINE, LINES, NAMES, TOTAL, Parsed, _doubt, distance

LIMIT = 0.80        # below this a sign counts as not read. To be set again when the real recognisers are measured.
NO_SECOND = "second reading"
NEAR, CLEARER = 6.0, 3.0    # nats: how badly an order of the ERP may fit the ink, and how much worse every other order has to fit
Orders = Mapping[str, Sequence[str]]        # what the ERP knows: order number -> its styles


def listed_order(readings: Sequence[Parsed], orders: Orders) -> str:
    """The one order of the ERP that each reader finds on its own in the ink, and whose style is on the sheet too; or "".
    Half of the ERP's orders have a neighbour that differs by one digit, so neither the list nor the style is enough alone. On 50 real sheets this
    settled 14 of 22 unclear numbers and none wrongly, also when the true order was taken out of the list."""
    found = set()
    for r in readings:
        known = sorted((cost, number) for number, cost in r.orders.items() if number in orders)
        if not known or known[0][0] > NEAR or min([r.orders_end] + [cost for cost, _ in known[1:]]) - known[0][0] < CLEARER:
            return ""
        found.add(known[0][1])
    number = found.pop() if len(found) == 1 and len(readings) > 1 else ""
    return number if number and any(same_style(r.sheet.style, style) for r in readings for style in orders[number]) else ""


def join(readings: Sequence[Parsed], limit: float = LIMIT, development: bool = False, orders: Orders | None = None) -> Sheet:
    """The first two readings joined. A single reading is good for nothing but development: every value becomes a doubt.
    `orders`: with them an order number that is not clear by itself may still be settled."""
    if not readings:
        raise ValueError("no reading")
    if len(readings) == 1:
        a = b = readings[0]
    else:
        a, b = readings[0], readings[1]
    one, two = a.sheet, b.sheet
    out = Sheet(ship=one.ship, box=one.box, total=one.total, order=one.order, article=one.article, doubts=[*one.doubts])
    for name in two.doubts:
        _doubt(out.doubts, name)
    if len(readings) == 1 and not development:
        _doubt(out.doubts, NO_SECOND)

    sure = lambda p, name: p.head.get(name, 0.0)
    for name in ("order", "article", "ship", "box"):
        x, y = getattr(one, name), getattr(two, name)
        if x != y:
            _doubt(out.doubts, HEAD[name])
        elif x and min(sure(a, name), sure(b, name)) < limit:
            _doubt(out.doubts, HEAD[name])
    if orders and HEAD["order"] in out.doubts and (number := listed_order(readings[:2], orders)):
        out.order = number
        out.doubts.remove(HEAD["order"])
    if one.total != two.total or a.mended_total and b.mended_total or one.total is not None and min(sure(a, "total"), sure(b, "total")) < limit:
        _doubt(out.doubts, TOTAL)
    for name in ("style", "colour"):
        x, y = getattr(one, name), getattr(two, name)
        setattr(out, name, x if sure(a, name) >= sure(b, name) else y)
        if distance(x, y) > max(len(x), len(y)) // 4:
            _doubt(out.doubts, HEAD[name])

    if a.sources != b.sources:
        _doubt(out.doubts, LINES)
        out.rows = deepcopy(one.rows)
        return out
    single = len(readings) == 1 and not development
    out.rows = [_row(*pair, limit, single) for pair in zip(one.rows, two.rows, a.sure, b.sure)]
    for row, x, y in zip(out.rows, a.mended, b.mended):         # both read something that breaks the rules: then it is on the paper, and no misreading
        for f in FIELDS if LINE not in row.doubts else ():
            if f in x & y:
                _doubt(row.doubts, NAMES[f])
    return out


def _row(x: Row, y: Row, sure_x: dict[str, float], sure_y: dict[str, float], limit: float, single: bool) -> Row:
    keep = y if LINE in x.doubts and LINE not in y.doubts else x
    row = Row(*(getattr(keep, f) for f in FIELDS), [*x.doubts])
    for name in y.doubts:
        _doubt(row.doubts, name)
    if LINE in row.doubts:
        return row
    for f in FIELDS:
        if single or getattr(x, f) != getattr(y, f) or min(sure_x.get(f, 0.0), sure_y.get(f, 0.0)) < limit:
            _doubt(row.doubts, NAMES[f])
    return row
