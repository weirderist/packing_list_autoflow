"""How many wrong readings would the checks let through? Changes one digit at a time in the answer key and counts what is missed."""
from __future__ import annotations

import copy
from collections import Counter

from packflow.checks import check
from tools.truth import load


def variants(value: str):
    for i, ch in enumerate(value):
        for d in "0123456789":
            if d != ch:
                yield value[:i] + d + value[i + 1:]


def main() -> None:
    tried, missed, examples = Counter(), Counter(), []
    for name, sheet in load().items():
        if check(sheet):
            continue
        for i, row in enumerate(sheet.rows):
            for fld in ("first", "last", "cartons", "pieces", "total", "gross", "net", "size"):
                text = f"{getattr(row, fld) // 100}" if fld in ("gross", "net") else str(getattr(row, fld))
                for new in variants(text):
                    if not new.replace("/", "").isdigit():
                        continue
                    bad = copy.copy(sheet); bad.rows = [copy.copy(r) for r in sheet.rows]
                    if fld == "size":            # ditto lines repeat the size, so they change with it
                        for r in bad.rows[i:]:
                            if r.size != row.size:
                                break
                            r.size = new
                        if i and sheet.rows[i - 1].size == row.size:
                            continue
                    else:
                        setattr(bad.rows[i], fld, int(new) * (100 if fld in ("gross", "net") else 1))
                    tried[fld] += 1
                    if not check(bad):
                        missed[fld] += 1
                        if fld in ("gross", "net") and len(examples) < 6:
                            examples.append((name, row.first, fld, text, new))
    for fld in tried:
        print(f"{fld:8} tried {tried[fld]:6}  missed {missed[fld]:5}  {100 * missed[fld] / tried[fld]:.2f}%")
    print(examples)


if __name__ == "__main__":
    main()
