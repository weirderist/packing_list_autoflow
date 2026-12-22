"""One sheet into the real ERP while the owner watches:  python -m tools.enter_sheet today [PERCENT]

The sheet is written in data/samples/today.txt in the form of the answer key (or is one of the answer key, for example s23). The program opens the
browser, signs in with the login from its Settings, types everything and then waits. It saves only when SAVE is typed in this window.
PERCENT is how far packed may differ from ordered, for this one entry only; without it the limit from Settings counts.
Pictures of the form before and after go to data/erp_pages/first_save (private).
"""
from __future__ import annotations

import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from packflow import settings
from packflow.checks import cartons_of, kg
from packflow.engine import for_erp
from packflow.erp import ErpSettings, Session, StopBatch
from packflow.erp.driver import Outcome
from packflow.sheet import Sheet
from tools import truth

ROOT = Path(__file__).resolve().parent.parent
QUESTION = "\nThe form in the browser is filled in. Compare it with the paper.\nType SAVE and press Enter to save it. Only Enter leaves without saving: "


class NotNow(Exception):
    pass


def enter(sheet: Sheet, erp: ErpSettings, out: Path, ask: Callable[[str], str] = input, headless: bool = False) -> Outcome:
    out.mkdir(parents=True, exist_ok=True)
    with Session(erp, practice=False, headless=headless) as session:
        def wait_for_yes() -> None:
            session.page.screenshot(path=out / "1_before.png")
            if ask(QUESTION).strip() != "SAVE":
                raise NotNow
        try:
            got = session.enter(sheet, saving=wait_for_yes)
        except NotNow:
            return Outcome("skipped", "Left without saving")
        session.page.screenshot(path=out / "2_after.png")
        (out / "answer.txt").write_text(f"{got}\nstatus and message: {session.answer}\n", "utf-8")
        return got


def show(sheet: Sheet) -> None:
    print(f"\nOrder {sheet.order}   style {sheet.style}   ship mode {sheet.ship or '(from Settings)'}   {sheet.total} pieces\n")
    for r in sheet.rows:
        print(f"  {cartons_of(r):18} size {r.size:8} {r.cartons:3} x {r.pieces:3} = {r.total:5}   gross {kg(r.gross):>7}   net {kg(r.net):>7}")


def main() -> int:
    if not 2 <= len(sys.argv) <= 3 or not all(a.isdigit() and int(a) <= 50 for a in sys.argv[2:]):
        sys.exit(__doc__)
    name = sys.argv[1]
    today = ROOT / "data/samples/today.txt"
    sheets = truth.load(ROOT / truth.KEY) | (truth.load(today) if today.exists() else {})
    if name not in sheets:
        sys.exit(f"There is no sheet called {name}")
    chosen = settings.load()
    if chosen.missing():
        sys.exit(f"Fill in the {' and the '.join(chosen.missing())} in the program's Settings first (python -m packflow)")
    show(sheets[name])
    login = for_erp(ErpSettings, chosen)
    if len(sys.argv) == 3:
        print(f"For this entry packed may differ from ordered by {sys.argv[2]}% per size (Settings: {login.difference_percent}%). Compare the sizes yourself.\n")
        login = replace(login, difference_percent=int(sys.argv[2]))
    out = ROOT / "data/erp_pages/first_save" / time.strftime("%Y%m%d_%H%M%S")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:      # not the program's own, which may be open
        try:
            got = enter(sheets[name], replace(login, profile_dir=Path(profile)), out)
        except StopBatch as no:
            print(f"\nStopped: {no}")
            return 1
    print(f"\n{got.state.upper()}  {got.erp_no}  {got.reason}")
    return 0 if got.state == "entered" else 1


if __name__ == "__main__":
    sys.exit(main())
