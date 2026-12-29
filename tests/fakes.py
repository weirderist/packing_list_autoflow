"""A made-up reader and ERP. The photo's text says what happens to it: b"JPG order what"."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

from packflow import engine
from packflow.erp.driver import SIZES
from packflow.known import Entry, Known, compare
from packflow.older import no_login_try
from packflow.reader import ReaderError
from packflow.sheet import BLANK, MISSED, PRINTED, Row, Sheet

HEAD = b"\xff\xd8\xff "


def good(order: str) -> Sheet:
    rows = [Row(1, 3, "44/46", 3, 20, 60, 6000, 5000), Row(4, 4, "48/50", 1, 30, 30, 9000, 8000)]
    return Sheet("T10-ABC-DEMO-100", order, "100200", "BLUE", "SEA", 90, rows)


def chrome(play, folder, **options):
    """The PC's Chrome for a test, in a prepared folder. Never play.chromium.launch(): its new folder costs one failed Windows login each time (older.no_login_try)."""
    return play.chromium.launch_persistent_context(str(no_login_try(Path(folder) / "chrome")), channel="chrome", headless=True, **options)


class NoPrint(Exception):
    pass


class StopBatch(Exception):
    passing = False


class World:
    """What the fakes saw, and gates that hold them where a test wants."""
    def __init__(self):
        self.saved, self.practised, self.sessions = [], [], []
        self.gates = {}                 # (place, order) -> Event the fake waits for
        self.reached = set()
        self.login_fails = ""
        self.tries = 0                  # how often the ERP was opened
        self.login_busy = False         # the reason goes away by itself
        self.no_reader = ""             # why the reader itself cannot work
        self.loaded = 0
        self.typed = []                 # every sheet that reached the ERP, with what the person had confirmed
        self.asks = ()                  # what the ERP part finds unusual
        self.refuses = []               # why it refuses the next sheets, without a question
        self.known = None               # the ERP's orders and entries; None: this ERP has no lists
        self.copied = 0                 # how often the lists were copied
        self.colours = 1                # of every order
        self.supplier = ""              # under whose name the ERP lists what was saved
        self.looked_up = []
        self.nothing_left = set()       # orders for which the ERP takes no packing list any more
        self.moves = []                 # what became of the ERP's windows: put aside, taken back, closed
        self.signed_in = 0              # how often before a sheet was there
        self.window_gone = False        # somebody closed it while it was aside
        self.prints = False             # this ERP gives the page for the printer
        self.printed = []               # what was asked for: number, order, pieces, and in whose window
        self.no_print = None            # what printout() raises
        self.unproven = False           # the order does not prove a size that is not clear

    def hold(self, place, order):
        self.gates[place, order] = threading.Event()
        return self.gates[place, order]

    def _at(self, place, order):
        self.reached.add((place, order))
        if (place, order) in self.gates:
            assert self.gates[place, order].wait(10)

    def read_photo(self, path, orders=None):
        order, _, what = path.read_bytes()[len(HEAD):].decode().partition(" ")
        self._at("read", order)
        if self.no_reader:
            raise ReaderError(self.no_reader)
        if what == "crash":
            raise RuntimeError("reader broke")
        if what == "blurred":
            return SimpleNamespace(sheet=None, retake="The photo is blurred. Take it again from closer.", page=None, row_boxes=[])
        sheet = good(order)
        if what == "strange":
            sheet.rows = [Row(i, i, "44/46", 1, 20, 20, 6000, 5000, ["size"]) for i in (1, 2, 3)]
        if what == "wrong":
            sheet.rows[1].net = 7400
        if what == "unclear":
            sheet.rows[1].doubts = ["net weight", "gross weight"]
        if what == "sizes":                        # a size and a weight are not clear
            sheet.rows[0].doubts, sheet.rows[1].doubts = ["size"], ["net weight", "gross weight"]
        if what in ("blank", "fourteen"):           # paper without lines, or a lined one with as many carton lines
            sheet.rows = [Row(i, i, "44/46", 1, 20, 20, 6000, 5000) for i in range(1, 15)]
            sheet.rows[3].doubts, sheet.total, sheet.box = ["net weight"], 280, "40x30x40, 40x30x20"
            sheet.doubts = [BLANK] if what == "blank" else ["order number", "style"]
        if what == "odd":                           # nothing unclear, but one weight that is not usual
            sheet.rows, sheet.total = [Row(1, 3, "44/46", 3, 20, 60, 6000, 5000), Row(4, 4, "44/46", 1, 6, 6, 3000, 2000)], 66
        if what == "printed":                       # a printed form, one line of it is not clear
            sheet.doubts, sheet.rows[1].doubts = [PRINTED], ["net weight"]
        if what == "weak":                          # six of fourteen lines are not clear
            sheet.rows = [Row(i, i, "44/46", 1, 20, 20, 6000, 5000, ["net weight"] if i % 2 == 0 and i < 13 else []) for i in range(1, 15)]
            sheet.total, sheet.box = 280, "40x30x40, 40x30x20"
        if what == "lost":                          # writing below the table that is no line the reader found
            sheet.doubts = ["page total", f"{MISSED}{sheet.rows[-1].last}"]
        if what == "short":                         # an order number with 6 digits: the reader never takes it as clear
            sheet.doubts = ["order number"]
        if what == "saysnothing":                                           # neither SEA nor AIR stands on the paper
            sheet.ship = ""
        if what == "noship":                                                # something stands there that nobody can read
            sheet.doubts = [*sheet.doubts, "ship mode"]
            sheet.ship = ""
        return SimpleNamespace(sheet=sheet, retake=None, page=path, row_boxes=[(10, 20, 300, 40), (10, 70, 300, 40)])

    def session(self, chosen, hidden=False):
        world = self

        class Session:
            def __enter__(self):
                world.tries += 1
                if world.login_fails:
                    stop = StopBatch(world.login_fails)
                    stop.passing = world.login_busy
                    raise stop
                world.sessions.append(threading.get_ident())
                return self

            def __exit__(self, *exc):
                assert threading.get_ident() == world.sessions[-1]
                world.moves.append("closed")

            def sign_in(self):
                world.signed_in += 1

            def aside(self):
                world.moves.append("aside")

            def back(self):
                world.moves.append("back")
                return not world.window_gone

            def known(self):
                world.copied += 1
                if world.known == "broken":
                    raise RuntimeError("the list did not load")
                return world.known

            def look_up(self, sheet, known=None):
                world.looked_up.append(sheet.order)
                if sheet.order in world.nothing_left:
                    return SimpleNamespace(state="blocked", reason="The ERP has nothing left to pack")
                if world.colours > 1 or sheet.order not in world.known.entries:
                    return None
                own, text = compare(sheet, world.known.entries[sheet.order])
                return SimpleNamespace(state="already" if own else "skipped", reason=text)

            def printout(self, no, order, pieces):
                world._at("print", order)
                world.printed.append((no, order, pieces, "practice" if chosen.practice else "own" if hidden else "batch"))
                if world.no_print:
                    raise world.no_print
                return f"<!doctype html><title>{no}</title><table><tr><td>INSPECTION {order}</td><td>{pieces}</td><td>copy {len(world.printed)}</td></tr></table>"

            def enter(self, sheet, saving=None, confirmed=(), known=None):
                world._at("type", sheet.order)
                if sheet.order == "100000666":
                    raise RuntimeError(f"broke before the save, typed {chosen.password}")
                world.typed.append((sheet, list(confirmed)))
                if world.refuses:
                    return SimpleNamespace(state="skipped", reason=world.refuses.pop(0), erp_no="", questions=())
                if world.unproven and any("size" in r.doubts for r in sheet.rows):
                    return SimpleNamespace(state="skipped", reason=SIZES, erp_no="", questions=())
                asks = tuple(t for t in world.asks if t not in confirmed)
                if asks:
                    return SimpleNamespace(state="skipped", reason="; ".join(asks), erp_no="", questions=asks)
                if chosen.practice:
                    world.practised.append(sheet.order)
                    return SimpleNamespace(state="practised", reason="Everything fitted", erp_no="", questions=())
                saving()
                world._at("save", sheet.order)
                if sheet.order == "100000777":
                    raise RuntimeError(f"broke in the save, typed {chosen.password}")
                if sheet.order == "100000888":
                    raise StopBatch(f"The ERP refused {chosen.password}")
                world.saved.append(sheet.order)
                return SimpleNamespace(state="entered", reason="", erp_no=f"PK-{len(world.saved)}", questions=(), supplier=world.supplier)
        return Session()

    def parts(self):
        return engine.Parts(self.read_photo, self.session, StopBatch, self.load_models, lists_orders=self.known is not None,
                            no_print=NoPrint, prints=(lambda chosen: self.session(chosen, hidden=True)) if self.prints else None)

    def load_models(self):
        if self.no_reader:
            raise ReaderError(self.no_reader)
        self.loaded += 1


def lists(orders: str, **entries) -> Known:
    """lists("100000001 100000002", x100000001=90): two orders, and one of them is entered with 90 pieces."""
    return Known({n: ["T10-ABC-DEMO-100"] for n in orders.split()}, {k[1:]: [Entry("PK-77", "T10-ABC-DEMO-100", n)] for k, n in entries.items()})


def until(test, seconds=8):
    end = time.monotonic() + seconds
    while not (got := test()):
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.01)
    return got
