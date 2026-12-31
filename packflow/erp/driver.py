"""Drives the ERP in Chrome or Edge. One Session serves a whole batch and must stay in one thread.

SAVE is pressed at one place only (`_save`), at most once per sheet, and never in practice mode. On top of that every request
that would change something in the ERP goes through `_gate`: it lets one save through, and only if its content is the sheet.
"""
from __future__ import annotations

import html
import json
import logging
import math
import re
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import Error as BrowserError
from playwright.sync_api import sync_playwright

from ..checks import FROM_LIST, IN_ERP, NEW_LIST, NO_QUESTIONS, ORDER_DOUBT, cartons_of, check, impossible, only_order, only_sizes, same_colour, ship_of, too_heavy, unanswered
from ..known import HIDDEN, STRANGE_LIST, Entry, Known, by_style, compare, neighbour, not_found, style_of, twins
from ..older import no_login_try, no_old_windows_bar, own_browser, together
from ..sheet import Sheet, colour_key
from .plan import NOT_ORDERED, TYPED, colour_proven, colour_questions, colour_twice, lines_for, nearest_colour, only_colour, order_proven, orders_of, other_colour, other_names, our_colour, quantity_problems, same_style, sizes_proven, size_key, totals_for, wrong_in_request

TOOLS = (Path(__file__).with_name("page_tools.js")).read_text(encoding="utf-8")
LIST_PATH = "/JobPackingListMain/JobPackingListMainIndex"
ADD_PATH = "/JobPackingListAdd/"
log = logging.getLogger("packflow")
# The ERP says "Your Session has expired" in the same moment in which it goes to its login page. Such a message could not be answered any more, and the page stood still for ever
# behind it. So its messages never open a box: they come to us as a line of the console.
SAID = "packflow-said:"
NO_BOX = f"window.alert = text => console.info({SAID!r} + text);"
LIST = ["JobPackNo", "RefNo", "Quantity"]
PRINT = "JobPacking List PrintOut"                      # the window after Print in the list: options, and Submit
# No size of the paper: then the browser lets the person choose portrait or landscape, as the ERP's own page does. What is wider than the paper is made smaller by the browser.
PRINTED = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>%(no)s</title><style>@page{margin:10mm}html,body{margin:0;background:#fff}.paper{display:table;margin:0 auto;padding:0 6px 0 3px}
%(style)s</style></head><body><div class="paper">%(body)s</div></body></html>
'''
FOUND = ["Ref No", "Job No", "Balance"]
START = 120                      # seconds that the browser may take to start: on 28 December 2026 an old PC with Windows 7 needed 49 right after an update
VIEWPORT = {"width": 1500, "height": 850}
GRID = ["CTN From", "CTN To", "Size", "PCS/CTN", "NO CTN"]
IN_USE = re.compile(r"already\s+log", re.I)            # "User Already LogIn - ..., Do you want to Relogin ?"
IN_USE_TEXT = ("Failed to log in: someone else is using the same credentials. If nobody is, sign in to the ERP yourself once, log out there, "
               "and try again")
FAILED = re.compile(r"did not show|does not keep|calculates|could not be prepared|look different|lines for order|did not say|did not react")       # a step went wrong, not the sheet
DATA = ("document", "xhr", "fetch")                    # requests that bring what the ERP shows, not its pictures and colours
FRESH = 5                                              # seconds for which the list that was just read again after a save counts as new for the next sheet
SILENT = 1.5                                           # seconds after which a request without an answer counts as lost, when a step has waited in vain
BROKE = "The connection to the ERP broke off. Check the internet connection"
SIZES = "The size of a line could not be read clearly, and the order in the ERP does not prove it"
ORDER = "The order number could not be read clearly, and the order in the ERP does not prove it"
KINDS, ROUNDS = ("External", "Internal"), 2        # the two kinds of orders in the window "Add PackingList", and how often both are tried before an order counts as packed
LISTS = 4                       # so often LIST is pressed before an empty table is believed; each time a second longer
CAME_NOT = re.compile(r"nothing left to pack|does not offer")               # reasons that an answer which got lost gives too
TAKEN = "The ERP signed this program out, because somebody signed in with the same login on another PC. Nothing was saved"
CLOSED = "The ERP window was closed. No sheet is lost. Press Resume to go on"
# Says what this window is, so that nobody closes it. It cannot be clicked, and it is hidden from everything that looks for words on the page.
# The ERP keeps the filters of its lists in the browser, the text in the Search box and the To Date too, and puts them back when the page opens again. In our own browser that hid every entry but those of
# the order saved last, and all that came after that day: 249 orders with entries looked like one, and nothing that had just been saved was found (30 and 31 December 2026).
FORGET = """try { for (const key of Object.keys(localStorage)) if (key.startsWith("AxonAF_")) localStorage.removeItem(key); } catch (e) {}"""
LABEL = """if (window.top === window) addEventListener("DOMContentLoaded", () => {
    const e = document.createElement("packflow-label");
    e.style.cssText = "position:fixed;left:0;bottom:0;z-index:2147483647;pointer-events:none";
    const text = e.attachShadow({mode: "closed"}).appendChild(document.createElement("div"));
    text.style.cssText = "background:#1d3b53;color:#fff;font:600 15px 'Segoe UI',sans-serif;padding:8px 16px";
    text.textContent = %s;
    document.documentElement.append(e);
})"""
CHANGES = re.compile(r"/(Save|Update|Delete)JobPackingList\b", re.I)      # requests that change something in the ERP


@dataclass(frozen=True)
class ErpSettings:
    address: str
    login: str                       # "supplier" or "master"
    user: str
    password: str = field(repr=False)
    browser: str = "chrome"          # "chrome" or "msedge"
    difference_percent: int = 10     # packed against ordered, per size
    profile_dir: Path = Path("erp_profile")


@dataclass(frozen=True)
class Outcome:
    state: str                       # "entered", "practised", "skipped", "unsure", "already" (in the ERP) or "no_order" (not in the ERP)
    reason: str = ""
    erp_no: str = ""
    questions: tuple[str, ...] = ()  # unusual, but a person may confirm exactly these
    supplier: str = ""               # whose list it is in the ERP: another supplier's login does not show it


class StopBatch(Exception):
    """The batch cannot go on. Only a person can put it right, unless it is `passing`: then it is worth trying again later.
    `broke`: the line to the ERP broke in the middle of the work, so what the page shows then says nothing about the sheet; `seen`: what it showed.
    `at_login`: it broke while signing in, so a wrong password would look the same."""
    def __init__(self, text: str, passing: bool = False, broke: bool = False, seen: str = "", at_login: bool = False):
        super().__init__(text)
        self.passing, self.broke, self.seen, self.at_login = passing, broke, seen, at_login


class SkipSheet(Exception):
    """This sheet cannot be entered. Nothing was saved."""
    known = False                    # it is about an entry of the same order that the ERP has already
    def __init__(self, text: str, questions: Sequence[str] = (), state: str = "skipped"):
        super().__init__(text)
        self.questions, self.state = tuple(questions), state


def _number(text: str) -> Decimal | None:
    try:
        return Decimal(text.replace(",", "").strip())
    except InvalidOperation:
        return None


REFERENCE, OWN_NUMBER, AMOUNT = re.compile(r"\d{5,}\W"), re.compile(r"\S*IPL\S*-\d{3,}"), re.compile(r"[\d,]+\.\d+")


def list_rows(head: Sequence[str], rows: Sequence[Sequence[str]]) -> list[dict[str, str]]:
    """The lines of the ERP's list by the names of its columns. On 30 December 2026 the list could not be understood for some hours: 249 entries looked like one, nothing that had been
    saved was found, and no order seemed to be entered already. Nobody saw why. When no references stand under REFNO, the columns are known by what stands in them, if that leaves no doubt."""
    out = [dict(zip(head, r)) for r in rows]
    if understood(out):
        return out
    most = lambda what: [c for c in range(min(map(len, rows))) if sum(bool(what.match(r[c])) for r in rows) >= 0.9 * len(rows)]
    ref, no, amount = most(REFERENCE), most(OWN_NUMBER), most(AMOUNT)
    if not len(ref) == len(no) == len(amount) == 1:
        return out
    style = [c for c in range(min(map(len, rows))) if c != ref[0] and sum(bool(r[c]) and r[ref[0]].endswith(r[c]) for r in rows) >= 0.8 * len(rows)]
    log.info("the columns of the list are known by what stands in them")
    return [{"refno": r[ref[0]], "jobpackno": r[no[0]], "quantity": r[amount[0]], "style": r[style[0]] if len(style) == 1 else ""} for r in rows]


def understood(rows: Sequence[Mapping[str, str]]) -> bool:
    """Does every other line at least show the number of an order where it belongs?"""
    return 2 * sum(bool(REFERENCE.match(r["refno"])) for r in rows) >= len(rows)


def shape(text: str) -> str:
    """How a value looks, without what it says, for the log: 123456700-DEMO is 9-A."""
    return re.sub(r"[A-Za-z]+", "A", re.sub(r"\d+", "9", text))[:24]


def _entry(row: dict[str, str]) -> Entry:
    return Entry(row["jobpackno"], row.get("style", ""), int(_number(row["quantity"]) or 0), row.get("supplier", ""))


def _already(sheet: Sheet, entries: Sequence[Entry], exact: bool = False) -> SkipSheet:
    own, text = compare(sheet, entries, exact)
    out = SkipSheet(text, state="already" if own else "skipped")
    out.known = True
    return out


def _no_password_windows(profile: Path) -> None:
    """Chrome and Edge ask "Save password?" and warn "This password was found in a data breach". The warning lies over the page and takes every
    click. Both are switched off in the program's own browser folder, never in the person's."""
    file = profile / "Default/Preferences"
    try:
        chosen = json.loads(file.read_text("utf-8"))
    except (OSError, ValueError):
        chosen = {}
    if not isinstance(chosen, dict):
        chosen = {}
    if not isinstance(chosen.get("profile"), dict):
        chosen["profile"] = {}
    chosen["credentials_enable_service"] = False
    chosen["profile"].update(password_manager_enabled=False, password_manager_leak_detection=False)
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(chosen), "utf-8")
    except OSError:
        pass                                       # another window of this browser folder is open; launching says so


class Session:
    def __init__(self, settings: ErpSettings, practice: bool = True, headless: bool = False, patience: float = 30, pictures: bool = True):
        self.s, self.practice, self.headless, self.patience = settings, practice, headless, patience
        parts = urlsplit(settings.address if "//" in settings.address else "http://" + settings.address)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise StopBatch("The ERP address in Settings is not a web address")
        self.origin, self.start_url = f"{parts.scheme}://{parts.netloc}", parts.geturl()
        self.messages: list[str] = []
        self.logins = 0
        self._confirmed: set[str] = set()        # what a person has answered for in this sheet
        self._twin = ""                          # the question about other orders of the same style
        self._near = ""                          # the same for a usual order, asked only when something else is odd
        self._before: list[Entry] = []           # entries of this order that were in the ERP before
        self._own: list[Entry] = []              # those of them that are not of another style of this number
        self._same: list[Entry] = []             # and those of them that this program entered in the colour of the sheet
        self._exact = False                      # the style must match exactly, see known.by_style
        self._unknown: list[Entry] = []          # those of them whose colour we do not know
        self._ids: dict[tuple[int, ...], list[str]] = {}       # size -> the ERP's own numbers of our colour and that size
        self._in_use = False                     # the ERP says that this login is open somewhere else, and does not let us in
        self._took_over = False                  # this time we have answered "Relogin?" with yes
        self._inside = False                     # we are signed in, so we must sign out
        self._cookies = ""                       # what the ERP knows this window by; only in memory
        self._sheet: Sheet | None = None
        self._job = ""
        self._may_save = self._sent = False      # the gate is open for one save; a save went through
        self._stopped = ""                       # why the gate held a save back
        self._reply = None                       # the ERP's answer to the save
        self.answer = "", ""                     # its status and message
        self.picture = b""                       # the ERP page at the step that failed, for reports.py
        self._pictures = pictures                # False: no report will be sent, so no time is spent on it
        self._asked: dict[object, float] = {}    # requests that the ERP has not answered yet -> since when
        self._scripts: dict[object, float] = {}  # the same for the scripts of its pages: without them a page never fills
        self._at_work = False                    # a page of the ERP is open that only somebody who is signed in sees
        self._list_at = -math.inf                # when a saved sheet was found in the list, while that list is still open
        self._refused = False                    # one was answered with an error: an empty list proves nothing then
        self._lost = False                       # one was lost on the way since the page was opened
        self._marks: list[tuple[str, float]] = []            # how long each step took, for the log
        self.leave: Callable[[], bool] = lambda: False       # the person closes the program: do not go on waiting for the ERP
        self.frame = None        # where we work: the page itself, or the frame inside it that shows one entry

    # --- opening and closing -------------------------------------------------------------------------------------
    def __enter__(self) -> "Session":
        began = time.monotonic()
        _no_password_windows(self.s.profile_dir)
        no_login_try(self.s.profile_dir)
        no_old_windows_bar(self.s.profile_dir)
        self._pw = sync_playwright().start()
        try:
            self._ctx = self._pw.chromium.launch_persistent_context(
                str(self.s.profile_dir), headless=self.headless, viewport=VIEWPORT, **({"executable_path": own_browser()} if own_browser() else {"channel": self.s.browser}),
                args=["--disable-extensions", "--disable-background-networking"], timeout=1000 * START)
        except BrowserError as e:
            self._pw.stop()
            log.warning("the browser did not start in %.0f s: %s", time.monotonic() - began, str(e)[:600])
            raise StopBatch("The browser for the ERP could not be started. Press Resume to try again. If it does not help, close other ERP windows of this program" if own_browser()
                            else "Chrome could not be started. Choose Edge in Settings, or close other ERP windows of this program") from e
        self._ctx.add_init_script(FORGET)
        self._ctx.add_init_script(NO_BOX)
        self._ctx.add_init_script(TOOLS)
        self._ctx.add_init_script(LABEL % json.dumps("Packing List Autoflow is working in this window. Please do not close it."
                                                     + (" Practice mode: nothing is saved." if self.practice else "")))
        self.page = self._ctx.pages[0] if self._ctx.pages else self._ctx.new_page()
        self.page.set_default_timeout(self.patience * 1000)
        self.page.on("dialog", self._on_message)
        self.page.on("console", self._on_console)
        self.page.on("response", self._on_response)
        self.page.on("request", self._on_request)
        self.page.on("requestfinished", lambda request: (self._asked.pop(request, None), self._scripts.pop(request, None)))
        self.page.on("requestfailed", self._on_failed)
        log.info("the browser is open after %.1f s", time.monotonic() - began)
        return self

    def __exit__(self, *exc) -> None:
        try:
            if self._inside:                       # else the ERP says "already logged in" the next time, to the person too
                self.page.goto(self.origin + "/Login/Logout", wait_until="commit", timeout=10_000)
        except BrowserError:
            self._sign_out_without_window()
        try:
            self._ctx.close()
        except BrowserError:
            pass
        self._pw.stop()

    def sign_in(self) -> None:
        """As far as one can go before a sheet is there."""
        self._open_list()

    def aside(self) -> None:
        """The window out of the way while a person answers what was not clear. We stay signed in: the sheet goes in at once afterwards."""
        self._window("minimized")

    def back(self) -> bool:
        """To work again. False: the window is gone or does not answer."""
        try:
            self._window("normal")
            return self.page.evaluate("1") == 1
        except BrowserError:
            return False

    def _window(self, state: str) -> None:
        browser = self._ctx.new_cdp_session(self.page)
        browser.send("Browser.setWindowBounds", {"windowId": browser.send("Browser.getWindowForTarget")["windowId"], "bounds": {"windowState": state}})
        browser.detach()

    def _sign_out_without_window(self) -> None:
        """Somebody closed the window. The ERP would keep the login open and refuse the next one, ours and the person's."""
        request = urllib.request.Request(self.origin + "/Login/Logout", headers={"Cookie": self._cookies})
        try:
            urllib.request.urlopen(request, timeout=10).close()
        except (OSError, ValueError):
            pass

    def _on_console(self, line) -> None:
        if line.text.startswith(SAID):
            text = line.text[len(SAID):]
            if IN_USE.search(text):
                self._in_use = True
            else:
                self.messages.append(text)

    def _on_message(self, box) -> None:
        """Questions of the ERP; what it only says comes to _on_console. An error must never leave here: Playwright then waits for ever, and with it the whole program."""
        try:
            self._answer_message(box)
        except BrowserError as e:
            log.info("a message of the ERP was gone before the answer: %s", str(e).splitlines()[0])

    def _answer_message(self, box) -> None:
        if IN_USE.search(box.message):
            # The owner's decision: always sign in again, which closes the other session. Everybody has a login of their own, so it is
            # nearly always the person's own window that was closed without signing out. Once for each time we sign in.
            if box.type == "confirm" and not self._took_over:
                self._took_over = True
                return box.accept()
            self._in_use = True
            return box.dismiss() if box.type == "confirm" else box.accept()
        self.messages.append(box.message)
        box.accept() if box.type in ("alert", "beforeunload") else box.dismiss()

    def _gate(self, route) -> None:
        """Every request that would change something in the ERP passes here."""
        if self._may_save and "savejobpackinglist" in route.request.url.lower():
            self._may_save = False
            try:
                wrong = wrong_in_request(self._sheet, self._job, self._ids, json.loads(route.request.post_data))
            except (ValueError, KeyError, TypeError, AttributeError, ArithmeticError):
                wrong = "the ERP page has changed"
            if not wrong:
                self._sent = True
                return route.continue_()
            self._stopped = f"Held back before saving, because {wrong}. Nothing was saved"
        route.abort()

    def _on_response(self, response) -> None:
        if self._sent and CHANGES.search(response.url):
            self._reply = response
        if response.status >= 400 and self._brings_data(response.request):
            self._refused = True
            self._lost = self._lost or response.status >= 500              # the ERP is starting again, or has a fault

    def _brings_data(self, request) -> bool:
        return request.resource_type in DATA and request.url.startswith(self.origin + "/")

    def _is_script(self, request) -> bool:
        return request.resource_type == "script" and request.url.startswith(self.origin + "/")

    def _on_request(self, request) -> None:
        if self._brings_data(request):
            self._asked[request] = time.monotonic()
        elif self._is_script(request):
            self._scripts[request] = time.monotonic()

    def _on_failed(self, request) -> None:
        self._asked.pop(request, None)
        self._scripts.pop(request, None)
        # Given up because the page went on, or held back by our own gate: not lost.
        if (self._brings_data(request) or self._is_script(request)) and "ERR_ABORTED" not in (request.failure or "") and not CHANGES.search(request.url):
            self._lost = True

    def _broke(self) -> bool:
        """A request was lost, or waits for its answer for too long. Asked only when a step has failed or a list is empty: then the page says nothing about the sheet."""
        return self._lost or any(time.monotonic() - since > SILENT for since in (*self._asked.values(), *self._scripts.values()))

    def _out(self) -> bool:
        """Does the ERP show its login page in the middle of the work? Each of its pages asks after a moment whether this login is still ours, and leaves when it is not."""
        return self._at_work and not self.page.is_closed() and any("/login/" in f.url.lower() for f in self.page.frames)

    def _again(self, work: Callable[[], object], after_save: bool = False):
        """Until SAVE nothing is lost when the ERP signs us out: sign in again and do it once more. `after_save`: `work` only looks."""
        self._may_save = self._sent = self._sent and after_save
        for last in (False, True):
            try:
                return work()
            except (SkipSheet, StopBatch, BrowserError) as e:
                if (self._may_save or self._sent) and not after_save:
                    raise
                end = time.monotonic() + 3 * isinstance(e, BrowserError)            # the page that we asked is gone, and the login page is not there yet
                while not (out := self._out()) and time.monotonic() < end and not self.page.is_closed():
                    time.sleep(0.05) if self.leave() else self.page.wait_for_timeout(50)
                if not out:
                    raise
                if last:
                    raise StopBatch(TAKEN, passing=True) from e
                log.info("signed out by the ERP, signing in again: %s", e)
                self.messages.clear()

    def _said(self) -> str:
        """What the ERP told us, in its message window or in a browser message."""
        try:
            return self._js("popup") or (self.messages[-1] if self.messages else "")
        except BrowserError:
            return self.messages[-1] if self.messages else ""

    # --- small helpers -------------------------------------------------------------------------------------------
    def _wait(self, test: Callable[[], object], what: str, seconds: float | None = None):
        """Waits for the thing itself. A page that is changing under us counts as "not yet"."""
        end = time.monotonic() + (seconds or self.patience)
        while True:
            try:
                got = test()
            except BrowserError:
                got = None
            if got:
                return got
            self._stop_if_closing()
            if self._out():
                raise StopBatch(TAKEN, passing=True)
            if time.monotonic() > end:
                raise SkipSheet(f"The ERP did not show {what}")
            self.page.wait_for_timeout(40)

    def photograph(self) -> None:
        """For the report about something that the engine finds strange."""
        self._photograph()

    def _photograph(self) -> None:
        """What the ERP shows now, for a problem report. Never with a password box in sight, at most a few seconds, and it changes nothing."""
        try:
            if not self._pictures or self.leave() or self._may_save:
                return
            for frame in self.page.frames[:5]:
                frame.locator("input[type=password]:visible").first.wait_for(state="hidden", timeout=700)
            self.picture = self.page.screenshot(type="jpeg", quality=50, timeout=3000)
        except Exception:
            pass

    def _stop_if_closing(self) -> None:
        """Never from SAVE on: its result must be seen."""
        if self.leave() and not (self._may_save or self._sent):
            raise StopBatch("The program was closed")

    def _js(self, call: str, *args):
        return self.frame.evaluate(f"a => __pf.{call}(...a)", list(args))

    def _find(self, call: str, *args):
        return self.frame.evaluate_handle(f"a => __pf.{call}(...a)", list(args)).as_element()

    def _press(self, text: str) -> None:
        """Never used for SAVE: a click that did not land is tried again."""
        self._wait(lambda: self._click(self._find("button", text)), f'the button "{text}"')

    @staticmethod
    def _click(element) -> bool:
        """False when the page was still moving or being built, so that the click did not land."""
        if element is None:
            return False
        try:
            element.click(timeout=3000)
            return True
        except BrowserError:
            return False

    def _value(self, label: str) -> str:
        el = self._find("control", label)
        return (el.evaluate("e => 'value' in e ? e.value : e.textContent") or "").strip() if el else ""

    def _choose(self, label: str, search: str, fits: Callable[[str], bool], missing: str | SkipSheet, among: Callable[[str], bool] | None = None) -> str:
        """Picks from a searchable drop-down. The choices may still be loading, so it looks again until time is up. `among`: picks one
        when several fit."""
        end = time.monotonic() + self.patience
        while True:
            hits, options = [], self.frame.locator("li.select2-results__option:visible")
            if box := self._open_choices(label):
                box.fill(search)
                hits = self._quiet(lambda: [(i, t.strip()) for i, t in enumerate(options.all_inner_texts()) if fits(t.strip())], 0.4)
            if len(hits) > 1:
                mine = [h for h in hits if among(h[1])] if among else []
                if len(mine) != 1:
                    raise SkipSheet(f"The ERP has {len(hits)} different entries for {search}, " + ("and this style stands there more than once. Enter this one by hand" if mine or not among
                                    else f"and none has exactly the style of the sheet: {', '.join(t for _, t in hits[:4])}. Compare the style with the paper"))
                hits = mine
            if hits:
                options.nth(hits[0][0]).click()
                self._wait(lambda: self._value(label) == hits[0][1], f"{hits[0][1]} in the field {label}")
                return hits[0][1]
            if box:
                self._click(self._find("control", label))      # closes the list
            if time.monotonic() > end:
                raise missing if isinstance(missing, SkipSheet) else SkipSheet(missing)
            self.page.wait_for_timeout(500)

    def _quiet(self, look: Callable[[], list], most: float) -> list:
        """What `look` finds, as soon as it finds something and it stays the same for a moment while no answer of the ERP is awaited. `most`: seconds, then what is there counts."""
        end, seen, same = time.monotonic() + most, None, 0
        while True:
            self.page.wait_for_timeout(50)
            now = look()
            same = same + 1 if now == seen else 0
            seen = now
            if time.monotonic() > end or now and same >= 2 and not self._asked:
                return now

    def _open_choices(self, label: str):
        """The search box of a drop-down, or None if the page has not finished building the drop-down yet."""
        control = self._wait(lambda: self._find("control", label), f'the field "{label}"')
        try:
            if not control.evaluate("e => e.classList.contains('select2-selection')") or not self._click(control):
                return None
        except BrowserError:                       # the drop-down was built anew at this moment
            return None
        box = self.frame.locator("input.select2-search__field:visible").last
        try:
            box.wait_for(timeout=1500)
        except BrowserError:
            return None
        return box

    # --- login and the list ---------------------------------------------------------------------------------------
    def _open(self, url: str) -> None:
        """Tries for a while. A weak connection, or a page that is still moving on from the login, makes the first try fail."""
        self.frame, self._list_at, self._at_work = self.page.main_frame, -math.inf, False
        self.page.unroute(CHANGES)                 # a gate switches off the browser's cache, so it is there only while an entry is open
        end = time.monotonic() + 3 * self.patience
        while True:
            self._lost = self._refused = False
            self._asked.clear()
            self._scripts.clear()
            try:
                self.page.goto(url, wait_until="domcontentloaded", timeout=2000 * self.patience)
                return
            except BrowserError as e:
                if self.page.is_closed():
                    raise
                self._stop_if_closing()
                if time.monotonic() > end:
                    raise StopBatch("The ERP cannot be reached. Check the internet connection and the ERP address in Settings", passing=True) from e
            self.page.wait_for_timeout(1000)

    def _at_login(self) -> bool:
        """/Login/LoginIndex and /SupplierLogin/SupplierLoginIndex. While the page loads again after a wrong password it has no password box for a moment, and that is no sign-in."""
        return "login" in urlsplit(self.page.url).path.lower()

    def _password_box(self):
        return self.page.locator("input[type=password]:visible").first

    def _login(self) -> None:
        began = time.monotonic()
        self.logins += 1
        self._in_use = self._inside = self._took_over = False
        if self.logins > 4:
            raise StopBatch("The ERP keeps signing out. Is this login open on another PC?", passing=True)
        if not (self.s.user and self.s.password):
            raise StopBatch("The ERP user name and password are missing in Settings")
        self._open(self.start_url)
        try:
            self._password_box().wait_for()
            if self.s.login == "supplier":
                # On a slow evening the click landed, the page changed under it, and the button was looked for on the supplier's page until time was up (30 December 2026).
                self._wait(lambda: "supplierlogin" in self.page.url.lower() or self._click(self._find("button", "Go to Supplier Login")), 'the button "Go to Supplier Login"')
                self._wait(lambda: not self._find("button", "Go to Supplier Login") and self._password_box().count(), "the supplier login")
            form = self.page.locator("form:has(input[type=password]:visible)").first
            scope = form if form.count() else self.page
            scope.locator("input:visible:not([type=password]):not([type=checkbox]):not([type=radio]):not([type=submit]):not([type=button])").last.fill(self.s.user)
            self._password_box().fill(self.s.password)
            self._press("Login")
        except (BrowserError, SkipSheet) as e:
            if self._broke() and not self.page.is_closed():
                raise StopBatch(BROKE, passing=True, at_login=True) from e
            raise StopBatch("The ERP login page looks different from what the program knows") from e
        try:
            self._wait(lambda: self._in_use or not self._at_login() and not self._password_box().count(), "the start page")
        except SkipSheet:
            if self._broke():
                raise StopBatch(BROKE, passing=True, at_login=True) from None
            raise StopBatch("The ERP did not accept the user name or password. Check them in Settings") from None
        self._inside = not self._in_use
        if self._in_use:
            raise StopBatch(IN_USE_TEXT, passing=True)
        self._note_cookies()                                    # the page of the list may bring the browser down before it is there (a slow evening, 30 December 2026): then the login stayed open
        log.info("signed in to the ERP after %.1f s", time.monotonic() - began)

    def _note_cookies(self) -> None:
        self._cookies = "; ".join(f"{c['name']}={c['value']}" for c in self.page.context.cookies(self.origin))

    def _open_list(self) -> None:
        for _ in range(2):
            self._open(self.origin + LIST_PATH)
            try:
                if self._wait(lambda: "list" if self._find("button", "ADD NEW") else "login" if self._password_box().count() else None, "the list") == "list":
                    self._inside = self._at_work = True
                    self._note_cookies()
                    return
            except SkipSheet:
                pass                               # signed out in a way we do not know: sign in again
            self._login()
        if self._broke():
            raise StopBatch(BROKE, passing=True)
        raise StopBatch("The packing list page did not open after signing in")

    def _saved_rows(self, order: str) -> list[dict[str, str]]:
        """Lines of the ERP's list whose reference starts with the order number.

        The list fills some time after the page. Looking too early would miss an order that is already entered, so a list
        without any entry only counts after it has stayed empty for as long as we wait for anything, and never when a request was lost.
        """
        self._settled_rows()
        if search := self._find("control", "Search"):           # the list may have several pages
            search.fill(order)
            self.page.wait_for_timeout(150)
        rows, end = self._settled_rows(empty_is_fine=bool(search), only=order if search else ""), time.monotonic() + 3
        while search and time.monotonic() < end and any(order not in " ".join(r.values()) for r in rows):       # the page has not searched yet
            rows = self._settled_rows(empty_is_fine=True, only=order)
        if search and self._list_at > -math.inf and any(order not in " ".join(r.values()) for r in rows):       # it still shows what was searched for before: see _begin
            raise SkipSheet("The ERP did not show the list of packing lists")
        return [r for r in rows if re.match(rf"{order}(?!\d)", r["refno"])]

    def _settled_rows(self, empty_is_fine: bool = False, only: str = "") -> list[dict[str, str]]:
        self._wait(lambda: self._js("read", LIST), "the list of packing lists")
        seen, since = None, time.monotonic()
        while True:
            if self._out():                                             # that page has no list either, and must not look like an empty one
                raise StopBatch(TAKEN, passing=True)
            table = self._js("read", LIST) or {"head": [], "rows": []}
            if table["rows"] != seen:
                seen, since = table["rows"], time.monotonic()
            # Quick only when no answer of the ERP is awaited and, after a search, when the list shows nothing but what was searched for.
            done = not self._asked and seen and all(only in " ".join(r) for r in seen)
            # The lines of the whole list may come bit by bit, and a search finds only what has come.
            if time.monotonic() - since > (0.3 if done and only else 1.0 if done else 0.7 if seen else 1.5 if empty_is_fine else self.patience):
                if not seen and not empty_is_fine and (self._broke() or self._refused):        # its lines did not come: an order that is entered already would be overlooked
                    raise StopBatch(BROKE, passing=True, broke=True)
                if not only:
                    self._shows_all()
                rows = list_rows(table["head"], seen)
                if not only and rows:
                    self._js("mark", LIST)
                if not only and rows and not understood(rows):
                    log.warning("the list of packing lists is strange: %d lines under %s, the first one like %s", len(rows), ", ".join(table["head"]), " | ".join(map(shape, seen[0])))
                    self._photograph()
                    raise StopBatch(STRANGE_LIST)
                return rows
            self.page.wait_for_timeout(60)

    def _shows_all(self) -> None:
        """Stops when the list hides entries: a To Date before today. An order that is entered already would look like a new one."""
        until = re.fullmatch(r"(\d{1,2})\W(\d{1,2})\W(\d{4})", self._value("To Date"))
        if until and tuple(map(int, reversed(until.groups()))) < time.localtime()[:3]:
            log.warning("the list of packing lists ends at %s", until[0])
            self._photograph()
            raise StopBatch(HIDDEN)

    def printout(self, no: str, order: str, pieces: int) -> str:
        """The page that the ERP prints for an entered packing list, as one file that needs nothing else. Only looks. By number, order and pieces together: the ERP gave one number to two
        lists whose windows were open at the same time (00248 on 26 Dec 2026, of two orders and two suppliers)."""
        self.messages.clear()
        try:
            return self._again(lambda: self._printout(no, order, pieces))
        except StopIteration:
            raise SkipSheet("The ERP's list changed at this moment. Try it again") from None
        except BrowserError as e:
            if self.page.is_closed():
                raise StopBatch(CLOSED) from e
            if self._broke():
                raise StopBatch(BROKE, passing=True, broke=True) from e
            raise SkipSheet("The ERP did not show the page for printing. Try it again") from e

    def _printout(self, no: str, order: str, pieces: int) -> str:
        look = lambda: [r for r in self._saved_rows(order) if (r["jobpackno"], _entry(r).pieces) == (no, pieces)]
        open_before, self._list_at = self._list_at, -math.inf           # its small window may lie over the list when something goes wrong
        mine = look() if open_before > -math.inf and self._at_list() else []         # the list is open since the last save: opening it again takes 15 seconds in the real ERP
        if len(mine) != 1:
            self._open_list()
            mine = look()
        if len(mine) != 1:
            raise SkipSheet(f"The ERP's list shows {'more than one' if mine else 'no'} packing list {no} of order {order} with {pieces} pieces. " + (
                "Print it in the ERP" if mine else "Perhaps it was changed or deleted there, or it belongs to another login"))
        table = self._js("read", LIST)
        at = next(i for i, r in enumerate(list_rows(table["head"], table["rows"])) if r == mine[0])
        self._wait(lambda: self._click(self._find("cell", LIST, at, "Action", '[title="Print"]')), "the Print button of the list")
        self._wait(lambda: self._js("scope", PRINT, "Submit"), "the window for printing")
        with self._ctx.expect_page(timeout=1000 * self.patience) as came:
            self._press("Submit")                                       # nothing is ticked there, as when a person prints
        page = came.value
        try:
            made = self._as_file(page, no, order, pieces)
        finally:
            page.close()
        self._press("Cancel")                                           # the small window; the list below it stays open for the next one
        self._wait(lambda: not self._js("scope", PRINT, "Submit"), "the list again", 3)
        self._js("scope", "", "")
        self._list_at = max(open_before, time.monotonic() - FRESH - 1)  # good for the next page to print, too old for the next sheet to enter
        return made

    def _at_list(self) -> bool:
        return not self.page.is_closed() and self.frame is self.page.main_frame and LIST_PATH.lower() in self.page.url.lower() and bool(self._find("button", "ADD NEW"))

    def _as_file(self, page, no: str, order: str, pieces: int) -> str:
        end, last = time.monotonic() + self.patience, None
        while True:
            try:
                found = page.evaluate("order => window.__pf ? __pf.printed(order) : null", order)
            except BrowserError:                                        # it is still moving
                if page.is_closed():
                    raise
                found = None
            if found and found == last:
                break
            last = found
            self._stop_if_closing()
            if time.monotonic() > end:
                raise SkipSheet("The ERP did not show the page for printing. Try it again")
            page.wait_for_timeout(250)
        if not re.search(rf"(?<!\d){pieces}(?!\d)", found["text"]):
            raise SkipSheet(f"The ERP's page for printing does not show our {pieces} pieces. Look at this packing list in the ERP")
        return PRINTED % {"no": html.escape(no), **found}

    # --- one sheet --------------------------------------------------------------------------------------------------
    def enter(self, sheet: Sheet, saving: Callable[[], None] | None = None, confirmed: Sequence[str] = (), known: Mapping[str, str] | None = None) -> Outcome:
        """`confirmed`: the exact texts of unusual things that a person has looked at and found right.
        `known`: entries of this order that this program made, and their colours."""
        self._confirmed, self._marks = set(confirmed), [("", time.monotonic())]
        open_ = unanswered(check(sheet), confirmed, sheet)
        problems = [p.text for p in ([] if only_sizes(sheet, open_, confirmed) or only_order(sheet, open_, confirmed) else open_) or too_heavy(sheet) or impossible(sheet)]      # sizes and order number: see _fill
        if problems:
            return Outcome("skipped", problems[0])
        self.messages.clear()
        self.picture = b""
        try:
            self._again(lambda: self._prepare(sheet, known))
            if self.practice:
                self._log_steps("practice", sheet)
                return Outcome("practised", "Everything fitted. Practice mode is on, so nothing was saved")
        except SkipSheet as e:
            self._mark("until it stopped")
            self._log_steps("no entry", sheet)
            if (e.state == "no_order" or FAILED.search(str(e)) or CAME_NOT.search(str(e))) and self._broke():      # the page did not get what it asked for: no fault of the sheet
                raise StopBatch(BROKE, passing=True, broke=True, seen=str(e)) from e
            said = self._said()
            if FAILED.search(str(e)):
                self._photograph()
            return Outcome(e.state, str(e) + (f'. The ERP said: "{said}"' if said and said not in str(e) else ""), questions=e.questions)
        except BrowserError as e:
            if self.page.is_closed():
                raise StopBatch(CLOSED) from e
            if self._broke():
                raise StopBatch(BROKE, passing=True, broke=True) from e
            self._photograph()
            return Outcome("skipped", "The ERP page did not react as expected. Nothing was saved")
        except StopBatch:
            self._photograph()
            raise
        if saving:
            saving()
        got = self._save(sheet)
        self._mark("save")
        self._log_steps("entry", sheet)
        return got

    def _prepare(self, sheet: Sheet, known: Mapping[str, str] | None) -> None:
        """Everything before SAVE."""
        self._begin(sheet, known)
        self._mark("entry page")
        self._order_info(sheet)
        self._mark("ship mode")
        self._fill(sheet)
        self._mark("typing")
        if said := self._said():
            raise SkipSheet(f'The ERP said: "{said}"')
        if self.practice:
            self._open_list()
            self._mark("list again")

    def _mark(self, name: str) -> None:
        self._marks.append((name, time.monotonic()))

    def _log_steps(self, what: str, sheet: Sheet) -> None:
        """Where the time went, for the reports."""
        log.info("%s of %d lines: %s", what, len(sheet.rows), ", ".join(f"{name} {b - a:.1f} s" for (_, a), (name, b) in zip(self._marks, self._marks[1:])))

    def _begin(self, sheet: Sheet, known: Mapping[str, str] | None) -> None:
        """From the list to the entry of this order."""
        if time.monotonic() - self._list_at <= FRESH:                # the list is still open from the look after the last save
            try:
                self._look_before(sheet, known)
                return self._open_order(sheet)
            except (SkipSheet, BrowserError) as e:                   # perhaps the login has ended since then: once more, with a new list
                if self.page.is_closed() or getattr(e, "state", "") == "already":
                    raise
                self.messages.clear()
        self._open_list()
        self._mark("list page")
        self._look_before(sheet, known)
        self._mark("entered before?")
        self._open_order(sheet)

    def _look_before(self, sheet: Sheet, known: Mapping[str, str] | None) -> None:
        """The entries of this order that the ERP has already. Several colours of one order are packing lists of their own."""
        self._before = [_entry(r) for r in self._saved_rows(sheet.order)]
        known = {no: colour_key(colour) for no, colour in (known or {}).items() if colour_key(colour)}
        others = [e for e in self._before if NEW_LIST + e.no not in self._confirmed]       # not those of which a person said that this sheet is another delivery. One that came since then counts
        self._own, self._unknown = others, [e for e in others if e.no not in known]
        self._same = [e for e in others if e.no in known and known[e.no] == colour_key(sheet.colour)]
        if exact := [e for e in self._same if same_style(sheet.style, e.style, True)]:
            raise _already(sheet, exact)
        # Any other of them has its style written a little differently, or the number has several styles: _open_order() sees which.

    def look_up(self, sheet: Sheet, known: Mapping[str, str] | None = None) -> Outcome | None:
        """Is this packing list in the ERP already? For a sheet that is not clear enough to be typed. None: not sure. "blocked": the ERP takes nothing for this order. Only looks, nothing can be saved."""
        self._confirmed = set()
        self.messages.clear()
        self.picture = b""
        def look() -> None:
            self._open_list()
            self._look_before(sheet, known)
            if self._own:
                self._open_order(sheet)
                self._press("Packing Details")
                self._wait(self._grid, "the carton lines")
                if len({r["color"] for r in self._grid()}) == 1:
                    raise _already(sheet, self._own, self._exact) if self._own else SkipSheet("")
            elif not self._before:                                       # does the ERP take anything for this order at all?
                self._find_order(sheet)
        try:
            self._again(look)
        except SkipSheet as e:
            if not e.known and "nothing left to pack" in str(e):
                if self._broke():                                       # its answer was lost: that says nothing about the order
                    raise StopBatch(BROKE, passing=True, broke=True, seen=str(e)) from e
                return Outcome("blocked", str(e))
            return Outcome(e.state, str(e)) if e.known else None
        except BrowserError as e:
            if self.page.is_closed():
                raise StopBatch(CLOSED) from e
        return None

    def known(self) -> Known:
        """Every order that the ERP knows, with its styles, and every packing list in it. Only looks: nothing is typed or chosen."""
        try:
            return self._again(self._known)
        except BrowserError as e:
            if self.page.is_closed():                                   # by a person, or because the program stops
                raise StopBatch(CLOSED) from e
            raise

    def _known(self) -> Known:
        self._open_list()
        entries: dict[str, list[Entry]] = {}
        rows = self._settled_rows()
        for row in rows:
            if m := re.match(r"\d+", row["refno"]):
                entries.setdefault(m[0], []).append(_entry(row))
        log.info("the list of the ERP has %d lines%s", len(rows), ", the first one like " + " | ".join(f"{k}: {shape(v)}" for k, v in rows[0].items()) if rows else "")
        self._open_add()
        seen, since = None, time.monotonic()
        while True:                                                     # the choices come some time after the window
            now = self._js("choices", "RefNo") or []
            if len(now) != seen:
                seen, since = len(now), time.monotonic()
            if time.monotonic() - since > (1.0 if len(now) > 1 else self.patience):
                break
            self.page.wait_for_timeout(200)
        if len(now) < 2 and self._broke():
            raise StopBatch(BROKE, passing=True, broke=True)
        self._open_list()
        return Known(orders_of(now), entries)

    def _open_add(self) -> None:
        self._list_at = -math.inf
        self._press("ADD NEW")
        self._wait(lambda: self._js("scope", "Add PackingList", "LIST"), 'the window "Add PackingList"')

    def _open_order(self, sheet: Sheet) -> None:
        table = self._find_order(sheet)
        rows = [dict(zip(table["head"], r)) for r in table["rows"]]
        if len(rows) != 1 or not re.match(rf"{sheet.order}(?!\d)", rows[0]["refno"]):
            raise SkipSheet(f"The ERP shows {len(rows)} lines for order {sheet.order}, one was expected")
        if not same_style(sheet.style, rows[0]["style"], exact=self._exact):
            raise SkipSheet(f"The style on the sheet ({sheet.style}) is not the style of this order in the ERP ({rows[0]['style']})"
                            + (". Compare the order number and the style with the paper" if self._exact else ""))
        self._sheet, self._job = sheet, rows[0]["jobno"]
        self._may_save = self._sent = False
        self._stopped, self._reply = "", None
        self.page.route(CHANGES, self._gate)
        self._wait(lambda: self._click(self._find("cell", FOUND, 0, "Action", "button, a, input, img, i")), "the + button of the order")
        self._to_entry()

    def _find_order(self, sheet: Sheet) -> dict:
        """What the ERP lists for this order. Only looks."""
        self._open_add()
        try:
            self._choose("RefNo", sheet.order, lambda t: bool(re.match(rf"{sheet.order}(?!\d)", t)), SkipSheet(not_found(sheet, {}), state="no_order"),
                         lambda t: same_style(sheet.style, style_of(re.sub(r"^\d+\W+", "", t)), True))
        except SkipSheet as e:
            raise (_already(sheet, self._same) if self._same and e.state == "no_order" else e) from None
        orders = orders_of(self._js("choices", "RefNo") or [])
        self._twin, self._exact = twins(sheet, orders), by_style(sheet.order, orders)
        self._near = "" if self._twin else neighbour(sheet, orders)
        if sheet.order not in orders:
            raise SkipSheet(f"The ERP writes the reference of order {sheet.order} in a way that the program does not know. Enter this one by hand")
        styles = [style_of(s) for s in orders[sheet.order]]
        if len(styles) > 1:                                             # only an entry that is surely of another of its styles is not this packing list
            other = [e for e in self._before if not same_style(sheet.style, e.style, True) and any(same_style(s, e.style, True) for s in styles)]
            self._own, self._same, self._unknown = ([e for e in some if e not in other] for some in (self._own, self._same, self._unknown))
        if self._same:
            raise _already(sheet, self._same)
        self._mark("order chosen")
        table = self._listed(sheet)
        self._mark("LIST")
        return table

    def _listed(self, sheet: Sheet) -> dict:
        """The order after LIST. The ERP sends the company along from a drop-down that is still loading when the window is new: pressed too early, the table stays empty, on two of
        three sheets of the first morning with 0.9.7. So we wait until nothing loads any more, and an empty table counts only after LIST was pressed again a few times.
        And it shows an order only under its own kind: "External" is chosen at first, and an order made in-house is there only under "Internal" (26 Dec, in an office with the master login)."""
        self._calm(3.0)
        kinds = [kind for kind in KINDS if self._js("chosen", kind) is not None] or [""]
        for seconds in range(1, (LISTS if len(kinds) < 2 else ROUNDS) + 1):
            for kind in kinds:
                if kind and not self._js("chosen", kind):
                    clicked = time.monotonic()
                    self._wait(lambda: self._click(self._find("radio", kind)) and self._js("chosen", kind), f'the choice "{kind}"')
                    self._calm(3.0, clicked)
                early = len(kinds) > 1 and seconds == 1 and not self._value("Company")          # then an empty table says nothing about this kind
                for wait in (seconds, seconds + 1)[:1 + early]:
                    if table := self._list(sheet, wait):
                        return table
                    log.info("LIST showed nothing%s", f" under {kind}" if kind else "")
        self._photograph()
        raise SkipSheet(f"The ERP has nothing left to pack for order {sheet.order}{', neither under External nor under Internal' if len(kinds) > 1 else ''}. " + (
                        # the choice RefNo has the orders of all suppliers, LIST only one's own (29 December 2026: an order of one supplier, tried with the login of another)
                        f'You are signed in to the ERP as "{self.s.user}", and it shows only the orders of this supplier. If the order belongs to another supplier, enter the sheet with that login. '
                        "Otherwise it is entered completely already" if self.s.login == "supplier" else "Perhaps it is entered completely already"))

    def _list(self, sheet: Sheet, seconds: float) -> dict | None:
        """Presses LIST. None: the table is there and stays empty for so many seconds."""
        self._press("LIST")
        pressed = time.monotonic()
        while True:
            self.page.wait_for_timeout(60)
            table = self._js("read", FOUND)
            if table and table["rows"]:
                return table
            self._stop_if_closing()
            now = time.monotonic()
            if table and now - pressed > seconds and not self._open_since(pressed):
                return None
            if now > pressed + max(self.patience, seconds + 1):
                self._photograph()
                raise SkipSheet("The ERP did not show the order after LIST")

    def _open_since(self, start: float) -> bool:
        """Is there a request from this time on that the ERP has not answered? One from before may never end, and says nothing about this step."""
        return any(since >= start for since in self._asked.values())

    def _calm(self, most: float, start: float = -math.inf) -> None:
        """Until the ERP owes no answer any more to what was asked from `start` on, at most so many seconds."""
        end, since = time.monotonic() + most, time.monotonic()
        while time.monotonic() < end and time.monotonic() - since < 0.25:
            self.page.wait_for_timeout(50)
            if self._open_since(start):
                since = time.monotonic()

    def _to_entry(self) -> None:
        """An entry opens as a page of its own or in a frame that covers the list."""
        self.frame = self._wait(lambda: next((f for f in self.page.frames if ADD_PATH.lower() in f.url.lower()), None), "the entry page")
        self._wait(lambda: self._value("Style") and self._value("PackingNo"), "the order details")

    def _entry_closed(self) -> bool:
        return self.frame.is_detached() or ADD_PATH.lower() not in self.frame.url.lower()

    def _order_info(self, sheet: Sheet) -> None:
        ship = ship_of(sheet)
        if ship not in ("SEA", "AIR"):
            raise SkipSheet("The sheet does not say if it goes by sea or by air")
        self._choose("Ship Mode", ship, lambda t: t.upper() == ship, f"The ERP does not offer the ship mode {ship}")
        self._press("Packing Details")
        self._wait(lambda: self._grid(), "the carton lines")

    def _grid(self) -> list[dict[str, str]]:
        table = self._js("read", GRID)
        return [dict(zip(table["head"], r)) for r in table["rows"]] if table else []

    def _fill(self, sheet: Sheet) -> None:
        grid = self._grid()
        colours, asks = list(dict.fromkeys(r["color"] for r in grid)), []
        twin = [self._twin] if self._twin and self._twin not in self._confirmed else []
        if len(colours) == 1:
            if self._own:
                raise _already(sheet, self._own, self._exact)
            if self._near and other_colour(sheet, colours[0]):                  # the number may be misread
                asks = [same_colour(sheet, colours[0])]
        else:
            pieces = {c: {size_key(r["size"]): int(_number(r["qty"]) or 0) for r in grid if r["color"] == c} for c in colours}
            sheet = only_colour(sheet, colours, pieces)
            mine, wrong = our_colour(sheet, colours)
            twice, question = colour_twice(sheet, colours, pieces, self.s.difference_percent)
            if twice:
                mine = twice
                asks = [question] if question and question not in self._confirmed else []
            elif wrong and (near := nearest_colour(sheet, colours, pieces, self.s.difference_percent)):              # always a question, also when it was answered: the answer changes the sheet itself
                asks, mine = [] if colour_proven(sheet, near, pieces, self.s.difference_percent) else [same_colour(sheet, near)], near
                sheet = replace(sheet, colour=near)                             # what else there is to ask when the answer is yes
            elif "colour" in sheet.doubts and mine:                             # not read clearly, but one of the ERP's colours: one click
                asks = [] if colour_proven(sheet, mine, pieces, self.s.difference_percent) else [same_colour(sheet, mine)]
            elif "colour" in sheet.doubts:
                raise SkipSheet(f"This order has the colours {', '.join(colours)} in the ERP. The colour on the sheet could not be read clearly. Write it as the ERP has it")
            elif wrong:
                raise SkipSheet(wrong)
            asks += [q for q in colour_questions(sheet, colours, [str(e) for e in self._unknown]) if q not in self._confirmed]
            grid = [r for r in grid if r["color"] == mine]
        ordered: dict[tuple[int, ...], int] = {}
        for r in grid:
            if size_key(r["size"]) in ordered:
                raise SkipSheet(f"The ERP lists size {r['size']} twice. Enter it by hand")
            ordered[size_key(r["size"])] = int(_number(r["qty"]) or 0)
        renamed, question = other_names(sheet, [r["size"] for r in grid])
        if renamed:
            log.info("the sizes on the paper and in the ERP: %s", question or renamed)
            if question and question not in self._confirmed:                                 # also after Enter anyway: nobody has seen it yet
                raise SkipSheet(question, (question,))
            self._sheet = sheet = replace(sheet, rows=[replace(r, size="/".join(map(str, size_key(renamed[size_key(r.size)])))) for r in sheet.rows])
        if FROM_LIST in sheet.doubts and (len(sheet.rows) < 3 or quantity_problems(sheet, ordered, self.s.difference_percent)):
            raise SkipSheet("The style on the paper could not be read, and the quantities do not prove the order. Compare the order number and the style with the paper")
        if any("size" in r.doubts for r in sheet.rows) and not sizes_proven(sheet, ordered, self.s.difference_percent):
            raise SkipSheet(SIZES)
        others = [e for e in self._before if NEW_LIST + e.no in self._confirmed]                  # this sheet is another delivery besides these
        if ORDER_DOUBT in sheet.doubts and (self._before or other_colour(sheet, grid[0]["color"]) or not order_proven(sheet, ordered, self.s.difference_percent)):
            raise SkipSheet(ORDER)
        wrong, whole = quantity_problems(sheet, ordered, self.s.difference_percent, part=bool(others)), not others
        if others and len(colours) == 1:                                        # all deliveries together against the order. With several colours nobody knows which list is of which
            packed, want = sum(e.pieces for e in others) + sum(r.total for r in sheet.rows), sum(ordered.values())
            whole = abs(packed - want) * 100 <= self.s.difference_percent * want
            if packed > want and not whole:
                wrong.append(f"All packing lists of order {sheet.order} together: {packed} packed, {want} ordered")
        if self._near and self._near not in self._confirmed and (wrong or not whole or len(colours) == 1 and asks):
            twin = [self._near]
        left = twin + asks + [w for w in wrong if w not in self._confirmed or w.endswith(NOT_ORDERED)]
        if NO_QUESTIONS in self._confirmed:
            left = [w for w in left if w.endswith(NOT_ORDERED) or IN_ERP in w]
        if any(w.endswith(NOT_ORDERED) for w in left):                          # without the names that the ERP has nobody can put it right
            has = f"The ERP has these sizes for the order: {', '.join(r['size'] for r in grid)}. "
            # Every size of the ERP stands on the paper too, so none of them is meant (an office typed the sheet five times, 31 December 2026).
            left.append(has + ("Write them as the ERP has them" if ordered.keys() - {size_key(r.size) for r in sheet.rows} else
                               "They are all on the sheet, so typing it again does not help. Ask the office: is the paper wrong, or must the size be added to the order in the ERP?"))
        if left:
            raise SkipSheet("; ".join(left), () if any(w.endswith(NOT_ORDERED) for w in left) else left)
        if len(colours) > 1:
            self._only_colour(mine)
        self._ids = {size_key(r["size"]): ids for r, ids in together(self._grid(), self._js("ids", GRID))}
        if len({colour for colour, _ in self._ids.values()}) != 1 or not all(all(ids) for ids in self._ids.values()):
            raise SkipSheet("The carton lines in the ERP look different from what the program knows")

        want = lines_for(sheet)
        self._match_lines([w.size for w in want])
        places = self._places([w.size for w in want])
        for attempt in range(3):
            numbers = [(i, heading, line.cells[heading]) for i, line in sorted(zip(places, want), key=lambda p: p[0]) for heading in TYPED[:3]]       # top down: each of these renumbers the lines below
            self._type_all(numbers, one_by_one=attempt > 0)
            self._type_all(self._differences(want, places), one_by_one=attempt > 0)
            wrong = self._differences(want, places)                             # read back from the page
            if not wrong:
                break
        if wrong:
            row, heading, value = wrong[0]
            raise SkipSheet(f"{cartons_of(sheet.rows[places.index(row)])}: the ERP does not keep the value {value} in {heading.upper()}")
        for label, value in totals_for(sheet).items():
            shown = _number(self._value(label))
            if shown != value:
                raise SkipSheet(f"The ERP calculates {label} {shown}, the sheet gives {value}")

    def _only_colour(self, mine: str) -> None:
        """Takes the lines of the other colours out of this packing list, with the ERP's own - button."""
        while True:
            colours = [r["color"] for r in self._grid()]
            others = [i for i, c in enumerate(colours) if c != mine]
            if not others:
                return
            self._wait(lambda: self._click(self._find("cell", GRID, others[-1], "-", "button, a, input, img, i")), "the - button")
            self._wait(lambda: len(self._grid()) != len(colours), "the lines of our colour")

    def _match_lines(self, sizes: list[tuple[int, ...]]) -> None:
        """As many grid lines of each size as the sheet has, using the ERP's own + and - buttons."""
        for _ in range(len(sizes) + 40):
            have = [size_key(r["size"]) for r in self._grid()]
            short = next((s for s in dict.fromkeys(sizes) if have.count(s) < sizes.count(s)), None)
            extra = next((s for s in dict.fromkeys(have) if have.count(s) > sizes.count(s)), None)
            if short is None and extra is None:
                return
            size, sign = (short, "+") if short is not None else (extra, "-")
            row = len(have) - 1 - have[::-1].index(size)
            self._wait(lambda: self._js("press", GRID, row, sign), f"the {sign} button")
            self._wait(lambda: self._js("count", GRID) not in (0, len(have)), "the new carton line")
        raise SkipSheet("The carton lines in the ERP could not be prepared")

    def _places(self, sizes: list[tuple[int, ...]]) -> list[int]:
        """For every sheet line, the grid line it goes to."""
        free = [(i, size_key(r["size"])) for i, r in enumerate(self._grid())]
        out = []
        for size in sizes:
            i = next(i for i, s in free if s == size)
            free = [f for f in free if f[0] != i]
            out.append(i)
        return out

    def _differences(self, want, places) -> list[tuple[int, str, Decimal]]:
        grid = self._grid()
        out = [(place, k, line.cells[k]) for k in TYPED for place, line in sorted(zip(places, want), key=lambda p: p[0]) if _number(grid[place][k]) != line.cells[k]]
        if not out:
            out = [(p, "ttlpcs", w.cells["ttlpcs"]) for p, w in zip(places, want) if _number(grid[p]["ttlpcs"]) != w.cells["ttlpcs"]]
        return out

    def _type_all(self, jobs: list[tuple[int, str, Decimal]], one_by_one: bool) -> None:
        """All at once. What the page did not take shows when the lines are read back, and is typed again like a person does it."""
        jobs = [job for job in jobs if job[1] != "ttlpcs"]                      # that one the ERP calculates
        if one_by_one:
            for job in jobs:
                self._type(*job)
        elif jobs:
            self._js("fill", GRID, [[row, heading, f"{value.normalize():f}"] for row, heading, value in jobs])

    def _type(self, row: int, heading: str, value: Decimal) -> None:
        el = self._wait(lambda: self._find("cell", GRID, row, heading, "input"), f"the field {heading.upper()}")
        if _number(el.input_value()) == value:
            return
        el.press("Control+A")
        el.type(f"{value.normalize():f}", delay=20)
        el.press("Tab")

    # --- the only place that saves ----------------------------------------------------------------------------------
    def _save(self, sheet: Sheet) -> Outcome:
        self._may_save = not self.practice
        try:
            button = self._find("button", "SAVE")
            if button is None:
                return Outcome("skipped", "The SAVE button was not found. Nothing was saved")
            button.click(no_wait_after=True)
            self._wait(lambda: self._stopped or self._reply or self._said() or self._entry_closed(), "an answer after SAVE", 2 * self.patience)
        except (SkipSheet, BrowserError):
            pass
        finally:
            self._may_save = False                 # from here on nothing can be saved for this sheet any more
        said = self._said()
        if not self._sent:
            return Outcome("skipped", self._stopped or (f'The ERP did not save it and said: "{said}"' if said else "SAVE did not react. Nothing was saved"))
        status, message = self.answer = self._answer()      # now: it is gone when the page changes
        try:
            self._wait(self._said, "the ERP's message", 5)      # by then the page has also written its own log of the entry
        except (SkipSheet, BrowserError):
            pass
        if status != "SUCCESS":
            self._photograph()
        pieces = sum(r.total for r in sheet.rows)
        def look() -> list[dict[str, str]]:
            self._open_list()
            return [r for r in self._saved_rows(sheet.order) if r["jobpackno"] not in {e.no for e in self._before}]
        try:
            rows = self._again(look, after_save=True)
            if not rows and status == "SUCCESS":                    # it is saved, only the list does not show it yet. This looks once more, it never saves
                self.page.wait_for_timeout(2000)
                rows = self._again(look, after_save=True)
        except (SkipSheet, StopBatch, BrowserError):
            return Outcome("unsure", "SAVE was pressed, but the ERP list could not be read afterwards. Look in the ERP")
        if match := [r for r in rows if _number(r["quantity"]) == pieces]:
            self._list_at = time.monotonic()
            return Outcome("entered", "", match[-1]["jobpackno"], supplier=match[-1].get("supplier", ""))
        if rows:
            return Outcome("unsure", f"The ERP shows {_number(rows[-1]['quantity']):.0f} pieces for this order, the sheet has {pieces}. Look in the ERP", rows[-1]["jobpackno"])
        if status and status != "SUCCESS":
            return Outcome("skipped", f'The ERP did not save it and said: "{message or said or status}"')
        return Outcome("unsure", "SAVE was pressed, but the order is not in the ERP list. Look in the ERP")

    def _answer(self) -> tuple[str, str]:
        """Status and message of the ERP's answer to the save, empty when there was none."""
        try:
            data = self._reply.json()
            return str(data.get("Status") or ""), str(data.get("Message") or "")
        except (BrowserError, ValueError, AttributeError):
            return "", ""
