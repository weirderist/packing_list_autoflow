"""Records how the ERP pages are built while the owner clicks through them in a normal browser window.

    python -m tools.record_erp http://address-of-the-erp/ --name supplier

With --look and --try the owner only signs in and the program does the clicking: --look opens entries that are already in the ERP,
--try types one sheet of the answer key into the ERP, as practice mode does, and leaves without saving.

Every screen goes to data/erp_pages/<name>/ (private, never in git): a picture, the page, and a list of its fields and buttons.
Passwords are never read or saved. SAVE and delete are blocked, unless --allow-save is given.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import Error as BrowserError
from playwright.sync_api import Page, sync_playwright

from packflow.erp import ErpSettings, Session, StopBatch
from packflow.erp.driver import IN_USE, IN_USE_TEXT, LIST, TOOLS, VIEWPORT, SkipSheet
from packflow.older import no_login_try
from packflow.sheet import Sheet
from tools import truth

ROOT = Path(__file__).resolve().parent.parent
SECRET = "input[type=password], input[name*=pass i], input[id*=pass i], input[placeholder*=pass i], input[name*=pwd i], input[id*=pwd i]"

WATCH = r"""
(() => {
  if (window.__rec) return; window.__rec = true;
  const SECRET = %s, BLOCK = %s;
  const text = e => (e.value && /^(button|submit)$/.test(e.type) ? e.value : e.innerText || e.title || e.placeholder || "").trim().replace(/\s+/g, " ").slice(0, 80);
  const tell = (kind, e) => { try { window.__tell({kind, tag: e.tagName, id: e.id, name: e.name || "", cls: String(e.className?.baseVal ?? e.className ?? "").slice(0, 120), text: e.matches(SECRET) ? "" : text(e)}) } catch {} };
  const target = e => e.closest?.("button, a, input, select, [role=button], [onclick], li, td, th") || e;
  const danger = e => /^(save|update|delete|remove|submit)$/i.test(text(e)) || !/JobPackingListAdd/i.test(location.pathname) && /delete|trash|fa-(times|remove)/i.test((e.outerHTML || "").slice(0, 400));
  for (const type of ["pointerdown", "mousedown", "mouseup", "click"]) addEventListener(type, ev => {
    const e = target(ev.target); if (!e.matches) return;
    const login = !!document.querySelector("input[type=password]");
    if (BLOCK && !login && danger(e)) { ev.preventDefault(); ev.stopImmediatePropagation(); if (type === "click") tell("blocked", e); return }
    if (type === "click") tell("click", e);
  }, true);
  addEventListener("submit", ev => { if (BLOCK && !document.querySelector("input[type=password]")) { ev.preventDefault(); ev.stopImmediatePropagation() } }, true);
  addEventListener("change", ev => ev.target.matches && tell("change", ev.target), true);
})()
"""

# The page as text, without any password or security token, and a short list of what can be typed into or clicked.
SNAPSHOT = r"""
SECRET => {
  const secret = e => e.matches(SECRET) || /token|viewstate|eventvalidation/i.test((e.name || "") + (e.id || ""));
  const copy = document.documentElement.cloneNode(true);
  copy.querySelectorAll("input").forEach(e => { if (secret(e)) for (const a of [...e.attributes]) if (!["type", "id", "name", "class"].includes(a.name)) e.removeAttribute(a.name) });
  copy.querySelectorAll("script:not([src])").forEach(e => e.textContent = e.textContent.replace(/((?:pass\w*|pwd|token)["']?\s*[:=]\s*)(["']).*?\2/gi, "$1$2$2"));
  const items = [...document.querySelectorAll("input, select, textarea, button, a, table, [role=button], [role=tab], .select2-selection")].slice(0, 1500).map(e => {
    const r = e.getBoundingClientRect(), hidden = secret(e);
    return {tag: e.tagName.toLowerCase(), type: e.type || "", id: e.id, name: e.name || "", cls: String(e.className?.baseVal ?? e.className ?? ""), seen: r.width > 1 && r.height > 1,
      text: hidden ? "" : (e.tagName === "TABLE" ? [...e.querySelectorAll("th")].map(h => h.innerText.trim()).join(" | ") : (e.innerText || "").trim()).slice(0, 300),
      value: hidden || e.value === undefined ? "" : String(e.value).slice(0, 80), readonly: !!(e.readOnly || e.disabled), at: [r.left, r.top, r.width, r.height].map(Math.round)};
  });
  return {html: "<!doctype html>" + copy.outerHTML, items};
}
"""


class Recorder:
    def __init__(self, out: Path):
        self.out, self.number, self.due = out, 0, 0.0
        self.page: Page | None = None
        self.messages: list[str] = []
        self.scripts = []                  # answers of the server that are page scripts, kept later
        out.mkdir(parents=True, exist_ok=True)

    def note(self, line: str) -> None:
        with (self.out / "steps.txt").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def happened(self, source, event: dict) -> None:
        self.note(f"{event['kind']:8} {event['tag']} id={event['id']!r} name={event['name']!r} class={event['cls']!r} text={event['text']!r}")
        if event["kind"] == "blocked":
            print(f'  "{event["text"] or "This button"}" was blocked. Nothing was saved or deleted.')
        self.soon(source["page"])

    def soon(self, page: Page) -> None:
        """Takes the picture a moment later, when the page has reacted."""
        self.page, self.due = page, time.monotonic() + 0.8

    def message(self, box) -> None:
        self.note(f"message  {box.type}: {box.message!r}")
        if IN_USE.search(box.message):             # saying yes would throw out a colleague at work
            if box.type == "confirm":
                print(f"{IN_USE_TEXT}.")
                return box.dismiss()
            return box.accept()
        self.messages.append(box.message)
        box.accept() if box.type in ("alert", "beforeunload") else box.dismiss()

    def answer(self, response) -> None:
        if "/AxonScripts/" in response.url and response.url.split("?")[0].endswith(".js"):
            self.scripts.append(response)

    def keep_scripts(self) -> None:
        """The scripts of the ERP pages tell what a button really does."""
        while self.scripts:
            response = self.scripts.pop()
            path = self.out / "scripts" / re.sub(r"[^\w.]+", "_", urlsplit(response.url).path.split("/AxonScripts/")[1])
            try:
                if not path.exists():
                    data = response.body()
                    path.parent.mkdir(exist_ok=True)
                    path.write_bytes(data)
            except BrowserError:
                pass                               # the browser no longer has it; another page may load it again

    def take(self) -> None:
        self.keep_scripts()
        page, self.due = self.page, 0.0
        if page is None or page.is_closed():
            return
        try:
            frames = [(f.url, f.evaluate(SNAPSHOT, SECRET)) for f in page.frames]
            title = re.sub(r"\W+", "_", page.url.split("?")[0].rsplit("/", 1)[-1]) or "start"
            self.number += 1
            stem = self.out / f"{self.number:03}_{title}"
            page.screenshot(path=stem.with_suffix(".png"), mask=[page.locator(SECRET)])
        except BrowserError:                       # the page changed while we looked: try again
            return self.soon(page)
        for i, (url, shot) in enumerate(frames):
            part = f"_frame{i}" if i else ""
            stem.with_name(stem.name + part + ".html").write_text(shot["html"], encoding="utf-8")
            stem.with_name(stem.name + part + ".json").write_text(json.dumps({"url": url, "items": shot["items"]}, indent=0), encoding="utf-8")
        self.note(f"--- {stem.name}  {page.url}")
        print(f"  screen {self.number} recorded")


    def picture(self, page: Page, title: str) -> None:
        """A picture right now, for the guided tour."""
        self.note(f"tour     {title}")
        print(f"  {title}")
        page.wait_for_timeout(500)
        self.page = page
        self.take()


def tour(rec: Recorder, page: Page, address: str, look: list[str], sheet: Sheet | None) -> None:
    """The clicking, with the same code that later enters real sheets. Nothing is saved."""
    session = Session(ErpSettings(address, "supplier", "", "", difference_percent=100), practice=True)
    session.page, session.frame, session.messages = page, page.main_frame, rec.messages
    page.set_default_timeout(30_000)
    end = time.monotonic() + 600
    while "login" in page.url.lower() or page.locator("input[type=password]:visible").count():
        if time.monotonic() > end:
            return print("Nobody signed in within 10 minutes. Start again when you are ready.")
        page.wait_for_timeout(500)
    try:
        page.wait_for_load_state("load")           # the ERP is still moving on from the login
    except BrowserError:
        pass                                       # a slow page; the steps below try again by themselves
    print("Signed in. The program clicks by itself now. Please do not touch that window.")
    for order in look:
        _step(rec, page, f"Looking at the entry of order {order}", lambda: _look(rec, session, order))
    if sheet:
        _step(rec, page, f"Trying order {sheet.order} without saving", lambda: _try(rec, session, sheet))
    try:
        page.goto(session.origin + "/Login/Logout", wait_until="commit", timeout=10_000)       # else the login stays "in use"
        print("Signed out.")
    except BrowserError:
        pass


def _step(rec: Recorder, page: Page, title: str, work: Callable[[], None]) -> None:
    print(title)
    try:
        work()
    except (StopBatch, SkipSheet, BrowserError) as e:
        rec.note(f"FAILED   {title}: {e} {e.__cause__ or ''}")
        rec.picture(page, f"Stopped here: {str(e).splitlines()[0]}")


def _look(rec: Recorder, session: Session, order: str) -> None:
    session._open_list()
    if not session._saved_rows(order):
        raise SkipSheet(f"Order {order} is not in the list")
    table = session._js("read", LIST)
    row = next(i for i, r in enumerate(table["rows"]) if r[table["head"].index("refno")].startswith(order))
    session._find("cell", LIST, row, "Action", "[title=View]").click()
    session._to_entry()
    rec.picture(session.page, "Order Info")
    session._press("Packing Details")
    session._wait(session._grid, "the carton lines")
    rec.picture(session.page, "Packing Details")


def _try(rec: Recorder, session: Session, sheet: Sheet) -> None:
    session._open_list()
    if session._saved_rows(sheet.order):
        raise SkipSheet(f"Order {sheet.order} is already in the ERP")
    session._open_order(sheet)
    rec.picture(session.page, "Order Info")
    session._order_info(sheet)
    rec.picture(session.page, "Packing Details, empty")
    session._fill(sheet)
    rec.picture(session.page, "Packing Details, filled in. Every value fits")
    session._open_list()


@contextmanager
def _folder() -> Iterator[str]:
    """For the browser. The ERP's login lies in it, so it goes away again."""
    folder = tempfile.mkdtemp()
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def record(address: str, out: Path, allow_save: bool = False, headless: bool = False, drive: Callable[[Page], None] | None = None,
           look: list[str] | None = None, sheet: Sheet | None = None) -> int:
    """Returns the number of screens. `drive` plays the owner in the tests."""
    rec = Recorder(out)
    with _folder() as folder, sync_playwright() as pw:
        size = {"viewport": VIEWPORT} if headless or look or sheet else {"no_viewport": True}       # the program always works at one size
        ctx = pw.chromium.launch_persistent_context(str(no_login_try(Path(folder) / "chrome")), channel="chrome", headless=headless, args=["--start-maximized"], **size)
        ctx.expose_binding("__tell", rec.happened)
        ctx.add_init_script(TOOLS)
        ctx.add_init_script(WATCH % (json.dumps(SECRET), json.dumps(not allow_save)))

        def watch(page: Page) -> None:
            page.on("dialog", rec.message)
            page.on("load", lambda: rec.soon(page))
        ctx.on("page", watch)
        ctx.on("response", rec.answer)
        page = ctx.new_page()
        ctx.pages[0].close()                       # the empty one that the browser opens by itself
        try:
            page.goto(address, wait_until="domcontentloaded", timeout=30_000)
        except BrowserError:
            print("The ERP did not open from this PC. Check the address, or run this on the office PC.")
            return 0
        if drive:
            drive(page)
        if look or sheet:
            try:
                tour(rec, page, address, look or [], sheet)
            except BrowserError:
                print("The window was closed before the tour was finished.")
            return rec.number
        while ctx.pages and not (drive and not rec.due):
            try:
                ctx.pages[0].wait_for_timeout(200)
                if rec.due and time.monotonic() > rec.due:
                    rec.take()
            except BrowserError:                   # a window was closed
                continue
    return rec.number


def main() -> None:
    p = argparse.ArgumentParser(description="Records the ERP pages while you click through them.")
    p.add_argument("address")
    p.add_argument("--name", default="supplier", help="name of the recording, for example supplier or master")
    p.add_argument("--allow-save", action="store_true", help="do not block SAVE and delete")
    p.add_argument("--look", nargs="*", default=[], metavar="ORDER", help="open these entries, which are already in the ERP")
    p.add_argument("--try", dest="sample", metavar="SAMPLE", help="type this sheet of the answer key, for example s23, without saving")
    a = p.parse_args()
    if a.allow_save and (a.look or a.sample):
        p.error("--allow-save cannot be used with --look or --try")
    out = ROOT / "data" / "erp_pages" / re.sub(r"\W+", "_", a.name) / time.strftime("%Y%m%d_%H%M%S")
    guided = a.look or a.sample
    print("A Chrome window opens. " + ("Only sign in there. The program does the rest and closes the window." if guided else
          "Sign in and work slowly, as you always do. Wait a second after every click."))
    print("SAVE and delete are " + ("NOT blocked: what you save is real." if a.allow_save else "blocked, so nothing can change in the ERP."))
    print("Your password is not recorded." + ("" if guided else " Close the Chrome window when you have finished.") + "\n")
    sheet = truth.load()[a.sample] if a.sample else None
    print(f"\n{record(a.address, out, a.allow_save, look=a.look, sheet=sheet)} screens recorded in {out}")


if __name__ == "__main__":
    main()
