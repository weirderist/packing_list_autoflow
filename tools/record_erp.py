"""Records how the ERP pages are built while the owner clicks through them in a normal browser window.

    python -m tools.record_erp http://address-of-the-erp/ --name supplier

Every screen goes to data/erp_pages/<name>/ (private, never in git): a picture, the page, and a list of its fields and buttons.
Passwords are never read or saved. SAVE and delete are blocked, unless --allow-save is given.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Callable
from pathlib import Path

from playwright.sync_api import Error as BrowserError
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SECRET = "input[type=password], input[name*=pass i], input[id*=pass i], input[placeholder*=pass i], input[name*=pwd i], input[id*=pwd i]"

WATCH = r"""
(() => {
  if (window.__rec) return; window.__rec = true;
  const SECRET = %s, BLOCK = %s;
  const text = e => (e.value && /^(button|submit)$/.test(e.type) ? e.value : e.innerText || e.title || e.placeholder || "").trim().replace(/\s+/g, " ").slice(0, 80);
  const tell = (kind, e) => { try { window.__tell({kind, tag: e.tagName, id: e.id, name: e.name || "", cls: String(e.className?.baseVal ?? e.className ?? "").slice(0, 120), text: e.matches(SECRET) ? "" : text(e)}) } catch {} };
  const target = e => e.closest?.("button, a, input, select, [role=button], [onclick], li, td, th") || e;
  const danger = e => /^(save|update|delete|remove|submit)$/i.test(text(e)) || /delete|trash|fa-(times|remove)/i.test((e.outerHTML || "").slice(0, 400));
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
  copy.querySelectorAll("input").forEach(e => { if (secret(e)) e.removeAttribute("value") });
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
        box.accept() if box.type in ("alert", "beforeunload") else box.dismiss()

    def take(self) -> None:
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


def record(address: str, out: Path, allow_save: bool = False, headless: bool = False, drive: Callable[[Page], None] | None = None) -> int:
    """Returns the number of screens. `drive` plays the owner in the tests."""
    rec = Recorder(out)
    with sync_playwright() as pw:
        ctx = pw.chromium.launch(channel="chrome", headless=headless, args=["--start-maximized"]).new_context(no_viewport=True)
        ctx.expose_binding("__tell", rec.happened)
        ctx.add_init_script(WATCH % (json.dumps(SECRET), json.dumps(not allow_save)))

        def watch(page: Page) -> None:
            page.on("dialog", rec.message)
            page.on("load", lambda: rec.soon(page))
        ctx.on("page", watch)
        page = ctx.new_page()
        try:
            page.goto(address, wait_until="domcontentloaded", timeout=30_000)
        except BrowserError:
            print("The ERP did not open from this PC. Check the address, or run this on the office PC.")
            return 0
        if drive:
            drive(page)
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
    a = p.parse_args()
    out = ROOT / "data" / "erp_pages" / re.sub(r"\W+", "_", a.name) / time.strftime("%Y%m%d_%H%M%S")
    print("A Chrome window opens. Sign in and work slowly, as you always do. Wait a second after every click.")
    print("SAVE and delete are " + ("NOT blocked: what you save is real." if a.allow_save else "blocked, so nothing can change in the ERP."))
    print("Your password is not recorded. Close the Chrome window when you have finished.\n")
    print(f"\n{record(a.address, out, a.allow_save)} screens recorded in {out}")


if __name__ == "__main__":
    main()
