"""The reports in data/reports, and what they say together. relay/training.mjs brings them, packflow/reports.py makes them. Everything here also works without internet."""
from __future__ import annotations

import base64
import html
import json
import os
import re
import subprocess
import threading
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KINDS = {"pressed": "Report button","error": "Fault in the program", "page": "Fault on the page", "question": "Same question again", "halt": "Entering stopped", "sheet": "Sheet needs a person", "corrected": "Corrected by a person"}
ERRORS = ("error", "page", "question", "halt")               # the program did something wrong or could not go on
ACTIVE = 7                                                  # days without a word, then a PC does not count as active
NAME = re.compile(r"[\w.-]{1,120}\.zip")
PHONE_DAYS, PHONE_FILES = 60, 300                            # what a phone gets when it is linked: problem reports of so many days, and the last count of each PC
LARGEST = 20 * 1024 * 1024                                  # of one part of a report: a damaged or strange file must not fill the memory


def folder() -> Path:
    """Private, never in git. TRAINING_DATA is what relay/training.mjs uses too."""
    return Path(os.environ.get("TRAINING_DATA") or ROOT / "data")


class Box:
    def __init__(self):
        self._known: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._syncing = threading.Lock()
        self.link = ""                                      # for the phone's QR code, only while it is shown

    # --- reading

    def all(self) -> list[dict]:
        """Every report, the newest first. A file is opened once."""
        with self._lock:
            found = {f.name: f for f in (folder() / "reports").glob("*.zip")} if (folder() / "reports").is_dir() else {}
            self._known = {name: r for name, r in self._known.items() if name in found}
            for name, file in found.items():
                if name not in self._known:
                    self._known[name] = {**_head(file), "file": name}
            return sorted(self._known.values(), key=lambda r: (r["at"], r["file"]), reverse=True)

    def part(self, name: str, inside: str) -> bytes:
        """One file of a report, nothing when it is not there."""
        file = folder() / "reports" / name
        if not NAME.fullmatch(name) or not file.is_file():
            raise KeyError(name)
        with zipfile.ZipFile(file) as z:
            if inside not in z.namelist() or z.getinfo(inside).file_size > LARGEST:
                return b""
            return z.read(inside)

    def one(self, name: str) -> dict:
        """Everything of a report except its pictures."""
        report = json.loads(self.part(name, "report.json").decode("utf-8") or "{}")
        with zipfile.ZipFile(folder() / "reports" / name) as z:
            has = z.namelist()
        return {"file": name, "kind_name": KINDS.get(report.get("kind"), str(report.get("kind"))), "report": report, "log": self.part(name, "log.txt").decode("utf-8", "replace"),
                "has": [n for n in ("photo.jpg", "page.html", "erp.jpg", "window.jpg") if n in has]}

    def page(self, name: str) -> bytes:
        """The program's page as that person had it, complete in one file: our own style sheet and the photo of the report go into it."""
        text = self.part(name, "page.html").decode("utf-8", "replace")
        text = re.sub(r"(?is)<script\b.*?</script\s*>", "", text)
        style = (ROOT / "packflow/ui/app.css").read_text("utf-8")
        text = re.sub(r'<link[^>]*href="/app\.css"[^>]*>', lambda _: f"<style>{style}</style>", text)
        photo = self.part(name, "photo.jpg")
        picture = "data:image/jpeg;base64," + base64.b64encode(photo).decode() if photo else "data:,"
        return re.sub(r'src="/api/(?:page|photo)[^"]*"', lambda _: f'src="{picture}"', text).encode("utf-8")

    # --- what they say together

    def state(self) -> dict:
        reports, notes, now = self.all(), _notes(), datetime.now()
        seen = set(notes["seen"])
        problems = [{"file": r["file"], "at": r["at"], "pc": r["pc"], "version": r["version"], "kind": r["kind"], "kind_name": KINDS.get(r["kind"], r["kind"]), "text": r["text"][:300],
                     "error": r["kind"] in ERRORS, "new": r["file"] not in seen} for r in reports if r["kind"] != "usage"]
        pcs = self._pcs(reports, now)
        add = lambda *path: sum(_deep(pc, *path) for pc in pcs)
        done = {span: {"entered": add("done", span, "entered"), "without": add("done", span, "without")} for span in ("today", "week", "all")}
        last = datetime.fromisoformat(notes["synced"]) if notes["synced"] else None
        return {"pcs": pcs, "installations": len(pcs), "active": sum(pc["active"] for pc in pcs), "done": done, "problems": problems[:500], "all_problems": len(problems), "kinds": KINDS,
                "errors": sum(p["error"] for p in problems), "new_errors": sum(p["error"] and p["new"] for p in problems),
                "synced": notes["synced"], "came": notes["came"], "fault": notes["fault"], "overdue": last is not None and now - last > timedelta(days=6), "syncing": self._syncing.locked(), "phone": _phone(),
                "numbers_from": min((pc["counted"] for pc in pcs if pc["counted"]), default="")}

    @staticmethod
    def _pcs(reports: list[dict], now: datetime) -> list[dict]:
        out = {}
        for r in reports:                                   # the newest first
            pc = out.setdefault(r["pc"], {"pc": r["pc"], "heard": r["at"], "version": r["version"], "windows": _windows(r["windows"]), "count": None, "errors": 0, "later": {}})
            if r["kind"] == "usage" and pc["count"] is None:
                pc["count"] = r
            pc["errors"] += r["kind"] in ERRORS
            for sheet, when in (r.get("entered") or {}).items():
                pc["later"][sheet] = max(when, pc["later"].get(sheet, ""))
        today, week = f"{now:%Y-%m-%d}", f"{now - timedelta(days=6):%Y-%m-%d}"
        for pc in out.values():
            count = pc.pop("count") or {}
            days, total = count.get("days") or {}, count.get("total") or {}
            span = lambda first: {k: sum(_whole(d.get(k)) for day, d in days.items() if day >= first and isinstance(d, dict)) for k in ("entered", "without", "questions")}
            pc.update(supplier=str(count.get("supplier") or ""), since=str(count.get("since") or "")[:10], practice=bool(count.get("practice")), seconds=count.get("seconds"), counted=count.get("at", ""),
                      active=pc["heard"] >= f"{now - timedelta(days=ACTIVE):%Y-%m-%d %H:%M:%S}", total={k: _whole(v) for k, v in total.items()},
                      done={"today": span(today), "week": span(week), "all": {k: _whole(total.get(k)) for k in ("entered", "without", "questions")}})
            for when in pc.pop("later").values():                   # a PC sends its count a while after the work, but a report at once
                if when > pc["counted"]:
                    for name in ["all"] + ["week"] * (when >= week) + ["today"] * (when >= today):
                        pc["done"][name]["entered"] += 1
        return list(out.values())

    def look(self, names: list[str] | None) -> None:
        """These reports are no longer new. None: all of them."""
        notes = _notes()
        here = {r["file"] for r in self.all()}
        notes["seen"] = sorted(here if names is None else (set(notes["seen"]) | set(names)) & here)
        _write(notes)

    # --- the owner's phone: it fetches the reports from Cloudflare itself (relay/src/control.html), this PC only links it

    def for_phone(self) -> dict:
        """What the phone gets at once. What comes later it finds at Cloudflare."""
        reports, first = self.all(), f"{datetime.now() - timedelta(days=PHONE_DAYS):%Y-%m-%d}"
        counts = {}
        for r in reports:                                   # the newest first
            if r["kind"] == "usage":
                counts.setdefault(r["pc"], r["file"])
        here = {r["file"] for r in reports}
        return {"seen": [n for n in _notes()["seen"] if n in here], "files": [*counts.values(), *[r["file"] for r in reports if r["kind"] != "usage" and r["at"] >= first][:PHONE_FILES]]}

    def phone(self, what: str) -> str:
        """phone: a new link, and a phone that was linked before is cut off. phone-done: the link is used up. phone-off: no phone may look. Why it did not work, or ""."""
        with self._syncing:
            self.link = ""
            fault, out = _relay(what, json.dumps(self.for_phone()) if what == "phone" else "")
            if not fault and what == "phone":
                self.link = json.loads(out.strip().splitlines()[-1])["link"]
            return fault

    # --- the only other thing that uses the internet

    def sync(self) -> None:
        """Brings what waits at Cloudflare to this PC. Runs once for each press of the button."""
        if not self._syncing.acquire(blocking=False):
            return
        try:
            before, photos = {r["file"] for r in self.all()}, _photos()
            fault = _collect()
            reports = [r for r in self.all() if r["file"] not in before]
            notes = _notes()
            notes["fault"] = fault
            notes["came"] = {"photos": _photos() - photos, "reports": sum(r["kind"] != "usage" for r in reports), "counts": sum(r["kind"] == "usage" for r in reports)}
            if not fault:
                notes["synced"] = datetime.now().isoformat(" ", "seconds")
            _write(notes)
        finally:
            self._syncing.release()


def _phone() -> str:
    """Since when a phone may look; "" when none may."""
    try:
        return datetime.fromisoformat(json.loads((folder() / "control_phone.json").read_text("utf-8"))["at"].replace("Z", "+00:00")).astimezone().replace(tzinfo=None).isoformat(" ", "seconds")
    except (OSError, ValueError, KeyError, AttributeError):
        return ""


def _collect() -> str:
    fault, out = _relay("collect")
    bad = re.search(r"(\d+) could not be opened", out)
    return fault or (f"{bad[1]} of them could not be opened. They may be damaged; Cloudflare deletes them after 7 days." if bad else "")


def _relay(command: str, given: str = "") -> tuple[str, str]:
    """Why it did not work, in plain words, or "", and what relay/training.mjs printed."""
    if not (folder() / "training_box.json").is_file():
        return "The key file data/training_box.json is not on this PC. Without it nothing can be opened.", ""
    try:
        done = subprocess.run(["node", str(ROOT / "relay/training.mjs"), command], input=given, cwd=str(ROOT), env={**os.environ, "TRAINING_DATA": str(folder())}, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=1800, creationflags=subprocess.CREATE_NO_WINDOW)
    except FileNotFoundError:
        return "Node is not installed on this PC.", ""
    except subprocess.TimeoutExpired:
        return "It took longer than half an hour and was stopped. Try again: what came is kept.", ""
    if done.returncode == 0:
        return "", done.stdout
    if answer := re.search(r"The relay answered (\d+)", done.stderr):
        if answer[1] == "404":
            return "The relay at Cloudflare is an older version that knows no phone. Put the new one online first: node relay/training.mjs deploy", ""
        return "The free limit of Cloudflare for today is used up. Try again tomorrow." if answer[1] == "429" else f"Cloudflare answered with a fault ({answer[1]}). Try again later.", ""
    if re.search(r"fetch failed|ENOTFOUND|ECONN|ETIMEDOUT|EAI_AGAIN|UND_ERR", done.stderr):
        return "Cloudflare could not be reached. Check the internet, then try again.", ""
    return f"It stopped: {(done.stderr.strip().splitlines() or ['no reason given'])[-1][:200]}", ""


def _photos() -> int:
    where = folder() / "from_phones"
    return sum(f.suffix == ".jpg" for f in where.iterdir()) if where.is_dir() else 0


def _head(file: Path) -> dict:
    """What the lists need of a report. A damaged file is a report too: nothing disappears in silence."""
    try:
        with zipfile.ZipFile(file) as z:
            if z.getinfo("report.json").file_size > LARGEST:
                raise ValueError("too large")
            r = json.loads(z.read("report.json").decode("utf-8"))
        out = {k: str(r.get(k) or "") for k in ("kind", "text", "at", "version", "windows", "pc")}
        datetime.fromisoformat(out["at"])
        if out["kind"] != "usage":                          # sheets that this report says were entered: they are newer than the last count
            sheets = [r["sheet"]] if isinstance(r.get("sheet"), dict) else []
            out["entered"] = {str(s["id"]): str(s["updated"]) for s in [*sheets, *(r.get("recent") or [])] if s.get("state") == "entered" and s.get("updated")}
        return {**out, **({k: r.get(k) for k in ("total", "days", "supplier", "since", "seconds", "practice", "problems")} if out["kind"] == "usage" else {})}
    except (OSError, ValueError, KeyError, AttributeError, zipfile.BadZipFile):
        at = datetime.fromtimestamp(file.stat().st_mtime).isoformat(" ", "seconds")
        return {"kind": "error", "text": "This report cannot be opened: the file is damaged", "at": at, "version": "", "windows": "", "pc": "unknown"}


def _windows(version: str) -> str:
    try:
        a, b, build = (int(n) for n in version.split(".")[:3])
    except ValueError:
        return ""
    return {(6, 1): "7", (6, 2): "8", (6, 3): "8.1"}.get((a, b)) or ("11" if build >= 22000 else "10")


def _whole(value) -> int:
    return value if type(value) is int and value >= 0 else 0


def _deep(value, *path) -> int:
    for key in path:
        value = value.get(key, {}) if isinstance(value, dict) else {}
    return _whole(value)


def _notes() -> dict:
    fresh = {"synced": "", "came": None, "fault": "", "seen": []}
    try:
        kept = json.loads((folder() / "control.json").read_text("utf-8"))
        return {**fresh, **{k: v for k, v in kept.items() if k in fresh}}
    except (OSError, ValueError, AttributeError):
        return fresh


def _write(notes: dict) -> None:
    folder().mkdir(parents=True, exist_ok=True)
    part = folder() / "control.part"
    part.write_text(json.dumps(notes, indent=1), "utf-8")
    for _ in range(20):
        try:
            os.replace(str(part), str(folder() / "control.json"))
            return
        except PermissionError:                             # another program reads it just now
            time.sleep(0.05)
