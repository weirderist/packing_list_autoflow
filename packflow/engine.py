"""Runs a batch in the background. One thread types sheets into the ERP; another reads photos and stays one sheet ahead.

The person's commands only change `mode`; the typing thread acts on it between two sheets, so a save is never interrupted.
idle -> running -> finishing -> idle, running -> pausing -> paused -> running, any of them -> stopping -> idle
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import checks, correct, inbox, paths, settings
from .inbox import Refused
from .reader import ReaderError
from .store import Store, reason, to_sheet

log = logging.getLogger("packflow")
STARTING = "The program is starting again"
RESULTS = ("entered", "practised", "skipped", "unsure")


@dataclass
class Parts:
    """The reader and the ERP, passed in so that tests can use others."""
    read_photo: Callable                                  # (photo) -> Reading
    session: Callable[[settings.Settings], object]        # a context manager with enter(sheet, saving)
    stop_batch: type[Exception]
    load_models: Callable[[], object] = lambda: None      # raises ReaderError


class Cancelled(Exception):
    """The person skipped the sheet, or restarted, before SAVE was pressed."""


def load_parts() -> Parts:
    try:
        from .reader import load_models, read_photo
    except ImportError:
        log.exception("reader")
        raise Refused("The photo reader is not available yet") from None
    try:
        from .erp import ErpSettings, Session, StopBatch
    except ImportError:
        log.exception("erp")
        raise Refused("The ERP connection is not available yet") from None
    return Parts(read_photo, lambda chosen: Session(for_erp(ErpSettings, chosen), chosen.practice), StopBatch, load_models)


def for_erp(kind: type, chosen: settings.Settings):
    """Our settings in the form the ERP part wants."""
    return kind(address=chosen.erp_url, login=chosen.login, user=chosen.user, password=chosen.password,
                browser={"edge": "msedge"}.get(chosen.browser, chosen.browser), difference_percent=chosen.over_percent,
                ship_default={"sea": "SEA", "air": "AIR"}.get(chosen.ship, ""), profile_dir=paths.home() / "Browser")


class Engine:
    def __init__(self, store: Store, box: inbox.Inbox, parts: Callable[[], Parts] = load_parts,
                 load_settings: Callable[[], settings.Settings] = settings.load):
        self.store, self.inbox = store, box
        self._load_parts, self._load_settings = parts, load_settings
        self._parts: Parts | None = None
        self.mode = "idle"
        self.batch: int | None = None
        self.stopped_by = ""             # why the batch paused by itself
        self.typing: int | None = None   # the sheet that is in the ERP now
        self.cancelled = False           # the person skipped it before SAVE
        self.reading = False             # a photo is being read, also for a moment after Stop
        self.changed = threading.Condition(threading.RLock())
        store.recover()
        self._threads = [threading.Thread(target=work, daemon=True) for work in (self._type_sheets, self._read_sheets)]
        for thread in self._threads:
            thread.start()

    # --- commands from the person

    def start(self) -> None:
        self._load()
        with self.changed:
            if self.mode != "idle":
                raise Refused(STARTING if self.mode == "closed" else "A batch is already running")
            self._prepare()
            photos, waiting = self.inbox.look()[0], self.store.in_state("waiting")
            if not photos and not waiting:
                raise Refused("There are no new photos")
            batch = self.store.new_batch() if photos else waiting[-1]["batch"]
            for sheet in waiting:
                self.store.put_in_batch(sheet["id"], batch)
            taken = [self._take(photo, batch) for photo in photos]
            if not waiting and not any(taken):
                self.store.drop_empty_batch(batch)
                raise Refused("The photos are still in use by another program. Try again in a moment.")
            self._go(batch)

    def pause(self) -> None:
        with self.changed:
            if self.mode not in ("running", "finishing"):
                raise Refused("No batch is running")
            self._set("pausing")

    def resume(self) -> None:
        self._load()
        with self.changed:
            if self.mode not in ("paused", "pausing"):
                raise Refused("The batch is not paused")
            self._prepare()
            self.stopped_by = ""
            self._set("running")

    def stop(self) -> None:
        with self.changed:
            if self.mode == "idle":
                raise Refused("No batch is running")
            self._set("stopping")

    def skip(self, sheet: int) -> None:
        """A sheet that is being typed is dropped at the latest just before SAVE. Once SAVE is pressed it cannot be skipped."""
        with self.changed:
            if sheet == self.typing and self.store.sheet(sheet)["state"] == "entering":
                self.cancelled = True
            elif not self.store.move(sheet, ["waiting", "reading", "ready"], "skipped", problems=[reason("Skipped by you")]):
                raise Refused("This sheet is being saved or is already done. It cannot be skipped.")
            self.changed.notify_all()

    def retry(self, sheet: int, photo: Path | None = None) -> None:
        """Read a skipped sheet again, from a new photo if there is one."""
        self._again([sheet], ["skipped", "retake"], "Only a skipped sheet can be tried again",
                    {"path": str(photo), "name": photo.name, "hash": ""} if photo else {})

    def correct(self, sheet: int, form: dict) -> dict:
        """The person has corrected a skipped sheet. When every rule is satisfied it is entered without reading the photo again."""
        self._load()
        with self.changed:
            record = self.store.sheet(sheet)
            if not record or record["state"] not in ("skipped", "retake"):
                raise Refused("Only a skipped sheet can be corrected")
            if self.mode == "closed":
                raise Refused(STARTING)
            fixed, answer = correct.judge(record, form)
            if fixed is None:
                return answer
            if self.mode == "idle":
                self._prepare()
            first = record["by_hand"] or json.dumps(record["sheet"] or {})
            self.store.move(sheet, ["skipped", "retake"], "waiting", sheet=fixed, boxes=correct.boxes(record, form),
                            confirmed=answer["confirmed"], by_hand=first, problems=[], erp_no="")
            if self.mode == "idle":
                self._go(record["batch"])
            else:
                self.store.put_in_batch(sheet, self.batch)
                self.changed.notify_all()
            return answer

    def enter_for_real(self, batch: int) -> None:
        """Sheets that were only practised go through again, now with SAVE."""
        if self._load_settings().practice:
            raise Refused("Turn practice mode off in Settings first")
        self._again([s["id"] for s in self.store.in_state("practised", batch=batch)], ["practised"], "This batch has no practised sheets", {}, keep=True)

    def _again(self, sheets: list[int], before: list[str], refusal: str, values: dict, keep: bool = False) -> None:
        self._load()
        with self.changed:
            if self.mode == "closed":
                raise Refused(STARTING)
            if self.mode == "idle":
                self._prepare()
            fresh = {"problems": [], "erp_no": ""}
            read_again = {"boxes": [], "page": "", "sheet": "", "order_no": "", "confirmed": [], "by_hand": ""}
            new = lambda s: fresh if keep and self.store.sheet(s)["by_hand"] else fresh | read_again
            moved = [s for s in sheets if self.store.move(s, before, "waiting", **new(s), **values)]
            if not moved:
                raise Refused(refusal)
            if self.mode == "idle":
                self._go(self.store.sheet(moved[0])["batch"])
            else:
                for sheet in moved:
                    self.store.put_in_batch(sheet, self.batch)
                self.changed.notify_all()

    def remove(self, sheet: int) -> None:
        with self.changed:
            if not self.store.move(sheet, ["skipped", "retake"], "removed"):
                raise Refused("Only a skipped sheet can be removed from the list")

    def found_in_erp(self, sheet: int, found: bool) -> None:
        with self.changed:
            if not self.store.move(sheet, ["unsure"], "entered" if found else "waiting", problems=[]):
                raise Refused("This sheet does not need an answer any more")
            self.changed.notify_all()

    def is_busy(self) -> bool:
        """A batch is open, paused or not, or a photo is still being read."""
        return self.mode != "idle" or self.reading

    def end(self) -> None:
        """From now on nothing can start. Refused while a sheet is being saved."""
        with self.changed:
            if self.store.in_state("saving"):
                raise Refused("A sheet is being saved. Wait a moment and try again.")
            self._set("closed")

    def close(self) -> None:
        """End the threads, for Restart and exit. Not while holding `changed`: the threads need it to end."""
        self.end()
        for thread in self._threads:
            thread.join(15)

    # --- inside

    def _load(self) -> None:
        """The reader is loaded once and kept. The first time takes seconds, so the page must not wait for it: call without the lock."""
        parts = self._load_parts()
        try:
            parts.load_models()
        except ReaderError as error:
            log.exception("reader")
            raise Refused(str(error)) from None
        self._parts = parts

    def _prepare(self) -> None:
        chosen = self._load_settings()
        if chosen.missing():
            raise Refused(f"Fill in the {' and the '.join(chosen.missing())} in Settings first")

    def _take(self, photo: Path, batch: int) -> bool:
        """Move a photo into the batch. It is written down first, so a power cut in between cannot lose it."""
        target = paths.free_name(paths.batch(batch), photo.name)
        sheet = self.store.add_sheet(batch, photo.name, target)
        try:
            os.rename(photo, target)
            return True
        except OSError:
            self.store.forget_sheet(sheet)
            return False

    def _go(self, batch: int) -> None:
        self.batch, self.stopped_by = batch, ""
        self.store.set_batch(batch, "running")
        self._set("running")

    def _set(self, mode: str) -> None:
        if self.mode != "closed":
            self.mode = mode
        self.changed.notify_all()

    def _halt(self, text: str) -> None:
        """Pause because of something only a person can put right."""
        with self.changed:
            self.stopped_by = text
            if self.mode in ("running", "finishing"):
                self._set("pausing")

    # --- typing thread. The ERP session is opened, used and closed only here.

    def _type_sheets(self) -> None:
        session = chosen = None
        while True:
            try:
                with self.changed:
                    while (step := self._next_step()) is None:
                        self.changed.wait()
                if step in ("rest", "quit"):
                    self._close_session(session)
                    session = None
                    if step == "quit":
                        return
                    self._settle()
                    continue
                if session is None:
                    chosen = self._load_settings()
                    session = self._open_session(chosen)
                if session is not None and not self._enter(session, step["id"], chosen):
                    self._close_session(session)
                    session = None
            except Exception:
                log.exception("typing")
                self.typing = None
                self._halt("The program had an internal error. Press Resume to carry on.")

    def _next_step(self):
        """None: wait. A sheet: type it. "rest": close the ERP, then settle. "quit": end."""
        if self.mode == "closed":
            return "quit"
        if self.mode in ("idle", "paused"):
            return None
        if self.mode == "running":
            if ready := self.store.in_state("ready", batch=self.batch):
                return ready[0]
            if self.store.in_state("waiting", "reading", batch=self.batch):
                return None
            self.mode = "finishing"
        return "rest"

    def _settle(self) -> None:
        with self.changed:
            if self.mode == "stopping":
                self.store.tidy(self.batch)
                self.store.set_batch(self.batch, "stopped")
                self._set("idle")
            elif self.mode == "pausing":
                self._set("paused")
            elif self.mode == "finishing":
                if self.store.in_state("waiting", "reading", "ready", batch=self.batch):
                    self._set("running")
                else:
                    self.store.tidy(self.batch)
                    self.store.set_batch(self.batch, "finished")
                    self._set("idle")

    def _open_session(self, chosen: settings.Settings):
        try:
            return self._parts.session(chosen).__enter__()
        except self._parts.stop_batch as stop:
            self._halt(chosen.scrub(str(stop)))
        except Exception:
            log.exception("opening the ERP")
            self._halt("The ERP could not be opened. Check the internet and the ERP address, then press Resume.")
        return None

    def _close_session(self, session) -> None:
        if session is not None:
            try:
                session.__exit__(None, None, None)
            except Exception:
                log.exception("closing the ERP")

    def _enter(self, session, sheet: int, chosen: settings.Settings) -> bool:
        """Type one sheet. False when the session must be opened again."""
        with self.changed:
            record = self.store.sheet(sheet)
            if self.mode != "running" or record["state"] != "ready":
                return True
            if twin := self.store.same_order(record, chosen.practice):
                self.store.move(sheet, ["ready"], "skipped", problems=[reason(f"Order {record['order_no']} {_where(twin)}")])
                self.changed.notify_all()
                return True
            self.store.move(sheet, ["ready"], "entering")
            self.typing, self.cancelled = sheet, False
            self.changed.notify_all()       # the reader can take the next photo

        def saving() -> None:
            """Called just before SAVE is pressed. An error here means SAVE is not pressed."""
            with self.changed:
                if self.cancelled or self.mode == "closed":
                    raise Cancelled
                if not self.store.move(sheet, ["entering", "saving"], "saving"):
                    raise Cancelled
                self.changed.notify_all()

        good, state, text, erp_no, asks = True, "", "", "", ()
        try:
            outcome = session.enter(to_sheet(record), saving, record["confirmed"])
            if outcome.state not in RESULTS:
                raise ValueError("unknown outcome")
            state, text, erp_no, asks = outcome.state, outcome.reason, outcome.erp_no, outcome.questions
        except Cancelled:
            good = False
        except self._parts.stop_batch as stop:
            good, text = False, str(stop)
            self._halt(chosen.scrub(text))
            state = "ready"
        except Exception:
            log.exception("typing a sheet")
            good, state, text = False, "skipped", "The ERP stopped answering. Nothing was saved. Try again later."
        with self.changed:
            pressed = self.store.sheet(sheet)["state"] == "saving"
            if pressed and not good:
                state, text = "unsure", "The ERP stopped answering during the save. Look in the ERP whether the order is there."
            elif not pressed and self.cancelled and state not in ("entered", "unsure"):
                state, text = "skipped", "Skipped by you"
            problems = [reason(chosen.scrub(text))] if text and state in ("skipped", "unsure") else []
            if asks and state == "skipped" and not self.cancelled:
                problems = [{"code": "quantity", "text": t, "row": None} for t in asks]
            self.store.move(sheet, ["entering", "saving"], state or "waiting", problems=problems, erp_no=erp_no or "")
            self.typing = None
            self.changed.notify_all()
        return good

    # --- reading thread

    def _read_sheets(self) -> None:
        while True:
            try:
                with self.changed:
                    self.reading = False
                    while (record := self._next_photo()) is None:
                        if self.mode == "closed":
                            return
                        self.changed.wait()
                try:
                    state, values = self._read(record)
                except ReaderError as error:              # no photo can be read, so the others are not tried
                    log.exception("reader")
                    with self.changed:
                        self.store.move(record["id"], ["reading"], "waiting")
                        self._halt(str(error))
                    continue
                with self.changed:
                    # does nothing when the sheet was skipped or the batch was stopped in the meantime
                    self.store.move(record["id"], ["reading"], state, **values)
                    self.changed.notify_all()
            except Exception:
                log.exception("reading")
                self._halt("The program had an internal error. Press Stop, then Start.")

    def _next_photo(self) -> dict | None:
        if self.mode != "running" or self.store.in_state("ready", batch=self.batch):
            return None
        waiting = self.store.in_state("waiting", batch=self.batch)
        if waiting and self.store.move(waiting[0]["id"], ["waiting"], "reading"):
            self.reading = True
            self.changed.notify_all()
            return waiting[0]
        return None

    def _read(self, record: dict) -> tuple[str, dict]:
        """The next state of the sheet and the values to keep with it."""
        if record["by_hand"]:
            left = checks.unanswered(checks.check(to_sheet(record)), record["confirmed"])
            return ("skipped" if left else "ready"), {"problems": [{"code": p.code, "text": p.text, "row": p.row} for p in left]}
        chosen, photo = self._load_settings(), Path(record["path"])
        try:
            with open(photo, "rb") as file:
                fingerprint = hashlib.file_digest(file, "sha256").hexdigest()
        except OSError:
            return "retake", {"problems": [reason("The photo file is missing. Add the photo again.")]}
        self.store.set_hash(record["id"], fingerprint)
        if twin := self.store.same_photo(record, fingerprint, chosen.practice):
            return "skipped", {"problems": [reason(f"The same photo {_where(twin)}")]}
        try:
            reading = self._parts.read_photo(photo)
            values = {"page": str(reading.page or ""), "boxes": [[int(n) for n in box] for box in reading.row_boxes or []]}
            sheet = reading.sheet
            if sheet is not None:
                values["sheet"] = sheet
            if reading.retake or sheet is None:
                return "retake", values | {"problems": [reason(reading.retake or "No packing list was found in the photo")]}
            problems = [{"code": p.code, "text": p.text, "row": p.row} for p in checks.check(sheet)]
        except ReaderError:
            raise
        except Exception:
            log.exception("reading a photo")
            return "skipped", {"problems": [reason("The photo could not be read. Try again or take a new photo.")]}
        if not sheet.ship:
            if chosen.ship == "ask":
                problems.append(reason("The sheet does not say Sea or Air"))
            sheet.ship = {"sea": "SEA", "air": "AIR"}.get(chosen.ship, "")
        return ("skipped" if problems else "ready"), values | {"problems": problems}


def _where(twin: dict) -> str:
    at = f"in batch {twin['batch']}, sheet {twin['pos']}"
    if twin["state"] == "entered":
        return f"was already entered {at}"
    if twin["state"] == "unsure":
        return f"is also {at}, which must be looked up in the ERP first"
    return f"is also {at}"
