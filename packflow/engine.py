"""Runs the queue of batches in the background, first come, first served. One thread types sheets into the ERP; another reads photos and stays
one sheet ahead; a third makes a batch of the photos that arrive together.

The person's commands only change `mode`; the typing thread acts on it between two sheets, so a save is never interrupted.
idle -> running -> finishing -> idle, running -> pausing -> paused -> running, any of them -> stopping -> idle
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import checks, correct, inbox, paths, settings
from .inbox import Refused
from .reader import ReaderError
from .store import Store, reason, to_sheet

log = logging.getLogger("packflow")
STARTING = "The program is starting again"
NO_SHIP = "The sheet does not say Sea or Air"
FRESH = 6 * 3600             # seconds for which the ERP's list of orders is good
QUIET = 90                   # seconds without another photo of a batch that is still arriving; then it is complete
# A phone gives the photos that were chosen together the same first 16 digits, then how many there are and which one this is.
PHONE = re.compile(r"([0-9a-f]{16})([0-9a-f]{2})([0-9a-f]{2})[0-9a-f]{12} (.+\.(?:jpg|png))")
RESULTS = ("entered", "practised", "skipped", "unsure")


@dataclass
class Parts:
    """The reader and the ERP, passed in so that tests can use others."""
    read_photo: Callable                                  # (photo) -> Reading
    session: Callable[[settings.Settings], object]        # a context manager with enter(sheet, saving)
    stop_batch: type[Exception]
    load_models: Callable[[], object] = lambda: None      # raises ReaderError
    lists_orders: bool = False                            # the session has orders(), and read_photo takes them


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
    return Parts(read_photo, lambda chosen: Session(for_erp(ErpSettings, chosen), chosen.practice), StopBatch, load_models, lists_orders=True)


def for_erp(kind: type, chosen: settings.Settings):
    """Our settings in the form the ERP part wants."""
    return kind(address=chosen.erp_url, login=chosen.login, user=chosen.user, password=chosen.password,
                browser={"edge": "msedge"}.get(chosen.browser, chosen.browser), difference_percent=chosen.over_percent,
                profile_dir=paths.home() / "Browser")


class Engine:
    def __init__(self, store: Store, box: inbox.Inbox, parts: Callable[[], Parts] = load_parts,
                 load_settings: Callable[[], settings.Settings] = settings.load):
        self.store, self.inbox = store, box
        self._load_parts, self._load_settings = parts, load_settings
        self._parts: Parts | None = None
        self.mode = "idle"
        self.batch: int | None = None
        self.wanted: set[int] | None = None      # the batches that are entered; None: the whole queue
        self.stopped_by = ""             # why the batch paused by itself
        self._arrived: dict[int, float] = {}     # when the last photo of an arriving batch came
        self._ended = threading.Event()
        self.typing: int | None = None   # the sheet that is in the ERP now
        self.cancelled = False           # the person skipped it before SAVE
        self.orders: dict[str, list[str]] = {}   # what the ERP knows: order number -> styles. It settles numbers that are not clear on the paper
        self._orders_from = None, 0.0            # the address they came from, and when
        self.reading = False             # a photo is being read, also for a moment after Stop
        self.changed = threading.Condition(threading.RLock())
        store.recover()
        self._threads = [threading.Thread(target=work, daemon=True) for work in (self._type_sheets, self._read_sheets, self._gather)]
        for thread in self._threads:
            thread.start()

    # --- commands from the person

    def start(self) -> None:
        """Enter all batches of the queue. Batches that arrive in the meantime are entered after them."""
        self._load()
        with self.changed:
            if self.mode == "closed":
                raise Refused(STARTING)
            if self.mode != "idle" and self.wanted is None:
                raise Refused("The queue is already running")
            self._prepare()
            self.collect(now=True)
            if self.mode != "idle":                      # so far only one batch was wanted
                self.wanted = None
                self.changed.notify_all()
            elif first := self.store.batches_in("queued"):
                self.wanted = None
                self._go(first[0])
            elif self.store.batches_in("arriving") or self.inbox.look()[1]:
                raise Refused("The photos are still arriving. Try again in a moment.")
            else:
                raise Refused("All batches are paused. Press Resume next to a batch." if self.store.batches_in("held") else "There are no new photos")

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

    def hold(self, batch: int) -> None:
        """Pause one batch. A sheet of it that is in the ERP is finished first; then the next batch goes on."""
        with self.changed:
            if self.store.batch_state(batch) not in ("arriving", "queued", "running"):
                raise Refused("This batch is not in the queue")
            self._leave(batch, "held")

    def cancel(self, batch: int) -> None:
        """Take a batch out of the queue. What is already entered stays entered. A sheet that is being typed is dropped unless SAVE is pressed."""
        with self.changed:
            if self.store.batch_state(batch) not in ("arriving", "queued", "running", "held"):
                raise Refused("This batch is not in the queue")
            if self.typing and (sheet := self.store.sheet(self.typing))["batch"] == batch and sheet["state"] == "entering":
                self.cancelled = True
            self._leave(batch, "cancelled")

    def _leave(self, batch: int, state: str) -> None:
        self.store.set_batch(batch, state)
        for sheet in self.store.in_state("reading", "ready", batch=batch):
            self.store.move(sheet["id"], ["reading", "ready"], "waiting")
        if self.mode == "paused" and batch == self.batch and not self._advance():
            self._set("idle")
        self.changed.notify_all()

    def put_back(self, batch: int) -> None:
        """A paused or cancelled batch goes back to its place in the queue."""
        self._load()
        with self.changed:
            if self.mode == "closed":
                raise Refused(STARTING)
            if self.store.batch_state(batch) not in ("held", "cancelled"):
                raise Refused("This batch is not paused")
            if self.mode == "idle":
                self._prepare()
            self._queue(batch)

    def _queue(self, batch: int, start: bool = True) -> None:
        """Enter what is left of this batch: at once when nothing runs, else when its turn comes."""
        if self.mode == "idle" and start:
            self.wanted = {batch}
            return self._go(batch)
        if self.store.batch_state(batch) != "running":
            self.store.set_batch(batch, "queued")
        if self.wanted is not None and start:
            self.wanted.add(batch)
        self.changed.notify_all()

    def _enter_again(self, sheets: list[int], start: bool = True) -> None:
        """These sheets wait again. In a batch that is paused or cancelled the others must not go with them."""
        batch = self.store.sheet(sheets[0])["batch"]
        if self.store.batch_state(batch) in ("held", "cancelled", "arriving"):
            batch = self.store.new_batch("queued", "Corrected")
            for sheet in sheets:
                self.store.put_in_batch(sheet, batch)
        self._queue(batch, start)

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
            self._enter_again([sheet])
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
            self._enter_again(moved)

    def remove(self, sheet: int) -> None:
        with self.changed:
            if not self.store.move(sheet, ["skipped", "retake"], "removed"):
                raise Refused("Only a skipped sheet can be removed from the list")

    def found_in_erp(self, sheet: int, found: bool) -> None:
        with self.changed:
            if not self.store.move(sheet, ["unsure"], "entered" if found else "waiting", problems=[]):
                raise Refused("This sheet does not need an answer any more")
            if not found:
                self._enter_again([sheet], start=False)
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
            self._ended.set()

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

    # --- photos that arrive

    def add(self, group: str, name: str, data: bytes) -> None:
        """A photo from the window. Photos with the same group were chosen together; without a group the photo is a batch of its own."""
        with self.changed:
            if self.mode == "closed":
                raise Refused(STARTING)
            batch = self._batch_of(group and "window " + group, "This PC")
            try:
                photo = inbox.keep(paths.batch(batch), name, data)
                self.store.add_sheet(batch, photo.name, photo)
            finally:
                self.store.drop_empty_batch(batch)
            if not group:
                self._complete(batch)
            self.changed.notify_all()

    def all_added(self, group: str) -> int | None:
        """The window has sent all photos of this group. The number of the batch, or None when no photo was good."""
        with self.changed:
            found = self.store.batches_in("arriving", "queued", "held", group="window " + group)
            if found:
                self._complete(found[0])
            return found[0] if found else None

    def collect(self, now: bool = False) -> None:
        """Make batches of the photos that came from phones or lie in the Inbox folder."""
        with self.changed:
            if self.mode == "closed":
                return
            for photo in sorted(paths.phone_photos().glob("*.*"), key=lambda p: (p.name[33:], p.name)):
                if found := PHONE.fullmatch(photo.name):
                    group, total, place, name = found[1], int(found[2], 16), int(found[3], 16), found[4]
                    batch = self._batch_of("phone " + group, "Phone")
                    taken = self._take(photo, batch, name)
                    self.store.drop_empty_batch(batch)
                    if taken and (place >= total or self.store.photos(batch) >= total):
                        self._complete(batch)
            if photos := self.inbox.batch(now):
                batch = self.store.new_batch("queued", "Inbox folder")
                for photo in photos:
                    self._take(photo, batch, photo.name)
                self.store.drop_empty_batch(batch)
                self.changed.notify_all()
            for batch in self.store.batches_in("arriving"):
                if time.monotonic() - self._arrived.get(batch, 0) > QUIET:
                    self._complete(batch)

    def _batch_of(self, group: str, source: str) -> int:
        """The batch this photo belongs to, as long as it has not begun."""
        found = self.store.batches_in("arriving", "queued", "held", group=group) if group else []
        batch = found[0] if found else self.store.new_batch("arriving", source, group)
        self._arrived[batch] = time.monotonic()
        return batch

    def _complete(self, batch: int) -> None:
        self._arrived.pop(batch, None)
        if self.store.batch_state(batch) == "arriving":
            self.store.set_batch(batch, "queued")
        self.changed.notify_all()

    def _take(self, photo: Path, batch: int, name: str) -> bool:
        """Move a photo into the batch. It is written down first, so a power cut in between cannot lose it."""
        target = paths.free_name(paths.batch(batch), name)
        sheet = self.store.add_sheet(batch, name, target)
        try:
            os.rename(photo, target)
            return True
        except OSError:
            self.store.forget_sheet(sheet)
            return False

    def _gather(self) -> None:
        while not self._ended.wait(1):
            try:
                self.collect()
            except Exception:
                log.exception("collecting photos")

    # --- the queue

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
                if step == "orders":
                    if session is not None:
                        self._look_up_orders(session, chosen)
                    continue
                if session is not None and not self._enter(session, step["id"], chosen):
                    self._close_session(session)
                    session = None
            except Exception:
                log.exception("typing")
                self.typing = None
                self._halt("The program had an internal error. Press Resume to carry on.")

    def _orders_due(self) -> bool:
        """The list is copied before the first photo is read, and again when it is old or from another address."""
        if self.mode != "running" or not self._parts.lists_orders or not self.store.in_state("waiting"):
            return False
        address, at = self._orders_from
        return address != self._load_settings().erp_url or time.monotonic() - at > FRESH

    def _look_up_orders(self, session, chosen: settings.Settings) -> None:
        """Without the list every sheet is read as before, so nothing stops when it cannot be had."""
        found = {}
        try:
            found = session.orders()
        except self._parts.stop_batch as stop:
            self._halt(chosen.scrub(str(stop)))
            return
        except Exception:
            log.exception("the list of orders")
        with self.changed:
            self.orders, self._orders_from = found, (chosen.erp_url, time.monotonic())
            log.info("the ERP knows %d orders", len(found))
            self.changed.notify_all()

    def _next_step(self):
        """None: wait. A sheet: type it. "orders": copy the ERP's list of orders. "rest": close the ERP, then settle. "quit": end."""
        if self.mode == "closed":
            return "quit"
        if self.mode in ("idle", "paused"):
            return None
        if self._orders_due():
            return "orders"
        if self.mode == "running":
            while True:
                if self.store.batch_state(self.batch) == "running":
                    if ready := self.store.in_state("ready", batch=self.batch):
                        return ready[0]
                    if self.store.in_state("waiting", "reading", batch=self.batch):
                        return None
                if not self._advance():
                    break
            self.mode = "finishing"
        return "rest"

    def _advance(self) -> bool:
        """Leave the present batch and go to the next one. False when there is none."""
        self.store.tidy(self.batch)
        if self.store.batch_state(self.batch) == "running":           # a sheet is left only after an internal error
            self.store.set_batch(self.batch, "held" if self.store.in_state("waiting", batch=self.batch) else "finished")
        coming = self._coming()
        if coming is None:
            return False
        self.batch = coming
        self.store.set_batch(coming, "running")
        self.changed.notify_all()
        return True

    def _coming(self) -> int | None:
        return next((b for b in self.store.batches_in("queued") if self.wanted is None or b in self.wanted), None)

    def _settle(self) -> None:
        with self.changed:
            if self.mode == "stopping":
                self.store.tidy()
                if self.store.batch_state(self.batch) == "running":
                    self.store.set_batch(self.batch, "queued" if self.store.in_state("waiting", batch=self.batch) else "finished")
                self._set("idle")
            elif self.mode == "pausing":
                self._set("paused")
            elif self.mode == "finishing":               # more may have come while the ERP was being closed
                self._set("running" if self._advance() else "idle")

    def _open_session(self, chosen: settings.Settings):
        try:
            session = self._parts.session(chosen)
            session.leave = self._ended.is_set
            return session.__enter__()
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
            if self.mode != "running" or record["state"] != "ready" or self.store.batch_state(record["batch"]) != "running":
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
            outcome = session.enter(to_sheet(record), saving, record["confirmed"], self.store.entries(record["order_no"]))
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
                state, text = ("waiting", "") if self.store.batch_state(record["batch"]) == "cancelled" else ("skipped", "Skipped by you")
            problems = [reason(chosen.scrub(text))] if text and state in ("skipped", "unsure") else []
            if asks and state == "skipped" and not self.cancelled:
                problems = [{"code": "quantity" if t.startswith("Size ") else "colour", "text": t, "row": None} for t in asks]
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
        """The next photo of this batch; after its last one the first photo of the batch that comes next."""
        if self.mode != "running" or self._orders_due():
            return None
        for batch, state in ((self.batch, "running"), (self._coming(), "queued")):
            if self.store.batch_state(batch) != state:
                continue
            if self.store.in_state("ready", batch=batch):
                return None
            waiting = self.store.in_state("waiting", batch=batch)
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
            reading = self._parts.read_photo(photo, orders=self.orders) if self.orders else self._parts.read_photo(photo)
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
            problems.append({"code": "ship", "text": NO_SHIP, "row": None})
        return ("skipped" if problems else "ready"), values | {"problems": problems}


def _where(twin: dict) -> str:
    at = f"in batch {twin['batch']}, sheet {twin['pos']}"
    if twin["state"] == "entered":
        return f"was already entered {at}"
    if twin["state"] == "unsure":
        return f"is also {at}, which must be looked up in the ERP first"
    return f"is also {at}"
