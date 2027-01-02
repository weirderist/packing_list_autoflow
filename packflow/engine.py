"""Runs the queue of batches in the background, first come, first served. One thread types sheets into the ERP; another reads photos and stays
one sheet ahead; a third makes a batch of the photos that arrive together.

The person's commands only change `mode`; the typing thread acts on it between two sheets, so a save is never interrupted.
idle -> running -> finishing -> idle, running -> pausing -> paused -> running, any of them -> stopping -> idle
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from . import __version__, checks, correct, inbox, paths, reports, settings
from .inbox import Refused
from .known import NAMED, STRANGE_LIST, Known, another_delivery, by_style, is_there, not_found, sure_number
from .older import sha256
from .reader import ReaderError
from .sheet import Sheet, colour_key, right_colour, same_style
from .store import OPEN, Store, reason, to_sheet

log = logging.getLogger("packflow")
STARTING = "The program is starting again"
NO_SHIP = "Sea or Air is not clear on the sheet"
OTHER_FORM = "No line could be read for certain. The sheet may not be written in the agreed way. Type the values into the table, or ask for a sheet in the agreed way"
LOOK_FIRST = "Everything was read clearly. Compare the sheet with the photo once, then send it"
FRESH = 6 * 3600             # seconds for which the ERP's lists of orders and entries are good
AGAIN = 300             # seconds until a batch that could not reach the ERP, or found the login in use, tries again by itself
SIZES = "The size of a line could not be read clearly"           # how the ERP part begins when the order does not prove it
ORDER = "The order number could not be read clearly"
BREAKS = 3              # so often the line to the ERP may break at one sheet, then it is set aside and the others go on
RECENT = 600                 # the same while a sheet waits for its order, or before a person is told that the ERP does not have it
INBOX = "inbox"              # the group of a batch that is arriving through the Inbox folder
PRINTS = 60                  # seconds after a batch for the pages that the ERP prints; what is left is fetched when somebody wants it
ASIDE = 90                   # seconds for which the ERP window stays signed in, out of the way, while a person answers what was not clear
QUIET = 90                   # seconds without another photo of a batch that is still arriving; then it is complete
# A phone gives the photos that were chosen together the same first 16 digits, then how many there are and which one this is.
PHONE = re.compile(r"([0-9a-f]{16})([0-9a-f]{2})([0-9a-f]{2})[0-9a-f]{12} (.+\.(?:jpg|png))")
RESULTS = ("entered", "practised", "skipped", "unsure", "already", "no_order")
READ_AGAIN = {"boxes": [], "page": "", "sheet": "", "order_no": "", "confirmed": [], "by_hand": ""}


def _afresh(record: dict) -> dict:
    """Read the photo again. What a person said about values goes; that this sheet is another delivery of its order stays true."""
    return {**READ_AGAIN, "confirmed": [t for t in record["confirmed"] if t.startswith(checks.NEW_LIST)]}


@dataclass
class Parts:
    """The reader and the ERP, passed in so that tests can use others."""
    read_photo: Callable                                  # (photo) -> Reading
    session: Callable[[settings.Settings], object]        # a context manager with enter(sheet, saving)
    stop_batch: type[Exception]
    load_models: Callable[[], object] = lambda: None      # raises ReaderError
    lists_orders: bool = False                            # the session has known() and look_up(), and read_photo takes the orders
    no_print: type[Exception] = ValueError                 # printout() raises it when the ERP has no such page, with a plain reason
    prints: Callable[[settings.Settings], object] | None = None        # as `session`, but nobody sees its window: for a packing list that is printed later. None: nothing is fetched for printing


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
        from .erp.driver import SkipSheet
    except ImportError:
        log.exception("erp")
        raise Refused("The ERP connection is not available yet") from None
    return Parts(read_photo, lambda chosen: Session(for_erp(ErpSettings, chosen), chosen.practice, pictures=bool(chosen.phone_address)), StopBatch, load_models, lists_orders=True, no_print=SkipSheet,
                 prints=lambda chosen: Session(for_erp(ErpSettings, chosen), True, headless=True))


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
        self._at_login = 0                       # how often the line broke while signing in, one time after the other
        self._there: dict[int, set[str]] = {}    # sheet with an unclear save -> the entries of its order that were there before
        self._looked_for: set[int] = set()       # sheets with an unclear save that were looked for in the ERP's list
        self._breaks: dict[int, int] = {}        # sheet (0: the lists) -> how often the line broke at it, one time after the other
        self.again_at = 0.0              # when it goes on by itself, because the reason may be over by then; 0: a person must act
        self._arrived: dict[int, float] = {}     # when the last photo of an arriving batch came
        self._ended = threading.Event()
        self._erp = None                 # the ERP session; it keeps a picture of the step that failed, for reports.py
        self._opened = False             # the ERP was opened since it was closed the last time, with or without success
        self.typing: int | None = None   # the sheet that is in the ERP now
        self.cancelled = False           # the person skipped it before SAVE
        self.known = Known()             # the ERP's orders and entries. The orders settle numbers that are not clear on the paper
        self._known_from = None, 0.0     # the address they came from, and when
        self._to_print: list[int] = []           # entered sheets whose page for the printer somebody waits for
        self._print_said: dict[int, str] = {}    # why there is none
        self._entered: list[int] = []            # entered since the ERP was opened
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

    def start_batch(self, batch: int) -> None:
        """Enter this batch; the others of the queue wait until they are started too."""
        self._load()
        with self.changed:
            if self.mode == "closed":
                raise Refused(STARTING)
            if self.store.batch_state(batch) != "queued":
                raise Refused("This batch is not waiting")
            if self.mode == "idle":
                self._prepare()
            elif self.wanted is None or batch in self.wanted:
                raise Refused("The batch is in the queue. It is entered when its turn comes.")
            self._queue(batch)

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
            self.stopped_by, self.again_at = "", 0.0
            self._set("running")

    def stop(self) -> None:
        with self.changed:
            if self.mode == "idle":
                raise Refused("No batch is running")
            self.again_at = 0.0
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
        for sheet in self.store.in_state("reading", "looking", "ready", batch=batch):
            self.store.move(sheet["id"], ["reading", "looking", "ready"], "waiting")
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
            elif not self.store.move(sheet, ["waiting", "reading", "looking", "ready"], "skipped", problems=[reason("Skipped by you")]):
                raise Refused("This sheet is being saved or is already done. It cannot be skipped.")
            self.changed.notify_all()

    def retry(self, sheet: int, photo: Path | None = None) -> None:
        """Read a skipped sheet again, from a new photo if there is one. When only the ERP was the reason, what a person has corrected stays."""
        asks_erp = (self.store.sheet(sheet) or {}).get("state") in ("no_order", "already")
        if asks_erp:
            self._known_from = None, 0.0         # the person knows that something has changed there
        self._again([sheet], OPEN, "Only a skipped sheet can be tried again",
                    {"path": str(photo), "name": photo.name, "hash": ""} if photo else {}, keep=asks_erp and not photo)

    def enter_as_new(self, sheet: int) -> None:
        """The order has a packing list already, and a person says that this sheet is another one: same order and style, another delivery. It goes in besides those that are there now.
        One that is entered from now on still stops it, so it cannot go in twice."""
        with self.changed:
            record = self.store.sheet(sheet)
            text = record["problems"][0]["text"] if record and record["problems"] else ""
            if not record or not is_there(record["state"], text):
                raise Refused("This sheet does not wait for that answer")
            numbers = {*NAMED.findall(text), *(e.no for e in self.known.entries.get(record["order_no"], ())), *self.store.entries(record["order_no"])}
            said = [*record["confirmed"], *sorted({checks.NEW_LIST + n for n in numbers} - {*record["confirmed"]})]
        self._again([sheet], ["skipped", "already"], "This sheet does not wait for that answer", {"confirmed": said}, keep=True)

    def look_again(self) -> None:
        """All sheets whose order was not found."""
        self._load()                             # the first time takes seconds, so not under the lock
        with self.changed:                       # or the fresh list would put some of them back in between
            waiting = self.store.in_state("no_order")
            if not waiting:
                raise Refused("No sheet waits for its order")
            for sheet in waiting:
                self.retry(sheet["id"])

    def correct(self, sheet: int, form: dict) -> dict:
        """The person has corrected a skipped sheet. When every rule is satisfied it is entered without reading the photo again."""
        self._load()
        with self.changed:
            record = self.store.sheet(sheet)
            if not record or record["state"] not in OPEN:
                raise Refused("Only a skipped sheet can be corrected")
            if self.mode == "closed":
                raise Refused(STARTING)
            fixed, answer = correct.judge(record, form, self.known.orders)
            if fixed is None:
                return answer
            if self.mode == "idle":
                self._prepare()
            first = record["by_hand"] or json.dumps(record["sheet"] or {})
            self.store.move(sheet, OPEN, "waiting", sheet=fixed, boxes=correct.boxes(record, form),
                            confirmed=answer["confirmed"], by_hand=first, problems=[], erp_no="")
            self._enter_again([sheet])
            return answer

    def enter_for_real(self, batch: int, turn_off: Callable[[], None] | None = None) -> None:
        """Sheets that were only practised go through again, now with SAVE. `turn_off` turns practice mode off, when the person has agreed to that too:
        only while nothing is running, because an open ERP session goes on as it was opened."""
        self._load()
        none = "This batch has no practised sheets"
        with self.changed:
            practised = [s["id"] for s in self.store.in_state("practised", batch=batch)]
            if self._load_settings().practice:
                if turn_off is None:
                    raise Refused("Turn practice mode off in Settings first")
                if self.mode != "idle":
                    raise Refused("Sheets are being entered. Wait until they are done, then try again.")
                if not practised:
                    raise Refused(none)
                self._prepare()
                turn_off()
            self._again(practised, ["practised"], none, {}, keep=True)

    def _again(self, sheets: list[int], before: list[str], refusal: str, values: dict, keep: bool = False) -> None:
        self._load()
        with self.changed:
            if self.mode == "closed":
                raise Refused(STARTING)
            if self.mode == "idle":
                self._prepare()
            fresh = {"problems": [], "erp_no": ""}
            new = lambda s: fresh if keep and self.store.sheet(s)["by_hand"] else {**fresh, **(READ_AGAIN if "path" in values else _afresh(self.store.sheet(s)))}
            moved = [s for s in sheets if self.store.move(s, before, "waiting", **{**new(s), **values})]
            if not moved:
                raise Refused(refusal)
            self._enter_again(moved)

    def remove(self, sheet: int) -> None:
        with self.changed:
            if not self.store.move(sheet, OPEN, "removed"):
                raise Refused("Only a skipped sheet can be removed from the list")
            self.changed.notify_all()                    # perhaps the ERP waited for its answer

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

    def holds_update(self) -> bool:
        """A batch is open, so no new version now. Only when the program itself has stopped the batch it does not hold it up: the message about the ERP's list says "Press Update", and the button could not be
        pressed, because of that very stop (an office, 31 December 2026). Nothing is being typed then, and the batch is still there after the restart."""
        with self.changed:
            stopped = self.mode == "paused" and self.stopped_by and not self.store.in_state("entering", "saving")
            return self.reading or self.mode != "idle" and not stopped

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
            self._empty_inbox(now)
            for batch in self.store.batches_in("arriving"):
                if time.monotonic() - self._arrived.get(batch, 0) > QUIET:
                    self._complete(batch)

    def _empty_inbox(self, now: bool) -> None:
        """Take every photo out of the Inbox as soon as it is copied completely. `now`: the batch is complete, do not wait for more photos."""
        ready, copying, _ = self.inbox.look()
        if ready:
            found = self.store.batches_in("arriving", group=INBOX)
            batch = found[0] if found else self.store.new_batch("arriving", "Inbox folder", INBOX)
            if any([self._take(photo, batch, photo.name) for photo in ready]):       # one that another program holds must not keep the batch waiting
                self._arrived[batch] = time.monotonic()
                self.changed.notify_all()
            self.store.drop_empty_batch(batch)
        for batch in self.store.batches_in("arriving", group=INBOX):
            if now or self.inbox.is_over(time.monotonic() - self._arrived.get(batch, 0), copying):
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
            self._go_on()

    def _go_on(self) -> None:
        """Try again by itself what may be over by now. The ERP never throws anybody out for us: when the login is still in use, we wait again."""
        with self.changed:
            if not (self.mode == "paused" and self.again_at and time.monotonic() >= self.again_at):
                return
            self.again_at = 0.0
        try:
            self.resume()
        except Exception as e:                    # a person was quicker, or the settings are not complete any more
            log.info("not going on by itself: %s", e)

    # --- the queue

    def _go(self, batch: int) -> None:
        self.batch, self.stopped_by, self.again_at = batch, "", 0.0
        self.store.set_batch(batch, "running")
        self._set("running")

    def _set(self, mode: str) -> None:
        if self.mode != "closed":
            self.mode = mode
        self.changed.notify_all()

    def _halt(self, text: str, passing: bool = False) -> None:
        """Pause because of something only a person can put right, or for a while because it may be over by itself: a login in use, no internet."""
        with self.changed:
            self.stopped_by, self.again_at = text, time.monotonic() + AGAIN if passing else 0.0
            if self.mode in ("running", "finishing"):
                self._set("pausing")
        reports.add("halt", text, erp=self._picture())

    def _halt_for(self, stop: Exception, chosen: settings.Settings) -> None:
        text, passing = str(stop), getattr(stop, "passing", False)
        self._at_login = self._at_login + 1 if getattr(stop, "at_login", False) else 0
        if self._at_login >= BREAKS:                                    # never again and again with a password that may be wrong: the ERP could lock the login
            self._at_login, passing = 0, False
            text = f"Signing in to the ERP failed {BREAKS} times. Check the internet connection, and the user name and password in Settings. Then press Resume"
        self._halt(chosen.scrub(text), passing)

    def _too_often(self, stop: Exception, sheet: int) -> bool:
        """The line to the ERP broke at this sheet again, now for the last time: a sheet must not hold up the batch for ever."""
        if not getattr(stop, "broke", False):
            return False
        self._breaks[sheet] = self._breaks.get(sheet, 0) + 1
        if self._breaks[sheet] < BREAKS:
            return False
        del self._breaks[sheet]
        log.info("the line broke %d times here, the last time at: %s", BREAKS, stop.__cause__ or stop)
        return True

    def _picture(self) -> bytes:
        return getattr(self._erp, "picture", b"")

    # --- typing thread. The ERP session is opened, used and closed only here.

    def _type_sheets(self) -> None:
        session = chosen = None
        aside = 0.0                      # until when an open session waits for the answers of a person; 0: it is at work, or there is none
        while True:
            try:
                with self.changed:
                    while (step := self._next_step()) is None:
                        left = aside - time.monotonic() if aside and self.mode != "running" else None
                        if left is not None and (left <= 0 or self.mode != "idle" or not self._answers_wanted()):
                            step = "leave"
                            break
                        self.changed.wait(left)
                if step == "rest" and self.mode == "finishing" and session is not None:
                    self._fetch_prints(session, chosen)
                if step == "print":
                    if aside and self._load_settings() != chosen:       # another login by now
                        self._close_session(session)
                        session, aside, self._opened = None, 0.0, False
                    self._print_later(session, chosen)
                    continue
                if step == "rest" and self.mode == "finishing" and session is not None and self._answers_wanted() and self._put_aside(session):
                    aside = time.monotonic() + ASIDE
                    self._settle()
                    continue
                if step in ("rest", "quit", "leave"):
                    self._close_session(session)
                    session, aside, self._opened = None, 0.0, False
                    if step == "quit":
                        return
                    if step == "rest":
                        self._settle()
                    continue
                if aside:                # practice mode, the address or the login may be another one by now: never go on with a session of before
                    aside = 0.0
                    if self._load_settings() != chosen or not session.back():
                        self._close_session(session)
                        session = None
                self._opened = True
                if session is None:
                    chosen = self._load_settings()
                    session = self._open_session(chosen)
                if step == "open":
                    if session is not None and not self._sign_in(session, chosen):
                        self._close_session(session)
                        session = None
                    continue
                if step == "orders":
                    if session is not None:
                        self._look_up_orders(session, chosen)
                    continue
                if session is not None and not (self._look if step["state"] == "looking" else self._enter)(session, step["id"], chosen):
                    self._close_session(session)
                    session = None
            except Exception:
                log.exception("typing")
                self.typing = None
                self._halt("The program had an internal error. Press Resume to carry on.")

    def _answers_wanted(self) -> bool:
        """A sheet of this batch goes in as soon as a person has answered."""
        return any(s["sheet"] for s in self.store.in_state("skipped", batch=self.batch))

    # --- the page that the ERP prints for an entered packing list

    def print_again(self, sheet: int) -> None:
        """A person wants this page, or how it is in the ERP now. The ERP is asked by the typing thread, between two sheets."""
        with self.changed:
            record = self.store.sheet(sheet)
            if not record or record["state"] != "entered" or not record["erp_no"]:
                raise Refused("Only a packing list that this program entered can be printed here")
            if self.mode == "closed":
                raise Refused("The program is closing")
            if missing := self._load_settings().missing():
                raise Refused(f"Missing in Settings: {', '.join(missing)}")
            if self._parts is None:
                self._parts = self._load_parts()
            if self._parts.prints is None:
                raise Refused("This is not possible here")
            if sheet not in self._to_print:
                self._to_print.append(sheet)
                self._print_said.pop(sheet, None)
            self.changed.notify_all()

    def printing(self, sheet: int) -> dict:
        with self.changed:
            return {"asked": sheet in self._to_print, "said": self._print_said.get(sheet, "")}

    def _fetch_prints(self, session, chosen: settings.Settings) -> None:
        """The pages of what was just entered, while the list of the ERP is still open: then Print works at once, also without the internet.
        When this does not work nothing is lost: the page is fetched when somebody wants it."""
        end = time.monotonic() + PRINTS
        while self._entered and self._parts.prints is not None:
            with self.changed:
                if self.mode != "finishing" or time.monotonic() > end or self._coming() is not None:
                    break
            sheet = self._entered.pop()                                 # the latest first
            if not self._fetch_print(session, sheet, chosen):
                break
        self._entered.clear()

    def _fetch_print(self, session, sheet: int, chosen: settings.Settings) -> bool:
        """False: the ERP does not answer now."""
        record = self.store.sheet(sheet)
        if not record or record["state"] != "entered":
            return True
        try:
            page = session.printout(record["erp_no"], record["order_no"], sum(r.total for r in to_sheet(record).rows))
            file = paths.printout(sheet)
            fresh = file.with_suffix(".new")
            fresh.write_text(page, encoding="utf-8")
            os.replace(fresh, file)                                     # never half a page
            self._print_said.pop(sheet, None)
            return True
        except self._parts.no_print as no:
            log.info("no page for printing: %s", chosen.scrub(str(no)))
            self._print_said[sheet] = chosen.scrub(str(no))
            return True
        except self._parts.stop_batch as stop:
            log.info("no page for printing: %s", chosen.scrub(str(stop)))
            self._print_said[sheet] = chosen.scrub(str(stop))
        except Exception:
            log.exception("the page for printing")
            self._print_said[sheet] = "The ERP did not give the page for printing. Try it again"
        return False

    def _print_later(self, session, chosen) -> None:
        """In the ERP window that is open, or in one that nobody sees and that is closed again."""
        own, said = session is None, ""
        try:
            if own:
                chosen = self._load_settings()
                session = self._parts.prints(chosen)
                session.leave = self._ended.is_set
                session = session.__enter__()
            while self._to_print and self.mode != "closed":
                sheet = self._to_print[0]
                good = self._fetch_print(session, sheet, chosen)
                with self.changed:
                    self._to_print.pop(0)
                    self.changed.notify_all()
                if not good:                                            # it would be the same for the others
                    said = self._print_said.get(sheet, "")
                    break
        except self._parts.stop_batch as stop:
            log.info("no ERP for printing: %s", chosen.scrub(str(stop)))
            said = chosen.scrub(str(stop))
        except Exception:
            log.exception("opening the ERP for printing")
            said = "The ERP could not be opened. Check the internet and the ERP address"
        finally:
            if own and session is not None:
                self._close_session(session)
            with self.changed:
                for sheet in self._to_print:
                    self._print_said[sheet] = said or "The ERP did not give the page for printing. Try it again"
                self._to_print.clear()
                self.changed.notify_all()

    def _put_aside(self, session) -> bool:
        try:
            session.aside()
            return True
        except Exception as e:
            log.info("the ERP window is closed instead: %s", e)
            return False

    def _unclear(self) -> set[int]:
        """Sheets of which nobody knows whether they were saved. Of every batch: after the ERP window was closed during a save, an office went on with the next photo, and nobody ever looked for the
        first one in the ERP's list (2 January 2027)."""
        return {s["id"] for s in self.store.in_state("unsure")}

    def _orders_due(self) -> bool:
        """The lists are copied before the first photo is read, and again when they are old or from another address."""
        if self.mode != "running" or not self._parts.lists_orders or not self.store.in_state("waiting"):
            return False
        address, at = self._known_from
        return address != self._load_settings().erp_url or time.monotonic() - at > (RECENT if self.store.in_state("no_order", "unsure") else FRESH)

    def _look_up_orders(self, session, chosen: settings.Settings) -> bool:
        """False: the batch was halted. Without the lists every sheet is read and typed as before, so nothing stops when they cannot be had."""
        found, at = Known(), time.monotonic()
        try:
            found = session.known()
            at = time.monotonic()
            self._breaks.pop(0, None)
            self._at_login = 0
        except self._parts.stop_batch as stop:
            if not self._too_often(stop, 0):
                self._halt_for(stop, chosen)
                return False
            log.info("the lists did not come: going on with those of before")
            found = self.known
        except Exception:
            log.exception("the lists of orders and entries")
            at = time.monotonic() - FRESH + RECENT                      # ask again soon
            if self._known_from[0] == chosen.erp_url:                   # never "the ERP has no orders" only because it could not be asked
                found = self.known
        if found.orders and self._too_few(found, chosen):
            log.warning("the list of the ERP shows entries for %d orders, far fewer than before", len(found.entries))
            getattr(session, "photograph", lambda: None)()
            self._halt_for(self._parts.stop_batch(STRANGE_LIST), chosen)
            return False
        with self.changed:
            self.known, self._known_from = found, (chosen.erp_url, at)
            self._looked_for |= self._unclear()
            log.info("the ERP knows %d orders and has entries for %d", len(found.orders), len(found.entries))
            self._keep_orders(chosen.erp_url, chosen.login)
            self._settle_by_lists()
            self.changed.notify_all()
        return True

    def _too_few(self, found: Known, chosen: settings.Settings) -> bool:
        """Entries do not vanish. When the ERP shows less than half of what it showed this login before, or one at most although this PC has entered more than that, its list cannot be trusted
        (30 December 2026: 249 one day, 1 the next). Then an order that is entered already would go in again."""
        shown = {e.no for entries in found.entries.values() for e in entries}
        kept = self._kept(chosen.erp_url).get("entries", {})
        before = kept.get(chosen.login, 0) if kept.get("version") == __version__ else 0        # a new version may know better: it counts anew
        # What this PC has entered itself for the suppliers in the list has to be there too: on 31 December three lines of one order were left, and that did not look strange.
        own = self.store.numbers({e.supplier for entries in found.entries.values() for e in entries if e.supplier})
        gone = own - shown
        return before >= 6 and 2 * len(shown) < before or len(shown) <= 1 and len(self.store.numbers() - shown) >= 2 or len(gone) >= 2 and 2 * len(gone) > len(own)

    def _keep_orders(self, address: str, login: str = "") -> None:
        """For the first sheets of the next start: the lists take minutes to come on a slow PC. And how many entries this login saw."""
        if self.known.orders:
            kept = self._kept(address).get("entries", {})
            counts = {**(kept if kept.get("version") == __version__ else {}), "version": __version__, login: sum(map(len, self.known.entries.values()))}
            try:
                fresh = paths.orders().with_suffix(".new")
                fresh.write_text(json.dumps({"address": address, "orders": self.known.orders, "entries": counts}), encoding="utf-8")
                os.replace(fresh, paths.orders())
            except OSError as error:
                log.info("the orders were not kept: %s", error)

    def _kept(self, address: str) -> dict:
        """What _keep_orders() wrote for this ERP, {} when it is not there or damaged."""
        try:
            kept = json.loads(paths.orders().read_text(encoding="utf-8"))
            return kept if kept["address"] == address and isinstance(kept.get("entries", {}), dict) else {}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return {}

    def _orders_of_before(self, address: str) -> dict[str, list[str]]:
        try:
            kept = json.loads(paths.orders().read_text(encoding="utf-8"))
            return kept["orders"] if kept["address"] == address and all(isinstance(styles, list) for styles in kept["orders"].values()) else {}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return {}

    def _settle_by_lists(self) -> None:
        """Sheets that waited for the ERP: their order is there now, or a save that was not clear turns out to be there."""
        for s in self.store.in_state("no_order"):
            if s["order_no"] in self.known.orders:
                self.store.move(s["id"], ["no_order"], "waiting", problems=[], **({} if s["by_hand"] else _afresh(s)))
                self._enter_again([s["id"]], start=False)
        unsure = self.store.in_state("unsure")
        for s in unsure:
            if sum(o["order_no"] == s["order_no"] for o in unsure) > 1:       # two colours of one order, both lost: nobody knows whose entry it is
                continue
            there, exact = self.known.entries.get(s["order_no"], []), by_style(s["order_no"], self.known.orders)
            before = self._there.get(s["id"], set())                    # another colour of the order, perhaps, that a person has told us about: not this sheet
            if len(there) == 1 and there[0].no not in before and checks.NEW_LIST + there[0].no not in s["confirmed"] and not any(f": {there[0]}. Is that" in t for t in s["confirmed"]) and there[0].pieces == sum(r.total for r in to_sheet(s).rows) and there[0].no not in self.store.entries(s["order_no"]) and (
                    not exact or same_style(to_sheet(s).style, there[0].style, True)):
                self.store.move(s["id"], ["unsure"], "entered", problems=[], erp_no=there[0].no)

    def _look(self, session, sheet: int, chosen: settings.Settings) -> bool:
        """A sheet whose order is not in the ERP's list, or one that is not clear but may be entered already. The person must not correct lines for
        nothing, so the ERP is asked first. False when the session must be opened again."""
        with self.changed:
            record = self.store.sheet(sheet)
            if self.mode != "running" or record["state"] != "looking" or self.store.batch_state(record["batch"]) != "running":
                return True
        mine, left, good, state, text = to_sheet(record), record["problems"], True, "", ""
        try:
            if mine.order not in self.known.orders and time.monotonic() - self._known_from[1] > RECENT and not self._look_up_orders(session, chosen):
                good, state = False, "waiting"
            elif self.known.orders and mine.order not in self.known.orders:
                state, text = "no_order", not_found(mine, self.known.orders)
            elif left and not any(t.startswith(checks.NEW_LIST) for t in record["confirmed"]) and (found := session.look_up(mine, self.store.entries(mine.order))):
                state, text = found.state, found.reason
                if state == "blocked":                                  # the ERP takes nothing for this order: no other question helps before that is settled
                    left, state = [], "skipped"
        except self._parts.stop_batch as stop:
            good = False
            if not self._too_often(stop, sheet):
                self._halt_for(stop, chosen)
                state = "waiting"
        except Exception:
            log.exception("looking up an order")
            good = False
        with self.changed:
            problems = ([reason(chosen.scrub(text))] if text else []) + left
            self.store.move(sheet, ["looking"], state or ("ready" if self._to_erp(mine, left, bool(record["by_hand"]) or not chosen.look_first, record["confirmed"]) else "skipped"), problems=problems)
            self.changed.notify_all()
        reports.sheet_ended(self.store.sheet(sheet), self._picture())
        return good

    def _next_step(self):
        """None: wait. A sheet: type it. "orders": copy the ERP's list of orders. "open": sign in while the first photo is read, so that its sheet does not
        have to wait for that. "rest": close the ERP, then settle. "quit": end."""
        if self.mode == "closed":
            return "quit"
        if self._to_print and (self.mode in ("idle", "paused") or self.mode == "running" and self._opened):
            return "print"
        if self.mode in ("idle", "paused"):
            return None
        if self._orders_due():
            return "orders"
        if self.mode == "running":
            while True:
                if self.store.batch_state(self.batch) == "running":
                    if ready := self.store.in_state("looking", "ready", batch=self.batch):
                        return ready[0]
                    if self.store.in_state("waiting", "reading", batch=self.batch):
                        return None if self._opened else "open"
                    if self._parts.lists_orders and self._unclear() - self._looked_for:       # the line broke at SAVE: is the sheet in the ERP's list now?
                        return "orders"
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
            session = self._erp = self._parts.session(chosen)
            session.leave = self._ended.is_set
            return session.__enter__()
        except self._parts.stop_batch as stop:
            self._halt_for(stop, chosen)
        except Exception:
            log.exception("opening the ERP")
            self._halt("The ERP could not be opened. Check the internet and the ERP address, then press Resume.")
        return None

    def _sign_in(self, session, chosen: settings.Settings) -> bool:
        try:
            session.sign_in()
            self._at_login = 0
            return True
        except self._parts.stop_batch as stop:
            self._halt_for(stop, chosen)
        except Exception:
            log.exception("signing in")              # the first sheet tries again, and says what is wrong
        return False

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
            if twin := self.store.same_order(record, chosen.practice, by_style(record["order_no"], self.known.orders)):
                sure = sure_number(to_sheet(record))
                if sure and twin["erp_no"] and twin["sheet"] and another_delivery(to_sheet(record), to_sheet(twin)):          # never "already entered": nobody looks at those, and a delivery would be missing in the ERP
                    self.store.move(sheet, ["ready"], "skipped", problems=[reason(_two_deliveries(record, twin))])
                else:
                    self.store.move(sheet, ["ready"], "already" if sure else "skipped", problems=[reason(f"Order {record['order_no']} {_where(twin)}")] if sure else record["problems"])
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

        good, state, text, erp_no, asks, supplier = True, "", "", "", (), ""
        try:
            outcome = session.enter(to_sheet(record), saving, record["confirmed"], self.store.entries(record["order_no"]))
            self._at_login = 0
            if outcome.state not in RESULTS:
                raise ValueError("unknown outcome")
            state, text, erp_no, asks = outcome.state, outcome.reason, outcome.erp_no, outcome.questions
            supplier = getattr(outcome, "supplier", "")
            if state == "no_order":
                text = not_found(to_sheet(record), self.known.orders)
            if state in ("already", "no_order") and not sure_number(to_sheet(record)):              # perhaps quite another order: a person reads the number
                state, text = "skipped", ORDER
        except Cancelled:
            good = False
        except self._parts.stop_batch as stop:
            good, text, state = False, str(stop), "ready"
            if self._too_often(stop, sheet):
                state, text = "skipped", f"The connection to the ERP broke off {BREAKS} times at this sheet. Nothing was saved. Try it again later"
                text += f". The last time: {stop.seen}" if getattr(stop, "seen", "") else ""
            else:
                self._halt_for(stop, chosen)
        except Exception:
            log.exception("typing a sheet")
            good, state, text = False, "skipped", "The ERP stopped answering. Nothing was saved. Try again later."
        with self.changed:
            pressed = self.store.sheet(sheet)["state"] == "saving"
            if pressed and not good:
                state, text = "unsure", "The ERP stopped answering during the save. Look in the ERP whether the order is there."
            elif not pressed and self.cancelled and state not in ("entered", "unsure"):
                state, text = ("waiting", "") if self.store.batch_state(record["batch"]) == "cancelled" else ("skipped", "Skipped by you")
            problems = [reason(chosen.scrub(text))] if text and state in ("skipped", "unsure", "already", "no_order") else []
            if asks and state == "skipped" and not self.cancelled:
                problems = [{"code": "quantity" if t.startswith(("Size ", "All packing lists ", "The ERP has other names for the sizes ")) else "same_colour" if checks.SAME_COLOUR.fullmatch(t) else "order_twin" if checks.TWIN.fullmatch(t) else "colour", "text": t, "row": None} for t in asks]
            if state in ("skipped", "ready"):                                   # sizes that the order did not prove are asked now, with what else there is
                problems = record["problems"] + ([] if text.startswith((SIZES, ORDER)) or state == "ready" else problems)
            self.store.move(sheet, ["entering", "saving"], state or "waiting", problems=problems, erp_no=erp_no or "", supplier=supplier)
            if state == "entered":
                self._entered.append(sheet)
            if state != "ready":
                self._breaks.pop(sheet, None)
            if state == "unsure":
                self._there[sheet] = {e.no for e in getattr(session, "_before", ())}
            if state == "entered":
                self._drop_repeats(self.store.sheet(sheet))
            self.typing = None
            self.changed.notify_all()
        reports.sheet_ended(self.store.sheet(sheet), self._picture())
        return good

    def _drop_repeats(self, done: dict) -> None:
        """Another photo of the packing list that is now entered: nobody has to correct that one any more."""
        for other in self.store.in_state("skipped", "no_order"):
            if other["order_no"] == done["order_no"] and _same_list(other, done, by_style(done["order_no"], self.known.orders)):
                self.store.move(other["id"], ["skipped", "no_order"], "already", problems=[reason(f"Order {done['order_no']} {_where(done)}")])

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
                reports.sheet_ended(self.store.sheet(record["id"]))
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
        chosen, photo = self._load_settings(), Path(record["path"])
        if record["by_hand"]:
            sheet = to_sheet(record)
            left = checks.unanswered(checks.check(sheet), record["confirmed"], sheet)
            return self._next_for(record, sheet, [{"code": p.code, "text": p.text, "row": p.row} for p in left], chosen.practice, by_erp=True)
        try:
            with open(photo, "rb") as file:
                fingerprint = sha256(file)
        except OSError:
            return "retake", {"problems": [reason("The photo file is missing. Add the photo again.")]}
        self.store.set_hash(record["id"], fingerprint)
        if twin := self.store.same_photo(record, fingerprint, chosen.practice):
            return "already", {"problems": [reason(f"The same photo {_where(twin)}")]}
        try:
            orders = self.known.orders or self._orders_of_before(chosen.erp_url)                       # only to settle what is not clear on the paper. Whether an order is there, the ERP itself says
            reading = self._parts.read_photo(photo, orders=orders) if orders else self._parts.read_photo(photo)
            values = {"page": str(reading.page or ""), "boxes": [[int(n) for n in box] for box in reading.row_boxes or []]}
            sheet = reading.sheet
            if sheet is not None:
                values["sheet"] = sheet
                if (colour := right_colour(sheet.colour)) != sheet.colour.upper():          # "CHAMTAGNE DRINTED" stood on the screen, and people typed it themselves (31 December 2026)
                    sheet.colour = colour
                    sheet.doubts += [d for d in ("colour",) if d not in sheet.doubts]       # with several colours in the ERP a person says yes
            if reading.retake or sheet is None:
                return "retake", {**values, "problems": [reason(reading.retake or "No packing list was found in the photo")]}
            problems = [{"code": p.code, "text": p.text, "row": p.row} for p in checks.check(sheet)]
        except ReaderError:
            raise
        except Exception:
            log.exception("reading a photo")
            return "skipped", {"problems": [reason("The photo could not be read. Try again or take a new photo.")]}
        if not checks.ship_of(sheet):                                   # one question, with a button for each answer
            problems = [p for p in problems if p["text"] != checks.SHIP_OPEN]
            problems.append({"code": "ship", "text": NO_SHIP, "row": None})
        if len(sheet.rows) >= 3 and len({p["row"] for p in problems} - {None}) == len(sheet.rows) and not checks.adds_up(sheet):
            problems.insert(0, reason(OTHER_FORM))
        if chosen.look_first and not problems:
            problems.append(reason(LOOK_FIRST))
        state, after = self._next_for(record, sheet, problems, chosen.practice, by_erp=not chosen.look_first)
        return state, {**values, **after}

    def _next_for(self, record: dict, sheet: Sheet, problems: list[dict], practice: bool, by_erp: bool = False) -> tuple[str, dict]:
        """What comes after reading. When the order number is clear, an order that is entered already or that the ERP does not know is found out first.
        `by_erp`: a sheet of which only sizes are open is typed all the same: the ERP part goes on only when the order proves them, else a person is asked."""
        if problems and sure_number(sheet):
            mine = {**record, "order_no": sheet.order, "sheet": asdict(sheet)}
            for twin in self.store.same_orders(mine, practice):
                if _same_list(mine, twin, by_style(sheet.order, self.known.orders)):
                    return "already", {"problems": [reason(f"Order {sheet.order} {_where(twin)}")]}
        if self.known.orders and sure_number(sheet) and (
                sheet.order not in self.known.orders or problems and (sheet.order in self.known.entries or not self._to_erp(sheet, problems, by_erp, record["confirmed"]))):
            return "looking", {"problems": problems}
        return ("ready" if self._to_erp(sheet, problems, by_erp, record["confirmed"]) else "skipped"), {"problems": problems}

    def _to_erp(self, sheet: Sheet, problems: list[dict], by_erp: bool, confirmed: list[str]) -> bool:
        if not problems or not by_erp or not self._parts.lists_orders:
            return not problems
        if sure_number(sheet):
            return checks.only_sizes(sheet, problems, confirmed)
        return sheet.order in self.known.orders and sheet.order not in self.known.entries and checks.only_order(sheet, problems, confirmed)


def _same_list(one: dict, other: dict, exact: bool = False) -> bool:
    """Two sheets of the same order are the same packing list when the order number and the colour are clear on both and equal.
    `exact`: the number stands for several styles, so the style must be the same too."""
    a, b = (to_sheet(r) if r["sheet"] else None for r in (one, other))
    return bool(a and b) and all(sure_number(s) and "colour" not in s.doubts for s in (a, b)) and colour_key(a.colour) == colour_key(b.colour) and (
        not exact or same_style(a.style, b.style, True)) and not another_delivery(a, b)


def _two_deliveries(record: dict, twin: dict) -> str:
    """The question about a sheet whose order and colour went in with other pieces, or with the other ship mode."""
    a, b = to_sheet(record), to_sheet(twin)
    mine, theirs = (sum(r.total for r in s.rows) for s in (a, b))
    by = [f" by {s.ship}" if a.ship and b.ship and a.ship != b.ship else "" for s in (a, b)]
    return (f"Order {a.order} is already in the ERP ({twin['erp_no']}, {theirs} pieces{by[1]}), but this sheet has {mine} pieces{by[0]}. "
            "If it is another delivery, press Enter as new packing list")


def _where(twin: dict) -> str:
    at = f"in batch {twin['batch']}, sheet {twin['pos']}"
    if twin["state"] == "entered":
        return f"was already entered {at}"
    if twin["state"] == "unsure":
        return f"is also {at}, which must be looked up in the ERP first"
    return f"is also {at}"
