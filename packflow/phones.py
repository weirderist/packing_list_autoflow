"""Photos from phones: the code a phone scans, and one background thread that brings new photos into the Inbox. It never starts a batch."""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from . import paths, settings
from .inbox import Refused

log = logging.getLogger("packflow")
EVERY = 20                       # seconds between two looks
ROUNDS = 100                     # looks at most, 20 photos each, before an old code is closed
LOST = "The phone code of this PC cannot be opened any more. Make a new code."


class Stuck(Refused):
    """The old code could not be emptied and closed. The person may give it up all the same."""


class Phones:
    def __init__(self, wanted: Callable[[], bool]):
        self._wanted = wanted                  # is a window open, or does a batch run?
        self._using = threading.Lock()         # one look, or one change of the code, at a time
        self._collector = self._collects = None
        self._ended, self._now = threading.Event(), threading.Event()
        self.error = ""                        # why the last look failed
        self.problems: list[str] = []          # photos that cannot be used, until the person closes the message
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def status(self) -> dict:
        chosen = settings.load()
        try:
            pairing, lost = _pairing(chosen), ""
        except (OSError, ValueError):
            pairing, lost = None, LOST
        # `old`: the address in Settings was changed after the code was made
        return {"address": chosen.phone_address, "paired": bool(pairing), "old": bool(lost or pairing and pairing.relay != chosen.phone_address),
                "error": lost or self.error, "problems": list(self.problems)}

    def picture(self) -> bytes:
        from . import relay_client
        if not (pairing := _pairing(settings.load())):
            raise Refused("There is no phone code yet")
        return relay_client.qr_png(pairing)

    def first_code(self) -> None:
        """A code when there is none. An existing one is kept, so phones stay linked."""
        with settings.LOCK:
            if not settings.load().phone_pairing:
                _keep_new_pairing()
        self._now.set()

    def new_code(self, give_up: bool = False) -> None:
        """Collect what still waits under the old code, close it, then make a new one. `give_up`: also when the old one cannot be reached."""
        from . import relay_client
        with self._using:
            _check_address()
            try:
                old = _pairing(settings.load())
            except (OSError, ValueError):
                old = None
            if old:
                try:
                    if not _closed_before(old):
                        self._empty(old)
                    relay_client.close(old)
                except relay_client.RelayError as error:
                    if not give_up:
                        raise Stuck(str(error)) from None
            _keep_new_pairing()
            self.error = ""
        self._now.set()

    def forget_problems(self) -> None:
        self.problems = []

    def look(self) -> None:
        """Bring new photos into the Inbox."""
        with self._using:
            chosen = settings.load()
            try:
                pairing = _pairing(chosen) if chosen.phone_address else None
            except (OSError, ValueError):
                return                         # status() tells it
            self.error = self._collect(pairing).error if pairing else ""

    def close(self) -> None:
        self._ended.set()
        self._now.set()
        self._thread.join(25)                  # a look may wait 20 seconds for the internet

    def _collect(self, pairing):
        from . import relay_client
        if self._collects != pairing:
            self._collects, self._collector = pairing, relay_client.Collector(pairing, paths.inbox(), paths.home() / "phone_photos.txt")
        got = self._collector.poll()
        self.problems = [*self.problems, *(p for p in got.problems if p not in self.problems)][-5:]
        return got

    def _empty(self, pairing) -> None:
        from . import relay_client
        same, before = 0, -1
        for _ in range(ROUNDS):
            got = self._collect(pairing)
            if got.error:
                raise relay_client.RelayError(got.error)
            same = same + 1 if got.waiting == before else 0
            before = got.waiting
            if not got.waiting or same >= relay_client.UNREADABLE_TRIES:     # what is left cannot be opened
                return
        raise relay_client.RelayError("Photos are still arriving from a phone.")

    def _work(self) -> None:
        due = 0.0
        while not self._ended.is_set():
            if self._now.wait(1):
                self._now.clear()
                due = 0.0
            if self._ended.is_set() or time.monotonic() < due or not self._wanted():
                continue
            try:
                self.look()
            except Exception:
                log.exception("phone photos")
                self.error = "Photos from phones could not be collected. It is tried again."
            due = time.monotonic() + EVERY


def _pairing(chosen: settings.Settings):
    if not chosen.phone_pairing:
        return None
    from . import relay_client
    return relay_client.Pairing.from_text(settings.unseal(chosen.phone_pairing))


def _check_address() -> str:
    address = settings.load().phone_address
    if not address:
        raise Refused("Fill in the address for phone photos in Settings first")
    return address


def _keep_new_pairing() -> None:
    from . import relay_client
    with settings.LOCK:
        pairing = relay_client.make_pairing(_check_address())
        settings.save(settings.replace(settings.load(), phone_pairing=settings.seal(pairing.text())))


def _closed_before(pairing) -> bool:
    """True when the relay already closed this code: then nothing waits there."""
    from . import relay_client
    try:
        relay_client._request(pairing, "GET")
    except relay_client.Replaced:
        return True
    return False
