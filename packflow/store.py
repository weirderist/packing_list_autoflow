"""The database: batches, their sheets, and what happened. Every change of a sheet's state goes through move()."""
from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Collection, Iterable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .checks import NEW_LIST
from .known import another_delivery
from .sheet import Row, Sheet, colour_key, same_style

# waiting -> reading -> ready -> entering -> saving -> entered, or practised (practice mode, nothing saved),
# skipped (a person must correct it), retake (new photo needed), no_order (the ERP does not know the order), already (entered before),
# unsure (a person must look in the ERP), removed (from the list). looking: read, and now the ERP is asked about its order.
# A batch: arriving -> queued -> running -> finished; held (paused by the person) and cancelled can go back to queued.
# `by_hand`: a person corrected the sheet; it holds what the reader had found, "{}" for nothing. Such a sheet is never read from its photo again.
IN_WORK = ("reading", "looking", "ready", "entering", "saving")
OPEN = ("skipped", "retake", "no_order", "already")            # not entered; the person may correct it, try it again or remove it
DONE_TODAY = ("entered", "practised", "already")               # counted per day; all other states are counted until they are settled

TABLES = """
create table if not exists batches (
    id integer primary key autoincrement, started text not null, ended text not null default '', state text not null default 'running');
create table if not exists sheets (
    id integer primary key autoincrement, batch integer not null references batches(id), pos integer not null, name text not null,
    path text not null, hash text not null default '', state text not null default 'waiting', order_no text not null default '',
    sheet text not null default '', page text not null default '', boxes text not null default '[]',
    problems text not null default '[]', erp_no text not null default '', updated text not null,
    confirmed text not null default '[]', by_hand text not null default '', packed text not null default '', cleared text not null default '',
    supplier text not null default '');
create index if not exists sheets_batch on sheets(batch, state);
create index if not exists sheets_state on sheets(state);
create index if not exists sheets_hash on sheets(hash);
create index if not exists sheets_order on sheets(order_no);
create table if not exists events (id integer primary key, at text not null, batch integer, sheet integer, text text not null);
"""


def now() -> str:
    return datetime.now().isoformat(" ", "seconds")


def reason(text: str) -> dict:
    return {"code": "", "text": text, "row": None}


class Store:
    def __init__(self, path: Path | str):
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("pragma journal_mode = wal")
        self._db.execute("pragma synchronous = full")     # a power cut must not lose "saving"
        self._db.executescript(TABLES)
        for table, name, start in (("sheets", "confirmed", "[]"), ("sheets", "by_hand", ""), ("sheets", "packed", ""), ("sheets", "cleared", ""), ("sheets", "supplier", ""), ("batches", "source", ""), ("batches", "grp", "")):
            if name not in {r["name"] for r in self._db.execute(f"pragma table_info({table})")}:       # a database from an older version
                self._db.execute(f"alter table {table} add column {name} text not null default '{start}'")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _run(self, sql: str, args: Iterable = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._db.execute(sql, tuple(args))

    def _all(self, sql: str, args: Iterable = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, tuple(args))]

    # --- batches

    def new_batch(self, state: str = "queued", source: str = "", group: str = "") -> int:
        return self._run("insert into batches (started, state, source, grp) values (?, ?, ?, ?)", [now(), state, source, group]).lastrowid

    def set_batch(self, batch: int, state: str) -> None:
        self._run("update batches set state = ?, ended = ? where id = ?", [state, now() if state in ("finished", "cancelled") else "", batch])

    def batch_state(self, batch: int | None) -> str:
        return next((b["state"] for b in self._all("select state from batches where id = ?", [batch])), "")

    def batches_in(self, *states: str, group: str = "") -> list[int]:
        """First come, first served."""
        return [b["id"] for b in self._all(f"select id from batches where state in ({_marks(states)}) and (? = '' or grp = ?) order by id", [*states, group, group])]

    def drop_empty_batch(self, batch: int) -> None:
        self._run("delete from batches where id = ? and not exists (select 1 from sheets where batch = ?)", [batch, batch])

    def batches(self) -> list[dict]:
        """Newest first, each with the number of sheets per state."""
        found = {b["id"]: {**b, "counts": {}} for b in self._all("select * from batches order by id desc")}
        for r in self._all("select batch, state, count(*) as n from sheets where state != 'removed' group by batch, state"):
            found[r["batch"]]["counts"][r["state"]] = r["n"]
        return [b for b in found.values() if b["counts"]]

    def batch(self, batch: int) -> dict | None:
        return next((b for b in self.batches() if b["id"] == batch), None)

    # --- sheets

    def add_sheet(self, batch: int, name: str, path: Path) -> int:
        return self._run("insert into sheets (batch, pos, name, path, updated) "
                         "values (?, (select coalesce(max(pos), 0) + 1 from sheets where batch = ?), ?, ?, ?)",
                         [batch, batch, name, str(path), now()]).lastrowid

    def photos(self, batch: int) -> int:
        return self._all("select count(*) as n from sheets where batch = ?", [batch])[0]["n"]

    def forget_sheet(self, sheet: int) -> None:
        self._run("delete from sheets where id = ?", [sheet])

    def put_in_batch(self, sheet: int, batch: int) -> None:
        self._run("update sheets set pos = (select coalesce(max(pos), 0) + 1 from sheets where batch = ?), batch = ? where id = ? and batch != ?",
                  [batch, batch, sheet, batch])

    def sheet(self, sheet: int) -> dict | None:
        return next(map(_unpacked, self._all("select * from sheets where id = ?", [sheet])), None)

    def sheets(self, batch: int) -> list[dict]:
        return [_unpacked(r) for r in self._all("select * from sheets where batch = ? and state != 'removed' order by pos", [batch])]

    def in_state(self, *states: str, batch: int | None = None) -> list[dict]:
        where, args = f"state in ({_marks(states)})", list(states)
        if batch is not None:
            where, args = where + " and batch = ?", args + [batch]
        return [_unpacked(r) for r in self._all(f"select * from sheets where {where} order by batch, pos", args)]

    def tally(self) -> dict[str, int]:
        """How many sheets are in each state: what is done today and not cleared from the main screen, and everything that is still open."""
        return {r["state"]: r["n"] for r in self._all(f"select state, count(*) as n from sheets where state != 'removed' and (state not in ({_marks(DONE_TODAY)}) "
                                                      "or updated >= ? and cleared = '') group by state", [*DONE_TODAY, now()[:10]])}

    def listed(self, state: str, limit: int) -> list[dict]:
        """The sheets behind a number of tally(), the latest batch first."""
        seen = "and updated >= ? and cleared = ''" if state in DONE_TODAY else ""
        return [_unpacked(r) for r in self._all(f"select * from sheets where state = ? {seen} order by batch desc, pos limit ?",
                                                [state, *([now()[:10]] if seen else []), limit])]

    def entered(self, limit: int) -> list[dict]:
        """The packing lists that this program entered, the latest first."""
        return [_unpacked(r) for r in self._all("select * from sheets where state = 'entered' and erp_no != '' order by updated desc, id desc limit ?", [limit])]

    def clear_done(self) -> None:
        """What is done leaves the main screen. It stays in its batch, so in History; what still needs a person is never cleared."""
        self._run(f"update sheets set cleared = ? where cleared = '' and state in ({_marks(DONE_TODAY)})", [now(), *DONE_TODAY])

    def cleared_today(self) -> int:
        return self._all("select count(*) as n from sheets where cleared != '' and updated >= ?", [now()[:10]])[0]["n"]

    def not_packed(self) -> list[dict]:
        """Finished sheets that are in no file for the training yet."""
        return [_unpacked(r) for r in self._all("select * from sheets where state in ('entered', 'practised') and packed = '' and sheet != '' order by id")]

    def packed(self, sheets: Iterable[int], file: str) -> None:
        with self._lock:
            for sheet in sheets:
                self._run("update sheets set packed = ? where id = ?", [file, sheet])

    def move(self, sheet: int, before: Iterable[str], state: str, /, **values) -> bool:
        """Change the state, but only from one of the states in `before`. False when the sheet was in another state."""
        before = tuple(before)
        for key in ("problems", "boxes", "confirmed"):
            if key in values:
                values[key] = json.dumps(values[key])
        if isinstance(values.get("sheet"), Sheet):
            values["order_no"] = values["sheet"].order
            values["sheet"] = json.dumps(asdict(values["sheet"]))
        values.update(state=state, updated=now(), cleared="")            # something new happened: it is on the main screen again
        with self._lock:
            done = self._run(f"update sheets set {', '.join(f'{k} = ?' for k in values)} where id = ? and state in ({_marks(before)})",
                             [*values.values(), sheet, *before]).rowcount == 1
            if done:
                self._run("insert into events (at, batch, sheet, text) select ?, batch, id, ? from sheets where id = ?", [now(), state, sheet])
        return done

    def set_hash(self, sheet: int, value: str) -> None:
        self._run("update sheets set hash = ? where id = ?", [value, sheet])

    def same_photo(self, record: dict, value: str, practice: bool) -> dict | None:
        """Another sheet with the same picture that is in work or in the ERP."""
        return self._twin("hash", value, record, IN_WORK, practice)

    def same_order(self, record: dict, practice: bool, exact: bool = False) -> dict | None:
        """Another sheet of this order in the same colour. Every colour is a packing list of its own. `exact`: every style of this number too.
        When there are several, the one that is the same packing list, not another delivery."""
        colour = lambda r: colour_key(r["sheet"]["colour"]) if r["sheet"] else ""
        mine = colour(record)
        found = [t for t in self._twins("order_no", record["order_no"], record, ("entering", "saving"), practice)
                 if not _another(record, t) and (not mine or colour(t) in ("", mine))
                 and not (exact and record["sheet"] and t["sheet"] and not same_style(record["sheet"]["style"], t["sheet"]["style"], True))]
        return min(found, key=lambda t: bool(record["sheet"] and t["sheet"]) and another_delivery(to_sheet(record), to_sheet(t)), default=None)

    def same_orders(self, record: dict, practice: bool) -> list[dict]:
        """The other sheets of this order that are in work or entered, in any colour."""
        return [t for t in self._twins("order_no", record["order_no"], record, IN_WORK, practice) if not _another(record, t)]

    def entries(self, order: str) -> dict[str, str]:
        """The ERP's numbers of the packing lists of this order that were entered here, and their colours."""
        return {r["erp_no"]: json.loads(r["sheet"])["colour"] for r in self._all(
            "select erp_no, sheet from sheets where order_no = ? and state = 'entered' and erp_no != '' and sheet != ''", [order])}

    def numbers(self, suppliers: Collection[str] | None = None) -> set[str]:
        """The ERP's numbers of all packing lists that were entered here. `suppliers`: only those of them."""
        return {r["erp_no"] for r in self._all("select erp_no, supplier from sheets where state = 'entered' and erp_no != ''", []) if suppliers is None or r["supplier"] in suppliers}

    def _twin(self, *args) -> dict | None:
        return next(iter(self._twins(*args)), None)

    def _twins(self, column: str, value: str, record: dict, states: tuple[str, ...], practice: bool) -> list[dict]:
        """A practised sheet was not saved, so it counts only while practising the same batch."""
        states += ("entered", "unsure")
        found = self._all(f"select * from sheets where {column} = ? and id != ? and (state in ({_marks(states)}) "
                          "or (? and state = 'practised' and batch = ?)) order by state",
                          [value, record["id"], *states, int(practice), record["batch"]])
        return [_unpacked(f) for f in found]

    def tidy(self, batch: int | None = None) -> None:
        """Nothing is being read or typed any more. An unfinished save is unsure; everything before a save waits again."""
        text = "The program stopped while this sheet was being saved. Look in the ERP whether the order is there."
        for s in self.in_state("saving", batch=batch):
            self.move(s["id"], ["saving"], "unsure", problems=[reason(text)])
        for s in self.in_state("reading", "looking", "ready", "entering", batch=batch):
            self.move(s["id"], ["reading", "looking", "ready", "entering"], "waiting")

    def recover(self) -> None:
        """After a start: put right what a power cut left behind. Unfinished batches are in the queue again."""
        self.tidy()
        for batch in self.batches_in("running", "arriving", "stopped"):
            self.set_batch(batch, "queued" if self.in_state("waiting", batch=batch) else "finished")


def to_sheet(record: dict) -> Sheet:
    return Sheet(**{**record["sheet"], "rows": [Row(**r) for r in record["sheet"]["rows"]]})


def _marks(values: tuple) -> str:
    return ", ".join("?" * len(values))


def _unpacked(row: dict) -> dict:
    return {**row, "sheet": json.loads(row["sheet"]) if row["sheet"] else None, "boxes": json.loads(row["boxes"]), "problems": json.loads(row["problems"]),
                  "confirmed": json.loads(row["confirmed"])}


def _another(record: dict, twin: dict) -> bool:
    """A person said that this sheet is another packing list than the one that was entered from the twin."""
    return bool(twin["erp_no"]) and NEW_LIST + twin["erp_no"] in record["confirmed"]
