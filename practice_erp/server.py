"""Serves the fake ERP on 127.0.0.1. `python -m practice_erp` runs it on port 8099 (user: maker, password: demo)."""
from __future__ import annotations

import json
import re
import secrets
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from packflow.older import without_start

PAGES = Path(__file__).parent / "pages"


OLD = {"no": "DEMO-IPL-00000", "job": "DEMO-JOB-00000", "ref": "100000100-DEMO-OLD", "style": "OLD", "order": "DEMO-ION-00000", "supplier": "DEMO GARMENTS",
       "quantity": 12, "rows": []}


def demo_orders() -> dict[str, dict]:
    def order(n, ref, style, colours, sizes, kind="S"):
        return {"job": f"DEMO-JOB-{n:05}", "order": f"DEMO-ION-{n:05}", "ref": ref, "style": style, "supplier": "DEMO GARMENTS", "kind": kind,
                "lines": [{"colour": c, "size": s, "qty": q} for c in colours for s, q in sizes]}
    items = [
        order(1, "123456700-DEMO-T10S54-ABC-ROSE-551", "T10S54-ABC-ROSE-551", ["BLUE"], [("36", 75), ("38", 145), ("40", 190)]),
        order(2, "123456800-DEMO-T20S15-ABC-LILY-552(154)", "T20S15-ABC-LILY-552(154)", ["RED-BLACK"], [("44/46", 60), ("48/50", 30)]),
        order(3, "123456900-DEMO-T30S15-ABC-IRIS-553", "T30S15-ABC-IRIS-553", ["RED", "GREEN"], [("36", 20), ("38", 20)]),
        order(4, "123457000-DEMO-T40S15-ABC-NERO1-51", "T40S15-ABC-NERO1-51(155)", ["BLUE"], [("36", 75)]),
        order(6, "123457100-DEMO-T50S15-ABC-LOTUS-51", "T50S15-ABC-LOTUS-51", ["BLUE"], [("40", 190), ("38", 145), ("36", 75)]),
        order(5, "123457000-DEMO-T40S15-ABC-NERO2-51", "T40S15-ABC-NERO2-51(155)(XY)", ["BLUE"], [("36", 75)]),
        order(7, "123457200-DEMO-T60S15-ABC-FERN-51", "T60S15-ABC-FERN-51", ["BLUE"], [("36", 0)]),      # nothing left to pack: LIST shows an empty table
        order(8, "123457300-DEMO-T70S15-ABC-REED-51", "T70S15-ABC-REED-51", ["BLUE"], [("40", 190), ("38", 145), ("36", 75)], kind="P"),      # made in-house: only under "Internal"
    ]
    return {o["job"]: o for o in items}


HEADS = "".join(f"<th>{h}</th>" for h in ("JobPackNo", "EntryDate", "JobNo", "Style", "OrderNo", "RefNo", "Supplier", "Quantity", "Action"))
CHANGED = [         # how the list of the ERP may change overnight: mode, what stands in list.html, what stands there instead
    ("remembers", 'let saved = [], orders = [], printing = "";', 'let saved = [], orders = [], printing = ""; const box = document.getElementById("q"); box.value = localStorage.getItem("AxonAF_Demo") || "";'
     ' box.addEventListener("input", () => localStorage.setItem("AxonAF_Demo", box.value));'),            # the text in the Search box comes back the next time
    ("ends_early", "<p>Search:", "<p><label>To Date</label><input value='29/12/2020'></p><p>Search:"),
    ("moved_list", "<th>RefNo</th><th>Supplier</th>", "<th>Supplier</th><th>RefNo</th>"),
    ("strange_list", "s.order, s.ref, s.supplier", "s.order, 'open', s.supplier"),
    ("second_table", '<div class="modal" id="modal">', f'<table id="last"><thead><tr>{HEADS}</tr></thead><tbody><tr>' + "<td>1</td>" * 9 + '</tr></tbody></table><div class="modal" id="modal">'),
    ("bit_by_bit", 'saved = await (await fetch("/api/saved")).json(); draw()', 'const all = await (await fetch("/api/saved")).json(); saved = all.slice(0, 1); draw(); await wait(700); saved = all; draw()')]


class PracticeErp(ThreadingHTTPServer):
    """`mode` changes how it misbehaves: "", "silent_save" (no message), "refuse_save", "lost_save" (says saved, keeps nothing),
    "one_kind" (a supplier's login does not see the choice "Internal"), "late_list" (the list stays empty for a second), "late_company" (LIST finds nothing until the company has been loaded), "embed" (an entry opens in a frame
    that covers the list, as in the real one). Several can be combined: "embed lost_save".
    "moved_list", "strange_list", "second_table", "bit_by_bit", "remembers", "ends_early": the list has changed, see CHANGED. "bad_line": the list page fails five times before it opens. `in_use`: somebody is signed in with
    this login, and so does a session that was never signed out. "spoil": the page sends other numbers than it shows; "wrong_size": another size than it shows.
    "slow_supplier": the supplier's login page takes 4 seconds to come.
    `cut`: the connection breaks for every address that fits this pattern, `cuts` times; `mute`: there it takes the request and never answers."""
    daemon_threads = True

    def __init__(self, port: int = 0, password: str = "demo", mode: str = "", delay_ms: int = 150):
        super().__init__(("127.0.0.1", port), Handler)
        self.password, self.mode, self.delay_ms = password, mode, delay_ms
        self.orders, self.sessions = demo_orders(), set()
        self.saved: list[dict] = []
        self.save_requests = 0
        self.login_tries = 0
        self.failures = 5
        self.in_use = self.stubborn = False         # `stubborn`: signing in again does not help either
        self.taken = 0                              # so many pages find out, a moment after they are there, that somebody else signed in with this login
        self.relogins = 0
        self.logouts = 0
        self.cut, self.cuts, self.mute, self.broken = "", 0, False, []

    @property
    def address(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/"

    def start(self) -> "PracticeErp":
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self


class Handler(BaseHTTPRequestHandler):
    server: PracticeErp

    def log_message(self, *args):
        pass

    def send(self, body: str | bytes, kind="text/html; charset=utf-8", status=HTTPStatus.OK, headers=()):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def go(self, where: str, headers=()):
        self.send("", status=HTTPStatus.FOUND, headers=[("Location", where), *headers])

    def signed_in(self) -> bool:
        return any(without_start(c.strip(), "sid=") in self.server.sessions for c in self.headers.get("Cookie", "").split(";"))

    def lost(self) -> bool:
        """The line is down."""
        s = self.server
        if not (s.cut and s.cuts > 0 and re.search(s.cut, self.path)):
            return False
        s.cuts -= 1
        s.broken.append(self.path)
        self.close_connection = True
        end = time.monotonic() + 60
        while s.mute and s.cut and time.monotonic() < end:
            time.sleep(0.05)
        self.connection.close()
        return True

    def page(self, name: str):
        shell = (PAGES / "shell.html").read_text(encoding="utf-8")
        if self.server.taken and self.path != "/DefaultPage/DefaultPage":
            self.server.taken -= 1
            self.server.sessions.clear()
            self.server.in_use = True
            shell = shell.replace("</body>", '<script>setTimeout(() => { location = "/Login/LoginIndex"; alert("Your Session has expired") }, 350)</script></body>')
        body = (PAGES / name).read_text(encoding="utf-8")
        for mode, old, new in CHANGED:
            if mode in self.server.mode:
                assert old in body or name != "list.html"
                body = body.replace(old, new)
        self.send(shell.replace("{{BODY}}", body).replace("{{PASSWORD}}", self.server.password)
                  .replace("{{DELAY}}", str(self.server.delay_ms))
                  .replace("{{SPOIL}}", "1" if "spoil" in self.server.mode else "0").replace("{{WRONGSIZE}}", "1" if "wrong_size" in self.server.mode else "0")
                  .replace("{{EMBED}}", "true" if "embed" in self.server.mode else "false")
                  .replace("{{INTERNAL}}", "hidden" if "one_kind" in self.server.mode else "").replace("{{COMPANY}}", "2500" if "late_company" in self.server.mode else "0")
                  .replace("{{LATE}}", "1000" if "late_list" in self.server.mode else "0"))

    def report(self, ask: dict):
        """What the ERP prints. "no_print": the page opens and stays empty; "wrong_print": it shows another number of pieces."""
        s = next((s for s in self.server.saved if s["no"] == ask["JobPackID"][0] and s["job"] == ask["JobNo"][0]), None)
        if s is None or "no_print" in self.server.mode:
            return self.send("<!doctype html><title></title><button>Print</button>")
        rows = "".join(f"<tr><td>{r['from']}-{r['to']}</td><td>{r['size']}</td><td>{r['pcs']}</td><td>{r['nw']}</td><td>{r['gw']}</td></tr>" for r in s["rows"])
        self.send((PAGES / "report.html").read_text(encoding="utf-8").replace("{{REF}}", s["ref"]).replace("{{STYLE}}", s["style"]).replace("{{ROWS}}", rows)
                  .replace("{{TOTAL}}", str(s["quantity"] + ("wrong_print" in self.server.mode))).replace("{{DELAY}}", str(3 * self.server.delay_ms)))

    def do_GET(self):
        if self.lost():
            return
        path = urlparse(self.path).path
        if path in ("/", "/Login/LoginIndex"):
            return self.send((PAGES / "login.html").read_text(encoding="utf-8").replace("{{KIND}}", "master"))
        if path == "/Login/SupplierLogin":
            if "slow_supplier" in self.server.mode:
                time.sleep(4)
            return self.send((PAGES / "login.html").read_text(encoding="utf-8").replace("{{KIND}}", "supplier"))
        if path == "/Login/Logout":
            self.server.logouts += self.signed_in()
            self.server.sessions.clear()
            return self.go("/Login/LoginIndex")
        if not self.signed_in():
            return self.go("/Login/LoginIndex")
        if path == "/DefaultPage/DefaultPage":
            return self.page("home.html")
        if path == "/JobPackingListMain/JobPackingListMainIndex":
            if "bad_line" in self.server.mode and self.server.failures:
                self.server.failures -= 1
                return self.connection.close()
            return self.page("list.html")
        if path == "/JobPackingListAdd/JobPackingListAddIndex":
            return self.page("add.html")
        if path == "/Reports/JobPackingListReport.aspx":
            return self.report(parse_qs(urlparse(self.path).query))
        if path == "/Reports/logo.svg":
            return self.send('<svg xmlns="http://www.w3.org/2000/svg" width="60" height="20"><rect width="60" height="20" fill="#a33"/></svg>', "image/svg+xml")
        if path == "/api/company":
            return self.send("[]", "application/json")
        if path == "/api/orders":
            return self.send(json.dumps(list(self.server.orders.values())), "application/json")
        if path == "/api/saved":
            return self.send(json.dumps([OLD, *self.server.saved]), "application/json")
        if path == "/AxonScripts/practice.js":
            return self.send("// a script of the practice ERP\n", "text/javascript")
        self.send("not found", status=HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if self.lost():
            return
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
        path = urlparse(self.path).path
        if path == "/Login/Check":
            form = parse_qs(raw)
            self.server.login_tries += 1
            if form.get("password", [""])[0] != self.server.password:
                return self.send((PAGES / "login.html").read_text(encoding="utf-8").replace("{{KIND}}", form.get("kind", ["master"])[0])
                                 .replace("<!--error-->", "<p class=error>Invalid user name or password</p>"))
            if "relogin" in form and not self.server.stubborn:
                self.server.relogins += 1
                self.server.in_use = False
                self.server.sessions.clear()
            if self.server.in_use or self.server.sessions and not self.signed_in():
                again = """<script>if (confirm("User Already LogIn - 203.0.113.5, Do you want to Relogin ?")) {
                    const f = document.querySelector("form"), i = (name, value) => Object.assign(document.createElement("input"), {type: "hidden", name, value});
                    f.append(i("relogin", "1"), i("password", PASS)); f.submit() } else alert("User Already LogIn-203.0.113.5")</script>"""
                return self.send((PAGES / "login.html").read_text(encoding="utf-8").replace("{{KIND}}", form.get("kind", ["master"])[0])
                                 .replace("</body>", "") + again.replace("PASS", json.dumps(self.server.password)))
            sid = secrets.token_hex(8)
            self.server.sessions.add(sid)
            return self.go("/DefaultPage/DefaultPage", [("Set-Cookie", f"sid={sid}; Path=/; HttpOnly")])
        if path == "/JobPackingListAdd/SaveJobPackingList" and self.signed_in():
            self.server.save_requests += 1
            data = json.loads(raw)
            if "refuse_save" in self.server.mode:
                return self.send(json.dumps({"Status": "FAIL", "Message": "Quantity exceeds the allowed limit"}), "application/json")
            if "lost_save" not in self.server.mode:
                order = self.server.orders[data["Job_ord_No"]]
                rows = [{"colour": order["lines"][r["SizeID"] - 1]["colour"], "size": order["lines"][r["SizeID"] - 1]["size"], "from": r["CtnFrom"], "to": r["CtnTo"], "pcs": r["PcsPerCtn"], "no": r["NoofCtn"], "total": r["OfferedQty"],
                         "nw": r["NetWt"], "gw": r["GrossWt"], "box": r["Ctnsize"]} for r in data["JobPackDet"]]
                self.server.saved.append({"no": f"DEMO-IPL-{len(self.server.saved) + 1:05}", "job": order["job"], "ref": order["ref"], "style": order["style"],
                                          "order": order["order"], "supplier": order["supplier"], "ship": data["Mode_Of_ShipmentID"], "rows": rows,
                                          "quantity": sum(r["total"] for r in rows)})
            if "silent_save" in self.server.mode:         # saved, but the answer gets lost on the way
                return self.connection.close()
            return self.send(json.dumps({"Status": "SUCCESS", "Message": "", "Value": len(self.server.saved)}), "application/json")
        self.send("not found", status=HTTPStatus.NOT_FOUND)
