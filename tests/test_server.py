"""The local page: who may ask, and that the password never comes out."""
import http.client
import json
import logging
import threading
import zipfile
from pathlib import Path

import pytest

from packflow import correct, inbox, learning, paths, server, settings, update
from tests.fakes import HEAD, World, until

PASSWORD = "Made-Up-Pass-77"
FORM = {"erp_url": "http://erp.example", "user": "someone", "password": PASSWORD, "login": "master", "browser": "edge",
        "practice": False, "over_percent": "10", "look_first": False}


class Page:
    def __init__(self, app, server):
        self.app, self.port = app, server.server_port
        self.here = f"127.0.0.1:{self.port}"
        self.cookie = f"packflow_{self.port}={app.token}"

    def ask(self, method, path, body=None, **change):
        headers = {"Host": self.here, "Cookie": self.cookie, **({"Origin": f"http://{self.here}"} if method == "POST" else {}), **change}
        line = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        line.request(method, path, body, {k: v for k, v in headers.items() if v is not None})
        answer = line.getresponse()
        data = answer.read()
        line.close()
        return answer.status, data, answer.headers

    def get(self, path):
        status, data, _ = self.ask("GET", path)
        assert status == 200, data
        return json.loads(data)

    def post(self, path, body=b""):
        status, data, _ = self.ask("POST", path, body)
        assert status == 200, data
        return json.loads(data)


@pytest.fixture
def page(tmp_path, monkeypatch):
    monkeypatch.setenv("PACKFLOW_HOME", str(tmp_path))
    server._start_log()
    world = World()
    app = server.App(world.parts, inbox.Inbox(settle=0))
    web = server.Server(app)
    threading.Thread(target=web.serve_forever, args=(0.05,), daemon=True).start()
    page = Page(app, web)
    page.world = world
    yield page
    app.ended.set()
    web.shutdown()
    web.server_close()
    if app.engine.mode != "closed":
        app.close()
    for handler in list(server.log.handlers):
        handler.close()
        server.log.removeHandler(handler)


def test_requests_from_elsewhere_are_refused(page):
    for path in ("/", "/app.js", "/api/state", "/api/settings", "/api/photo?id=1", "/api/csv?id=1", "/api/alive"):
        assert page.ask("GET", path, Cookie=None)[0] == 403
        assert page.ask("GET", path, Cookie=f"packflow_{page.port}=wrong")[0] == 403
        assert page.ask("GET", path, Host="evil.example")[0] == 403
        assert page.ask("GET", path, Origin="http://evil.example")[0] == 403
    for change in (dict(Cookie=None), dict(Origin="http://evil.example"), dict(Origin=None), dict(Origin="null"), dict(Host=f"localhost:{page.port}")):
        assert page.ask("POST", "/api/start", b"", **change)[0] == 403
    assert page.ask("POST", "/open", b"")[0] == 403
    assert page.ask("POST", "/open", b"", Origin=None, **{"X-Packflow": "wrong"})[0] == 403


def test_the_link_works_once(page):
    key = page.app.add_key()
    assert page.ask("GET", f"/up?key={key}", Cookie=None)[0] == 204
    status, _, headers = page.ask("GET", f"/?key={key}", Cookie=None)
    assert status == 303 and "HttpOnly; SameSite=Strict" in headers["Set-Cookie"]
    assert page.ask("GET", f"/?key={key}", Cookie=None)[0] == 403
    assert page.ask("GET", "/?key=", Cookie=None)[0] == 403
    assert page.ask("GET", "/")[0] == 200


def test_a_batch_through_the_page_and_the_password_stays_inside(page, tmp_path):
    answers = [page.ask("POST", "/api/settings", json.dumps(FORM).encode())[1]]
    assert settings.load().password == PASSWORD and settings.load().browser == "edge"
    page.post("/api/settings", json.dumps({**FORM, "password": ""}))
    assert settings.load().password == PASSWORD            # empty keeps the saved one
    for name, text in [("a", "100000001"), ("b", "100000777"), ("c", "100000666"), ("d", "100000004 wrong"), ("e", "100000888")]:
        page.post(f"/api/add?group=g&name={name}.jpg", HEAD + text.encode())
    assert page.post("/api/added?group=g") == {"batch": 1}
    assert [(b["state"], b["counts"]) for b in page.get("/api/state")["queue"]] == [("queued", {"waiting": 5})]
    page.post("/api/start")
    until(lambda: page.get("/api/state")["mode"] == "paused")
    page.post("/api/resume")
    until(lambda: page.get("/api/state")["mode"] == "idle")
    sheets = page.get("/api/batch?id=1")["sheets"]
    assert [s["state"] for s in sheets] == ["entered", "unsure", "skipped", "skipped", "unsure"]
    wrong = page.get(f"/api/sheet?id={sheets[3]['id']}")
    assert wrong["problems"][0]["row"] == 1 and wrong["values"]["rows"][1]["net"] == "7.400" and wrong["boxes"][1] == [10, 70, 300, 40]
    assert page.ask("GET", f"/api/page?id={sheets[3]['id']}")[1].startswith(HEAD)

    csv = page.ask("GET", "/api/csv?id=1")[1]
    assert csv.startswith(b"\xef\xbb\xbfBatch,Sheet") and b"100000001" in csv and csv.count(b"\n") == 6
    answers += [csv] + [page.ask("GET", p)[1] for p in ("/api/state", "/api/settings", "/api/batches", "/api/batch?id=1",
                                                       *(f"/api/sheet?id={s['id']}" for s in sheets))]
    logging.getLogger("packflow").error("typed %s", PASSWORD)
    logs = b"".join(p.read_bytes() for p in paths.logs().iterdir())
    assert b"typed ***" in logs and b"broke in the save" in logs
    page.app.close()
    files = [p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()]
    for data in answers + files:
        assert PASSWORD.encode() not in data and PASSWORD.encode("utf-16-le") not in data


def test_wrong_settings_and_refusals_are_explained(page):
    for change in ({"erp_url": "ftp://x"}, {"over_percent": "abc"}, {"login": "boss"}, {"practice": "yes"}, {"look_first": "yes"}):
        status, data, _ = page.ask("POST", "/api/settings", json.dumps({**FORM, **change}).encode())
        assert status == 409 and json.loads(data)["error"]
    assert "user name" in json.loads(page.ask("POST", "/api/start", b"")[1])["error"]
    page.post("/api/settings", json.dumps(FORM))
    status, data, _ = page.ask("POST", "/api/start", b"")
    assert status == 409 and json.loads(data)["error"] == "There are no new photos"
    assert page.ask("POST", "/api/settings", b"{")[0] == 400
    assert page.ask("GET", "/api/sheet?id=abc")[0] == 400
    assert page.ask("GET", "/api/sheet?id=99")[0] == 409
    assert page.ask("GET", "/../server.py")[0] == 404


def test_restart_and_settings_are_refused_during_a_save(page):
    page.post("/api/settings", json.dumps(FORM))
    gate = page.world.hold("save", "100000001")
    page.post("/api/add?name=a.jpg", HEAD + b"100000001")
    page.post("/api/start")
    until(lambda: ("save", "100000001") in page.world.reached)
    assert page.ask("POST", "/api/restart", b"")[0] == 409
    assert page.ask("POST", "/api/settings", json.dumps(FORM).encode())[0] == 409
    gate.set()
    until(lambda: page.get("/api/state")["mode"] == "idle")
    key = page.post("/api/restart")["next"]
    assert key and page.app.ended.wait(3)


def test_close_ends_the_program_but_not_during_a_save(page):
    page.post("/api/settings", json.dumps(FORM))
    gate = page.world.hold("save", "100000001")
    page.post("/api/add?name=a.jpg", HEAD + b"100000001")
    page.post("/api/start")
    until(lambda: ("save", "100000001") in page.world.reached)
    status, answer, _ = page.ask("POST", "/api/close", b"")
    assert status == 409 and b"being saved" in answer and not page.app.ended.wait(0.5)
    gate.set()
    until(lambda: page.get("/api/state")["mode"] == "idle")
    assert page.post("/api/close") == {}
    assert page.app.ended.wait(3) and page.app.next_key == ""       # nothing starts after it
    assert not any(t.is_alive() for t in page.app.engine._threads)


def test_the_program_ends_when_no_window_is_left(page, monkeypatch):
    monkeypatch.setattr(server, "QUIET", 0.2)
    page.app.engine.mode = "running"
    waiting = threading.Thread(target=server._wait_for_the_end, args=(page.app, 0.05), daemon=True)
    waiting.start()
    assert not page.app.ended.wait(0.5)             # a batch runs without a window
    page.app.engine.mode = "idle"
    assert page.app.ended.wait(2)


def test_no_formula_in_the_table():
    assert server._plain("=1+1") == "'=1+1" and server._plain("") == "" and server._plain(5) == "5"


@pytest.mark.parametrize("error, verdict, code", [(update.Failed("given up"), "bad", 1), (OSError("disk full"), "", 1), (OSError("disk full"), "good", 0)])
def test_a_version_that_cannot_report_ends_before_a_batch(tmp_path, monkeypatch, error, verdict, code):
    monkeypatch.setenv("PACKFLOW_HOME", str(tmp_path))
    before = list(server.log.handlers)

    def fails():
        raise error
    monkeypatch.setattr(server.update, "started_well", fails)
    monkeypatch.setattr(server.update, "installed", lambda: tmp_path)
    monkeypatch.setattr(server.update, "verdict", lambda *_: verdict)
    monkeypatch.setattr(server, "_wait_for_the_end", lambda app: None)
    assert server.run(World().parts, window=False) == code
    assert not (tmp_path / "running.json").exists()
    for handler in set(server.log.handlers) - set(before):
        handler.close()
        server.log.removeHandler(handler)


def test_finished_sheets_go_into_one_file_for_training_once(page, monkeypatch):
    opened = []
    monkeypatch.setattr(server.os, "startfile", opened.append, raising=False)
    page.post("/api/settings", json.dumps(FORM))
    for name, text in [("a", "100000001"), ("b", "100000004 wrong"), ("c", "100000005 wrong")]:
        page.post(f"/api/add?group=g&name={name}.jpg", HEAD + text.encode())
    page.post("/api/added?group=g")
    page.post("/api/start")
    until(lambda: [s["state"] for s in page.app.store.sheets(1)] == ["entered", "skipped", "skipped"])
    corrected = page.app.store.sheets(1)[1]
    form = correct.as_form(corrected)
    form["rows"][1]["net"] = "8"
    assert page.post(f"/api/correct?id={corrected['id']}", json.dumps(form).encode())["ok"]
    until(lambda: [s["state"] for s in page.app.store.sheets(1)] == ["entered", "entered", "skipped"])
    answer = page.post("/api/for_training")
    assert answer["sheets"] == 2 and opened == [paths.learning()]            # the skipped one is not proven
    with zipfile.ZipFile(paths.learning() / answer["file"]) as file:
        assert file.testzip() is None
        sheets = json.loads(file.read("sheets.json"))["sheets"]
        assert [file.read(s["photo"]) for s in sheets] == [HEAD + b"100000001", HEAD + b"100000004 wrong"]
        everything = b"".join(file.read(n) for n in file.namelist())
    assert sheets[1]["sheet"]["rows"][1]["net"] == 8000
    assert sheets[0]["read_as"] is None and sheets[1]["read_as"]["rows"][1]["net"] == corrected["sheet"]["rows"][1]["net"] != 8000
    assert not any(FORM[k].encode() in everything for k in ("erp_url", "user", "password"))
    status, data, _ = page.ask("POST", "/api/for_training", b"")
    assert status == 409 and "no new finished sheets" in json.loads(data)["error"]


def test_a_full_disk_leaves_the_sheets_for_the_next_file(page, monkeypatch):
    monkeypatch.setattr(server.os, "startfile", lambda folder: None, raising=False)
    page.post("/api/settings", json.dumps(FORM))
    page.post("/api/add?group=g&name=a.jpg", HEAD + b"100000001")
    page.post("/api/added?group=g")
    page.post("/api/start")
    until(lambda: [s["state"] for s in page.app.store.sheets(1)] == ["entered"])
    with monkeypatch.context() as m:
        m.setattr(learning.zipfile.ZipFile, "write", lambda *a: (_ for _ in ()).throw(OSError(28, "full")))
        status, data, _ = page.ask("POST", "/api/for_training", b"")
    assert status == 409 and "disk full" in json.loads(data)["error"] and not list(paths.learning().iterdir())
    assert page.post("/api/for_training")["sheets"] == 1


def test_from_the_source_code_an_update_is_refused(page):
    assert page.get("/api/state")["update"] == {"step": "idle", "version": "", "percent": 0, "text": "", "installed": False, "busy": False}
    status, data, _ = page.ask("POST", "/api/update_look", b"")
    assert status == 409 and json.loads(data)["error"] == "Only an installed program can update itself"


def test_clear_sheets_go_in_by_themselves_and_a_person_may_choose_to_compare_them(page, monkeypatch):
    """The owner decided it for 0.9.7. Older versions wrote look_first = true for everybody: nobody had chosen that."""
    file = settings.paths.settings()
    page.post("/api/settings", json.dumps(FORM))
    file.write_text(json.dumps({**{k: v for k, v in json.loads(file.read_text("utf-8")).items() if k != "look_chosen"}, "look_first": True}), "utf-8")
    assert settings.load().look_first is False
    page.post("/api/settings", json.dumps({**FORM, "look_first": True}))
    assert settings.load().look_first is True                   # chosen now: it stays, also when something else is saved
    page.post("/api/settings", json.dumps({**FORM, "look_first": True, "over_percent": "12"}))
    assert settings.load().look_first is True and settings.load().public()["look_first_may_change"] is True
    page.post("/api/settings", json.dumps(FORM))
    assert settings.load().look_first is False
    monkeypatch.setattr(settings, "WITHOUT_A_LOOK", False)
    assert settings.load().look_first is True and settings.load().public()["look_first_may_change"] is False
