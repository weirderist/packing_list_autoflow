"""The master control on the owner's phone: linked once by a QR code, then without the laptop. With the small relay of test_relay_client.py, and with RELAY_WORKER=1 with the real Worker too.
Needs Chrome and Node. Made-up reports."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import threading
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from control.box import Box
from control.server import Server
from packflow import relay_client as rc, reports
from tests.fakes import chrome, until
from tests.test_control import at, count, data, day, put as put_report  # noqa: F401
from tests.test_relay_client import RELAY, FakeRelay, fake, picture, play, put, training, worker  # noqa: F401

NOTHING = json.dumps({"seen": [], "files": []})
PHONE = dict(viewport={"width": 412, "height": 915}, device_scale_factor=2, is_mobile=True, has_touch=True)


@pytest.fixture(params=["small", "real"])
def relay(request, data, tmp_path):
    """The relay, with the key file of its owner in the folder of the reports."""
    if request.param == "small":
        found = request.getfixturevalue("fake")
        training(data, "new", found.url)
        yield found
        return
    found = request.getfixturevalue("worker")
    shutil.copy(found.folder / "training_box.json", data / "training_box.json")
    yield found
    training(data, "phone-off")
    training(data, "collect")


def box_of(data):
    kept = json.loads((data / "training_box.json").read_text("utf-8"))
    return kept, rc._url64(hashlib.sha256(bytes.fromhex(kept["secret"])).digest())


def hand_in(relay, data, content: bytes, id: str = "") -> str:
    """What an office PC or a phone does: the relay gets it sealed, and the owner a copy."""
    kept, owner = box_of(data)
    id, office = id or secrets.token_hex(16), "o" * 43
    body, head = reports.seal(reports.public_key(base64.b64decode(kept["public"])), office, id, content)
    if isinstance(relay, FakeRelay):
        assert put(relay.url, owner, id, base64.urlsafe_b64decode(head["X-Copy-Key"] + "==") + body) == 201
    else:
        assert put(relay, office, id, body, **head) == 201
        until(lambda: id in [p["id"] for p in waiting(relay, kept["secret"])])
    return id


def waiting(relay, secret):
    ask = urllib.request.Request(f"{getattr(relay, 'url', relay)}/v1/photos", headers={"X-Pickup-Secret": secret})
    return json.loads(urllib.request.urlopen(ask, timeout=10).read())["photos"]


def zipped(tmp_path, report, **files) -> bytes:
    (tmp_path / "one").mkdir(exist_ok=True)
    put_report(tmp_path / "one", "one", report, **files)
    return (tmp_path / "one/reports/one.zip").read_bytes()


def watched(context):
    page = context.new_page()
    page.set_default_timeout(15000)
    page.problems = []
    page.on("pageerror", lambda e: page.problems.append(str(e)))
    page.on("console", lambda m: page.problems.append(m.text) if m.type == "error" and "Content Security" in m.text else None)
    page.on("dialog", lambda d: d.accept())
    return page


def test_linked_by_the_code_and_then_without_the_laptop(relay, data, tmp_path, play):
    from playwright.sync_api import expect
    server = Server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    laptop = chrome(play, tmp_path / "laptop", viewport={"width": 1400, "height": 900})
    desk = watched(laptop)
    desk.goto(server.link)
    desk.get_by_role("button", name="Phone").click()
    expect(desk.get_by_text("No phone is linked.")).to_be_visible()
    desk.get_by_role("button", name="Show the code").click()
    code = desk.get_by_alt_text("QR code for your phone")
    expect(code).to_be_visible(timeout=30000)
    assert code.evaluate("i => i.decode().then(() => i.naturalWidth)") > 200
    link = cv2.QRCodeDetector().detectAndDecode(cv2.imdecode(np.frombuffer(code.screenshot(), np.uint8), cv2.IMREAD_COLOR))[0]
    assert link == server.box.link and link.startswith(getattr(relay, "url", relay) + "/control#")

    context = chrome(play, tmp_path / "phone", **PHONE)
    phone = watched(context)
    headers = phone.goto(link).headers
    if not isinstance(relay, FakeRelay):
        assert "default-src 'none'" in headers["content-security-policy"] and "unsafe" not in headers["content-security-policy"]
    expect(phone.get_by_role("status")).to_contain_text("Up to date today")
    assert "#" not in phone.url                                                          # the code does not stay in the address
    expect(desk.get_by_role("button", name="Done")).to_be_visible()
    desk.get_by_role("button", name="Done").click()
    expect(desk.get_by_role("button", name="Sync")).to_be_visible()
    here, there = Box().state(), phone.evaluate("summary()")                             # both work out the same numbers
    assert here["phone"][:10] == day(0)
    assert {k: there[k] for k in ("installations", "active", "done", "errors", "new_errors")} == {k: here[k] for k in ("installations", "active", "done", "errors", "new_errors")} and here["done"]["all"]["entered"] == 55
    assert len(here["pcs"]) == len(there["pcs"]) == 3
    for a, b in zip(here["pcs"], there["pcs"]):
        assert {k: a[k] for k in ("pc", "heard", "version", "windows", "supplier", "practice", "active", "errors", "seconds")} == {k: b[k] for k in ("pc", "heard", "version", "windows", "supplier", "practice", "active", "errors", "seconds")}
        assert all(a["done"][s][k] == b["done"][s][k] for s in a["done"] for k in ("entered", "without"))
    assert [(p["text"], p["error"]) for p in here["problems"]] == [(p["text"], p["error"]) for p in there["problems"]]

    laptop.close()                                                                       # from here on the phone is alone
    server.ended.set(), server.shutdown(), server.server_close()
    card = phone.get_by_role("button", name="TypeError")
    expect(card).to_contain_text("TypeError: <b>made up</b>")                            # text, never HTML
    card.click()
    expect(phone.get_by_alt_text("Photo of the sheet")).to_be_visible()
    assert phone.get_by_alt_text("Photo of the sheet").evaluate("i => i.decode().then(() => i.naturalWidth)") == 40
    expect(phone.get_by_role("cell", name="5.000")).to_be_visible()
    expect(phone.get_by_text("line two")).to_be_visible()
    assert phone.evaluate("document.documentElement.scrollWidth <= innerWidth")          # nothing sticks out at the side
    phone.go_back()                                                                      # Android's Back key
    expect(phone.get_by_role("heading", name="What went wrong")).to_be_visible()
    assert phone.evaluate("summary().new_errors") == 0 and phone.evaluate("document.documentElement.scrollWidth <= innerWidth")

    photo = hand_in(relay, data, picture(seed=3) + b"x" * 200_000)                       # a training copy: only its first bytes are looked at
    hand_in(relay, data, zipped(tmp_path, {"kind": "halt", "text": "Made up: the ERP is away", "at": at(), "pc": "dddddd", "version": "0.9.11", "windows": "10.0.22631"}, log_txt="new line"))
    hand_in(relay, data, zipped(tmp_path, count("aaaaaa", at(), {day(0): {"entered": 5, "without": 4}}, {"entered": 52, "without": 32})))
    asked = []
    phone.on("request", lambda r: asked.append(r.url))
    phone.get_by_role("button", name="Refresh").click()
    expect(phone.get_by_role("button", name="the ERP is away")).to_be_visible()
    expect(phone.locator(".numbers div").first).to_contain_text("5entered today")
    assert sorted(u.split(photo)[1] for u in asked if photo in u) == ["?start"]
    asked.clear()
    phone.reload()                                                                       # opened again from the Home screen: everything is there, and nothing is fetched twice
    expect(phone.get_by_role("button", name="the ERP is away")).to_be_visible()
    expect(phone.get_by_role("status")).to_contain_text("Up to date today")
    assert phone.evaluate("summary().installations") == 4 and [u for u in asked if "/v1/view/" in u and u.count("/") > 5] == []

    stranger = chrome(play, tmp_path / "stranger", **PHONE)
    other = watched(stranger)
    other.goto(link)                                                                     # somebody who saw the code later
    expect(other.get_by_role("heading", name="This code is used up. Show a new one on the laptop")).to_be_visible()
    stranger.close()

    out = training(data, "collect")
    assert "1 photos saved" in out and "2 reports" in out
    kept = json.loads((data / "training_box.json").read_text("utf-8"))["secret"]
    assert len(waiting(relay, kept)) == 2                                                # the reports stay for the phone, the photo does not
    assert "0 reports" in training(data, "collect") and len(list((data / "reports").glob("*.zip"))) == 7           # and come here only once
    assert Box().phone("phone-off") == "" and Box().state()["phone"] == ""
    phone.get_by_role("button", name="Refresh").click()
    expect(phone.get_by_role("heading", name="This phone is no longer linked")).to_be_visible()
    training(data, "collect")
    assert waiting(relay, kept) == []                                                    # no phone: nothing stays longer than it must
    phone.get_by_role("button", name="Delete them from this phone").click()
    phone.reload()
    expect(phone.get_by_role("heading", name="This phone is not linked")).to_be_visible()
    assert phone.evaluate("reports.length") == 0 and phone.problems == desk.problems == other.problems == []
    context.close()


def test_the_phone_can_only_look(relay, data):
    """Whoever finds the phone can neither delete reports nor close the way that they take."""
    kept, owner = box_of(data)
    id, url = hand_in(relay, data, b"PK made up"), getattr(relay, "url", relay)
    link = json.loads(run(data, "phone", NOTHING))["link"]
    pair = base64.urlsafe_b64decode(link.split("#")[1] + "=")
    mine = {"X-View-Secret": unpacked(url, pair)["link"]["secret"]}

    def ask(path, method="GET", **head):
        try:
            with urllib.request.urlopen(urllib.request.Request(url + path, method=method, headers=head, data=b"x" * 43 if method == "PUT" else None), timeout=10) as got:
                return got.status, got.read()
        except urllib.error.HTTPError as error:
            return error.code, b""
    status, listed = ask(f"/v1/view/{owner}", **mine)
    assert status == 200 and id in [p["id"] for p in json.loads(listed)["photos"]]
    whole = ask(f"/v1/view/{owner}/{id}", **mine)[1]
    assert len(whole) == 256 + 12 + 10 + 16 and whole.startswith(ask(f"/v1/view/{owner}/{id}?start", **mine)[1]) and b"made up" not in whole
    for method in ("DELETE", "PUT"):
        assert ask(f"/v1/view/{owner}/{id}", method, **mine)[0] == ask(f"/v1/view/{owner}", method, **mine)[0] == 405
        assert ask(f"/v1/photos/{id}", method, **mine)[0] in (401, 405) and ask("/v1/viewer", method, **mine)[0] in (401, 404)
    assert ask(f"/v1/view/{owner}", **{"X-View-Secret": "0" * 64})[0] == 403 and ask(f"/v1/view/{'x' * 43}", **mine)[0] == 403
    assert id in [p["id"] for p in waiting(relay, kept["secret"])]
    run(data, "phone", NOTHING)                                                       # a new code: the old phone and the old code are cut off
    assert ask(f"/v1/view/{owner}", **mine)[0] == 403 and ask("/v1/photos", **{"X-Pickup-Secret": pair.hex()})[0] == 410
    run(data, "phone-off")
    assert not (data / "control_phone.json").exists()


def run(data, command, given=""):
    done = subprocess.run(["node", str(RELAY / "training.mjs"), command], input=given, env={**os.environ, "TRAINING_DATA": str(data)}, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return done.stdout


def unpacked(url, pair: bytes) -> dict:
    """The first part of what waits for the phone, opened as the phone does it."""
    head = {"X-Pickup-Secret": pair.hex()}
    id = json.loads(urllib.request.urlopen(urllib.request.Request(f"{url}/v1/photos", headers=head), timeout=10).read())["photos"][0]["id"]
    data = urllib.request.urlopen(urllib.request.Request(f"{url}/v1/photos/{id}", headers=head), timeout=10).read()
    about = f"control/{rc._url64(hashlib.sha256(pair).digest())}/{id}".encode()
    plain = rc.aes_gcm_decrypt(hashlib.sha256(b"master control " + pair).digest(), data[:12], data[12:], about)
    return json.loads(plain[4:4 + int.from_bytes(plain[:4], "big")])


def test_a_relay_that_knows_no_phone_says_what_to_do(data, monkeypatch):
    from control import box as box_module
    from tests.test_control import answer
    (data / "training_box.json").write_text("{}", "utf-8")
    monkeypatch.setattr(box_module.subprocess, "run", answer(1, err="Error: The relay answered 404"))
    assert "older version" in Box().phone("phone") and Box().state()["phone"] == ""


def test_what_a_phone_gets_at_once(data):
    put_report(data, "ancient", {"kind": "error", "text": "long ago", "at": at(days=70), "pc": "aaaaaa", "version": "0.9.1", "windows": ""})
    box = Box()
    box.look(["fault.zip"])
    got = box.for_phone()
    assert got["seen"] == ["fault.zip"] and sorted(got["files"]) == ["b.zip", "fault.zip", "new_a.zip", "sheet.zip"]        # of each PC the last count, however old, and the problems of 60 days
