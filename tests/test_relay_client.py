"""Phone photos through the relay, with made-up photos and a small relay in Python that follows the contract of relay/src/worker.js.

Set RELAY_WORKER=1 to run the contract tests against the real Worker too (needs `npm install` in relay/).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import secrets
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from packflow.engine import PHONE
from packflow import relay_client as rc
from tests.fakes import chrome

RELAY = Path(__file__).resolve().parent.parent / "relay"
MAX_PHOTO = 4 * 1024 * 1024


class FakeRelay(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.waiting, self.done, self.closed, self.log, self.viewers = {}, set(), set(), [], {}
        self.fail = []              # (method, what) for the next matching request: a status, "drop" before, "lost" after the work, "short"
        threading.Thread(target=self.serve_forever, args=(0.02,), daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_port}"

    def handle_error(self, request, client_address):
        pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, body=b"", kind="application/octet-stream"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do(self):
        relay = self.server
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/":
            return self.reply(200, (RELAY / "src/phone.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/control":
            return self.reply(200, (RELAY / "src/control.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/v1/training":
            return self.reply(404)      # like a relay that makes no training copies
        relay.log.append((self.command, self.path))
        fault = next((f for f in relay.fail if f[0] == self.command), None)
        if fault:
            relay.fail.remove(fault)
            if fault[1] == "drop":
                return self.connection.shutdown(socket.SHUT_RDWR)
            if isinstance(fault[1], int):
                return self.reply(fault[1])
        status, answer = self.work(body)
        if fault and fault[1] == "lost":
            return self.connection.shutdown(socket.SHUT_RDWR)
        if fault and fault[1] == "short":
            self.send_response(200)
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer[:len(answer) // 2])
            return self.connection.shutdown(socket.SHUT_RDWR)
        self.reply(status, answer)

    do_GET = do_PUT = do_DELETE = do

    def work(self, body):
        relay = self.server
        if up := re.fullmatch(r"/v1/([\w-]{43})/([0-9a-f]{32})", self.path):
            channel, id = up.groups()
            if len(body) > MAX_PHOTO:
                return 413, b""
            if channel in relay.closed:
                return 410, b""
            if (channel, id) in relay.waiting or (channel, id) in relay.done:
                return 200, b""
            relay.waiting[channel, id] = (int(time.time() * 1000) + len(relay.log), body)
            return 201, b""
        if view := re.fullmatch(r"/v1/view/([\w-]{43})(?:/([0-9a-f]{32}))?(\?start)?", self.path):
            channel, id, start = view.groups()
            if self.command != "GET":
                return 405, b""
            if relay.viewers.get(channel, "") != rc._url64(hashlib.sha256(bytes.fromhex(self.headers.get("X-View-Secret", ""))).digest()):
                return 403, b""
            return self.waiting(channel, id) if not start else (200, self.waiting(channel, id)[1][:300])
        secret = self.headers.get("X-Pickup-Secret", "")
        if self.path == "/v1/viewer" and secret:
            relay.viewers[rc._url64(hashlib.sha256(bytes.fromhex(secret)).digest())] = body.decode()
            return 204, b""
        down = re.fullmatch(r"/v1/photos(?:/([0-9a-f]{32}))?", self.path)
        if not down or not re.fullmatch(r"[0-9a-f]{64}", secret):
            return (401 if down else 404), b""
        channel, id = rc._url64(hashlib.sha256(bytes.fromhex(secret)).digest()), down[1]
        if channel in relay.closed:
            return 410, b""
        if self.command == "DELETE" and not id:
            relay.closed.add(channel)
            for key in [k for k in relay.waiting if k[0] == channel]:
                del relay.waiting[key]
            return 204, b""
        if self.command == "DELETE":
            if relay.waiting.pop((channel, id), None):
                relay.done.add((channel, id))
            return 204, b""
        return self.waiting(channel, id)

    def waiting(self, channel, id):
        relay = self.server
        if id:
            found = relay.waiting.get((channel, id))
            return (200, found[1]) if found else (404, b"")
        rows = [{"id": i, "at": at, "size": len(b)} for (c, i), (at, b) in relay.waiting.items() if c == channel]
        return 200, json.dumps({"photos": sorted(rows, key=lambda r: r["at"])}).encode()


@pytest.fixture
def fake():
    relay = FakeRelay()
    yield relay
    relay.shutdown()
    relay.server_close()


@pytest.fixture
def pc(fake, tmp_path):
    return Pc(fake.url, tmp_path)


class Pc:
    def __init__(self, url, folder):
        self.pairing = rc.make_pairing(url)
        self.inbox = folder / "Inbox"
        self.inbox.mkdir(parents=True)
        self.ledger = folder / "phone.txt"
        self.restart()

    def restart(self):
        self.collector = rc.Collector(self.pairing, self.inbox, self.ledger)

    def poll(self, **kw):
        return self.collector.poll(**kw)

    def files(self):
        return sorted(p.name for p in self.inbox.iterdir())

    def send(self, photo, id=None, body=None):
        id = id or secrets.token_hex(16)
        body = body if body is not None else rc.seal_photo(self.pairing, id, photo)
        return id, put(self.pairing.relay, self.pairing.channel, id, body)


def put(url, channel, id, body, **headers):
    request = urllib.request.Request(f"{url}/v1/{channel}/{id}", data=body, method="PUT", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=20) as answer:
            return answer.status
    except urllib.error.HTTPError as error:
        return error.code


def picture(kind="JPEG", size=(300, 200), seed=1, **options) -> bytes:
    noise = np.random.default_rng(seed).integers(0, 255, (size[1] // 10, size[0] // 10, 3), np.uint8)
    out = io.BytesIO()
    Image.fromarray(noise).resize(size).save(out, kind, **options)
    return out.getvalue()


# --- AES-GCM and pairing -----------------------------------------------------------------------------------------------

def test_aes_gcm_known_answer():
    """Test case 16 of the GCM specification (McGrew and Viega): 256 bit key, with bound data."""
    h = bytes.fromhex
    key = h("feffe9928665731c6d6a8f9467308308" * 2)
    nonce = h("cafebabefacedbaddecaf888")
    plain = h("d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39")
    bound = h("feedfacedeadbeeffeedfacedeadbeefabaddad2")
    secret = h("522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662"
               "76fc6ece0f4e1768cddf8853bb2d551b")
    assert rc.aes_gcm_encrypt(key, nonce, plain, bound) == secret
    assert rc.aes_gcm_decrypt(key, nonce, secret, bound) == plain
    for at in (0, len(secret) - 1):
        damaged = bytearray(secret)
        damaged[at] ^= 1
        with pytest.raises(ValueError):
            rc.aes_gcm_decrypt(key, nonce, bytes(damaged), bound)
    with pytest.raises(ValueError):
        rc.aes_gcm_decrypt(key, nonce, secret, b"another photo")


def test_pairing_and_qr_code():
    pairing = rc.make_pairing("https://photo-relay.example.workers.dev/some/page")
    assert re.fullmatch(r"https://photo-relay\.example\.workers\.dev/#[\w-]{43}\.[\w-]{43}", pairing.link)
    assert pairing.secret not in repr(pairing) and pairing.key not in repr(pairing)
    assert rc.Pairing.from_text(pairing.text()) == pairing
    assert rc.make_pairing(pairing.relay).channel != pairing.channel
    fixed = rc.Pairing("https://photo-relay.example.workers.dev", "12" * 32, "34" * 32)
    # OpenCV's older detector misses a few perfect codes in a hundred, so it gets a fixed one; the newer one reads them all.
    for detector, code in ((cv2.QRCodeDetectorAruco(), pairing), (cv2.QRCodeDetector(), fixed)):
        image = cv2.imdecode(np.frombuffer(rc.qr_png(code), np.uint8), cv2.IMREAD_COLOR)
        assert detector.detectAndDecode(image)[0] == code.link


@pytest.mark.parametrize("address", ["", "photo-relay.example", "http://photo-relay.example", "https://me:pw@photo-relay.example", "ftp://localhost"])
def test_bad_address(address):
    with pytest.raises(ValueError):
        rc.make_pairing(address)


# --- Collecting --------------------------------------------------------------------------------------------------------

def test_photos_are_collected_in_order_and_deleted(fake, pc):
    first, second = picture(seed=1), picture("PNG", seed=2)
    a, _ = pc.send(first)
    b, _ = pc.send(second)
    got = pc.poll()
    assert (got.error, got.problems, got.waiting) == ("", [], 0)
    assert [p.read_bytes() for p in got.saved] == [first, second]
    assert [p.suffix for p in got.saved] == [".jpg", ".png"]
    assert not fake.waiting and len(pc.files()) == 2
    assert pc.poll() == rc.Collected()


def test_a_long_queue_is_collected_in_parts(pc):
    for n in range(3):
        pc.send(picture(seed=n))
    got = pc.poll(limit=2)
    assert (len(got.saved), got.waiting) == (2, 1)
    assert len(pc.poll(limit=2).saved) == 1


def test_wrong_key_is_told_once_and_does_not_stop_other_photos(fake, pc):
    other = rc.Pairing(pc.pairing.relay, pc.pairing.secret, "11" * 32)
    id = secrets.token_hex(16)
    pc.send(None, id, rc.seal_photo(other, id, picture()))
    pc.send(picture(seed=5))
    results = [pc.poll() for _ in range(5)]
    assert [len(r.saved) for r in results] == [1, 0, 0, 0, 0]
    assert [len(r.problems) for r in results] == [0, 0, 1, 0, 0]
    assert "could not be opened" in results[2].problems[0]
    assert len(fake.waiting) == 1 and len(pc.files()) == 1        # not saved, so not deleted
    assert fake.log.count(("GET", f"/v1/photos/{id}")) == 3


def test_damaged_or_swapped_photo_is_not_saved(pc):
    id = secrets.token_hex(16)
    good = rc.seal_photo(pc.pairing, id, picture())
    pc.send(None, id, good[:50] + bytes([good[50] ^ 1]) + good[51:])
    pc.send(None, None, good)                                      # right key, but handed in under another id
    pc.send(None, None, b"x" * 40)
    pc.send(b"%PDF-1.7 not a photo")
    pc.send(b"\xff\xd8\xff only the start of a photo")
    results = [pc.poll() for _ in range(3)]
    assert len(results[-1].problems) == 5 and pc.files() == []


def test_drop_between_download_and_delete(fake, pc):
    pc.send(picture())
    fake.fail = [("DELETE", "drop")]
    got = pc.poll()
    assert len(got.saved) == 1 and "No internet" in got.error
    got.saved[0].unlink()                                          # the program moved it into a batch
    pc.restart()
    got = pc.poll()
    assert got.saved == [] and got.error == "" and not fake.waiting and pc.files() == []


def test_photo_sent_again_after_it_was_collected(fake, pc):
    photo = picture()
    id, status = pc.send(photo)
    assert status == 201
    assert pc.send(photo, id)[1] == 200
    assert len(pc.poll().saved) == 1
    assert pc.send(photo, id)[1] == 200                            # the phone never heard the first answer
    assert pc.poll().saved == []
    fake.done.clear()                                              # even if the relay forgot it
    assert pc.send(photo, id)[1] == 201
    assert pc.poll().saved == [] and not fake.waiting


@pytest.mark.parametrize("moment", ["before the ledger", "half a ledger line", "before the rename"])
def test_power_cut_while_saving(fake, pc, monkeypatch, moment):
    photo = picture()
    id, _ = pc.send(photo)

    def cut(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(pc.collector, "_rename", cut)
    with pytest.raises(KeyboardInterrupt):
        pc.poll()
    assert pc.files() == [f"phone-{id}.part"]
    if moment != "before the rename":
        pc.ledger.write_text("" if moment == "before the ledger" else f"\n{id} Phone 20", "utf-8")
    pc.restart()
    got = pc.poll()
    assert [p.read_bytes() for p in got.saved] == [photo]
    assert len(pc.files()) == 1 and not fake.waiting
    pc.restart()
    assert pc.poll().saved == []


def test_connection_breaks_during_download(fake, pc):
    pc.send(picture())
    fake.fail = [("GET", "drop")]
    assert "No internet" in pc.poll().error
    collect = pc.collector._collect

    def short(*args):
        fake.fail = [("GET", "short")]
        return collect(*args)
    pc.collector._collect = short
    got = pc.poll()
    assert "No internet" in got.error and got.saved == [] and pc.files() == []
    pc.collector._collect = collect
    assert len(pc.poll().saved) == 1


def test_no_internet(tmp_path):
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    got = Pc(f"http://127.0.0.1:{port}", tmp_path).poll()
    assert got.saved == [] and "No internet" in got.error


@pytest.mark.parametrize("status, words", [(429, "daily limit"), (500, "fault"), (404, "address"), (302, "address")])
def test_refusals_are_explained(fake, pc, status, words):
    fake.fail = [("GET", status)]
    assert words in pc.poll().error


def test_disk_problem_is_explained(pc, monkeypatch):
    pc.send(picture())

    def full(*args):
        raise OSError(28, "No space left")
    monkeypatch.setattr(rc.os, "fsync", full)
    assert "disk" in pc.poll().error
    monkeypatch.undo()
    assert len(pc.poll().saved) == 1


def test_old_code_stops_working_after_close(fake, pc):
    pc.send(picture())
    rc.close(pc.pairing)
    rc.close(pc.pairing)
    assert pc.send(picture())[1] == 410
    assert "no longer in use" in pc.poll().error and not fake.waiting


# --- The phone page in a real Chrome -----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def play():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as play:
        yield play


@pytest.fixture
def phone(play, tmp_path):
    from playwright.sync_api import Error
    try:
        context = chrome(play, tmp_path, viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True)
    except Error:
        pytest.skip("Chrome is not installed")
    page = context.new_page()
    page.set_default_timeout(15000)
    page.problems = []
    page.on("pageerror", lambda e: page.problems.append(str(e)))
    yield page
    context.close()
    assert page.problems == []


def paper(size=(3000, 2000), blur=0, light=1.0, exif=None) -> bytes:
    """A made-up sheet: ruled paper with numbers."""
    image = np.full((size[1], size[0], 3), 215, np.uint8)
    for y in range(100, size[1], 100):
        cv2.line(image, (0, y), (size[0], y), (190, 150, 130), 3)
        for x in range(60, size[0] - 200, 300):
            cv2.putText(image, str((x * y) % 977), (x, y - 15), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2.6, (70, 40, 40), 6)
    image[:200, :200] = (0, 0, 255)                                # a red corner shows which way is up (OpenCV is BGR)
    if blur:
        image = cv2.GaussianBlur(image, (0, 0), blur)
    out = io.BytesIO()
    options = {}
    if exif:
        tags = Image.Exif()
        tags[0x0112] = exif
        options["exif"] = tags
    Image.fromarray((image * light).astype(np.uint8)[:, :, ::-1]).save(out, "JPEG", quality=92, **options)
    return out.getvalue()


def file(data, name="photo.jpg"):
    return {"name": name, "mimeType": "image/jpeg", "buffer": data}


def title(phone, text):
    phone.wait_for_function("t => document.getElementById('state-title').textContent === t", arg=text)


def test_phone_says_nothing_of_copies_when_there_are_none(fake, pc, phone):
    phone.goto(pc.pairing.link)
    phone.set_input_files("#gallery", [file(paper((1200, 900)))])
    title(phone, "1 photo sent")
    assert phone.locator("#copies").get_attribute("hidden") is not None and len(pc.poll().saved) == 1


def test_phone_to_pc(fake, pc, phone):
    phone.goto(pc.pairing.relay)
    assert phone.get_by_text("This phone is not linked to an office PC").is_visible()
    phone.goto("about:blank")
    phone.goto(pc.pairing.link)
    phone.set_input_files("#gallery", [file(paper(exif=6)), file(paper((1200, 900)))])
    title(phone, "All 2 photos sent")
    got = pc.poll()
    marks = [PHONE.fullmatch(p.name).groups()[:3] for p in got.saved]
    assert len({group for group, _, _ in marks}) == 1 and {total for _, total, _ in marks} == {"02"} and len({place for _, _, place in marks}) == 2     # one batch
    turned, small = (cv2.imread(str(p)) for p in got.saved)
    assert turned.shape[:2] == (2400, 1600) and small.shape[:2] == (900, 1200)
    red = turned[60, 1540]                                         # turned a quarter to the right: the corner is now top right
    assert red[2] > 200 and red[0] < 60
    phone.goto("about:blank")
    phone.goto(pc.pairing.relay)                                   # the phone remembers the code
    assert phone.locator("#take").is_visible()
    assert phone.url == pc.pairing.link


def test_phone_retries_when_the_signal_drops(fake, pc, phone):
    fake.fail = [("PUT", "drop"), ("PUT", 503), ("PUT", "lost")]
    phone.goto(pc.pairing.link)
    phone.evaluate("setInterval(() => wake(), 100)")               # no long waits in the test
    phone.set_input_files("#gallery", file(paper((1200, 900))))
    title(phone, "1 photo sent")
    assert [m for m, _ in fake.log].count("PUT") == 4
    assert len(pc.poll().saved) == 1


def test_phone_warns_about_a_poor_photo(fake, pc, phone):
    phone.goto(pc.pairing.link)
    phone.set_input_files("#gallery", [file(paper(blur=9)), file(paper(light=0.25)), file(paper())])
    title(phone, "2 photos are not good enough")
    assert phone.get_by_text("This photo is blurred.").is_visible() and phone.get_by_text("This photo is too dark.").is_visible()
    phone.locator("li.good").wait_for()
    assert len(fake.waiting) == 1                                  # only the good one went without asking
    with phone.expect_file_chooser() as chooser:
        phone.get_by_role("button", name="Take again").first.click()
    chooser.value.set_files(file(paper()))
    title(phone, "1 photo is not good enough")
    phone.get_by_role("button", name="Send anyway").click()
    title(phone, "All 3 photos sent")
    assert len(pc.poll().saved) == 3


def test_phone_says_so_when_the_file_or_the_code_is_no_good(fake, pc, phone):
    phone.goto(pc.pairing.link)
    phone.set_input_files("#gallery", file(b"this is not a photo"))
    title(phone, "1 photo was not sent")
    rc.close(pc.pairing)
    phone.set_input_files("#gallery", file(paper((1200, 900))))
    phone.get_by_text("This code is no longer in use").wait_for()
    assert phone.evaluate("localStorage.length") == 0


# --- The real Worker ---------------------------------------------------------------------------------------------------

class Relay(str):
    """The address, and the folder with the private key for the training copies."""
    def __new__(cls, url, folder):
        relay = super().__new__(cls, url)
        relay.folder = folder
        return relay


def training(folder, *command) -> str:
    done = subprocess.run(["node", str(RELAY / "training.mjs"), *command], env={**os.environ, "TRAINING_DATA": str(folder)}, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.fixture(scope="module")
def worker(tmp_path_factory):
    if not os.environ.get("RELAY_WORKER"):
        pytest.skip("RELAY_WORKER is not set")
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    folder = tmp_path_factory.mktemp("worker")
    url = f"http://127.0.0.1:{port}"
    training(folder, "new", url)
    box = json.loads((folder / "training_box.json").read_text("utf-8"))
    channel = rc._url64(hashlib.sha256(bytes.fromhex(box["secret"])).digest())
    with open(folder / "log.txt", "wb") as log:
        process = subprocess.Popen(["node", str(RELAY / "node_modules/wrangler/bin/wrangler.js"), "dev", "--port", str(port), "--ip", "127.0.0.1",
                                    "--persist-to", str(folder / "state"), "--show-interactive-dev-session=false",
                                    "--var", f"TRAINING_KEY:{box['public']}", "--var", f"TRAINING_BOX:{channel}"], cwd=RELAY, stdout=log,
                                   stderr=log, stdin=subprocess.DEVNULL, env={**os.environ, "WRANGLER_SEND_METRICS": "false", "CI": "1"})
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(url, timeout=5).close()
                break
            except OSError:
                assert process.poll() is None, (folder / "log.txt").read_text("utf-8", "replace")
                time.sleep(0.4)
        else:
            pytest.fail((folder / "log.txt").read_text("utf-8", "replace"))
        yield Relay(url, folder)
    finally:
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)


def test_worker_contract(worker, tmp_path):
    pc = Pc(worker, tmp_path)
    channel = pc.pairing.channel
    large = picture(size=(1200, 900)) + b"\0" * 3_000_000      # needs several database rows
    assert 3_000_000 < len(large) < MAX_PHOTO - 100
    id, status = pc.send(large)
    assert status == 201 and pc.send(large, id)[1] == 200
    small = picture(seed=2)
    assert pc.send(small)[1] == 201
    assert put(worker, channel, "0" * 32, b"x" * (MAX_PHOTO + 1)) == 413
    assert put(worker, channel, "0" * 32, b"x") == 400
    assert put(worker, channel, "nonsense", b"x" * 50) == 404
    stranger = Pc(worker, tmp_path / "other")
    assert stranger.poll() == rc.Collected()
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(f"{worker}/v1/photos", timeout=10)  # without the secret
    assert refused.value.code == 401
    got = pc.poll()
    assert got.error == "" and [p.read_bytes() for p in got.saved] == [large, small]
    assert pc.send(large, id)[1] == 200                            # collected already: not taken again
    assert pc.poll() == rc.Collected()
    pc.send(small)
    rc.close(pc.pairing)
    assert pc.send(small)[1] == 410 and "no longer in use" in pc.poll().error


def test_worker_limits_waiting_photos(worker, tmp_path):
    pc = Pc(worker, tmp_path)
    assert {pc.send(None, None, b"x" * 40)[1] for _ in range(150)} == {201}
    assert pc.send(None, None, b"x" * 40)[1] == 507


def test_worker_page_headers_and_phone(worker, tmp_path, phone):
    pc = Pc(worker, tmp_path)
    headers = phone.goto(pc.pairing.link).headers                  # the page's own policy lets its script and style run
    assert "default-src 'none'" in headers["content-security-policy"] and "unsafe" not in headers["content-security-policy"]
    assert headers["referrer-policy"] == "no-referrer" and headers["x-content-type-options"] == "nosniff"
    phone.set_input_files("#gallery", [file(paper()), file(paper((1200, 900)))])
    title(phone, "All 2 photos sent")
    assert phone.evaluate("getComputedStyle(document.getElementById('take')).backgroundColor") == "rgb(31, 78, 121)"
    assert len(pc.poll().saved) == 2


def test_worker_keeps_a_training_copy_that_only_its_owner_opens(worker, tmp_path, phone):
    training(worker.folder, "collect")
    pc, folder = Pc(worker, tmp_path), worker.folder / "from_phones"
    before = set(folder.glob("*"))
    assert pc.send(picture(seed=5))[1] == 201                      # a phone that does not know of copies: none is made
    phone.goto(pc.pairing.link)
    phone.locator("#copies").wait_for(state="visible")
    phone.set_input_files("#gallery", [file(paper()), file(paper((1200, 900)))])
    title(phone, "All 2 photos sent")
    office = [p.read_bytes() for p in pc.poll().saved][1:]
    assert "2 photos saved" in training(worker.folder, "collect")
    copies = {p.read_bytes() for p in set(folder.glob("*")) - before}
    assert len(office) == 2 and copies == set(office)
    assert "0 photos saved" in training(worker.folder, "collect")
