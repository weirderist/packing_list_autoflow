"""Phone photos in the program, with the small relay of test_relay_client."""
import json
import secrets

import cv2
import numpy as np
import pytest

from packflow import inbox, paths, phones, relay_client as rc, settings
from test_relay_client import FakeRelay, picture, put
from tests.fakes import until


@pytest.fixture
def relay():
    relay = FakeRelay()
    yield relay
    relay.shutdown()
    relay.server_close()


@pytest.fixture
def pc(relay, tmp_path, monkeypatch):
    monkeypatch.setenv("PACKFLOW_HOME", str(tmp_path))
    monkeypatch.setattr(phones, "EVERY", 0.1)
    settings.save(settings.Settings(phone_address=relay.url))
    made = phones.Phones(lambda: made.open)
    made.open = False
    yield made
    made.close()


def pairing():
    return phones._pairing(settings.load())


def send(photo, by=None, body=None):
    by, id = by or pairing(), secrets.token_hex(16)
    return put(by.relay, by.channel, id, body or rc.seal_photo(by, id, photo))


def files():
    return [p.name for p in paths.phone_photos().iterdir()]


def test_code_is_kept_sealed_and_shown_only_as_a_picture(pc):
    pc.first_code()
    first = pairing()
    pc.first_code()
    assert pairing() == first                                   # phones stay linked
    image = cv2.imdecode(np.frombuffer(pc.picture(), np.uint8), cv2.IMREAD_COLOR)
    assert cv2.QRCodeDetectorAruco().detectAndDecode(image)[0] == first.link
    for text in (json.dumps(settings.load().public()), repr(settings.load()), paths.settings().read_text(), json.dumps(pc.status())):
        assert first.key not in text and first.secret not in text and first.channel not in text


def test_photos_come_only_while_the_program_is_used(pc, relay):
    pc.first_code()
    send(picture())
    import time
    time.sleep(1.3)
    assert files() == [] and relay.log == [("PUT", relay.log[0][1])]
    pc.open = True
    until(lambda: files() and not relay.waiting)
    assert files()[0][32:].startswith(" Phone ") and (paths.home() / "phone_photos.txt").exists()


def test_new_code_collects_first_and_closes_the_old_one(pc, relay):
    pc.first_code()
    old = pairing()
    for n in range(23):                                         # more than one look brings
        send(picture(seed=n))
    send(b"", body=b"rubbish that cannot be opened")
    pc.new_code()
    assert len(files()) == 23 and old.channel in relay.closed and pairing().channel != old.channel
    assert pc.problems and send(b"x", by=old) == 410
    pc.forget_problems()
    assert pc.status()["problems"] == [] and pc.status()["error"] == ""


def test_old_code_that_cannot_be_reached_needs_a_second_yes(pc, relay):
    pc.first_code()
    old = pairing()
    send(picture())
    relay.fail = [("GET", 500), ("GET", 500)]
    with pytest.raises(phones.Stuck, match="fault"):
        pc.new_code()
    assert pairing() == old and not relay.closed
    pc.new_code(give_up=True)
    assert pairing() != old
    assert not rc.is_closed(pairing())
    rc.close(pairing())                                         # closed before, for example from a copy of the settings
    assert rc.is_closed(pairing())
    pc.new_code()


def test_changed_address_and_no_address(pc):
    with pytest.raises(settings.Invalid, match="https"):
        settings.changed(settings.load(), {"erp_url": "", "login": "supplier", "browser": "chrome", "ship": "ask", "practice": True, "over_percent": 1,
                                           "phone_address": "http://relay.example"})
    pc.first_code()
    assert not pc.status()["old"]
    settings.save(settings.replace(settings.load(), phone_address="https://relay.example"))
    assert pc.status()["old"]
    settings.save(settings.Settings())
    with pytest.raises(inbox.Refused, match="Settings first"):
        pc.first_code()
    settings.save(settings.Settings(phone_address="https://relay.example", phone_pairing="AAAA"))
    assert pc.status()["error"] == phones.LOST and pc.status()["old"]


def test_connection_faults_are_told_and_go_away(pc, relay):
    pc.first_code()
    relay.fail = [("GET", 500)]
    pc.look()
    assert "fault" in pc.status()["error"]
    pc.look()
    assert pc.status()["error"] == ""
