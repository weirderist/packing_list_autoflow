"""Updating from a release server on this PC, and the launcher that goes back when a new version does not start."""
import errno
import json
import shutil
import subprocess
import time
from collections import namedtuple


import pytest
from fake_release import KEY, PUBLIC, ReleaseServer, launcher, make_version, pack

from packflow import update
from packflow.update import Failed, Updater


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    """Zips of version 2.0.0 that are made once: what the start and the self-test do -> bytes."""
    made = {}

    def get(start="good", self_test=""):
        if (start, self_test) not in made:
            folder = tmp_path_factory.mktemp("package")
            made[start, self_test] = pack(make_version(folder / "2.0.0", "2.0.0", start, self_test), folder / "2.0.0.zip")
        return made[start, self_test]
    return get


@pytest.fixture
def server():
    server = ReleaseServer()
    yield server
    server.close()


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """An installed program, version 1.0.0, of a user whose name has a space and letters of other languages."""
    home = tmp_path / "Zoë देवी O'x"
    root = home / "Programs/PackingListAutoflow"
    make_version(root / "versions/1.0.0", "1.0.0")
    (root / "current.txt").write_text("1.0.0")
    (root / "verdicts").mkdir()
    (root / "verdicts/1.0.0.txt").write_text("good")
    (root / "installed.json").write_text(json.dumps({"shortcuts": []}))
    monkeypatch.setenv("PACKFLOW_HOME", str(home / "data"))
    monkeypatch.setenv("PACKFLOW_NO_MESSAGES", "1")
    monkeypatch.setattr(launcher, "ROOT", root)
    return root


@pytest.fixture
def make(folder, server):
    made = []

    def updater(busy=lambda: False, **more):
        made.append(Updater(busy, server.address, folder, "1.0.0", PUBLIC, wait=0.01, **more))
        return made[-1]
    yield updater
    for one in made:
        one.close()


def until(updater, *steps, seconds=30):
    end = time.monotonic() + seconds
    while updater.state()["step"] not in steps:
        assert time.monotonic() < end, updater.state()
        time.sleep(0.01)
    if updater._thread:
        updater._thread.join(10)
    return updater.state()


def get(updater):
    updater.check()
    assert until(updater, "available", "failed", "newest")["step"] == "available", updater.state()
    updater.start()
    return until(updater, "ready", "failed")


def nothing_changed(folder):
    return (folder / "current.txt").read_text() == "1.0.0" and [p.name for p in (folder / "versions").iterdir()] == ["1.0.0"]


def starts(folder):
    return (folder / "started.txt").read_text().splitlines()


def test_normal_update(folder, server, make, packages, monkeypatch):
    server.publish("2.0.0", packages())
    updater = make()
    assert get(updater)["text"] == "Version 2.0.0 is ready. The program must start again."
    assert (folder / "current.txt").read_text() == "1.0.0"
    assert list((folder / "downloads").iterdir()) == []
    updater.switch()
    assert ((folder / "current.txt").read_text(), (folder / "previous.txt").read_text()) == ("2.0.0", "1.0.0")
    monkeypatch.setenv("PACKFLOW_KEY", "secret")
    assert launcher.start(["--restarted"]) == 0
    assert starts(folder) == ["2.0.0 --restarted secret"]
    assert update.verdict(folder, "2.0.0") == "good"


def test_new_version_that_does_not_start_is_given_up(folder, server, make, packages, monkeypatch):
    server.publish("2.0.0", packages("crash"))
    updater = make()
    get(updater)
    updater.switch()
    monkeypatch.setenv("PACKFLOW_KEY", "secret")
    assert launcher.start(["--restarted"]) == 0
    assert starts(folder) == ["2.0.0 --restarted secret", "1.0.0 --restarted secret"]
    assert (folder / "current.txt").read_text() == "1.0.0"
    updater = make()
    updater.check()
    assert until(updater, "newest", "available")["text"] == "Version 2.0.0 did not start on this PC, so it is not offered again. You have version 1.0.0."
    with pytest.raises(Failed):            # had it been alive after all, it would end itself now
        update.started_well(folder, "2.0.0")


def test_new_version_that_hangs_is_ended(folder, monkeypatch):
    monkeypatch.setattr(launcher, "TRIAL", 2)
    ended = []
    real = subprocess.Popen
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *a, **k: ended.append(real(*a, **k)) or ended[-1])
    make_version(folder / "versions/2.0.0", "2.0.0", "hang")
    (folder / "current.txt").write_text("2.0.0")
    (folder / "previous.txt").write_text("1.0.0")
    assert launcher.start([]) == 0
    assert ended[0].poll() is not None
    assert starts(folder) == ["2.0.0", "1.0.0"]


def test_missing_version_and_nothing_to_go_back_to(folder, monkeypatch):
    (folder / "current.txt").write_text("9.9.9")
    assert launcher.start([]) == 0
    assert (folder / "current.txt").read_text() == "1.0.0"
    time.sleep(1.5)                        # until the program that was started has ended
    shutil.rmtree(folder / "versions/1.0.0")
    assert launcher.start([]) == 1


def test_a_first_version_that_fails_can_be_tried_again(folder):
    shutil.rmtree(folder / "versions/1.0.0")
    make_version(folder / "versions/2.0.0", "2.0.0", "crash")
    (folder / "current.txt").write_text("2.0.0")
    assert [launcher.start([]), launcher.start([])] == [1, 1]
    assert starts(folder) == ["2.0.0", "2.0.0"]


def test_wrong_hash(folder, server, make, packages):
    data = packages()
    server.publish("2.0.0", data)
    server.files["/releases/download/v2.0.0/PackingListAutoflow-2.0.0.zip"] = data[:-1] + b"x"
    assert get(make())["text"] == "The downloaded file is damaged and was deleted. Press Update again."
    assert nothing_changed(folder) and list((folder / "downloads").iterdir()) == []


def test_wrong_signature_and_changed_text(server, make, packages):
    server.publish("2.0.0", packages(), key=b"the key of somebody else, 32 b..")
    updater = make()
    updater.check()
    assert until(updater, "failed", "available")["text"] == "The new version does not come from the maker of this program. It was not installed."
    server.publish("2.0.0", packages())
    name = "/releases/latest/download/update.json"
    server.files[name] = server.files[name].replace(b"2.0.0", b"3.0.0")
    updater.check()
    assert until(updater, "failed", "available")["step"] == "failed"
    with pytest.raises(Failed):
        updater.start()


def test_cut_off_download_goes_on_where_it_stopped(folder, server, make, packages):
    data = packages()
    server.publish("2.0.0", data)
    server.cut = [len(data) // 2, 1000]
    assert get(make())["step"] == "ready"
    ranges = [asked for path, asked in server.asked if path.endswith(".zip")]
    assert ranges == ["", f"bytes={len(data) // 2}-", f"bytes={len(data) // 2 + 1000}-"]


def test_cut_off_download_from_a_server_that_cannot_go_on(server, make, packages):
    server.publish("2.0.0", packages())
    server.cut, server.resume = [5000], False
    assert get(make())["step"] == "ready"


def test_connection_that_never_works_again(folder, server, make, packages):
    server.publish("2.0.0", packages())
    server.cut = [5000] + [0] * 20
    assert "carries on where it stopped" in get(make())["text"]
    assert nothing_changed(folder)
    server.cut = []
    assert get(make())["step"] == "ready"
    assert server.asked[-1][1] == "bytes=5000-"


def test_new_version_fails_its_self_test(folder, server, make, packages):
    server.publish("2.0.0", packages(self_test="Google Chrome is missing."))
    assert get(make())["text"] == "The new version does not work on this PC, so the old one stays. Google Chrome is missing."
    assert nothing_changed(folder)


def test_no_internet_and_no_release_yet(folder, server, make):
    updater = make()
    updater.check()
    assert until(updater, "newest", "failed")["text"] == "You have the newest version, 1.0.0."
    server.close()
    updater = make()
    updater.check()
    assert until(updater, "newest", "failed", seconds=60)["text"] == "There is no internet connection. Try again later."


def test_only_a_higher_version_is_offered(server, make, packages):
    for version in ("1.0.0", "0.9.12"):
        server.publish(version, b"zip")
        updater = make()
        updater.check()
        assert until(updater, "newest", "available")["step"] == "newest"
    server.publish("1.0.10", b"zip")
    updater.check()
    assert until(updater, "available")["version"] == "1.0.10"


def test_disk_full(folder, server, make, packages, monkeypatch):
    server.publish("2.0.0", packages())
    usage = namedtuple("usage", "total used free")
    with monkeypatch.context() as patch:
        patch.setattr(update.shutil, "disk_usage", lambda _: usage(0, 0, 1000))
        assert "not enough free space" in get(make())["text"]

    def full(*_):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(update.zipfile.ZipFile, "extract", full)
    assert get(make())["text"] == "The disk of this PC is full. Free some space and press Update again."
    assert nothing_changed(folder)


def test_never_during_a_batch(folder, server, make, packages):
    server.publish("2.0.0", packages())
    batch = [False]
    updater = make(lambda: batch[0])
    updater.check()
    until(updater, "available")
    batch[0] = True
    with pytest.raises(Failed, match="A batch is open"):
        updater.start()
    batch[0] = False
    get(updater)
    batch[0] = True
    with pytest.raises(Failed, match="A batch is open"):
        updater.switch()
    assert (folder / "current.txt").read_text() == "1.0.0"


def test_batch_that_starts_while_loading_goes_first(folder, server, make, packages, monkeypatch):
    server.publish("2.0.0", packages())
    batch = [False]
    updater = make(lambda: batch[0])
    monkeypatch.setattr(updater, "_pause", lambda seconds: time.sleep(0.01))
    updater.check()
    until(updater, "available")
    real = updater._load_more
    monkeypatch.setattr(updater, "_load_more", lambda *a: (batch.__setitem__(0, True), real(*a)))
    updater.start()
    time.sleep(0.5)
    assert updater.state()["step"] == "loading" and not list((folder / "versions").glob("2*"))
    monkeypatch.setattr(updater, "_load_more", real)
    batch[0] = False
    assert until(updater, "ready", "failed")["step"] == "ready"


def test_old_versions_are_deleted_but_not_the_one_before(folder):
    for version in ("0.8.0", "0.9.0", "2.0.0", "3.0.0", "3.1.0.new"):
        (folder / "versions" / version).mkdir()
    (folder / "current.txt").write_text("2.0.0")
    (folder / "previous.txt").write_text("1.0.0")
    update.tidy(folder, "2.0.0")
    assert sorted(p.name for p in (folder / "versions").iterdir()) == ["1.0.0", "2.0.0", "3.0.0"]


def test_from_the_source_code_there_is_no_update():
    assert update.installed() is None and update.restart_command() is None
    update.started_well()
    with pytest.raises(Failed, match="Only an installed program"):
        Updater(lambda: False).check()


def test_self_test_of_the_source_code():
    assert update.self_test(complete=False) == ""


def test_self_test_notices_a_missing_reader(tmp_path, monkeypatch):
    """The first package came without the reader files, and its self-test said that all was well."""
    from packflow.reader import recognise
    monkeypatch.setattr(recognise.load_recognisers, "__defaults__", (tmp_path,))
    assert "reading of handwriting" in update.self_test()
    monkeypatch.setattr(recognise, "load_recognisers", lambda: ["one"])
    assert "reading of handwriting" in update.self_test()
    monkeypatch.setattr(recognise, "load_recognisers", lambda: ["one", "two"])
    assert update.self_test() == ""


def test_signatures_against_rfc_8032():
    from fake_release import sign
    key = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
    public = "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"
    signature = ("92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
                 "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00")
    assert (sign.public_key(key).hex(), sign.sign(key, b"\x72").hex()) == (public, signature)
    good = bytes.fromhex(signature)
    assert update.signature_fits(bytes.fromhex(public), b"\x72", good)
    assert not update.signature_fits(bytes.fromhex(public), b"\x73", good)
    too_big = good[:32] + (int.from_bytes(good[32:], "little") + update.ORDER).to_bytes(32, "little")
    assert not update.signature_fits(bytes.fromhex(public), b"\x72", too_big)
    assert not update.signature_fits(bytes.fromhex(public), b"\x72", b"")
    assert KEY and len(KEY) == 32
