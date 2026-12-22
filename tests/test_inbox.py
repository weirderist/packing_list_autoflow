"""The Inbox folder. The desktop shortcut is never made here, only the call is looked at."""
import os
import subprocess

import pytest

from packflow import inbox, paths

JPG = b"\xff\xd8\xff made up"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PACKFLOW_HOME", str(tmp_path))
    return tmp_path


def test_only_photos_that_stopped_growing_are_ready():
    box = inbox.Inbox(settle=0.05)
    folder = paths.inbox()
    for name in ("a.jpg", "B.JPEG", "c.png", "d.heic", "e.jpg.part", "desktop.ini"):
        (folder / name).write_bytes(JPG)
    (folder / "empty.jpg").touch()
    assert box.look() == ([], 4, ["d.heic"])
    (folder / "a.jpg").write_bytes(JPG * 2)            # still growing
    import time
    time.sleep(0.06)
    ready, copying, _ = box.look()
    assert [p.name for p in ready] == ["B.JPEG", "c.png"] and copying == 2
    time.sleep(0.06)
    assert len(box.look()[0]) == 3


def test_photo_from_the_window_gets_a_safe_free_name():
    folder = paths.inbox()
    assert inbox.keep(folder, "..\\..\\x/sheet.jpg", JPG) == folder / "sheet.jpg"
    assert inbox.keep(folder, "sheet.png", JPG).name == "sheet (2).jpg"
    assert inbox.keep(folder, 'a<b>:"c".jpg', JPG).name == "a_b___c_.jpg"
    assert inbox.keep(folder, "con.jpg", JPG).name == "photo con.jpg"
    with pytest.raises(inbox.Refused):
        inbox.keep(folder, "note.jpg", b"hello")


@pytest.mark.parametrize("code, fits", [(0, True), (1, False), (3, False)])
def test_shortcut_asks_windows_for_the_desktop(code, fits):
    calls = []

    def fake(command, **more):
        calls.append((command, more))
        return subprocess.CompletedProcess(command, code)
    if fits:
        inbox.make_shortcut(run=fake)
    else:
        with pytest.raises(inbox.Refused):
            inbox.make_shortcut(run=fake)
    command, more = calls[0]
    assert "GetFolderPath('Desktop')" in command[-1] and "Inbox.lnk" in command[-1]
    assert more["env"]["PACKFLOW_LINK_TARGET"] == str(paths.inbox()) and os.path.isfile(command[0])
