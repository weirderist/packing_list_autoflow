"""The Inbox folder. The real desktop is never touched: shortcuts go to a temporary folder."""
import os
from pathlib import Path

import pytest

from packflow import inbox, paths, shortcut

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


def test_a_photo_saved_from_a_web_page_is_a_photo():
    """Windows names such a JPG .jfif. It lay in the Inbox and was called no photo."""
    from packflow.server import TYPES
    box = inbox.Inbox(settle=0)
    (paths.inbox() / "WhatsApp Image.jfif").write_bytes(JPG)
    assert [p.name for p in box.look()[0]] == ["WhatsApp Image.jfif"] and all(TYPES[ending].startswith("image/") for ending in inbox.PHOTOS)


def test_photo_from_the_window_gets_a_safe_free_name():
    folder = paths.inbox()
    assert inbox.keep(folder, "..\\..\\x/sheet.jpg", JPG) == folder / "sheet.jpg"
    assert inbox.keep(folder, "sheet.png", JPG).name == "sheet (2).jpg"
    assert inbox.keep(folder, 'a<b>:"c".jpg', JPG).name == "a_b___c_.jpg"
    assert inbox.keep(folder, "con.jpg", JPG).name == "photo con.jpg"
    with pytest.raises(inbox.Refused):
        inbox.keep(folder, "note.jpg", b"hello")


def test_shortcut_in_a_folder_with_hindi_letters(tmp_path, monkeypatch):
    monkeypatch.setenv("PACKFLOW_HOME", str(tmp_path / "सुनीता डेटा"))
    desktop = tmp_path / "देवी डेस्कटॉप"
    desktop.mkdir()
    inbox.make_shortcut(desktop)
    inbox.make_shortcut(desktop)                                   # again is fine
    assert [p.name for p in desktop.iterdir()] == ["Inbox.lnk"]
    assert shortcut.target_of(desktop / "Inbox.lnk") == str(paths.inbox())


def test_a_shortcut_of_somebody_else_stays(tmp_path):
    shortcut.make(tmp_path / "Inbox.lnk", Path(os.environ["SystemRoot"]), "other")
    with pytest.raises(inbox.Refused, match="another shortcut"):
        inbox.make_shortcut(tmp_path)
    assert os.path.normcase(shortcut.target_of(tmp_path / "Inbox.lnk")) == os.path.normcase(os.environ["SystemRoot"])
    with pytest.raises(inbox.Refused, match="could not be made"):
        inbox.make_shortcut(tmp_path / "not there")


def test_windows_knows_the_desktop():
    assert shortcut.desktop().is_absolute()                        # only asked, nothing is put there
