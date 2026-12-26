"""The picture for the Report button is only ever of the program's own window."""
from packflow import picture


def test_another_window_is_never_photographed():
    assert picture.window_picture() == b""                               # in front is what runs the tests, whatever it is


def test_a_fault_is_no_picture_and_nothing_else(monkeypatch):
    monkeypatch.setattr(picture, "_libraries", lambda: 1 / 0)
    assert picture.window_picture() == b""
