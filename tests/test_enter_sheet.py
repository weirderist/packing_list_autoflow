"""The supervised entry of one sheet, against the practice ERP. Needs Chrome."""
import pytest

from packflow.erp import ErpSettings
from tests.test_erp import erp, sheet  # noqa: F401
from tools import enter_sheet
from tools.enter_sheet import enter


def test_only_the_typed_word_saves(erp, tmp_path):  # noqa: F811
    login = ErpSettings(erp.address, "supplier", "maker", "demo", profile_dir=tmp_path / "profile")
    erp.mode = "embed"
    asked = []
    for answer in ("", "save", "yes"):
        assert enter(sheet(), login, tmp_path / "out", lambda text: asked.append(erp.save_requests) or answer, headless=True).state == "skipped"
    assert erp.save_requests == 0 and (tmp_path / "out/1_before.png").exists()
    got = enter(sheet(), login, tmp_path / "out", lambda text: asked.append(erp.save_requests) or "SAVE", headless=True)
    assert got.state == "entered" and erp.save_requests == 1 and asked == [0, 0, 0, 0]
    assert "SUCCESS" in (tmp_path / "out/answer.txt").read_text("utf-8") and erp.logouts == 4


@pytest.mark.parametrize("words", [[], ["today", "x"], ["today", "99"], ["today", "20", "30"]])
def test_a_wrong_command_opens_nothing(words, monkeypatch):
    monkeypatch.setattr(enter_sheet.sys, "argv", ["enter_sheet", *words])
    monkeypatch.setattr(enter_sheet, "enter", None)
    with pytest.raises(SystemExit, match="One sheet into the real ERP"):
        enter_sheet.main()
