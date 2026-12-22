"""The recorder, with the practice ERP and a made-up owner. Needs Chrome."""
import pytest

from practice_erp.server import PracticeErp
from test_erp import sheet
from tools.record_erp import record


def test_screens_are_recorded_without_the_password_and_save_is_blocked(tmp_path):
    erp = PracticeErp(password="s3cret-pw", delay_ms=30).start()

    def owner(page):
        page.set_default_timeout(5000)
        page.click("#other")
        page.wait_for_url("**/SupplierLogin")
        page.fill("[name=user]", "maker")
        page.fill("[name=password]", "s3cret-pw")
        page.wait_for_timeout(300)
        page.click("[type=submit]")
        page.goto(erp.address + "JobPackingListAdd/JobPackingListAddIndex?JobNo=DEMO-JOB-00001")
        page.wait_for_selector("#grid tbody tr", state="attached")
        page.evaluate("document.querySelector('#ship').value = 'SEA'")
        page.click("text=Packing Details")
        page.click("#save")
        page.wait_for_timeout(500)

    assert record(erp.address, tmp_path, headless=True, drive=owner) >= 1
    erp.shutdown()
    steps = (tmp_path / "steps.txt").read_text(encoding="utf-8")
    assert erp.login_tries == 1 and erp.save_requests == 0
    assert "blocked  BUTTON id='save'" in steps and "Go to Supplier Login" in steps
    assert list(tmp_path.glob("*.png")) and "CTN From" in "".join(f.read_text(encoding="utf-8") for f in tmp_path.glob("*.json"))
    assert not [f.name for f in tmp_path.rglob("*") if f.is_file() and b"s3cret-pw" in f.read_bytes()]


@pytest.mark.parametrize("mode", ["", "embed"])
def test_the_tour_looks_and_tries_but_never_saves(tmp_path, mode):
    erp = PracticeErp(password="s3cret-pw", mode=mode, delay_ms=30).start()
    erp.saved = [{"no": "DEMO-IPL-00001", "job": "DEMO-JOB-00002", "ref": "123456800-DEMO", "style": "X", "order": "X", "supplier": "X", "quantity": 60,
                  "rows": [{"size": "44/46", "from": 1, "to": 2, "pcs": 30, "no": 2, "total": 60, "nw": 5, "gw": 6, "box": "40X30X40"}]}]

    def owner(page):
        page.fill("[name=user]", "maker")
        page.fill("[name=password]", "s3cret-pw")
        page.click("[type=submit]")

    record(erp.address, tmp_path, headless=True, drive=owner, look=["123456800", "888888888"], sheet=sheet())
    erp.shutdown()
    steps = (tmp_path / "steps.txt").read_text(encoding="utf-8")
    assert "Order 888888888 is not in the list" in steps and "filled in. Every value fits" in steps and steps.count("FAILED") == 1, steps
    assert erp.save_requests == 0 and len(erp.saved) == 1
    assert "practice ERP" in (tmp_path / "scripts" / "practice.js").read_text("utf-8")
    assert not [f.name for f in tmp_path.rglob("*") if f.is_file() and b"s3cret-pw" in f.read_bytes()]
