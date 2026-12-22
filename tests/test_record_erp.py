"""The recorder, with the practice ERP and a made-up owner. Needs Chrome."""
from practice_erp.server import PracticeErp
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
    assert not [f.name for f in tmp_path.iterdir() if b"s3cret-pw" in f.read_bytes()]
