"""Mở trang web và tiện ích trong Chromium thật. Chạy: ``pip install playwright && pytest tests/e2e``.

Biến ``CHROME_PATH`` trỏ tới một bản Chromium có sẵn nếu không dùng bản của Playwright.
"""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote

import pytest

from vitoxic.config import ROOT

sync = pytest.importorskip("playwright.sync_api")
CHROME = {"executable_path": os.environ["CHROME_PATH"]} if os.environ.get("CHROME_PATH") else {}


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def serve(folder):
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(folder)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture(scope="module")
def play():
    with sync.sync_playwright() as p:
        yield p


@pytest.fixture(scope="module")
def site():
    server = serve(ROOT / "web")
    yield f"http://localhost:{server.server_port}/"
    server.shutdown()


@pytest.fixture
def page(play, site):
    browser = play.chromium.launch(args=["--no-sandbox"], **CHROME)
    # wait_for_function chạy chuỗi mã, bị chính sách bảo mật của trang chặn, nên tạm bỏ qua ở đây.
    context = browser.new_context(
        viewport={"width": 1280, "height": 900}, reduced_motion="reduce", bypass_csp=True
    )
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(site)
    page.wait_for_function("/\\d/.test(document.querySelector('#grade').textContent)")
    yield page
    browser.close()
    assert not errors


def test_security_policy_blocks_nothing_the_page_needs(play, site):
    browser = play.chromium.launch(args=["--no-sandbox"], **CHROME)
    page = browser.new_page(reduced_motion="reduce")
    problems = []
    page.on("console", lambda m: m.type == "error" and problems.append(m.text))
    page.goto(site)
    page.wait_for_selector(".stamp.bad")
    with page.expect_download() as download:
        page.click("#save-card")
    assert download.value.suggested_filename == "phieu-cham.png"
    browser.close()
    assert not problems


def test_grading_and_tabs(page):
    page.fill("#input", "Đ.m làm ăn kiểu gì v.c.l, trả tiền đây")
    # Câu mẫu ban đầu cũng có con dấu này, nên phải chờ đúng bản che của câu mới.
    page.get_by_text("Đ.* làm ăn kiểu gì v.*.*, trả tiền đây", exact=True).wait_for()
    page.wait_for_selector(".stamp.bad")
    page.wait_for_selector("#inspect-panel .word")
    page.click("#tab-fix")
    page.wait_for_selector("#inspect-panel del")
    page.click("#tab-dodge")
    page.wait_for_selector(".dodge tr")
    page.click("#tab-inside")
    page.wait_for_selector("#inspect-panel .slice.bad")
    page.fill("#input", "")
    page.wait_for_function("document.querySelector('#grade').textContent.trim() === '…'")


def test_moving_score_stays_between_0_and_10(play, site):
    """Máy chậm hay đưa cho trang khung hình cũ hơn đồng hồ; điểm đang chạy vẫn phải nằm trong thang."""
    browser = play.chromium.launch(args=["--no-sandbox"], **CHROME)
    page = browser.new_page(bypass_csp=True)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.add_init_script("""
        const frame = requestAnimationFrame;
        window.requestAnimationFrame = (f) => frame((now) => f(now - 200));
        window.seen = [];
        addEventListener("DOMContentLoaded", () => new MutationObserver(() =>
            seen.push(document.querySelector("#grade").textContent)
        ).observe(document.querySelector("#grade"), { childList: true, characterData: true, subtree: true }));
    """)
    page.goto(site)
    page.wait_for_selector(".stamp.bad")
    page.click("#samples button:has-text('Giao diện đẹp')")
    page.wait_for_selector(".stamp.good")
    page.locator("#map").scroll_into_view_if_needed()
    page.wait_for_timeout(2500)
    scores = [
        float(x.replace(",", "."))
        for x in page.evaluate("seen")
        if x[:1].isdigit() or x[:1] in "-−"
    ]
    browser.close()
    assert len(scores) > 10
    assert min(scores) >= 0 and max(scores) <= 10
    assert not errors


def test_dots_always_add_up_to_100(page):
    totals = page.evaluate("""async () => {
        const { share } = await import("./js/dots.js");
        return Array.from({ length: 200 }, () => {
            const raw = Array.from({ length: 4 }, () => Math.random() ** 3 + 1e-6);
            const sum = raw.reduce((a, b) => a + b);
            const [clean, spam, offensive, hate_speech] = raw.map((v) => v / sum);
            return share({ clean, spam, offensive, hate_speech }).reduce((a, b) => a + b);
        });
    }""")
    assert set(totals) == {100}


def test_page_mood_follows_the_label(page):
    page.fill("#input", "Giao diện đẹp, học rất vui")
    page.wait_for_selector("#thu[data-label=clean] #giant span:has-text('Sạch')")
    page.fill("#input", "")
    page.wait_for_selector("#thu[data-label=none]")
    assert page.locator("#giant span").count() == 0


def test_link_opens_with_the_same_comment(page, site):
    text = "app như cứt & 100% lừa đảo #1"
    page.goto(f"{site}?a#cau={quote(text)}")
    page.wait_for_function("t => document.querySelector('#input').value === t", arg=text)
    page.wait_for_function("document.querySelector('#masked').textContent.includes('c**')")


def test_quiz_runs_to_the_report(page):
    page.evaluate("document.querySelector('#thi').scrollIntoView()")
    page.wait_for_selector("#quiz .primary")
    assert page.evaluate("getComputedStyle(document.querySelector('#quiz .exam')).filter") == "none"
    page.click("#quiz .primary")
    for _ in range(10):
        page.locator("#quiz .choices button").first.click()
        page.click("#quiz .primary")
    assert page.locator(".scores tbody tr").count() == 4


def test_batch_reads_a_dropped_file(page):
    page.evaluate("""() => {
      const data = new DataTransfer();
      data.items.add(new File(['id,comment\\n1,"hay, đẹp"\\n2,đồ ngu'], "a.csv"));
      const at = document.querySelector("#batch-input");
      at.dispatchEvent(new DragEvent("drop", { dataTransfer: data, bubbles: true, cancelable: true }));
    }""")
    page.wait_for_selector("#batch-table tbody tr")
    assert page.locator("#batch-table tbody tr").count() == 2


def test_batch_feed_and_map(page):
    page.click("#batch-sample")
    page.wait_for_selector("#batch-table tbody tr")
    assert page.locator("#batch-table tbody tr").count() == 12
    page.evaluate("document.querySelector('#truc-lop').scrollIntoView()")
    page.wait_for_selector("#feed li")
    before = page.inner_text("#strict-text")
    page.locator("#strict").fill("90")
    assert page.inner_text("#strict-text") != before
    page.evaluate("document.querySelector('#map').scrollIntoView()")
    page.wait_for_selector("#near li")
    assert page.locator("#near li").count() == 5


@pytest.mark.parametrize("width", [320, 390])
def test_no_sideways_scroll_on_phone(page, width):
    page.set_viewport_size({"width": width, "height": 780})
    page.reload()
    page.wait_for_function("/\\d/.test(document.querySelector('#grade').textContent)")
    page.wait_for_selector("figure .lines")
    assert page.evaluate("document.documentElement.scrollWidth - innerWidth") <= 0


def test_works_offline_after_first_visit(page):
    page.evaluate("navigator.serviceWorker.ready.then(() => true)")
    page.wait_for_function("navigator.serviceWorker.controller !== null")
    page.context.set_offline(True)
    page.reload()
    page.wait_for_function("/\\d/.test(document.querySelector('#grade').textContent)")


def test_extension_blurs_only_rude_words(play, tmp_path):
    folder = tmp_path / "ext"
    script = ROOT / "scripts" / "build_extension.py"
    subprocess.run([sys.executable, str(script), "--dir", str(folder)], check=True)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    manifest["host_permissions"].append("http://localhost/*")
    manifest["content_scripts"][0]["matches"].append("http://localhost/*")
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    pages = tmp_path / "pages"
    pages.mkdir()
    (pages / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><p id=a>Video hay quá, cảm ơn anh</p>"
        "<p id=b>Đồ <b>ngu</b> vl, không biết làm thì nghỉ đi</p><textarea>đồ ngu vl</textarea>",
        encoding="utf-8",
    )
    server = serve(pages)
    context = play.chromium.launch_persistent_context(
        str(tmp_path / "profile"), headless=False,
        args=["--headless=new", "--no-sandbox", f"--disable-extensions-except={folder}",
              f"--load-extension={folder}"], **CHROME,
    )  # fmt: skip
    page = context.new_page()
    page.goto(f"http://localhost:{server.server_port}/")
    page.wait_for_selector("#b .cbl-blur")
    assert page.locator("#a .cbl-blur").count() == 0
    assert "ngu" in "".join(page.locator("#b .cbl-blur").all_inner_texts())
    assert page.inner_text("#b") == "Đồ ngu vl, không biết làm thì nghỉ đi"
    page.locator("#b .cbl-blur").first.click()
    assert page.locator("#b .cbl-open").count() == 1
    context.close()
    server.shutdown()
