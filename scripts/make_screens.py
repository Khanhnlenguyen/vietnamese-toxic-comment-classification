"""Chụp ảnh và quay GIF trang web cho README.

Cần ``pip install playwright pillow`` và ``playwright install chromium`` (hoặc đặt ``CHROME_PATH``).
"""

from __future__ import annotations

import functools
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageColor
from playwright.sync_api import sync_playwright

from vitoxic.config import ROOT

OUT = ROOT / "docs" / "images"
READY = "/\\d/.test(document.querySelector('#grade').textContent)"
RUDE = "Đ.m làm ăn kiểu gì v.c.l, trả tiền đây"
NICE = "Giao diện đẹp, học rất vui"
TYPED = "App này ngu vl, bug hoài mà không chịu sửa"


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def picture(raw: bytes) -> Image.Image:
    return Image.open(io.BytesIO(raw)).convert("RGB")


def save(image: Image.Image, name: str) -> None:
    path = OUT / name
    path.parent.mkdir(exist_ok=True)
    image.save(path, optimize=True)
    print(f"{path.relative_to(ROOT)}: {path.stat().st_size / 1024:.0f} KB")


def crop(page, selector: str, pad: int = 22) -> Image.Image:
    """Ảnh một phần tử, chừa lề ``pad`` điểm ảnh quanh nó."""
    box = page.locator(selector).first.evaluate(
        "e => { const r = e.getBoundingClientRect(); return [r.x + scrollX, r.y + scrollY, r.width, r.height] }"
    )
    clip = {"x": max(0, box[0] - pad), "y": box[1] - pad, "width": box[2] + 2 * pad, "height": box[3] + 2 * pad}  # fmt: skip
    return picture(page.screenshot(full_page=True, clip=clip))


def settle(page, selector: str, wait: int = 900) -> None:
    page.evaluate(f"document.querySelector('{selector}').scrollIntoView({{block: 'center'}})")
    page.wait_for_timeout(wait)


def demo(browser, url: str) -> None:
    """GIF: câu mẫu tự viết ra, 100 chấm rơi vào bốn cột, rồi đổi sang câu tục và câu sạch."""
    page = browser.new_page(bypass_csp=True, viewport={"width": 1200, "height": 840})
    shots: list[tuple[bytes, int]] = []

    def film(ms: int, step: int = 60) -> None:
        # Đồng hồ của trang chỉ chạy khi được bấm, nên khung hình cách đều dù máy chụp chậm.
        for _ in range(ms // step):
            page.clock.run_for(step)
            shots.append((page.screenshot(), step))

    page.clock.install()
    page.goto(url)
    page.wait_for_function(READY)
    page.click("#input")
    page.clock.pause_at(page.evaluate("Date.now()") / 1000 + 3)
    page.fill("#input", "")
    page.clock.run_for(400)
    for char in TYPED:
        page.keyboard.type(char)
        film(60)
    film(1500)
    shots.append((shots[-1][0], 1700))
    for text in (RUDE, NICE):
        page.click(f"#samples button:has-text('{text}')")
        film(1900)
        shots.append((shots[-1][0], 1700))
    page.close()
    frames, times, last = [], [], None
    for raw, ms in shots:
        image = picture(raw).resize((800, 560), Image.Resampling.LANCZOS)
        if last is not None and image.tobytes() == last:
            times[-1] += ms
            continue
        last = image.tobytes()
        frames.append(image)
        times.append(ms)
    # Bảng màu chung: chữ và màu nhãn pha dần sang trắng, phần còn lại lấy từ ba cảnh.
    inks = ("#1d2126", "#2ca02c", "#1f77b4", "#ff7f0e", "#d62728")
    ramps = [
        tuple(round(c + (255 - c) * k / 12) for c in ImageColor.getrgb(ink))
        for ink in inks
        for k in range(12)
    ]
    sheet = Image.new("RGB", (800, 560 * 3))
    for k, i in enumerate((len(frames) // 3, len(frames) * 3 // 4, len(frames) - 1)):
        sheet.paste(frames[i], (0, 560 * k))
    rest = sheet.quantize(255 - len(ramps), dither=Image.Dither.NONE).getpalette()
    palette = Image.new("P", (1, 1))
    palette.putpalette([c for color in ramps for c in color] + rest[: 3 * (255 - len(ramps))])
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    path = OUT / "demo.gif"
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=times,
        loop=0,
        optimize=True,
        disposal=1,
    )
    print(f"{path.relative_to(ROOT)}: {len(frames)} khung, {path.stat().st_size / 1024:.0f} KB")


def features(browser, url: str) -> None:
    page = browser.new_page(
        bypass_csp=True,
        viewport={"width": 1120, "height": 860},
        device_scale_factor=1.5,
        reduced_motion="reduce",
    )
    page.goto(url)
    page.wait_for_function(READY)
    page.fill("#input", TYPED)
    for name in ("why", "fix", "dodge", "inside"):
        page.click(f"#tab-{name}")
        page.wait_for_timeout(900)
        save(crop(page, "#inspect"), f"features/{name}.png")
    settle(page, "#quiz")
    page.wait_for_selector("#quiz .primary")
    page.click("#quiz .primary")
    for k in range(10):
        page.locator("#quiz .choices button").nth([0, 0, 0, 0, 0, 0, 0, 0, 2, 0][k]).click()
        page.click("#quiz .primary")
    settle(page, "#quiz")
    save(crop(page, "#thi .split"), "features/quiz.png")
    page.emulate_media(reduced_motion="no-preference")
    settle(page, ".duty")
    page.click("#feed-toggle")
    page.wait_for_timeout(11_000)
    save(crop(page, ".duty"), "features/duty.png")
    page.fill("#map-input", "Quảng cáo nhiều quá, đang học bị ngắt giữa chừng")
    settle(page, "#map", 4500)
    save(picture(page.locator("#map").screenshot()), "features/map.png")
    page.close()


def pages(browser, url: str) -> None:
    for scheme in ("light", "dark"):
        page = browser.new_page(bypass_csp=True, viewport={"width": 1280, "height": 860}, color_scheme=scheme,
                                device_scale_factor=1.5, reduced_motion="reduce")  # fmt: skip
        page.goto(url)
        page.wait_for_function(READY)
        page.wait_for_timeout(1200)
        save(picture(page.screenshot()), f"web-{scheme}.png")
        page.close()
    page = browser.new_page(
        bypass_csp=True, viewport={"width": 1200, "height": 630}, reduced_motion="reduce"
    )
    page.goto(url)
    page.wait_for_function(READY)
    page.add_style_tag(
        content=".bar nav, .bar button, .chips, .key { display: none !important } #stamp { display: none !important } .stage { margin-top: -176px } .desk { padding-top: 0 }"
    )
    page.wait_for_timeout(900)
    page.screenshot(path=ROOT / "web" / "og.png")
    page.close()


COMMENTS = [
    ("Minh Trang", "Bài giảng dễ hiểu, cảm ơn kênh nhiều!"),
    ("khach_2041", "Ngu vl, làm video như cứt mà cũng đăng"),
    ("Hải Đăng", "Phần hai bao giờ ra vậy ad ơi?"),
    ("nguoi_xem_8", "đm quảng cáo hoài, cút mẹ đi"),
]


def extension(p) -> None:
    """Nạp tiện ích thật vào Chromium rồi chụp một trang bình luận tự dựng."""
    with tempfile.TemporaryDirectory() as tmp:
        folder, pages = Path(tmp) / "ext", Path(tmp) / "pages"
        subprocess.run(
            [sys.executable, ROOT / "scripts" / "build_extension.py", "--dir", folder], check=True
        )
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        manifest["host_permissions"].append("http://localhost/*")
        manifest["content_scripts"][0]["matches"].append("http://localhost/*")
        (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        rows = "".join(
            f"<li><i style='background:{c}'></i><div><b>{who}</b><p>{text}</p></div></li>"
            for (who, text), c in zip(
                COMMENTS, ("#7f7f7f", "#ff7f0e", "#2ca02c", "#1f77b4"), strict=True
            )
        )
        pages.mkdir()
        (pages / "index.html").write_text(
            "<!doctype html><meta charset=utf-8><style>body{margin:0;padding:26px 34px;font:19px/1.5 Roboto,Arial,sans-serif;"
            "color:#1f2328;background:#fff}h1{font-size:23px;margin:0 0 8px}ul{list-style:none;margin:0;padding:0}"
            "li{display:flex;gap:16px;padding:13px 0;border-top:1px solid #e1e4e8}i{width:44px;height:44px;border-radius:50%;flex:none}"
            f"b{{font-size:16px}}p{{margin:0}}</style><h1>4 bình luận</h1><ul>{rows}</ul>",
            encoding="utf-8",
        )
        server = serve(pages)
        context = p.chromium.launch_persistent_context(
            str(Path(tmp) / "profile"), headless=False, device_scale_factor=1.5,
            viewport={"width": 760, "height": 440}, executable_path=os.environ.get("CHROME_PATH"),
            args=["--headless=new", "--no-sandbox", f"--disable-extensions-except={folder}", f"--load-extension={folder}"],
        )  # fmt: skip
        page = context.new_page()
        page.goto(f"http://localhost:{server.server_port}/")
        page.wait_for_selector(".cbl-blur")
        page.wait_for_timeout(1200)
        save(picture(page.screenshot()), "features/extension.png")
        context.close()
        server.shutdown()


def serve(folder: Path) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(folder)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> None:
    server = serve(ROOT / "web")
    url = f"http://localhost:{server.server_port}/"
    with sync_playwright() as p:
        browser = p.chromium.launch(
            args=["--no-sandbox"], executable_path=os.environ.get("CHROME_PATH")
        )
        pages(browser, url)
        features(browser, url)
        demo(browser, url)
        browser.close()
        extension(p)
    server.shutdown()


if __name__ == "__main__":
    main()
