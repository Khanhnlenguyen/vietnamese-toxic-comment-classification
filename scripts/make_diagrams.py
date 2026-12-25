"""Vẽ sơ đồ "Cách hoạt động" trong README (``docs/images/how-it-works.svg``) từ số liệu thật.

Dữ liệu, hai thầy, một trò và nơi dùng được vẽ phối cảnh đều trục: chồng bài cao theo số câu, khối mô
hình to theo số tham số. Cách trình bày tham khảo bộ quy tắc diagram-design của Cathryn Lavery (MIT).
Các biểu đồ còn lại nằm trong ``notebooks/Phien_ban_4_Truc_quan.ipynb``.

Chạy sau ``evaluate_all.py``: ``python scripts/make_diagrams.py`` (cần ``fonttools`` và ``brotli``).
"""

from __future__ import annotations

import base64
import io
import json
import math
import random
from html import escape

import pandas as pd
from fontTools import subset
from fontTools.ttLib import TTFont

from vitoxic.config import METRIC_DIR, ROOT, SPLIT_CSV
from vitoxic.data import load_labeled, load_unlabeled
from vitoxic.external import load_human_pool, load_own_train, load_vihos, load_vihsd

OUT = ROOT / "docs" / "images"
FONTS = ROOT / "web" / "fonts"
# Bảng màu tab10 của Matplotlib: thầy màu xanh, trò màu cam.
THEME = {"paper": "#ffffff", "side": "#eef1f4", "dark_side": "#dce1e6", "line": "#bfc5cb", "text": "#222222",
         "muted": "#555555", "ink": "#1f77b4", "ink_side": "#185f90", "ink_dark": "#124a70", "on_ink": "#ffffff",
         "pen": "#ff7f0e", "pen_side": "#cc650b", "pen_dark": "#a35109", "pen_text": "#c25700",
         "human": "#2ca02c", "before": "#7f7f7f"}  # fmt: skip
NAMES = {"clean": "Sạch", "spam": "Spam", "offensive": "Xúc phạm", "hate_speech": "Thù ghét"}
ORDER = ["clean", "spam", "offensive", "hate_speech"]
LABELS = ["clean", "offensive", "hate_speech", "spam"]


def vn(value: float, digits: int = 0) -> str:
    return f"{value:,.{digits}f}".replace(",", "_").replace(".", ",").replace("_", ".")


class Drawing:
    """Gom các mảnh SVG, nhớ chữ đã dùng để nhúng đúng phần phông cần thiết."""

    def __init__(self, width: int, height: int, theme: dict, title: str, desc: str):
        self.w, self.h, self.c, self.title, self.desc = width, height, theme, title, desc
        self.parts: list[str] = []
        self.used: dict[tuple[str, int], set[str]] = {}
        self.css = ""

    def add(self, *parts: str) -> None:
        self.parts += parts

    def color(self, name: str) -> str:
        return self.c.get(name, name)

    def text(
        self, x, y, s, size=17, color="text", weight=400, anchor="start", hand=False, extra=""
    ):
        family, weight = ("Hand", 300) if hand else ("Sans", weight)
        self.used.setdefault((family, weight), set()).update(s)
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-weight="{weight}" '
            f'font-size="{size}" fill="{self.color(color)}" text-anchor="{anchor}" {extra}>'
            f"{escape(s)}</text>"
        )

    def path(self, d, stroke="line", width=1.6, fill="none", extra=""):
        self.add(
            f'<path d="{d}" fill="{self.color(fill)}" stroke="{self.color(stroke)}" '
            f'stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round" {extra}/>'
        )

    def rect(self, x, y, w, h, fill="paper", stroke="none", r=0, width=1.4, extra=""):
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" '
            f'fill="{self.color(fill)}" stroke="{self.color(stroke)}" stroke-width="{width}" {extra}/>'
        )

    def arrow(self, x, y, direction, color):
        turn = {"right": 0, "down": 90, "left": 180, "up": 270}[direction]
        self.add(
            f'<path d="M-9 -5.5L1 0L-9 5.5Z" fill="{self.color(color)}" '
            f'transform="translate({x:.1f} {y:.1f}) rotate({turn})"/>'
        )

    def fonts(self) -> str:
        files = {"Hand": ["playwrite-vn.woff2"],
                 "Sans": ["be-vietnam-pro-latin-{w}-normal.woff2", "be-vietnam-pro-vietnamese-{w}-normal.woff2"]}  # fmt: skip
        css = ""
        for (family, weight), chars in sorted(self.used.items()):
            left = {ord(c) for c in chars}
            for name in files[family]:
                font = TTFont(FONTS / name.format(w=weight))
                have = left & set(font.getBestCmap())
                left -= have
                if not have:
                    continue
                options = subset.Options(flavor="woff2", layout_features=["*"], notdef_outline=True)
                tool = subset.Subsetter(options)
                tool.populate(unicodes=have)
                tool.subset(font)
                font.flavor = "woff2"
                buffer = io.BytesIO()
                font.save(buffer)
                data = base64.b64encode(buffer.getvalue()).decode()
                span = ",".join(f"U+{c:X}" for c in sorted(have))
                css += (f"@font-face{{font-family:{family};font-weight:{weight};unicode-range:{span};"
                        f"src:url(data:font/woff2;base64,{data}) format('woff2')}}")  # fmt: skip
        return css

    def save(self, name: str) -> None:
        body = "\n".join(self.parts)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
            f'height="{self.h}" role="img" aria-labelledby="t d"><title id="t">{escape(self.title)}</title>'
            f'<desc id="d">{escape(self.desc)}</desc><defs><style>{self.fonts()}{self.css}'
            f"@media (prefers-reduced-motion:reduce){{.move{{display:none}}*{{animation:none!important}}}}"
            "</style></defs>"
            f'<rect width="{self.w}" height="{self.h}" fill="{self.c["paper"]}"/>{body}</svg>'
        )
        path = OUT / f"{name}.svg"
        path.write_text(svg, encoding="utf-8")
        print(f"{path.relative_to(ROOT)}: {len(svg) / 1024:.0f} KB")


# ---------------------------------------------------------------- phối cảnh đều trục

COS, SIN = math.cos(math.pi / 6), 0.5


class Iso:
    """Một góc phối cảnh có gốc ở tâm đáy ``(cx, cy)`` trên giấy."""

    def __init__(self, g: Drawing, cx: float, cy: float):
        self.g, self.cx, self.cy = g, cx, cy

    def at(self, x, y, z=0.0):
        return self.cx + (x - y) * COS, self.cy + (x + y) * SIN - z

    def face(self, points, fill, stroke, width=1.2, extra=""):
        d = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points) + "Z"
        self.g.path(d, stroke, width, fill, extra)

    def box(self, w, d, h, z=0.0, colors=("paper", "side", "dark_side"), stroke="ink", dx=0.0, dy=0.0,
            width=1.2, extra=""):  # fmt: skip
        x0, x1, y0, y1 = dx - w / 2, dx + w / 2, dy - d / 2, dy + d / 2
        p = self.at
        self.face(
            [p(x0, y1, z), p(x1, y1, z), p(x1, y1, z + h), p(x0, y1, z + h)],
            colors[1],
            stroke,
            width,
            extra,
        )
        self.face(
            [p(x1, y1, z), p(x1, y0, z), p(x1, y0, z + h), p(x1, y1, z + h)],
            colors[2],
            stroke,
            width,
            extra,
        )
        self.face(
            [p(x0, y0, z + h), p(x1, y0, z + h), p(x1, y1, z + h), p(x0, y1, z + h)],
            colors[0],
            stroke,
            width,
            extra,
        )

    def plane(self, z, dx=0.0, dy=0.0) -> str:
        """Phép biến đổi để vẽ hình phẳng nằm trên mặt ở độ cao ``z``."""
        x, y = self.at(dx, dy, z)
        return f'transform="matrix({COS:.4f} {SIN} {-COS:.4f} {SIN} {x:.1f} {y:.1f})"'


def pile(iso: Iso, height: float, ink: str, seed: int) -> None:
    """Chồng bài: các xấp giấy lệch nhau một chút, tờ trên cùng có chữ."""
    rng = random.Random(seed)
    g, w, d, z, step = iso.g, 98, 74, 0.0, 13
    while z < height - 0.5:
        h = min(step, height - z)
        dx, dy = rng.uniform(-3.5, 3.5), rng.uniform(-3.5, 3.5)
        iso.box(w, d, h, z, stroke="line", dx=dx, dy=dy, width=1)
        for k in range(1, int(h // 4) + 1):
            (a, b), (c, e), (f, i) = (iso.at(dx - w / 2, dy + d / 2, z + 4 * k), iso.at(dx + w / 2, dy + d / 2, z + 4 * k),
                                      iso.at(dx + w / 2, dy - d / 2, z + 4 * k))  # fmt: skip
            if 4 * k < h:
                g.path(f"M{a:.1f} {b:.1f}L{c:.1f} {e:.1f}L{f:.1f} {i:.1f}", "line", 0.7)
        z += h
    g.add(f"<g {iso.plane(z, dx, dy)}>")
    for k in range(5):
        y = -24 + 12 * k
        g.path(f"M-40 {y}H{rng.randint(12, 38)}", ink, 2.6, extra='opacity=".75"')
    g.add("</g>")


def tower(
    iso: Iso, size: float, layers: int, thick: float, gap: float, colors, stroke, name: str
) -> float:
    """Mô hình là chồng các tầng mỏng, sáng dần từ trên xuống."""
    for k in range(layers):
        z = k * (thick + gap)
        wait = (layers - 1 - k) * 0.14
        iso.g.add(f'<g class="{name}" style="animation-delay:{wait:.2f}s">')
        iso.box(size, size, thick, z, colors, stroke, width=1)
        iso.g.add("</g>")
    return layers * (thick + gap)


def flow(
    g: Drawing, name: str, d: str, color: str, width=2.0, dash="", sheets=3, dur=3.6, red=False
) -> None:
    """Đường dẫn có giấy (hoặc chấm đỏ) chạy dọc theo."""
    g.path(d, color, width, extra=f'id="{name}"' + (f' stroke-dasharray="{dash}"' if dash else ""))
    for k in range(sheets):
        begin = -dur * k / sheets
        shape = (f'<circle r="5" fill="{g.c["pen"]}"/>' if red else
                 f'<path d="M-9 0L0 -5.2L9 0L0 5.2Z" fill="{g.c["paper"]}" stroke="{g.c["ink"]}" stroke-width="1.3"/>')  # fmt: skip
        g.add(f'<g class="move">{shape}<animateMotion dur="{dur}s" begin="{begin:.2f}s" repeatCount="indefinite">'
              f'<mpath href="#{name}"/></animateMotion></g>')  # fmt: skip


def how_it_works(g: Drawing, facts: dict) -> None:
    g.css += ("@keyframes lift{0%,60%,100%{transform:translateY(0)}30%{transform:translateY(-5px)}}"
              ".t,.s{animation:lift 3.6s ease-in-out infinite}")  # fmt: skip
    base, unit = 318, 150 / facts["own"]
    piles = [
        (128, facts["own"], "Bình luận của nhóm", "nhãn do LLM gán", "ink", 3),
        (300, facts["pool"], "ViHOS và ViHSD", "nhãn do người gán", "human", 5),
        (462, facts["raw"], "Bình luận thô", "chưa có nhãn", "before", 8),
    ]
    tops = []
    for x, n, *_, ink, seed in piles:
        iso = Iso(g, x, base)
        pile(iso, max(n * unit, 14), ink, seed)
        tops.append(base - max(n * unit, 14) - 40)

    # Thể tích phần đặc của mỗi khối tỷ lệ với số tham số.
    size, layers, thick, gap = 96, 12, 7.0, 4.4
    blue = ("ink", "ink_side", "ink_dark")
    for x in (676, 850):
        tower(Iso(g, x, base), size, layers, thick, gap, blue, "paper", "t")
    small = (size * size * layers * thick * facts["student"] / facts["teacher"] / 5) ** (
        1 / 3
    ) * 1.45
    s_thick = size * size * layers * thick * facts["student"] / facts["teacher"] / 5 / small**2
    student = Iso(g, 1066, base)
    tall = tower(student, small, 5, s_thick, 1.6, ("pen", "pen_side", "pen_dark"), "paper", "s")

    peak = 34
    apex = base - layers * (thick + gap) - size / 2 + gap
    for k, ((x, *_), y) in enumerate(zip(piles, tops, strict=True)):
        end = 704 - 28 * k
        rise = peak + 30 * k
        land = apex + abs(end - 676) * 0.577 - 7
        flow(g, f"a{k}", f"M{x} {y - 6:.0f}C{x} {rise} {end} {rise - 20} {end} {land - 8:.0f}", "muted", 1.6,
             dur=4.2 - 0.5 * k, sheets=[3, 3, 2][k])  # fmt: skip
        g.arrow(end, land, "down", "muted")
    flow(g, "b", f"M876 {apex + 6:.0f}C930 {peak - 6} 1050 {peak} 1066 {base - tall - small * 0.5 - 16:.0f}", "pen", 2.4,
         red=True, dur=2.8)  # fmt: skip
    g.arrow(1066, base - tall - small * 0.5 - 12, "down", "pen")
    g.text(966, 132, "nhãn mềm và", 17, "pen_text", 600, "middle")
    g.text(966, 154, "điểm từng từ", 17, "pen_text", 600, "middle")

    y = 396
    for x, n, name, note, *_ in piles:
        g.text(x, y, name, 18, "text", 600, "middle")
        g.text(x, y + 25, f"{vn(n)} câu", 16, "muted", 400, "middle")
        g.text(x, y + 47, note, 16, "muted", 400, "middle")
    g.text(763, y, "Hai thầy ViSoBERT", 21, "text", 600, "middle")
    g.text(
        763,
        y + 25,
        f"mỗi thầy {vn(facts['teacher'] / 1e6, 1)} triệu tham số, 12 tầng",
        16,
        "muted",
        400,
        "middle",
    )
    g.text(1066, y, "Trò ViToxicCNN", 21, "pen_text", 600, "middle")
    g.text(
        1066, y + 25, f"{vn(facts['student'] / 1e6, 1)} triệu tham số", 16, "muted", 400, "middle"
    )
    g.text(1066, y + 47, f"nén còn {vn(facts['bytes'] / 1e6, 1)} MB", 16, "muted", 400, "middle")

    # Nơi dùng: bốn mặt phẳng nhỏ, mỗi mặt là một giao diện.
    bus, tile = 486, 580
    places = [(392, "Trang web", "chạy trong trình duyệt"), (617, "Tiện ích Chrome", "che lời độc hại mọi nơi"),
              (842, "Python, dòng lệnh", "chỉ cần NumPy"), (1066, "REST API", "FastAPI, Docker")]  # fmt: skip
    g.path(f"M1066 {bus}H400Q392 {bus} 392 {bus + 8}V{tile - 58}", "pen", 2, extra='id="c"')
    g.path(f"M1066 {y + 60}V{bus}", "pen", 2)
    for x, *_ in places[1:]:
        g.path(f"M{x} {bus}V{tile - 58}", "pen", 2)
    for x, *_ in places:
        g.arrow(x, tile - 56, "down", "pen")
    g.add(f'<g class="move"><circle r="5" fill="{g.c["pen"]}"/><animateMotion dur="3.4s" repeatCount="indefinite">'
          '<mpath href="#c"/></animateMotion></g>')  # fmt: skip
    for k, (x, name, note) in enumerate(places):
        iso = Iso(g, x, tile)
        dark = k == 2
        iso.box(118, 78, 7, colors=("ink" if dark else "paper", "side", "dark_side"), stroke="ink")
        g.add(f"<g {iso.plane(7)}>")
        if k == 0:
            g.rect(-59, -39, 118, 14, "side")
            for i in range(3):
                g.add(f'<circle cx="{-51 + 9 * i}" cy="-32" r="2.6" fill="{g.c["ink"]}"/>')
            g.path("M-46 -10H28M-46 6H8M-46 22H34", "line", 4)
            g.path("M-20 11q5 -5 10 0t10 0t10 0", "pen", 2.6)
        elif k == 1:
            for i, (a, b) in enumerate([(-46, 40), (-46, 12), (-46, 30)]):
                g.path(f"M{a} {-22 + 21 * i}H{b}", "line", 4)
            g.rect(-18, -8, 44, 14, "pen", r=3, extra='opacity=".45"')
            g.rect(-46, 13, 30, 14, "pen", r=3, extra='opacity=".45"')
        elif k == 2:
            g.path("M-46 -22l9 7l-9 7", "on_ink", 3)
            g.path("M-28 -8H18", "on_ink", 3)
            g.path("M-46 10H30M-46 24H4", "on_ink", 3, extra='opacity=".55"')
        else:
            g.path(
                "M-22 -24q-12 0 -12 11q0 13 -11 13q11 0 11 13q0 11 12 11M22 -24q12 0 12 11q0 13 11 13q-11 0 -11 13q0 11 -12 11",
                "ink",
                3.4,
            )
            g.path("M-9 0h.1M0 0h.1M9 0h.1", "ink", 5)
        g.add("</g>")
        g.text(x, tile + 80, name, 18, "text", 600, "middle")
        g.text(x, tile + 104, note, 16, "muted", 400, "middle")

    # Đề thi cất riêng từ đầu.
    exam = Iso(g, 128, 590)
    exam.box(92, 84, 40, colors=("paper", "side", "dark_side"), stroke="ink")
    g.add(f"<g {exam.plane(40)}>")
    g.rect(-9, -42, 18, 84, "side", "ink", width=1)
    g.add("</g>")
    x0, y0 = exam.at(46, 0, 22)
    g.path(f"M{x0 - 9:.0f} {y0 + 1:.0f}v-9q0 -9 8 -9t8 5v8", "ink", 2.6)
    g.rect(
        x0 - 13,
        y0 - 1,
        25,
        20,
        "ink",
        r=3,
        extra=f'transform="skewY(-30) translate(0 {x0 * math.tan(math.pi / 6):.1f})"',
    )
    g.path(f"M128 {y + 60}V506", "ink", 1.8, extra='stroke-dasharray="5 5"')
    g.arrow(128, 510, "down", "ink")
    g.text(144, 488, "cất trước khi học", 16, "ink", 600)
    g.text(128, tile + 80, "Đề thi cất riêng", 18, "text", 600, "middle")
    g.text(128, tile + 104, f"5 bộ, {vn(facts['exam'])} câu", 16, "muted", 400, "middle")
    g.text(
        1176,
        34,
        "Chồng bài cao theo số câu, khối mô hình to theo số tham số.",
        15,
        "muted",
        400,
        "end",
    )


# ---------------------------------------------------------------- số liệu


def gather() -> dict:
    results = json.loads((METRIC_DIR / "results.json").read_text(encoding="utf-8"))
    own, pool, raw = load_own_train(), load_human_pool(), load_unlabeled()
    df = load_labeled().drop(columns="label").merge(pd.read_csv(SPLIT_CSV), on="STT")
    kind = {"train": "train", "val": "dev", "test": "exam", "human": "exam", "dropped": "out"}
    links = df.groupby(["source", df["split"].map(kind)]).size().to_dict()
    # Phần train còn bị bỏ thêm vì gần trùng với đề thi của ba bộ bên ngoài.
    for source, n in own["source"].value_counts().items():
        extra = links[source, "train"] - int(n)
        links[source, "train"] -= extra
        links[source, "out"] = links.get((source, "out"), 0) + extra
    links["raw", "train"] = len(raw)
    n_vihos = int(pool["tags"].notna().sum())
    # Thầy "a" học trọn ViHOS train, nên câu test gần trùng với nó bị loại khỏi đề thi.
    exam = {k: results["models"]["student"][k]["n"] for k in ("vihos", "vihsd", "victsd")}
    for name, load, learn in (("vihos", load_vihos, len(load_vihos("train"))),
                              ("vihsd", load_vihsd, len(pool) - n_vihos)):  # fmt: skip
        total, dev = sum(len(load(s)) for s in ("train", "dev", "test")), len(load("dev"))
        links |= {(name, "train"): learn, (name, "dev"): dev, (name, "exam"): exam[name],
                  (name, "out"): total - learn - dev - exam[name]}  # fmt: skip
    links["victsd", "exam"] = exam["victsd"]
    web = results["web_model"]
    return {
        "own": len(own), "pool": links["vihos", "train"] + links["vihsd", "train"], "raw": len(raw), "links": links, "results": results,
        "teacher": results["models"]["visobert"]["parameters"] / 2, "student": web["parameters"],
        "bytes": sum(p.stat().st_size for p in (ROOT / "web" / "model").iterdir()),
        "exam": sum(v for (_, b), v in links.items() if b == "exam"),
    }  # fmt: skip


def main() -> None:
    g = Drawing(1200, 712, THEME, "Cách hoạt động",
                "Ba chồng bài gồm bình luận của nhóm, hai bộ người gán và bình luận thô được đưa cho hai thầy ViSoBERT. "
                "Hai thầy dạy lại cho trò ViToxicCNN nhỏ hơn nhiều, chạy trên web, tiện ích, Python và API. "
                "Đề thi được cất riêng trước khi học.")  # fmt: skip
    how_it_works(g, gather())
    g.save("how-it-works")


if __name__ == "__main__":
    main()
