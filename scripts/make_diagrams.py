"""Vẽ các sơ đồ SVG trong README từ số liệu thật, mỗi sơ đồ có bản sáng và bản tối.

* ``how-it-works``: dữ liệu, hai thầy, một trò và nơi dùng, vẽ phối cảnh đều trục. Chồng bài cao theo
  số câu, khối mô hình to theo số tham số.
* ``one-sentence``: một câu đi qua từng bước của mô hình, các ô nhiệt là giá trị kích hoạt thật.
* ``data-flow``: bình luận từ hai nguồn chảy vào các tập như thế nào (Sankey).
* ``label-flow``: câu LLM gán nhãn này thì người gán nhãn gì.

Cách trình bày tham khảo bộ quy tắc diagram-design của Cathryn Lavery (giấy phép MIT): ít khối, một
điểm nhấn, đường nét mảnh, không đổ bóng. Phông được cắt gọn và nhúng thẳng vào tệp để GitHub hiện đúng.

Chạy sau ``evaluate_all.py``: ``python scripts/make_diagrams.py`` (cần ``fonttools`` và ``brotli``).
"""

from __future__ import annotations

import base64
import io
import json
import math
import random
from html import escape

import numpy as np
import pandas as pd
from fontTools import subset
from fontTools.ttLib import TTFont

from vitoxic.config import METRIC_DIR, ROOT, SPLIT_CSV
from vitoxic.data import load_labeled, load_unlabeled
from vitoxic.external import load_human_pool, load_own_train, load_vihos, load_vihsd
from vitoxic.hashing import char_ngrams
from vitoxic.inference import ToxicClassifier

OUT = ROOT / "docs" / "images"
FONTS = ROOT / "web" / "fonts"
THEMES = {
    "": {"paper": "#fdfdff", "desk": "#eeecf8", "ly": "#efedfa", "major": "#e1ddf5", "ink": "#3b2492",
         "pen": "#cc1b36", "text": "#1c1732", "muted": "#5d5776", "line": "#cbc6e4", "side": "#dcd8ef",
         "dark_side": "#c3bde0", "pen_side": "#a3142a", "pen_dark": "#7f0e20", "ink_side": "#2c1a72",
         "ink_dark": "#1f1254", "on_ink": "#ffffff", "clean": "#00a383", "spam": "#257de0",
         "offensive": "#f47230", "hate_speech": "#a81e5f", "before": "#9a94b8"},
    "-dark": {"paper": "#14281f", "desk": "#1c352b", "ly": "#1a3228", "major": "#234237", "ink": "#f4eec2",
              "pen": "#ff8f99", "text": "#edf4f0", "muted": "#a6bdb4", "line": "#3d6155", "side": "#b9c9bd",
              "dark_side": "#93a99b", "pen_side": "#d4636e", "pen_dark": "#a94650", "ink_side": "#cfc798",
              "ink_dark": "#a9a275", "on_ink": "#14281f", "clean": "#00b896", "spam": "#4b97ee",
              "offensive": "#e76624", "hate_speech": "#d1599a", "before": "#7f978e"},
}  # fmt: skip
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
        grid = (
            f'<pattern id="g" width="48" height="48" patternUnits="userSpaceOnUse">'
            f'<path d="M12 0V48M24 0V48M36 0V48M0 12H48M0 24H48M0 36H48" stroke="{self.c["ly"]}"/>'
            f'<path d="M0 0V48M0 0H48" stroke="{self.c["major"]}"/></pattern>'
        )
        body = "\n".join(self.parts)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
            f'height="{self.h}" role="img" aria-labelledby="t d"><title id="t">{escape(self.title)}</title>'
            f'<desc id="d">{escape(self.desc)}</desc><defs><style>{self.fonts()}{self.css}'
            f"@media (prefers-reduced-motion:reduce){{.move{{display:none}}*{{animation:none!important}}}}"
            f"</style>{grid}</defs>"
            f'<rect width="{self.w}" height="{self.h}" rx="14" fill="{self.c["paper"]}"/>'
            f'<rect width="{self.w}" height="{self.h}" rx="14" fill="url(#g)"/>{body}</svg>'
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
        (300, facts["pool"], "ViHOS và ViHSD", "nhãn do người gán", "pen", 5),
        (462, facts["raw"], "Bình luận thô", "chưa có nhãn", "before", 8),
    ]
    tops = []
    for x, n, *_, ink, seed in piles:
        iso = Iso(g, x, base)
        pile(iso, max(n * unit, 14), ink, seed)
        tops.append(base - max(n * unit, 14) - 40)

    # Thể tích phần đặc của mỗi khối tỷ lệ với số tham số.
    size, layers, thick, gap = 96, 12, 7.0, 4.4
    violet = ("ink", "ink_side", "ink_dark")
    for x in (676, 850):
        tower(Iso(g, x, base), size, layers, thick, gap, violet, "paper", "t")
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
    g.text(966, 132, "nhãn mềm và", 17, "pen", 600, "middle")
    g.text(966, 154, "điểm từng từ", 17, "pen", 600, "middle")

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
    g.text(1066, y, "Trò ViToxicCNN", 21, "pen", 600, "middle")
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


# ---------------------------------------------------------------- một câu đi qua mô hình


def one_sentence(g: Drawing, clf: ToxicClassifier, sentence: str) -> None:
    r = clf.predict(sentence)
    tokens = [t.text for t in r.tokens]
    x, spans = clf.trace(tokens)
    spots = 1 / (1 + np.exp(-spans))
    left, right = 292, g.w - 30
    col = (right - left) / len(tokens)
    mid = [left + col * (i + 0.5) for i in range(len(tokens))]
    y = {"raw": 74, "token": 158, "gram": 250, "heat": 336, "score": 606, "out": 742}

    def step(at, name, note):
        g.text(34, at, name, 19, "text", 600)
        for i, line in enumerate(note):
            g.text(34, at + 24 + 21 * i, line, 15.5, "muted")

    step(y["raw"] - 6, "Câu người dùng gõ", ["không dấu, viết tắt, kéo dài"])
    g.text(left + 14, y["raw"] + 6, sentence, 30, "ink", hand=True)

    step(y["token"], "Chuẩn hóa, tách từ", ["cùng một luật cho Python", "và JavaScript"])
    raw_words = sentence.lower().split()
    for i, t in enumerate(tokens):
        changed = t not in raw_words and any(c.isalpha() for c in t)
        wide = min(col - 12, 22 + 11 * len(t))
        g.rect(
            mid[i] - wide / 2, y["token"] - 16, wide, 40, "paper", "pen" if changed else "ink", 4
        )
        g.text(mid[i], y["token"] + 11, t, 19, "pen" if changed else "text", 600, "middle")

    step(y["gram"] - 4, "Mẩu ký tự", ["từ lạ vẫn đọc được nhờ", "các mẩu 2 đến 4 chữ"])
    for i, t in enumerate(tokens):
        grams = [s for s in dict.fromkeys(char_ngrams(t)) if not set(s) & {"^", "$"}][:4]
        g.path(f"M{mid[i]:.1f} {y['token'] + 26}V{y['gram'] - 24}", "line", 1.4)
        for k, s in enumerate(grams):
            g.text(mid[i], y["gram"] - 6 + 20 * k, s, 14.5, "muted", 400, "middle")

    step(
        y["heat"] + 14,
        "Tích chập đọc ngữ cảnh",
        ["mỗi cột là một từ, mỗi hàng", "là một đặc trưng mô hình", "tự học; càng đậm càng mạnh"],
    )
    rows = np.argsort(-x.std(0))[:18]
    grid = x[:, rows]
    # Xếp hàng theo vị trí từ kích hoạt mạnh nhất để thấy hình khối.
    grid = grid[:, np.argsort(grid.argmax(0), kind="stable")]
    grid = grid / np.maximum(grid.max(0), 1e-6)
    cell = 12.4
    g.css += "@keyframes in{from{opacity:0}}.c{animation:in .5s ease-out backwards}"
    for i in range(len(tokens)):
        g.add(f'<g class="c" style="animation-delay:{0.25 + 0.16 * i:.2f}s">')
        for k in range(grid.shape[1]):
            v = float(grid[i, k])
            if v > 0.03:
                g.rect(
                    mid[i] - col / 2 + 5,
                    y["heat"] + k * cell,
                    col - 10,
                    cell - 2,
                    "ink",
                    r=1.5,
                    extra=f'opacity="{0.08 + 0.92 * v:.2f}"',
                )
            else:
                g.rect(
                    mid[i] - col / 2 + 5, y["heat"] + k * cell, col - 10, cell - 2, "major", r=1.5
                )
        g.add("</g>")

    step(y["score"] + 6, "Chấm từng từ", ["xác suất từ đó độc hại"])
    for i, p in enumerate(spots):
        tall = 58 * float(p)
        bad = r.tokens[i].flagged
        g.rect(mid[i] - 19, y["score"] - 14, 38, 58, "major", r=3)
        g.rect(mid[i] - 19, y["score"] - 14 + 58 - tall, 38, tall, "pen" if bad else "before", r=3)
        g.text(mid[i], y["score"] + 66, f"{p:.0%}", 16, "pen" if bad else "muted", 600, "middle")

    step(y["out"], "Chấm cả câu", [f"điểm văn minh {vn(10 * (1 - r.toxicity), 1)}"])
    at, full = left + 6, right - left - 12
    for name in ORDER:
        w = full * r.probabilities[name]
        if w > 1:
            g.rect(at, y["out"] - 16, max(w - 2, 1), 26, name, r=3)
        if w > 120:
            g.text(
                at + 12,
                y["out"] + 3,
                f"{NAMES[name]} {r.probabilities[name]:.0%}",
                16,
                "#1c1732" if name == "offensive" else "#ffffff",
                600,
            )
        at += w
    g.text(left + 6, y["out"] + 40, "Bản đã che:", 16, "muted")
    g.text(left + 106, y["out"] + 40, r.masked, 17, "text", 600)


# ---------------------------------------------------------------- Sankey


def ribbon(g, x0, a0, a1, x1, b0, b1, color, opacity=0.3):
    m = (x0 + x1) / 2
    g.add(
        f'<path d="M{x0} {a0:.1f}C{m} {a0:.1f} {m} {b0:.1f} {x1} {b0:.1f}V{b1:.1f}'
        f'C{m} {b1:.1f} {m} {a1:.1f} {x0} {a1:.1f}Z" fill="{g.color(color)}" opacity="{opacity}"/>'
    )


def stack_nodes(sizes: dict, top: float, height: float, gap: float, total: float) -> dict:
    out, y = {}, top
    for k, n in sizes.items():
        h = max(n / total * height, 2.0)
        out[k] = [y, y + h]
        y += h + gap
    return out


def sankey(g, left: dict, right: dict, links: dict, x0, x1, top, height, gap, color_of, label_left, label_right,
           bar=14, hot=()):  # fmt: skip
    total = sum(left.values())
    a = stack_nodes(left, top, height, gap, total)
    b = stack_nodes(right, top, height, gap * (len(left) - 1) / max(1, len(right) - 1), total)
    pa, pb = {k: v[0] for k, v in a.items()}, {k: v[0] for k, v in b.items()}
    for i in left:
        for j in right:
            n = links.get((i, j), 0)
            if not n:
                continue
            h = n / total * height
            ribbon(
                g,
                x0 + bar,
                pa[i],
                pa[i] + h,
                x1,
                pb[j],
                pb[j] + h,
                color_of(i, j),
                0.62 if (i, j) in hot else 0.28,
            )
            pa[i] += h
            pb[j] += h
    for nodes, x, label in ((a, x0, label_left), (b, x1, label_right)):
        for k, (y0, y1) in nodes.items():
            label(k, x, y0, y1)


def data_flow(g: Drawing, facts: dict) -> None:
    names = {"google_play": ("Google Play", "đánh giá 11 ứng dụng"), "youtube": ("YouTube", "bình luận 10 video"),
             "vihos": ("ViHOS", "đánh dấu từng cụm từ"), "vihsd": ("ViHSD", "ba mức độc hại"), "victsd": ("ViCTSD", "bình luận báo điện tử"),
             "train": ("Để học", "hai thầy và một trò"), "raw": ("Bình luận thô", "chưa gán, chỉ trò học"),
             "dev": ("Chọn cấu hình", "val và dev"), "exam": ("Đề thi", "cất riêng, không dùng để dạy trò"),
             "out": ("Bỏ ra ngoài", "trùng nhau hoặc gần trùng đề thi")}  # fmt: skip
    links = facts["links"]
    left = {
        k: sum(v for (a, _), v in links.items() if a == k)
        for k in ("google_play", "youtube", "raw", "vihsd", "vihos", "victsd")
    }
    right = {
        k: sum(v for (_, b), v in links.items() if b == k) for k in ("train", "dev", "exam", "out")
    }

    def label(side):
        def draw(k, x, y0, y1):
            g.rect(x, y0, 14, y1 - y0, "pen" if k == "exam" else "ink", r=2)
            name, note = names[k]
            n = (left if side == "l" else right)[k]
            tx, anchor = (x - 16, "end") if side == "l" else (x + 30, "start")
            m = (y0 + y1) / 2
            g.text(tx, m - 1, f"{name}: {vn(n)}", 19, "pen" if k == "exam" else "text", 600, anchor)
            if note:
                g.text(tx, m + 22, note, 15.5, "muted", 400, anchor)

        return draw

    sankey(g, left, right, links, 330, 836, 56, 410, 32, lambda i, j: "pen" if j == "exam" else "ink",
           label("l"), label("r"), hot={(i, "exam") for i in left})  # fmt: skip


def label_flow(g: Drawing, tables: list, kappa: list) -> None:
    for k, (table, name) in enumerate(
        zip(tables, ("Người thứ nhất", "Người thứ hai"), strict=True)
    ):
        x0, x1 = 140 + 590 * k, 440 + 590 * k
        idx = {n: LABELS.index(n) for n in ORDER}
        left = {i: sum(table[idx[i]]) for i in ORDER}
        right = {j: sum(table[idx[i]][idx[j]] for i in ORDER) for j in ORDER}
        links = {(i, j): table[idx[i]][idx[j]] for i in ORDER for j in ORDER}

        def draw(side, sums):
            def f(key, x, y0, y1, side=side, sums=sums):
                g.rect(x, y0, 14, y1 - y0, key, r=2)
                tx, anchor = (x - 12, "end") if side == "l" else (x + 26, "start")
                m = (y0 + y1) / 2
                g.text(tx, m + 2, NAMES[key], 17, "text", 600, anchor)
                g.text(tx, m + 22, f"{sums[key]} câu", 14.5, "muted", 400, anchor)

            return f

        g.text(x0 + 14, 46, "LLM gán", 17, "muted", 600, "end")
        g.text(x1, 46, name, 17, "text", 600)
        sankey(g, left, right, links, x0, x1, 74, 300, 30, lambda i, j: i, draw("l", left), draw("r", right),
               hot={("hate_speech", j) for j in ORDER})  # fmt: skip
        same = table[idx["hate_speech"]][idx["hate_speech"]]
        g.text(
            x0 - 96,
            532,
            f"Đồng ý với {same}/125 câu LLM gọi là thù ghét, Kappa {vn(kappa[k], 2)}",
            16.5,
            "hate_speech",
            600,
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
    facts = gather()
    clf = ToxicClassifier.load()
    notes = facts["results"]["annotation"]
    for suffix, theme in THEMES.items():
        g = Drawing(1200, 712, theme, "Cách hoạt động",
                    "Ba chồng bài gồm bình luận của nhóm, hai bộ người gán và bình luận thô được đưa cho hai thầy ViSoBERT. "
                    "Hai thầy dạy lại cho trò ViToxicCNN nhỏ hơn nhiều, chạy trên web, tiện ích, Python và API. "
                    "Đề thi được cất riêng trước khi học.")  # fmt: skip
        how_it_works(g, facts)
        g.save(f"how-it-works{suffix}")

        g = Drawing(
            1200,
            808,
            theme,
            "Một câu đi qua mô hình",
            "Từng bước mô hình xử lý một câu, từ chuẩn hóa tới điểm từng từ.",
        )
        one_sentence(g, clf, "app nay ngu vlll, bug hoài k chịu sửa")
        g.save(f"one-sentence{suffix}")

        g = Drawing(1200, 680, theme, "Dữ liệu đi đâu", "Số câu từ mỗi nguồn vào từng tập.")
        data_flow(g, facts)
        g.save(f"data-flow{suffix}")

        g = Drawing(
            1200,
            562,
            theme,
            "LLM gán, người gán lại",
            "Nhãn của LLM so với nhãn của hai người trên 500 câu.",
        )
        kappa = [notes["kappa"]["llm_person1"], notes["kappa"]["llm_person2"]]
        label_flow(g, [notes["llm_vs_person1"], notes["llm_vs_person2"]], kappa)
        g.save(f"label-flow{suffix}")


if __name__ == "__main__":
    main()
