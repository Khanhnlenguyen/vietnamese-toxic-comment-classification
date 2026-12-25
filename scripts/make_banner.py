"""Vẽ banner động ``docs/images/banner.svg`` cho README.

Bốn tờ bài lần lượt bay lên bàn: câu được viết ra, bút đỏ khoanh từ độc hại, ghi điểm, rồi con dấu
đóng xuống. Điểm, từ bị khoanh và nhãn đều lấy từ mô hình thật. Tất cả là CSS trong một tệp SVG nên
chạy được ngay trên GitHub; người chọn giảm chuyển động sẽ thấy tờ đầu tiên đã chấm xong.

Chạy: ``python scripts/make_banner.py`` (cần ``fonttools`` và ``brotli``).
"""

from __future__ import annotations

import base64
import io
import itertools
import math
import random
from html import escape

from fontTools import subset
from fontTools.ttLib import TTFont

from facts import vn
from vitoxic.config import ROOT
from vitoxic.inference import ToxicClassifier

FONTS = ROOT / "web" / "fonts"
W, H = 1600, 760
SHEET = 5.0  # giây cho mỗi tờ bài
SHEETS = [
    # câu, lời phê, con dấu
    ("App này ngu vl, bug hoài", "Có lời xúc phạm.", "bad"),
    ("đồ n.g.u, app như cc", "Viết né vẫn nhận ra.", "caught"),
    ("Vay nhanh lãi thấp, ib zalo", "Giống quảng cáo.", "spam"),
    ("Giao diện đẹp, học rất vui", "Lời lẽ sạch sẽ.", "good"),
]
TOTAL = SHEET * len(SHEETS)
PAPER, INK, PEN, TEXT = "#ffffff", "#1c4e80", "#d62728", "#1f2328"
THEME = {"paper": PAPER, "ink": INK, "pen": PEN, "text": TEXT, "muted": "#57606a", "line": "#d5dbe1",
         "ly": "#e6eff7", "major": "#c5d9ea"}  # fmt: skip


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


class Track:
    """Gom keyframes theo giây rồi đổi sang phần trăm của cả vòng lặp."""

    def __init__(self):
        self.css: list[str] = []
        self.n = 0

    def add(self, frames: list[tuple[float, str]], ease="linear", base="") -> str:
        """Trả về tên lớp CSS. Ngoài các mốc đã cho, trạng thái đầu và cuối được giữ nguyên."""
        self.n += 1
        name = f"k{self.n}"
        frames = sorted(frames)
        if frames[0][0] > 0:
            frames.insert(0, (0.0, frames[0][1]))
        if frames[-1][0] < TOTAL:
            frames.append((TOTAL, frames[-1][1]))
        body = "".join(f"{100 * t / TOTAL:.3f}%{{{rule}}}" for t, rule in frames)
        self.css.append(
            f"@keyframes {name}{{{body}}}.{name}{{animation:{name} {TOTAL}s {ease} infinite;{base}}}"
        )
        return name


class Hand:
    """Đo bề rộng chữ viết tay để biết từ cần khoanh nằm ở đâu."""

    def __init__(self):
        font = TTFont(FONTS / "playwrite-vn.woff2")
        self.map, self.adv, self.em = font.getBestCmap(), font["hmtx"], font["head"].unitsPerEm

    def width(self, text: str, size: float) -> float:
        return (
            sum(self.adv[self.map[ord(c)]][0] for c in text if ord(c) in self.map) * size / self.em
        )


def loop_points(x, y, w, h, seed, n=22):
    """Vòng khoanh tay hơi lệch, đi quá điểm đầu một chút."""
    rng = random.Random(seed)
    start, wobble = -2.3 + rng.random() * 0.3, 0.03 + rng.random() * 0.02
    out = []
    for i in range(n + 1):
        a = start + i / n * (2 * math.pi + 0.7)
        k = 1 + math.sin(a * 2 + start) * wobble + i / n * 0.08
        out.append(
            (x + w / 2 + math.cos(a) * (w / 2 + 18) * k, y + h / 2 + math.sin(a) * (h / 2) * k)
        )
    return out


def line_path(points) -> str:
    return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)


def length(points) -> float:
    return sum(math.dist(a, b) for a, b in itertools.pairwise(points))


def backdrop(g: Drawing, rng: random.Random) -> None:
    g.add('<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#12524a"/>'
          '<stop offset=".45" stop-color="#0d2f2b"/><stop offset="1" stop-color="#101d2b"/></linearGradient>'
          '<radialGradient id="gl1"><stop stop-color="#22c9a5" stop-opacity=".55"/><stop offset="1" stop-color="#22c9a5" stop-opacity="0"/></radialGradient>'
          '<radialGradient id="gl2"><stop stop-color="#ff5d4d" stop-opacity=".6"/><stop offset="1" stop-color="#ff5d4d" stop-opacity="0"/></radialGradient>'
          '<radialGradient id="gl3"><stop stop-color="#2f8fd0" stop-opacity=".5"/><stop offset="1" stop-color="#2f8fd0" stop-opacity="0"/></radialGradient>'
          '<linearGradient id="hot" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#ffb072"/><stop offset="1" stop-color="#ff4d5e"/></linearGradient>'
          '<linearGradient id="body" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#ff6f80"/><stop offset=".45" stop-color="#e02643"/><stop offset="1" stop-color="#96122a"/></linearGradient>'
          '<linearGradient id="cap" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#4a90c8"/><stop offset=".5" stop-color="#1c4e80"/><stop offset="1" stop-color="#0e2c4a"/></linearGradient>'
          '<linearGradient id="gold" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#ffe9a8"/><stop offset="1" stop-color="#c98b1d"/></linearGradient>'
          f'<clipPath id="all"><rect width="{W}" height="{H}" rx="26"/></clipPath>'
          '<filter id="soft" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="16"/></filter>'
          '<filter id="hide" x="-20%" y="-60%" width="140%" height="220%"><feGaussianBlur stdDeviation="7"/></filter>'
          f'<pattern id="p" width="48" height="48" patternUnits="userSpaceOnUse"><path d="M12 0V48M24 0V48M36 0V48M0 12H48M0 24H48M0 36H48" stroke="{g.c["ly"]}"/>'
          f'<path d="M0 0V48M0 0H48" stroke="{g.c["major"]}"/></pattern>'
          '<pattern id="chalk" width="64" height="64" patternUnits="userSpaceOnUse"><path d="M0 0V64M0 0H64" stroke="#fff" stroke-opacity=".055"/></pattern></defs>')  # fmt: skip
    g.add(f'<rect width="{W}" height="{H}" fill="url(#bg)"/>')
    g.css += (
        "@keyframes d1{50%{transform:translate(70px,40px) scale(1.15)}}@keyframes d2{50%{transform:translate(-90px,-50px) scale(1.2)}}"
        ".g1{animation:d1 11s ease-in-out infinite}.g2{animation:d2 13s ease-in-out infinite}"
        "@keyframes up{0%{transform:translateY(40px);opacity:0}12%{opacity:var(--o)}85%{opacity:var(--o)}100%{transform:translateY(-190px);opacity:0}}"
        "@keyframes bob{50%{transform:translateY(-14px) rotate(2deg)}}"
    )
    g.add('<circle class="g1" cx="80" cy="60" r="420" fill="url(#gl1)"/><circle class="g2" cx="1500" cy="700" r="460" fill="url(#gl2)"/>'
          '<circle class="g1" cx="980" cy="60" r="360" fill="url(#gl3)"/>'
          f'<rect width="{W}" height="{H}" fill="url(#chalk)"/>')  # fmt: skip
    # Bụi phấn bay lên.
    for _ in range(26):
        x, y, r = rng.uniform(0, W), rng.uniform(180, H), rng.uniform(1.2, 3.4)
        dur, wait = rng.uniform(6, 13), rng.uniform(0, 13)
        g.add(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r:.1f}" fill="#fff" style="--o:{rng.uniform(0.25, 0.7):.2f};'
              f'animation:up {dur:.1f}s linear -{wait:.1f}s infinite" opacity=".35"/>')  # fmt: skip


def bubbles(g: Drawing) -> None:
    """Bong bóng bình luận trôi phía sau; phần độc hại đã được làm mờ."""
    items = [
        (738, 92, 326, 0.92, "#eafff8", "Hay quá, hóng phần sau!", None, 7.5),
        (1268, 34, 300, 0.96, "#ffe3e6", "Thứ rác rưởi, cút đi", "Thứ ", 8.8),
        (706, 632, 290, 0.9, "#e6efff", "Sub kênh mình nha", None, 9.6),
        (1330, 652, 300, 0.96, "#fff0df", "đm vcl, trả tiền đây", "", 7.9),
    ]
    for k, (x, y, w, scale, fill, text, keep, dur) in enumerate(items):
        g.add(
            f'<g transform="translate({x} {y}) scale({scale})"><g style="animation:bob {dur}s ease-in-out -{k * 1.7:.1f}s infinite;transform-box:fill-box;transform-origin:50% 50%">'
        )
        g.add(
            f'<path d="M26 0H{w - 26}q26 0 26 26v22q0 26 -26 26H70l-26 24l2 -24H26q-26 0 -26 -26V26Q0 0 26 0Z" fill="{fill}" opacity=".93"/>'
        )
        if keep is None:
            g.text(26, 46, text, 22, "#1c3b36", 600)
        else:
            g.text(26, 46, keep, 22, "#1c3b36", 600)
            off = 26 + 11.8 * len(keep)
            g.add('<g filter="url(#hide)">')
            g.text(off, 46, text[len(keep) :], 22, "#b3162f", 600)
            g.add("</g>")
        g.add("</g></g>")


def title(g: Drawing, facts: list[str]) -> None:
    g.css += (
        "@keyframes pop{0%,100%{transform:rotate(-3deg)}50%{transform:rotate(-1.4deg) translateY(-6px)}}"
        "@keyframes pop2{0%,100%{transform:rotate(-3deg)}50%{transform:rotate(-4deg) translateY(5px)}}"
        ".w1{animation:pop 5.2s ease-in-out infinite;transform-origin:300px 200px}"
        ".w2{animation:pop2 6s ease-in-out infinite;transform-origin:300px 320px}"
        "@keyframes sw{0%,6%{stroke-dashoffset:100}22%,88%{stroke-dashoffset:0}100%{stroke-dashoffset:-100}}"
        ".sw{stroke-dasharray:100;animation:sw 6s ease-in-out infinite}"
    )
    for cls, x, y, word, fill, size in (
        ("w1", 66, 228, "Chấm", "url(#hot)", 158),
        ("w2", 66, 366, "bình luận", "#ffffff", 128),
    ):
        g.add(f'<g class="{cls}">')
        for stroke, width in (("#06201d", 30), (fill, 0)):
            extra = (
                f'stroke="{stroke}" stroke-width="{width}" stroke-linejoin="round" letter-spacing="-5"'
                if width
                else 'letter-spacing="-5"'
            )
            g.text(x, y, word, size, "#06201d" if width else fill, 800, extra=extra)
        g.add("</g>")
    g.add(
        '<path class="sw" pathLength="100" d="M84 412C240 392 470 384 640 392C520 398 380 410 300 424" fill="none" stroke="#ff5a68" stroke-width="9" stroke-linecap="round"/>'
    )
    g.text(72, 492, "Đọc bình luận tiếng Việt,", 36, "#ffffff", 600)
    g.text(72, 538, "gạch chân đúng lời độc hại", 36, "#ffffff", 600)
    x, y = 72, 580
    for label in facts:
        w = 38 + 11.4 * len(label)
        if x + w > 690:
            x, y = 72, y + 58
        g.add(
            f'<rect x="{x}" y="{y}" width="{w:.0f}" height="44" rx="22" fill="#fff" fill-opacity=".13" stroke="#fff" stroke-opacity=".32"/>'
        )
        g.text(x + w / 2, y + 29, label, 20, "#eafff8", 600, "middle")
        x += w + 12


def pen_shape() -> str:
    """Bút đỏ có đầu ngòi ở gốc tọa độ, thân hướng lên phải."""
    return ('<g transform="rotate(-46)"><g transform="translate(0 0)">'
            '<path d="M0 0L34 -11V11Z" fill="#ffe3c2"/><path d="M0 0L13 -4.2V4.2Z" fill="#8d1126"/>'
            '<path d="M34 -15H214V15H34Z" fill="url(#body)"/><path d="M34 -15h9v30h-9zM206 -17h12v34h-12z" fill="url(#gold)"/>'
            '<path d="M218 -17H318q14 0 14 17t-14 17H218Z" fill="url(#cap)"/>'
            '<path d="M232 -20h76q7 0 7 5t-7 5h-76z" fill="url(#gold)"/>'
            '<path d="M44 -8H204" stroke="#fff" stroke-opacity=".5" stroke-width="3.4" stroke-linecap="round"/></g></g>')  # fmt: skip


def stamp(g: Drawing, kind: str) -> None:
    if kind == "good":
        petal = "M0 0C-23 -16 -21 -48 0 -53C21 -48 23 -16 0 0Z"
        g.add('<g transform="translate(0 -14)">')
        for a in range(0, 360, 72):
            g.add(
                f'<path d="{petal}" transform="rotate({a})" fill="{PEN}" stroke="{PAPER}" stroke-width="3"/>'
            )
        g.add('<circle r="15" fill="#ffc93c"/></g>')
        g.text(0, 74, "Bé ngoan", 30, "pen", anchor="middle", hand=True)
        return
    word, color, w = {"bad": ("Mời phụ huynh", PEN, 322), "caught": ("Bắt được rồi", "#c4540f", 276),
                      "spam": ("Spam", "#1f6fd0", 176)}[kind]  # fmt: skip
    g.add(f'<rect x="{-w / 2}" y="-48" width="{w}" height="96" rx="9" fill="{PAPER}" fill-opacity=".6" stroke="{color}" stroke-width="6"/>'
          f'<rect x="{-w / 2 + 11}" y="-37" width="{w - 22}" height="74" rx="4" fill="none" stroke="{color}" stroke-width="2.4"/>')  # fmt: skip
    g.text(0, 12, word, 32, color, anchor="middle", hand=True)


def sheets(g: Drawing, clf: ToxicClassifier, rng: random.Random) -> None:
    track, hand = Track(), Hand()
    cx, cy, w, h = 1146, 384, 760, 440
    x0, y0, head, size = -w / 2, -h / 2, 142, 44
    pen_frames: list[tuple[float, str]] = []
    away = "transform:translate(1640px,-60px);opacity:0"

    for k, (sentence, remark, kind) in enumerate(SHEETS):
        r = clf.predict(sentence)
        t0 = SHEET * k
        tilt = [3, -2, 4, 1.5][k]
        home = f"transform:translate(0px,0px) rotate({tilt}deg);opacity:1"
        off = "transform:translate(560px,430px) rotate(26deg);opacity:0"
        gone = "transform:translate(-160px,-620px) rotate(-19deg);opacity:0"
        slam = t0 + 3.25
        fly = [
            (t0 + 0.22, home), (slam, home),
            (slam + 0.06, f"transform:translate(3px,7px) rotate({tilt + 0.9}deg);opacity:1"),
            (slam + 0.14, f"transform:translate(-3px,-3px) rotate({tilt - 0.6}deg);opacity:1"),
            (slam + 0.24, home), (t0 + 4.62, home), (t0 + 5.0, gone),
        ]  # fmt: skip
        # Tờ sau bay vào khi tờ trước còn đang bay đi, nên mặt bàn không lúc nào trống.
        if k:
            fly = [(t0 - 0.38, off), *fly]
        else:
            half = f"transform:translate(210px,160px) rotate({tilt + 9}deg);opacity:.75"
            fly = [(0, half), *fly, (5.01, off), (TOTAL - 0.38, off), (TOTAL, half)]
        sheet = track.add(fly, "cubic-bezier(.3,.7,.3,1)")
        g.add(
            f'<g transform="translate({cx} {cy})"><g class="{sheet}" style="opacity:{1 if k == 0 else 0};transform:rotate({tilt}deg)">'
        )
        g.add(f'<rect x="{x0 + 14}" y="{y0 + 26}" width="{w}" height="{h}" rx="10" fill="#03110f" opacity=".5" filter="url(#soft)"/>'
              f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="8" fill="{PAPER}"/>'
              f'<rect x="{x0}" y="{y0 + head}" width="{w}" height="{h - head}" fill="url(#p)"/>'
              f'<path d="M{x0} {y0 + head}H{-x0}M{x0 + 214} {y0}V{y0 + head}" stroke="{g.c["major"]}" stroke-width="2"/>'
              f'<path d="M{x0 + 68} {y0 + head}V{-y0}" stroke="#ef9aa6" stroke-width="2.5"/>')  # fmt: skip
        g.text(x0 + 26, y0 + 34, "Điểm", 20, "muted", 600)
        g.text(x0 + 236, y0 + 34, "Lời phê", 20, "muted", 600)

        def reveal(x, y, width, height, start, dur, tag, t0=t0):
            """Khung cắt mở dần từ trái sang, như đang viết."""
            cls = track.add([(max(0, start), "transform:scaleX(0)"), (start + dur, "transform:scaleX(1)"),
                             (t0 + 4.99, "transform:scaleX(1)"), (t0 + 5.0, "transform:scaleX(0)" if t0 + 5 < TOTAL else "transform:scaleX(1)")], "linear",
                            f"transform-origin:{x}px 0px")  # fmt: skip
            g.add(
                f'<clipPath id="{tag}"><rect class="{cls}" x="{x}" y="{y}" width="{width}" height="{height}"/></clipPath>'
            )

        line_y = y0 + head + 122
        text_x = x0 + 96
        wide = hand.width(sentence, size)
        reveal(text_x - 6, line_y - 70, wide + 24, 120, t0 + 0.6, 1.15, f"a{k}")
        g.add(f'<g clip-path="url(#a{k})">')
        g.text(text_x, line_y, sentence, size, "ink", hand=True)
        g.add("</g>")

        # Các cụm bị gạch lấy từ mô hình; câu sạch được đánh dấu đúng, câu spam được gạch dưới.
        spans = []
        for t in r.tokens:
            if t.flagged and any(c.isalnum() for c in t.text):
                if spans and t.start <= spans[-1][1] + 1:
                    spans[-1][1] = t.end
                else:
                    spans.append([t.start, t.end])
        strokes = []
        for i, (a, b) in enumerate(spans[:2]):
            sx = text_x + hand.width(sentence[:a], size)
            strokes.append(
                loop_points(sx, line_y - 56, hand.width(sentence[a:b].strip(), size), 84, k * 7 + i)
            )
        if not strokes and kind == "good":
            bx = text_x + 40
            strokes = [
                [
                    (bx, line_y + 78),
                    (bx + 28, line_y + 112),
                    (bx + 44, line_y + 92),
                    (bx + 112, line_y + 30),
                ]
            ]
        elif not strokes:
            strokes = [
                [(text_x + wide * i / 80, line_y + 32 + 5 * math.sin(i * 0.95)) for i in range(81)]
            ]
        begin, budget = t0 + 1.95, 0.82
        total = sum(map(length, strokes))
        at = begin
        for points in strokes:
            dur = budget * length(points) / total
            cls = track.add([(at, "stroke-dashoffset:100"), (at + dur, "stroke-dashoffset:0"), (t0 + 4.99, "stroke-dashoffset:0"),
                             (t0 + 5.0, "stroke-dashoffset:100" if t0 + 5 < TOTAL else "stroke-dashoffset:0")])  # fmt: skip
            g.add(f'<path class="{cls}" d="{line_path(points)}" pathLength="100" stroke-dasharray="100 101" fill="none" '
                  f'stroke="{PEN}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>')  # fmt: skip
            done = 0.0
            for i, p in enumerate(points):
                if i:
                    done += math.dist(points[i - 1], p)
                pen_frames.append((at + dur * done / length(points), place(p, tilt, cx, cy)))
            at += dur
        score = vn(10 * (1 - r.toxicity), 1)
        reveal(x0 + 20, y0 + 38, 188, 104, t0 + 2.85, 0.34, f"b{k}")
        g.add(f'<g clip-path="url(#b{k})">')
        g.text(x0 + 32, y0 + 122, score, 54, "pen", hand=True)
        g.add("</g>")
        reveal(x0 + 230, y0 + 40, 440, 90, t0 + 2.95, 0.42, f"c{k}")
        g.add(f'<g clip-path="url(#c{k})">')
        g.text(x0 + 238, y0 + 100, remark, 32, "pen", hand=True)
        g.add("</g>")
        for t, p in (
            (2.85, (x0 + 40, y0 + 96)),
            (3.0, (x0 + 90, y0 + 70)),
            (3.12, (x0 + 150, y0 + 108)),
        ):
            pen_frames.append((t0 + t, place(p, tilt, cx, cy)))
        pen_frames += [(t0 + 1.4, away), (t0 + 3.5, away)]

        # Con dấu rơi xuống, làm tờ giấy nảy lên và bắn mực ra xung quanh.
        sx, sy = -x0 - 178, -y0 - (106 if kind == "good" else 74)
        turn = {"bad": -8, "caught": -6, "spam": -10, "good": 8}[kind]
        hidden = f"transform:scale(3) rotate({turn * 2}deg);opacity:0"
        shown = f"transform:scale(1) rotate({turn}deg);opacity:1"
        cls = track.add([(slam - 0.22, hidden), (slam, shown), (slam + 0.05, f"transform:scale(.93) rotate({turn}deg);opacity:1"),
                         (slam + 0.16, shown), (t0 + 4.99, shown), (t0 + 5.0, hidden if t0 + 5 < TOTAL else shown)], "ease-in")  # fmt: skip
        g.add(
            f'<g transform="translate({sx} {sy})"><g class="{cls}" style="transform:rotate({turn}deg)">'
        )
        stamp(g, kind)
        g.add("</g></g>")
        colors = {
            "good": ["#ff8fa0", "#ffc93c", PEN],
            "spam": ["#4b97ee"],
            "caught": ["#e07b2c"],
            "bad": [PEN],
        }[kind]
        for i in range(16):
            a = 2 * math.pi * i / 16 + rng.uniform(-0.15, 0.15)
            near, far = 60, rng.uniform(130, 210)
            fall = 130 if kind == "good" else 0
            cls = track.add([
                (slam, f"transform:translate({math.cos(a) * near:.0f}px,{math.sin(a) * near * 0.6:.0f}px);opacity:0"),
                (slam + 0.05, f"transform:translate({math.cos(a) * near:.0f}px,{math.sin(a) * near * 0.6:.0f}px);opacity:1"),
                (slam + 0.9, f"transform:translate({math.cos(a) * far:.0f}px,{math.sin(a) * far * 0.7 + fall:.0f}px);opacity:0"),
            ], "cubic-bezier(.1,.7,.3,1)")  # fmt: skip
            shape = (
                '<path d="M0 0C-7 -5 -6 -15 0 -17C6 -15 7 -5 0 0Z"'
                if kind == "good"
                else f'<circle r="{rng.uniform(3, 7):.1f}"'
            )
            g.add(f'<g transform="translate({sx} {sy})"><g class="{cls}" opacity="0">{shape} fill="{colors[i % len(colors)]}" '
                  f'transform="rotate({i * 40})"/></g></g>')  # fmt: skip
        g.add("</g></g>")

    pen_frames.sort()
    cls = track.add(pen_frames)
    g.add(
        f'<g class="{cls}" opacity="0"><g transform="translate(26 34)" opacity=".35" filter="url(#soft)"><path d="M0 0L220 -228" stroke="#000" stroke-width="26"/></g>{pen_shape()}</g>'
    )
    g.css += "".join(track.css)


def place(p, tilt, cx, cy) -> str:
    a = math.radians(tilt)
    x, y = (
        p[0] * math.cos(a) - p[1] * math.sin(a) + cx,
        p[0] * math.sin(a) + p[1] * math.cos(a) + cy,
    )
    return f"transform:translate({x:.1f}px,{y:.1f}px);opacity:1"


def main() -> None:
    clf = ToxicClassifier.load()
    rng = random.Random(4)
    g = Drawing(
        W,
        H,
        THEME,
        "Chấm bình luận",
        "Bút đỏ chấm từng bình luận tiếng Việt, khoanh lời độc hại, ghi điểm rồi đóng dấu.",
    )
    backdrop(g, rng)
    bubbles(g)
    title(g, ["ViSoBERT dạy CNN", "Chạy trong trình duyệt", "Tiện ích Chrome", "Không gửi dữ liệu"])
    sheets(g, clf, rng)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        f'aria-labelledby="t d"><title id="t">{g.title}</title><desc id="d">{g.desc}</desc><style>{g.fonts()}{g.css}'
        "@media (prefers-reduced-motion:reduce){*{animation:none!important}}</style>"
        f'<g clip-path="url(#all)">{"".join(g.parts)}</g></svg>'
    )
    path = ROOT / "docs" / "images" / "banner.svg"
    path.write_text(svg, encoding="utf-8")
    print(f"{path.relative_to(ROOT)}: {len(svg.encode()) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
