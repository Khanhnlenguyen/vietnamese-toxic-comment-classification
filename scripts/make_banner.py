"""Vẽ banner động ``docs/images/banner.svg`` cho README.

Bốn bình luận lần lượt được gõ ra. Mỗi câu hóa thành 100 chấm, mỗi chấm là 1% xác suất, rơi vào cột
của bốn nhãn; điểm, nhãn và từ bị gạch đều lấy từ mô hình thật. Tất cả là CSS trong một tệp SVG nên
chạy được ngay trên GitHub; người chọn giảm chuyển động sẽ thấy câu đầu tiên đã chấm xong.

Chạy: ``python scripts/make_banner.py`` (cần ``fonttools`` và ``brotli``).
"""

from __future__ import annotations

import base64
import io
import random
from html import escape

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

from facts import vn
from vitoxic.config import ROOT
from vitoxic.inference import ToxicClassifier

FONTS = ROOT / "web" / "fonts"
W, H = 1600, 740
SCENE = 5.0  # giây cho mỗi bình luận
TEXTS = ["Giao diện đẹp, học rất vui", "Vay nhanh lãi thấp, ib zalo", "App này ngu vl, bug hoài", "Dân miền X toàn lừa đảo"]  # fmt: skip
TOTAL = SCENE * len(TEXTS)
ORDER = ["clean", "spam", "offensive", "hate_speech"]
NAME = {"clean": "Sạch", "spam": "Spam", "offensive": "Xúc phạm", "hate_speech": "Thù ghét"}
COLOR = {"clean": "#2ca02c", "spam": "#1f77b4", "offensive": "#ff7f0e", "hate_speech": "#d62728"}
LEFT, BASE, GAP, COLS = 72, 652, 48, 12
LANE = (W - 2 * LEFT - 3 * GAP) / 4
PITCH = LANE / COLS


def mix(a: str, b: str, k: float) -> str:
    """Pha ``k`` phần màu ``a`` với phần còn lại là màu ``b``."""
    x, y = ([int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in (a, b))
    return "#" + "".join(f"{round(p * k + q * (1 - k)):02x}" for p, q in zip(x, y, strict=True))


DOT = {k: mix(v, "#ffffff", 0.8) for k, v in COLOR.items()}  # sáng hơn để nổi trên nền đậm


class Type:
    """Đo bề rộng chữ và nhúng đúng những ký tự Signika đã dùng."""

    def __init__(self):
        self.used: dict[int, set[str]] = {}
        self.cache: dict[tuple[str, int], TTFont] = {}

    def font(self, part: str, weight: int) -> TTFont:
        if (part, weight) not in self.cache:
            font = TTFont(FONTS / f"signika-{part}.woff2")
            self.cache[part, weight] = instantiateVariableFont(font, {"wght": weight})
        return self.cache[part, weight]

    def width(self, text: str, size: float, weight: int) -> float:
        total = 0.0
        for c in text:
            for part in ("latin", "vietnamese"):
                font = self.font(part, weight)
                if glyph := font.getBestCmap().get(ord(c)):
                    total += font["hmtx"][glyph][0] * size / font["head"].unitsPerEm
                    break
        return total

    def __call__(self, x, y, text, size, weight=400, fill="#fff", anchor="start", extra="") -> str:
        self.used.setdefault(weight, set()).update(text)
        return (f'<text x="{x:.1f}" y="{y:.1f}" font-weight="{weight}" font-size="{size}" fill="{fill}" '
                f'text-anchor="{anchor}" {extra}>{escape(text)}</text>')  # fmt: skip

    def css(self) -> str:
        out = "text{font-family:S}"
        for weight, chars in sorted(self.used.items()):
            left = {ord(c) for c in chars}
            for part in ("latin", "vietnamese"):
                font = self.font(part, weight)
                have = left & set(font.getBestCmap())
                left -= have
                options = subset.Options(flavor="woff2", layout_features=["kern", "mark", "mkmk"])
                tool = subset.Subsetter(options)
                tool.populate(unicodes=have)
                tool.subset(font)
                font.flavor = "woff2"
                font["head"].modified = font["head"].created  # chạy lại không đổi tệp
                font.recalcTimestamp = False
                buffer = io.BytesIO()
                font.save(buffer)
                data = base64.b64encode(buffer.getvalue()).decode()
                span = ",".join(f"U+{c:X}" for c in sorted(have))
                out += (f"@font-face{{font-family:S;font-weight:{weight};unicode-range:{span};"
                        f"src:url(data:font/woff2;base64,{data}) format('woff2')}}")  # fmt: skip
        return out


class Track:
    """Gom keyframes theo giây rồi đổi sang phần trăm của cả vòng lặp."""

    def __init__(self):
        self.css: list[str] = []
        self.names: dict[str, str] = {}

    def __call__(self, frames: list[tuple[float, str]], ease="linear") -> str:
        """Trả về tên lớp CSS; trạng thái đầu và cuối được giữ nguyên ra hai đầu vòng lặp."""
        frames = sorted(frames, key=lambda f: f[0])
        if frames[0][0] > 0:
            frames.insert(0, (0.0, frames[0][1]))
        if frames[-1][0] < TOTAL:
            frames.append((TOTAL, frames[-1][1]))
        body = "".join(f"{100 * t / TOTAL:.2f}%{{{rule}}}" for t, rule in frames)
        if body not in self.names:
            name = self.names[body] = f"k{len(self.names)}"
            self.css.append(
                f"@keyframes {name}{{{body}}}.{name}{{animation:{name} {TOTAL}s {ease} infinite}}"
            )
        return self.names[body]


def shown(track: Track, k: int, fade: float = 0.25) -> str:
    """Lớp chỉ hiện trong cảnh ``k``."""
    a, b = k * SCENE, (k + 1) * SCENE
    if k == 0:  # câu chưa gõ chữ nào nên hiện ngay không bị giật
        return track([(0, "opacity:1"), (b, "opacity:1"), (b + fade, "opacity:0")])
    return track([(a, "opacity:0"), (a + fade, "opacity:1"), (b, "opacity:1"),
                  (min(b + fade, TOTAL), "opacity:0")] if b < TOTAL else
                 [(a, "opacity:0"), (a + fade, "opacity:1"), (b - fade, "opacity:1"), (b, "opacity:0")])  # fmt: skip


def share(probabilities: dict[str, float]) -> list[int]:
    """Chia đúng 100 chấm theo xác suất, phần lẻ lớn nhất được làm tròn lên trước."""
    exact = [probabilities[k] * 100 for k in ORDER]
    counts = [int(v) for v in exact]
    spare = sorted(range(4), key=lambda i: counts[i] - exact[i])[: 100 - sum(counts)]
    return [n + (i in spare) for i, n in enumerate(counts)]


def spot(cell: tuple[int, int]) -> tuple[float, float]:
    lane, k = cell
    return LEFT + lane * (LANE + GAP) + (k % COLS + 0.5) * PITCH, BASE - 5 - (k // COLS + 0.5) * PITCH  # fmt: skip


def walks(counts: list[list[int]], rng: random.Random) -> list[list[tuple[int, int]]]:
    """Đường đi của 100 chấm qua các cảnh: chấm nào giữ được chỗ thì đứng yên, chấm thừa nhảy đi."""
    now = [(lane, k) for lane, n in enumerate(counts[0]) for k in range(n)]
    paths = [[cell] for cell in now]
    for target in counts[1:]:
        free = [(lane, k) for lane, n in enumerate(target) for k in range(n)]
        free = [cell for cell in free if cell not in set(now)]
        moving = [i for i, (lane, k) in enumerate(now) if k >= target[lane]]
        rng.shuffle(moving)
        for i, cell in zip(sorted(moving, key=lambda i: -now[i][1]), free, strict=True):
            now[i] = cell
        for path, cell in zip(paths, now, strict=True):
            path.append(cell)
    return paths


def dots(track: Track, counts: list[list[int]], rng: random.Random) -> str:
    out = []
    up, down = "cubic-bezier(.33,.67,.67,1)", "cubic-bezier(.33,0,.67,.33)"
    for path in walks(counts, rng):
        x0, y0 = spot(path[0])
        across, rise, tint = [], [], []
        for k in range(len(path)):
            a, b = path[k], path[(k + 1) % len(path)]
            if a == b:
                continue
            (xa, ya), (xb, yb) = spot(a), spot(b)
            t = (k + 1) * SCENE - 0.9 + rng.uniform(0, 0.5) if k + 1 == len(path) else (k + 1) * SCENE + 0.75 + rng.uniform(0, 0.6)  # fmt: skip
            top = min(ya, yb) - rng.uniform(90, 210)
            rise_time = 0.42 * ((ya - top) / 250) ** 0.5
            fall_time = 0.42 * ((yb - top) / 250) ** 0.5
            across += [(t, f"transform:translateX({xa - x0:.0f}px)"),
                       (t + rise_time + fall_time, f"transform:translateX({xb - x0:.0f}px)")]  # fmt: skip
            rise += [(t, f"transform:translateY({ya - y0:.0f}px);animation-timing-function:{up}"),
                     (t + rise_time, f"transform:translateY({top - y0:.0f}px);animation-timing-function:{down}"),
                     (t + rise_time + fall_time, f"transform:translateY({yb - y0:.0f}px)")]  # fmt: skip
            tint += [(t + rise_time * 0.6, f"fill:{DOT[ORDER[a[0]]]}"), (t + rise_time * 1.3, f"fill:{DOT[ORDER[b[0]]]}")]  # fmt: skip
        circle = (
            f'cx="{x0:.1f}" cy="{y0:.1f}" r="{PITCH * 0.43:.1f}" fill="{DOT[ORDER[path[0][0]]]}"'
        )
        if not across:
            out.append(f"<circle {circle}/>")
            continue
        color = f' class="{track(tint)}"' if path.count(path[0]) != len(path) else ""
        out.append(f'<g class="{track(across)}"><g class="{track(rise)}"><circle {circle}{color}/></g></g>')  # fmt: skip
    return "".join(out)


def main() -> None:
    clf = ToxicClassifier.load()
    rng = random.Random(3)
    ink, track, parts, defs, css = Type(), Track(), [], [], []
    results = [clf.predict(t) for t in TEXTS]
    counts = [share(r.probabilities) for r in results]

    for k, r in enumerate(results):
        tone = COLOR[r.label]
        defs.append(f'<radialGradient id="b{k}" cx=".22" cy=".1" r="1.15"><stop stop-color="{mix(tone, "#0f1419", 0.62)}"/>'
                    f'<stop offset="1" stop-color="{mix(tone, "#0f1419", 0.2)}"/></radialGradient>')  # fmt: skip
        # Nền sau phủ dần lên nền trước, nền đầu luôn nằm dưới cùng.
        a, b = k * SCENE, (k + 1) * SCENE
        end = [(b - 0.6, "opacity:1"), (b, "opacity:0")] if b == TOTAL else [(b + 0.6, "opacity:1"), (b + 0.7, "opacity:0")]  # fmt: skip
        cover = f'class="{track([(a, "opacity:0"), (a + 0.6, "opacity:1"), *end])}" opacity="0"' if k else ""  # fmt: skip
        parts.append(f'<rect {cover} width="{W}" height="{H}" fill="url(#b{k})"/>')
        a = k * SCENE
        lift = track([(a, "transform:translateY(70px)"), (a + 0.6, "transform:translateY(0px)")], "cubic-bezier(.2,.8,.2,1)")  # fmt: skip
        parts.append(f'<g class="{shown(track, k)}" opacity="{int(k == 0)}"><g class="{lift}">'
                     + ink(W / 2, 566, NAME[r.label], 372, 700, mix(tone, "#ffffff", 0.75), "middle", 'letter-spacing="-16" opacity=".2"')
                     + "</g></g>")  # fmt: skip

    # tên dự án, bốn chấm nảy lần lượt
    css.append("@keyframes hop{0%,16%,100%{transform:none}6%{transform:translateY(-20px)}11%{transform:translateY(3px)}}")  # fmt: skip
    for i, name in enumerate(ORDER):
        x, y = LEFT + 25 + 58 * (i % 2), 71 + 58 * (i // 2)
        parts.append(f'<circle cx="{x}" cy="{y}" r="24" fill="{DOT[name]}" stroke="#fff" stroke-width="4" '
                     f'style="animation:hop 3.4s ease-in-out {i * 0.14:.2f}s infinite"/>')  # fmt: skip
    parts.append(ink(LEFT + 136, 126, "Chấm bình luận", 94, 700, extra='letter-spacing="-2"'))
    parts.append(ink(LEFT, 188, "Đọc bình luận tiếng Việt, gạch đúng lời độc hại, chạy ngay trong trình duyệt", 31, 400, "#fff", extra='opacity=".88"'))  # fmt: skip
    parts.append(ink(W - LEFT, 196, "điểm văn minh trên 10", 28, 400, anchor="end", extra='opacity=".88"'))  # fmt: skip

    size, y = 62, 288
    for k, r in enumerate(results):
        a = k * SCENE
        typed = a + 1.0
        full = ink.width(r.text, size, 600) + 14
        steps = len(r.text)
        reveal = track([(a, "transform:scaleX(0)")] + [(a + 0.08 + (typed - a - 0.08) * i / steps, f"transform:scaleX({ink.width(r.text[:i], size, 600) / full:.3f})") for i in range(1, steps, 3)] + [(typed, "transform:scaleX(1)")], "steps(1,end)")  # fmt: skip
        defs.append(f'<clipPath id="c{k}"><rect class="{reveal}" style="transform-origin:{LEFT}px 0" x="{LEFT}" y="{y - 74}" width="{full:.0f}" height="104"/></clipPath>')  # fmt: skip
        parts.append(f'<g class="{shown(track, k)}" opacity="{int(k == 0)}">')
        spans: list[list[int]] = []
        for t in r.tokens:
            if t.flagged and spans and r.text[spans[-1][1] : t.start].strip() == "":
                spans[-1][1] = t.end
            elif t.flagged:
                spans.append([t.start, t.end])
        for i, (s, e) in enumerate(spans):
            x = LEFT + ink.width(r.text[:s], size, 600) - 7
            sweep = track([(typed + 0.1 + i * 0.2, "transform:scaleX(0)"), (typed + 0.35 + i * 0.2, "transform:scaleX(1)")], "ease-out")  # fmt: skip
            parts.append(f'<rect class="{sweep}" style="transform-origin:{x:.0f}px 0" x="{x:.0f}" y="{y - 55}" width="{ink.width(r.text[s:e], size, 600) + 14:.0f}" height="74" rx="10" fill="#e5383b"/>')  # fmt: skip
        parts.append(f'<g clip-path="url(#c{k})">' + ink(LEFT, y, r.text, size, 600) + "</g>")
        parts.append(ink(W - LEFT, 134, vn(10 * (1 - r.toxicity), 1), 138, 700, anchor="end", extra='letter-spacing="-5"'))  # fmt: skip
        for i, name in enumerate(ORDER):
            right = LEFT + i * (LANE + GAP) + LANE
            top = name == r.label
            parts.append(ink(right, BASE + 45, f"{round(100 * r.probabilities[name])}%", 40 if top else 30, 700 if top else 400, anchor="end"))  # fmt: skip
        parts.append("</g>")

    parts.append(dots(track, counts, rng))
    for i, name in enumerate(ORDER):
        x = LEFT + i * (LANE + GAP)
        parts.append(f'<rect x="{x:.0f}" y="{BASE}" width="{LANE:.0f}" height="6" fill="{DOT[name]}"/>')  # fmt: skip
        parts.append(ink(x, BASE + 45, NAME[name], 30, 600))

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d">'
        '<title id="t">Chấm bình luận</title><desc id="d">Bốn bình luận được gõ ra lần lượt, mỗi câu hóa thành 100 chấm rơi vào bốn cột: sạch, spam, xúc phạm, thù ghét.</desc>'
        f"<style>{ink.css()}{''.join(css)}{''.join(track.css)}"
        "@media (prefers-reduced-motion:reduce){*{animation:none!important}}</style>"
        f'<defs>{"".join(defs)}<clipPath id="all"><rect width="{W}" height="{H}" rx="26"/></clipPath></defs>'
        f'<g clip-path="url(#all)">{"".join(parts)}</g></svg>'
    )
    path = ROOT / "docs" / "images" / "banner.svg"
    path.write_text(svg, encoding="utf-8")
    print(f"{path.relative_to(ROOT)}: {len(svg.encode()) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
