"""Vẽ biểu đồ kết quả cho README thành SVG, có bản sáng và bản tối, từ ``reports/metrics`` và ``web/data``.

Chạy sau ``evaluate_all.py`` và ``build_site_data.py``: ``python scripts/make_charts.py``.
"""

from __future__ import annotations

import json

from make_diagrams import LABELS, NAMES, ORDER, THEMES, Drawing, vn
from vitoxic.config import METRIC_DIR, ROOT


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def axis(g, x, top, bottom, ticks, fmt):
    for t in ticks:
        g.path(f"M{x(t):.1f} {top}V{bottom}", "line", 1)
        g.text(x(t), bottom + 26, fmt(t), 15.5, "muted", 400, "middle")


def legend(g, x, y, items):
    for color, name in items:
        g.add(f'<circle cx="{x}" cy="{y - 6}" r="7" fill="{g.color(color)}"/>')
        g.text(x + 15, y, name, 17, "text")
        x += 46 + 9.0 * len(name)


def dot(g, x, y, color, r=8.5, extra=""):
    g.add(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{g.color(color)}" stroke="{g.color("paper")}" stroke-width="2.5" {extra}/>'
    )


def leakage(g, audit):
    """Điểm F1 trước và sau khi chia tập đúng cách; chấm đậm trượt từ điểm cũ về điểm thật."""
    rows = []
    for name in ("Logistic Regression", "SVM", "TextCNN"):
        for part, label in (
            ("f1_macro", "trung bình bốn nhãn"),
            ("f1_hate", "riêng nhãn thù ghét"),
        ):
            rows.append((name, label, *audit[name][part]))
    left, right, top, step = 430, g.w - 90, 96, 58
    x = lambda v: left + (v - 0.3) / 0.6 * (right - left)  # noqa: E731
    bottom = top + step * len(rows)
    axis(g, x, top - 12, bottom - 10, [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], lambda v: vn(v, 1))
    legend(g, 430, 44, [("before", "Cách chia trong bài nộp"), ("pen", "Cách chia đúng")])
    g.css += "@keyframes slide{from{transform:translateX(var(--d))}}.sl{animation:slide 1.3s cubic-bezier(.5,0,.2,1) .5s backwards}"
    for i, (name, label, old, new) in enumerate(rows):
        y = top + step * i + 16
        if i % 2 == 0:
            g.text(36, y + 6, name, 19, "text", 600)
        g.text(left - 24, y + 6, label, 16.5, "muted", 400, "end")
        g.path(f"M{x(new):.1f} {y}H{x(old):.1f}", "before", 2.4)
        dot(g, x(old), y, "before")
        dot(g, x(new), y, "pen", 9.5, f'class="sl" style="--d:{x(old) - x(new):.1f}px"')
        g.text(x(old) + 18, y + 6, vn(old, 2), 17, "muted")
        g.text(x(new) - 18, y + 6, vn(new, 2), 18, "text", 600, "end")
        if i % 2 and i < len(rows) - 1:
            g.path(f"M36 {y + step / 2:.0f}H{g.w - 36}", "line", 1)


def models(g, results):
    order = [("keyword", "Danh sách từ cấm"), ("logreg", "TF-IDF, Logistic"), ("cnn_hard", "CNN học nhãn gốc"),
             ("student", "CNN bản web"), ("visobert", "Hai thầy ViSoBERT")]  # fmt: skip
    panels = [
        ("Test của nhóm", "F1, nhãn LLM", (0.1, 0.6), lambda m: (m["test"]["balanced"]["f1_macro"], m["test"]["f1_macro_ci95"]["balanced"])),
        ("500 câu, hai người", "Kappa trung bình", (0.0, 0.4), lambda m: ((m["human"]["kappa_person1"] + m["human"]["kappa_person2"]) / 2, m["human"]["kappa_mean_ci95"])),
        ("ViHOS test", "AUROC", (0.5, 1.0), lambda m: (m["vihos"]["auroc"], m["vihos"]["auroc_ci95"])),
        ("ViHSD test", "AUROC", (0.5, 1.0), lambda m: (m["vihsd"]["auroc"], m["vihsd"]["auroc_ci95"])),
        ("ViCTSD", "AUROC, miền lạ", (0.5, 1.0), lambda m: (m["victsd"]["auroc"], m["victsd"]["auroc_ci95"])),
    ]  # fmt: skip
    left, gap, top, step = 236, 28, 108, 58
    width = (g.w - left - 30 - gap * 4) / 5
    y = [top + step * i + 14 for i in range(5)]
    g.rect(24, y[3] - 27, g.w - 48, 54, "desk", r=8)
    for i, (key, name) in enumerate(order):
        g.text(
            40,
            y[i] + 6,
            name,
            18,
            "pen" if key == "student" else "text",
            600 if key == "student" else 400,
        )
    for k, (name, unit, (lo, hi), get) in enumerate(panels):
        x0 = left + (width + gap) * k
        x = lambda v, x0=x0, lo=lo, hi=hi: x0 + (v - lo) / (hi - lo) * (width - 50)  # noqa: E731
        g.text(x0, 42, name, 18, "text", 600)
        g.text(x0, 66, unit, 15.5, "muted")
        for t in (lo, (lo + hi) / 2, hi):
            g.path(f"M{x(t):.1f} {top - 18}V{y[-1] + 24}", "line", 1)
            g.text(
                x(t),
                y[-1] + 48,
                vn(t, 2 if (lo + hi) / 2 * 10 % 1 else 1),
                14.5,
                "muted",
                400,
                "middle",
            )
        for i, (key, _) in enumerate(order):
            v, (a, b) = get(results["models"][key])
            color = "pen" if key == "student" else "ink"
            g.path(f"M{x(max(a, lo)):.1f} {y[i]}H{x(b):.1f}", color, 2.4, extra='opacity=".45"')
            dot(g, x(v), y[i], color, 8)
            g.text(x(b) + 9, y[i] + 6, vn(v, 2), 16.5, "text", 600 if key == "student" else 400)


def robustness(g, results):
    r = results["robustness"]
    old = results.get("previous", {}).get("robustness", {}).get("models", {}).get("previous")
    left, right, top, step = 330, g.w - 90, 92, 44
    x = lambda v: left + v * (right - left)  # noqa: E731
    rows = r["kinds"]
    axis(g, x, top - 16, top + step * len(rows) - 16, [0, 0.25, 0.5, 0.75, 1], lambda v: f"{v:.0%}")
    items = (
        [("before", "Danh sách từ cấm")]
        + ([("ink", "Bản web trước")] if old else [])
        + [("pen", "Bản web này")]
    )
    legend(g, 330, 42, items)
    for i, (kind, name) in enumerate(rows):
        y = top + step * i
        new, held = kind not in (*r["seen"], "none"), r["models"]
        g.text(
            left - 24,
            y + 6,
            name + (" (chưa học)" if new else ""),
            17.5,
            "text",
            600 if kind == "none" else 400,
            "end",
        )
        a, b = held["keyword"][kind], held["student"][kind]
        g.path(f"M{x(a):.1f} {y}H{x(b):.1f}", "before", 2, extra='opacity=".7"')
        dot(g, x(a), y, "before", 7.5)
        if old:
            dot(g, x(old[kind]), y, "ink", 7.5)
        dot(g, x(b), y, "pen", 9.5)
        g.text(g.w - 26, y + 6, f"{b:.0%}", 17.5, "pen", 600, "end")
    g.text(
        36,
        g.h - 18,
        f"Tỷ lệ phát hiện trên {r['n']} câu độc hại của ViHOS test. Hai kiểu cuối mô hình chưa từng thấy khi học.",
        15.5,
        "muted",
    )


def versions(g, results):
    """Bản web trước (chấm rỗng) và bản này (chấm đỏ), cả chỗ tốt lên lẫn chỗ kém đi."""
    old, new = results["previous"], results["models"]["student"]
    kinds = [k for k, _ in results["robustness"]["kinds"] if k != "none"]
    dodge = lambda row: sum(row[k] for k in kinds) / len(kinds)  # noqa: E731
    before, now = old["robustness"], results["robustness"]
    rows = [
        ("Câu thường không bị chặn nhầm", "ViHSD", 1 - old["vihsd_fresh"]["false_alarm"], 1 - new["vihsd_fresh"]["false_alarm"]),
        ("Câu độc hại bắt được", "ViHSD", old["vihsd_fresh"]["recall"], new["vihsd_fresh"]["recall"]),
        ("F1-macro, độc hại hay không", "ViHSD", old["vihsd_fresh"]["f1_macro"], new["vihsd_fresh"]["f1_macro"]),
        ("AUROC", "ViHOS", old["vihos"]["auroc"], new["vihos"]["auroc"]),
        ("AUROC, nguồn chưa từng học", "ViCTSD", old["victsd"]["auroc"], new["victsd"]["auroc"]),
        ("F1 tìm đúng từ độc hại", "ViHOS", old["spans"]["f1"], new["spans"]["f1"]),
        ("Bắt được khi viết né, 9 kiểu", "ViHOS", dodge(before["models"]["previous"]), dodge(now["models"]["student"])),
        ("Câu thường bẻ chữ, không bị chặn", "ViHOS", 1 - dodge(before["false_alarm"]["previous"]), 1 - dodge(now["false_alarm"]["student"])),
        ("F1-macro, nhãn LLM", "Test nhóm", old["test"]["balanced"]["f1_macro"], new["test"]["balanced"]["f1_macro"]),
        ("Kappa với hai người gán", "500 câu", sum(old["kappa"]) / 2, (new["human"]["kappa_person1"] + new["human"]["kappa_person2"]) / 2),
    ]  # fmt: skip
    left, right, top, step = 480, g.w - 130, 92, 44
    x = lambda v: left + (v - 0.2) / 0.8 * (right - left)  # noqa: E731
    axis(g, x, top - 16, top + step * len(rows) - 16, [0.2, 0.4, 0.6, 0.8, 1], lambda v: vn(v, 1))
    legend(g, 480, 42, [("ink", "Bản 3"), ("pen", "Bản 4")])
    for i, (name, where, a, b) in enumerate(rows):
        y = top + step * i
        g.text(36, y + 6, where, 15.5, "muted")
        g.text(140, y + 6, name, 17.5, "text")
        g.path(f"M{x(a):.1f} {y}H{x(b):.1f}", "pen", 3, extra='opacity=".45"')
        dot(g, x(a), y, "ink", 7.5)
        dot(g, x(b), y, "pen", 9.5)
        gap = b - a
        note = "như cũ" if abs(gap) < 0.005 else ("+" if gap > 0 else "−") + vn(abs(gap), 2)
        g.text(
            right + 26,
            y + 6,
            note,
            17.5,
            "text" if gap > -0.005 else "muted",
            600 if gap > 0.005 else 400,
        )


def strictness(g, results):
    curve = results["strictness"]
    pts = sorted(curve["points"], key=lambda p: -p["t"])
    left, right, top, bottom = 90, 760, 40, 360
    x = lambda t: left + (1 - t) * (right - left)  # noqa: E731
    y = lambda v: bottom - v * (bottom - top)  # noqa: E731
    for v in (0, 0.25, 0.5, 0.75, 1):
        g.path(f"M{left} {y(v):.1f}H{right}", "line", 1)
        g.text(left - 14, y(v) + 6, f"{v:.0%}", 15.5, "muted", 400, "end")
    g.css += "@keyframes run{from{stroke-dashoffset:100}}.run{stroke-dasharray:100;animation:run 2s ease-out .3s backwards}"
    for key, color in (("caught", "clean"), ("wrong", "pen")):
        d = "M" + "L".join(f"{x(p['t']):.1f} {y(p[key]):.1f}" for p in pts)
        g.path(d, color, 4, extra='pathLength="100" class="run"')
    mid = min(pts, key=lambda p: abs(p["t"] - 0.5))
    g.path(f"M{x(0.5):.1f} {top}V{bottom}", "muted", 1.6, extra='stroke-dasharray="5 6"')
    for key, color in (("caught", "clean"), ("wrong", "pen")):
        dot(g, x(0.5), y(mid[key]), color, 9.5)
    g.text(left, bottom + 32, "Dễ tính", 16.5, "muted")
    g.text(x(0.5), bottom + 32, "mặc định", 16.5, "muted", 400, "middle")
    g.text(right, bottom + 32, "Rất nghiêm", 16.5, "muted", 400, "end")
    toxic = round(curve["rate"] * 1000)
    g.text(810, 74, "Trong 1.000 bình luận", 20, "text", 600)
    g.text(810, 102, "mạng xã hội, ở mức mặc định", 17, "muted")
    for i, (n, of, text, color) in enumerate([
        (mid["caught"] * toxic, toxic, "câu độc hại bị bắt", "clean"),
        (mid["wrong"] * (1000 - toxic), 1000 - toxic, "câu bình thường bị chặn nhầm", "pen"),
    ]):  # fmt: skip
        yy = 176 + 118 * i
        g.text(810, yy, vn(n), 52, color, 800)
        g.text(810 + 16 + 32 * len(vn(n)), yy, f"trong {vn(of)}", 18, "muted")
        g.text(810, yy + 30, text, 17.5, "text")


def confusion(g, results):
    table = results["models"]["student"]["test"]["confusion"]
    left, top, cw, ch = 210, 92, 176, 64
    for j, b in enumerate(ORDER):
        g.text(left + cw * (j + 0.5), 62, NAMES[b], 17.5, "text", 600, "middle")
    g.text(left + cw * 2, 32, "Mô hình đoán", 16, "muted", 400, "middle")
    for i, a in enumerate(ORDER):
        row = [table[LABELS.index(a)][LABELS.index(b)] for b in ORDER]
        g.text(left - 20, top + ch * i + 38, NAMES[a], 17.5, "text", 600, "end")
        for j, n in enumerate(row):
            p = n / sum(row)
            g.rect(
                left + cw * j + 2,
                top + ch * i + 2,
                cw - 4,
                ch - 4,
                "ink",
                r=4,
                extra=f'opacity="{0.05 + 0.95 * p:.2f}"',
            )
            g.text(
                left + cw * (j + 0.5),
                top + ch * i + 40,
                f"{p:.0%}",
                20,
                "on_ink" if p > 0.6 else "text",
                600 if i == j else 400,
                "middle",
            )
    worst = max(((a, b) for a in range(4) for b in range(4) if a != b),
                key=lambda t: table[LABELS.index(ORDER[t[0]])][LABELS.index(ORDER[t[1]])] / sum(table[LABELS.index(ORDER[t[0]])]))  # fmt: skip
    a, b = worst
    g.path(f"M{left + cw * b + 4} {top + ch * a + 4}h{cw - 8}v{ch - 8}h{-(cw - 8)}z", "pen", 3)
    g.text(944, 128, "Hay nhầm nhất", 18, "pen", 600)
    for k, line in enumerate(
        (f"{NAMES[ORDER[a]].lower()} bị đoán", f"thành {NAMES[ORDER[b]].lower()}")
    ):
        g.text(944, 156 + 25 * k, line, 17, "text")
    g.text(944, 232, "Mỗi hàng là 100%", 16, "muted")
    g.text(944, 256, "số câu của một nhãn", 16, "muted")


def sources(g, site):
    rows = site["data"]["sources"]
    left, right, top, step = 210, g.w - 110, 84, 38
    x = 210
    for name in ORDER:
        g.add(f'<rect x="{x}" y="28" width="18" height="18" rx="3" fill="{g.color(name)}"/>')
        g.text(x + 27, 43, NAMES[name], 17, "text")
        x += 60 + 10 * len(NAMES[name])
    for i, r in enumerate(rows):
        y = top + step * i
        g.text(left - 18, y + 18, r["name"], 17, "text", 400, "end")
        at = left
        for name in ORDER:
            w = (right - left) * r["counts"][name] / r["total"]
            g.rect(at, y, max(w - 2, 1), 25, name, r=2)
            if w > 58:
                g.text(
                    at + 9,
                    y + 18,
                    f"{r['counts'][name] / r['total']:.0%}",
                    15,
                    "#1c1732" if name == "offensive" else "#ffffff",
                    600,
                )
            at += w
        g.text(right + 14, y + 18, vn(r["total"]), 16, "muted")


def main() -> None:
    results = read(METRIC_DIR / "results.json")
    site = read(ROOT / "web" / "data" / "site.json")
    audit = {}
    for name, runs in site["audit"]["impact"].items():
        old, new = runs["course"], runs["correct"]
        audit[name] = {"f1_macro": (old["f1_macro"], new["f1_macro"]),
                       "f1_hate": (old["f1"]["hate_speech"], new["f1"]["hate_speech"])}  # fmt: skip
    charts = [
        ("chart-leakage", 480, "Điểm F1 trước và sau khi chia tập đúng cách", lambda g: leakage(g, audit)),
        ("chart-models", 440, "Năm mô hình trên năm thước đo, kèm khoảng tin cậy 95%", lambda g: models(g, results)),
        ("chart-robustness", 592, "Tỷ lệ phát hiện khi người ta cố viết né", lambda g: robustness(g, results)),
        ("chart-versions", 560, "Bản 4 hơn và kém bản 3 ở đâu", lambda g: versions(g, results)),
        ("chart-strictness", 420, "Bắt được và chặn nhầm theo độ nghiêm", lambda g: strictness(g, results)),
        ("chart-confusion", 372, "Ma trận nhầm lẫn của mô hình web", lambda g: confusion(g, results)),
        ("chart-sources", 84 + 38 * len(site["data"]["sources"]) + 18, "Tỷ lệ nhãn theo từng nguồn", lambda g: sources(g, site)),
    ]  # fmt: skip
    for suffix, theme in THEMES.items():
        for name, height, title, draw in charts:
            g = Drawing(1200, height, theme, title, title)
            draw(g)
            g.save(name + suffix)


if __name__ == "__main__":
    main()
