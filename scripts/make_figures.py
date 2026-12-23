"""Vẽ các hình trong README từ ``reports/metrics``."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from vitoxic.config import FIGURE_DIR, METRIC_DIR

INK, PEN, TEXT, MUTED, LINE, BEFORE = (
    "#3b2492",
    "#cc1b36",
    "#1c1732",
    "#5d5776",
    "#d6d2ea",
    "#9a94b8",
)
ORDER = ["clean", "spam", "offensive", "hate_speech"]
VI = {"clean": "Sạch", "spam": "Spam", "offensive": "Xúc phạm", "hate_speech": "Thù ghét"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": TEXT,
        "axes.edgecolor": LINE, "axes.labelcolor": MUTED, "xtick.color": MUTED,
        "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "ytick.major.size": 0, "xtick.major.size": 0,
        "figure.facecolor": "white", "savefig.dpi": 160, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.25,
    }
)  # fmt: skip


def vn(v: float, d: int = 2) -> str:
    return f"{v:.{d}f}".replace(".", ",")


def grid(ax):
    ax.grid(axis="x", color=LINE, lw=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(lambda v, _: vn(v, 1))


def audit(data: dict) -> None:
    rows = []
    for model, p in data["impact"].items():
        rows.append((f"{model}, F1-macro", p["course"]["f1_macro"], p["correct"]["f1_macro"]))
        hate = [p[k]["f1"]["hate_speech"] for k in ("course", "correct")]
        rows.append((f"{model}, F1 thù ghét", *hate))
    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    y = np.arange(len(rows))[::-1]
    for i, (_, a, b) in zip(y, rows, strict=True):
        ax.plot([b, a], [i, i], color=BEFORE, lw=2, zorder=1)
        ax.text(b - 0.012, i, vn(b), ha="right", va="center")
        ax.text(a + 0.012, i, vn(a), ha="left", va="center", color=MUTED)
    ax.scatter([r[1] for r in rows], y, s=75, color=BEFORE, edgecolor="white", lw=1.5, zorder=2,
               label="Tăng cường rồi mới chia (bài đã nộp)")  # fmt: skip
    ax.scatter([r[2] for r in rows], y, s=75, color=INK, edgecolor="white", lw=1.5, zorder=2,
               label="Chia rồi mới tăng cường (đúng)")  # fmt: skip
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0.2, 0.9)
    grid(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, fontsize=10)
    fig.savefig(FIGURE_DIR / "leakage_impact.png")


def models(data: dict) -> None:
    panels = [
        ("Test của nhóm, nhãn LLM\nF1-macro", (0.1, 0.7),
         lambda m: (m["test"]["balanced"]["f1_macro"], m["test"]["f1_macro_ci95"]["balanced"])),
        ("500 mẫu người gán\nKappa trung bình", (0, 0.6),
         lambda m: ((m["human"]["kappa_person1"] + m["human"]["kappa_person2"]) / 2,
                    m["human"]["kappa_mean_ci95"])),
        ("ViHOS, người gán\nAUROC", (0.5, 1),
         lambda m: (m["vihos"]["auroc"], m["vihos"]["auroc_ci95"])),
        ("ViCTSD, chưa từng học\nAUROC", (0.5, 1),
         lambda m: (m["victsd"]["auroc"], m["victsd"]["auroc_ci95"])),
    ]  # fmt: skip
    items = list(data["models"].items())
    y = np.arange(len(items))[::-1]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.2), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (title, lim, get) in zip(axes, panels, strict=True):
        for i, (key, m) in zip(y, items, strict=True):
            v, ci = get(m)
            color = PEN if key == "student" else INK
            ax.plot(ci, [i, i], color=BEFORE, lw=2, zorder=1)
            ax.scatter(v, i, s=70, color=color, edgecolor="white", lw=1.5, zorder=2)
            ax.text(ci[1] + (lim[1] - lim[0]) * 0.03, i, vn(v), va="center",
                    weight="bold" if key == "student" else "normal")  # fmt: skip
        ax.set_xlim(lim[0], lim[1] + (lim[1] - lim[0]) * 0.12)
        ax.set_ylim(-0.6, len(items) - 0.2)
        ax.set_title(title, fontsize=11, loc="left", pad=10)
        grid(ax)
    human = data["annotation"]["kappa"]["person1_person2"]
    axes[1].axvline(human, color=MUTED, lw=1.5, ls=(0, (4, 3)))
    axes[1].text(
        human + 0.01, len(items) - 0.45, f"giữa hai người: {vn(human)}", fontsize=9, color=MUTED
    )
    axes[0].set_yticks(y, [m["name"] for _, m in items])
    fig.savefig(FIGURE_DIR / "model_comparison.png")


def confusion(data: dict) -> None:
    cmap = LinearSegmentedColormap.from_list("ink", ["#f6f5fc", INK])
    ix = [data["annotation"]["labels"].index(k) for k in ORDER]
    names = [VI[k] for k in ORDER]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, gridspec_kw={"wspace": 0.06})
    panels = [
        ("Bản web đoán nhãn LLM (4.101 câu)", data["models"]["student"]["test"]["confusion"],
         "Mô hình đoán"),
        ("Người thứ nhất gán lại (500 câu)", data["annotation"]["llm_vs_person1"],
         "Người gán"),
        ("Người thứ hai gán lại (500 câu)", data["annotation"]["llm_vs_person2"],
         "Người gán"),
    ]  # fmt: skip
    for ax, (title, table, cols) in zip(axes, panels, strict=True):
        m = np.array(table, float)[np.ix_(ix, ix)]
        share = m / m.sum(1, keepdims=True)
        ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
        for r in range(4):
            for c in range(4):
                ax.text(c, r, f"{share[r, c]:.0%}", ha="center", va="center",
                        color="white" if share[r, c] > 0.55 else TEXT)  # fmt: skip
        ax.set_xticks(range(4), names, fontsize=10)
        ax.set_yticks(range(4), names)
        ax.set_xticks(np.arange(5) - 0.5, minor=True)
        ax.set_yticks(np.arange(5) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", length=0)
        ax.spines["bottom"].set_visible(False)
        ax.set_title(title, fontsize=11, loc="left", pad=10)
        ax.set_xlabel(cols)
    axes[0].set_ylabel("Nhãn LLM")
    fig.savefig(FIGURE_DIR / "confusion.png")


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    audit(json.loads((METRIC_DIR / "audit.json").read_text()))
    results = json.loads((METRIC_DIR / "results.json").read_text())
    models(results)
    confusion(results)


if __name__ == "__main__":
    main()
