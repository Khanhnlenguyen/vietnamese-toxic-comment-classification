"""Gộp số liệu thực nghiệm và thống kê dữ liệu thành ``web/data/site.json``."""

from __future__ import annotations

import json
import re
from collections import Counter
from itertools import pairwise

import numpy as np

from vitoxic.config import LABELS, METRIC_DIR, ROOT
from vitoxic.data import load_labeled, load_split
from vitoxic.inference import mask_spans
from vitoxic.preprocessing import tokenize

TOP = 10
RUDE = set(
    [
        "đm",
        "đcm",
        "đmm",
        "vcl",
        "vl",
        "cc",
        "cl",
        "clm",
        "đéo",
        "đ",
        "đĩ",
        "địt",
        "đụ",
        "lồn",
        "cặc",
        "cặt",
        "buồi",
        "ngu",
        "chó",
        "cứt",
        "đái",
        "ỉa",
        "phò",
        "điếm",
        "rác",
        "khốn",
        "mẹ",
        "má",
        "cút",
        "óc",
        "dm",
        "dcm",
        "vãi",
        "loz",
        "súc",
        "vật",
        "bú",
        "dog",
        "đần",
    ]
)
SKIP = re.compile(r"^.$")
# Tên người trong các video, không đưa lên trang công khai.
HIDDEN = {"hoàng", "hiệp", "hoàng hiệp"}


def grams(tokens: list[str]) -> set[str]:
    """Từ đơn và cặp từ liền nhau, chỉ gồm chữ cái."""
    words = [t if t.isalpha() and not SKIP.match(t) else None for t in tokens]
    pairs = {f"{a} {b}" for a, b in pairwise(words) if a and b}
    return pairs | {w for w in words if w}


def terms(min_count: int = 25) -> dict[str, list[dict]]:
    """Log-odds có tiên nghiệm Dirichlet (Monroe và cộng sự, 2008) của từng từ theo nhãn."""
    train = load_split("train")
    counts = {name: Counter() for name in LABELS}
    for text, label in zip(train["norm"], train["label"], strict=True):
        counts[label].update(grams(tokenize(text, normalized=True)))
    total = sum(counts.values(), Counter())
    names = {s.lower() for s in load_labeled()["app_name"].unique()} | HIDDEN
    vocab = [w for w, n in total.items() if n >= min_count and w not in names]
    prior = np.array([total[w] for w in vocab], float) * 0.1
    out = {}
    for name in LABELS:
        a = np.array([counts[name][w] for w in vocab]) + prior
        b = np.array([total[w] - counts[name][w] for w in vocab]) + prior
        z = (np.log(a / (a.sum() - a)) - np.log(b / (b.sum() - b))) / np.sqrt(1 / a + 1 / b)
        picked: list[str] = []
        for i in np.argsort(-z):
            words = set(vocab[i].split())
            # Mỗi từ chỉ xuất hiện một lần; ưu tiên cặp từ hơn từ đơn nằm trong nó.
            pair = next(
                (vocab[j] for j in np.argsort(-z)[:120] if words < set(vocab[j].split())), None
            )
            term = pair or vocab[i]
            if any(set(term.split()) & set(p.split()) for p in picked):
                continue
            picked.append(term)
            if len(picked) == TOP:
                break
        out[name] = [
            {
                "term": t,
                "rude": bool(set(t.split()) & RUDE),
                "masked": " ".join(
                    mask_spans(w, [(0, len(w))]) if w in RUDE else w for w in t.split()
                ),
            }
            for t in picked
        ]
    return out


def sources() -> list[dict]:
    df = load_labeled()
    df["name"] = df["app_name"].where(df["source"] == "google_play", "10 video YouTube")
    df["name"] = df["name"].replace({"YouTube App": "Ứng dụng YouTube"})
    rows = []
    for name, g in df.groupby("name"):
        c = g["label"].value_counts()
        rows.append(
            {"name": name, "total": len(g), "counts": {k: int(c.get(k, 0)) for k in LABELS}}
        )
    return sorted(rows, key=lambda r: -r["total"])


def main() -> None:
    site = {
        "audit": json.loads((METRIC_DIR / "audit.json").read_text()),
        "results": json.loads((METRIC_DIR / "results.json").read_text()),
        "data": {"total": len(load_labeled()), "sources": sources(), "terms": terms()},
    }

    def tidy(v):
        if isinstance(v, float):
            return round(v, 4)
        if isinstance(v, dict):
            return {k: tidy(x) for k, x in v.items()}
        return [tidy(x) for x in v] if isinstance(v, list) else v

    out = ROOT / "web" / "data" / "site.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(tidy(site), ensure_ascii=False, separators=(",", ":")))
    print(f"{out.relative_to(ROOT)}: {out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
