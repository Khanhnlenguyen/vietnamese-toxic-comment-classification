"""Dựng dữ liệu cho trang web.

* ``web/data/site.json``: số liệu thực nghiệm và thống kê dữ liệu.
* ``web/data/quiz.json``: ngân hàng đề của phần "Thi chấm", lấy từ 500 mẫu có hai người gán.
* ``web/data/map.json``: đánh giá ứng dụng trong tập test kèm tọa độ và đặc trưng rút gọn.

Hai tệp sau chứa bình luận gốc nên chỉ lấy câu từ Google Play (nói về ứng dụng, không nói về một
cá nhân), và bỏ mọi câu có tài khoản, số điện thoại, đường dẫn, email, tên riêng hoặc tuổi. Phần còn
lại đã được đọc toàn bộ; câu bị loại ở bước đó nằm trong ``withheld.txt``. Nếu tập câu thay đổi, hãy
đọc lại những câu mới.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections import Counter
from itertools import pairwise

import numpy as np

from vitoxic.config import LABELS, METRIC_DIR, ROOT
from vitoxic.data import load_human, load_labeled, load_split
from vitoxic.inference import ToxicClassifier, mask_spans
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
                "z": float(z[vocab.index(t)]),
                "rude": bool(set(t.split()) & RUDE),
                "masked": " ".join(
                    mask_spans(w, [(0, len(w))]) if w in RUDE else w for w in t.split()
                ),
            }
            for t in sorted(picked, key=lambda t: -z[vocab.index(t)])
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


# Hai chữ viết hoa liền nhau giữa câu, hoặc danh xưng đi với tên, thường là tên người.
NAMES = re.compile(r"(?<=[^.!?\n] )[A-ZĐÀ-Ỹ][a-zà-ỹ]+ [A-ZĐÀ-Ỹ][a-zà-ỹ]+")
TITLES = re.compile(r"\b(?:anh|chị|cô|chú|bác|ông|bà|tài xế|tên|em) [A-ZĐÀ-Ỹ][a-zà-ỹ]+")
# Người nổi tiếng thường được nhắc bằng nghề kèm tên viết thường; tuổi và lớp cho biết người viết là trẻ em.
PEOPLE = re.compile(
    r"\b(?:nhạc|ca|nghệ|bác) (?:sĩ|sỹ)\b|\bdiễn viên\b|\b(?:youtube|tiktok|stream)er\b"
    r"|\b\d{1,2} ?tuổi\b|\blớp \d",
    re.IGNORECASE,
)
PRIVATE = {"<user>", "<phone>", "<url>", "<email>"}
# Câu bị loại sau khi đọc lại toàn bộ phần hiện trên trang.
WITHHELD = {
    line
    for line in (ROOT / "scripts" / "withheld.txt").read_text(encoding="utf-8").split("\n")
    if line and not line.startswith("#")
}


def fingerprint(text: str) -> str:
    return hashlib.sha256(tidy_text(text).encode()).hexdigest()[:16]


def shareable(text: str, low: int = 12, high: int = 150) -> bool:
    """Câu đủ ngắn để hiện trên trang và không có thông tin định danh."""
    if not low <= len(text) <= high or fingerprint(text) in WITHHELD:
        return False
    if any(rule.search(text) for rule in (NAMES, TITLES, PEOPLE)):
        return False
    return not PRIVATE & set(tokenize(text)) and not re.search(r"\d{4,}|@|#", text)


def tidy_text(text: str) -> str:
    return " ".join(text.split())


def quiz(per_label: int = 24) -> list[dict]:
    """Câu cho phần thi: nhãn của hai người và LLM, chưa kèm nhãn mô hình (web tự chấm)."""
    df = load_human()
    apps = set(load_labeled().query("source == 'google_play'")["text"])
    df["text"] = df["text"].map(tidy_text)
    df = df[df["text"].isin({tidy_text(t) for t in apps}) & df["text"].map(shareable)]
    df = df.drop_duplicates("text")
    ids = {name: i for i, name in enumerate(LABELS)}
    out = []
    for label in LABELS:
        rows = df[df["label_llm"] == label]
        for r in rows.sample(min(per_label, len(rows)), random_state=7).itertuples():
            out.append({"t": r.text, "p1": ids[r.label_person1], "p2": ids[r.label_person2],
                        "llm": ids[r.label_llm]})  # fmt: skip
    return out


def b64(a: np.ndarray) -> str:
    return base64.b64encode(a.astype(np.int8).tobytes()).decode()


def quantize(a: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """int8 theo từng cột."""
    scale = np.abs(a).max(0) / 127
    return np.rint(a / scale), [float(f"{v:.6g}") for v in scale]


def comment_map(limit: int = 1500, dim: int = 24) -> dict:
    """Chiếu đặc trưng của mô hình xuống mặt phẳng bằng PCA rồi t-SNE."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    clf = ToxicClassifier.load()
    df = load_split("test").query("source == 'google_play'")
    texts = [t for t in dict.fromkeys(df["text"].map(tidy_text)) if shareable(t, 8, 130)][:limit]
    x = np.stack([clf.features(tokenize(t))[0] for t in texts])
    pred = [LABELS.index(clf.predict(t).label) for t in texts]
    pca = PCA(dim, random_state=0).fit(x)
    basis, basis_scale = quantize(pca.components_.T)
    feats, feature_scale = quantize((x - pca.mean_) @ pca.components_.T)
    low = feats * feature_scale
    xy = TSNE(2, metric="cosine", perplexity=35, init="pca", random_state=0).fit_transform(low)
    xy = (xy - xy.min(0)) / np.ptp(xy, axis=0)
    return {
        "dim": dim,
        "mean": [round(float(v), 4) for v in pca.mean_],
        "basis": b64(basis), "basis_scale": basis_scale,
        "features": b64(feats), "feature_scale": feature_scale,
        "norms": [round(float(v), 4) for v in np.linalg.norm(low, axis=1)],
        "points": [[round(float(a), 4), round(float(b), 4), p, t]
                   for (a, b), p, t in zip(xy, pred, texts, strict=True)],
    }  # fmt: skip


def main() -> None:
    site = {
        "audit": json.loads((METRIC_DIR / "audit.json").read_text(encoding="utf-8")),
        "results": json.loads((METRIC_DIR / "results.json").read_text(encoding="utf-8")),
        "data": {"total": len(load_labeled()), "sources": sources(), "terms": terms()},
    }

    def tidy(v):
        if isinstance(v, float):
            return round(v, 5)
        if isinstance(v, dict):
            return {k: tidy(x) for k, x in v.items()}
        return [tidy(x) for x in v] if isinstance(v, list) else v

    folder = ROOT / "web" / "data"
    folder.mkdir(exist_ok=True)
    for name, value in {"site": tidy(site), "quiz": quiz(), "map": comment_map()}.items():
        out = folder / f"{name}.json"
        out.write_text(
            json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )
        print(f"{out.relative_to(ROOT)}: {out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
