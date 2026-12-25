"""Đo hai lỗi của phiên bản nộp ở môn học và tác động của chúng lên kết quả.

1. Rò rỉ: EDA chạy trước khi chia tập, nên biến thể của cùng một câu nằm ở cả train và test.
2. Chuẩn hóa: thay chuỗi không xét ranh giới từ.

Tác động được đo bằng cách huấn luyện *cùng một mô hình, cùng cách tiền xử lý* dưới hai quy trình:
quy trình cũ (tăng cường rồi chia) và quy trình đúng (chia rồi mới tăng cường).
"""

from __future__ import annotations

import json
import random

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from vitoxic.augmentation import oversample
from vitoxic.config import COURSE_DIR, LABEL2ID, LABELS, METRIC_DIR, SEED
from vitoxic.data import max_jaccard
from vitoxic.evaluation import evaluate, f1_macro_balanced
from vitoxic.neural import CourseTextCNN, bucket_batches, build_vocab

# Bảng thay thế của Tuan3_v2.ipynb.
COURSE_RULES = {
    "đ m": "đm", "đ.m": "đm", "d m": "đm", "d.m": "đm", "v c l": "vcl", "v.c.l": "vcl",
    "vl": "vcl", "c c": "cc", "c.c": "cc", "đ ụ": "đụ", "đ.ụ": "đụ", "đ ê o": "đéo",
    "đ.ê.o": "đéo", "m.e": "mẹ", "m e": "mẹ", "b.o.c": "bóc", "l.o.n": "lồn",
    "cl": "cái lồn", "đcm": "đụ con mẹ",
}  # fmt: skip


def corrupted_by_rules(text: str) -> bool:
    """Có phép thay nào chạm vào giữa một từ bình thường không."""
    s = " ".join(str(text).lower().split())
    for pattern, replacement in COURSE_RULES.items():
        start = s.find(pattern)
        while start != -1:
            before, after = s[start - 1 : start], s[start + len(pattern) :][:1]
            if before.isalnum() or after.isalnum():
                return True
            start = s.find(pattern, start + 1)
        s = s.replace(pattern, replacement)
    return False


def read(name: str) -> pd.DataFrame:
    df = pd.read_csv(COURSE_DIR / f"{name}.csv", encoding="utf-8-sig")
    df["text_clean"] = df["text_clean"].fillna("")
    df["y"] = df["label"].map(LABEL2ID)
    return df


def correct_protocol(parts: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    base = pd.concat(parts.values(), ignore_index=True)
    base = base[base["source"] != "augmented_eda"][["text_clean", "y"]]
    train, tmp = train_test_split(base, test_size=0.2, random_state=SEED, stratify=base["y"])
    val, test = train_test_split(tmp, test_size=0.5, random_state=SEED, stratify=tmp["y"])
    hate = LABEL2ID["hate_speech"]
    extra = oversample(train.loc[train["y"] == hate, "text_clean"].tolist(), 6000, SEED)
    train = pd.concat([train, pd.DataFrame({"text_clean": extra, "y": hate})], ignore_index=True)
    return {"train": train, "val": val, "test": test}


def linear(model):
    def fit(parts):
        vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), sublinear_tf=True)
        model.fit(vec.fit_transform(parts["train"]["text_clean"]), parts["train"]["y"])
        return model.predict(vec.transform(parts["test"]["text_clean"]))

    return fit


def textcnn(parts, epochs: int = 15, max_len: int = 128):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    vocab = build_vocab((t.split() for t in parts["train"]["text_clean"]), 40000)
    data = {
        k: ([[vocab.get(w, 1) for w in t.split()[:max_len]] for t in d["text_clean"]],
            d["y"].to_numpy())
        for k, d in parts.items()
    }  # fmt: skip
    model = CourseTextCNN(len(vocab))
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = torch.nn.CrossEntropyLoss()

    def pad(rows):
        n = max(model.min_len, max(map(len, rows)))
        return torch.tensor([r + [0] * (n - len(r)) for r in rows])

    def predict(split):
        model.eval()
        xs, out = data[split][0], np.zeros(len(data[split][0]), int)
        with torch.no_grad():
            for b in bucket_batches([len(x) for x in xs], 256, rng, shuffle=False):
                out[b] = model(pad([xs[i] for i in b])).argmax(1).numpy()
        return out

    best, state = -1.0, None
    xs, ys = data["train"]
    for epoch in range(epochs):
        model.train()
        for b in bucket_batches([len(x) for x in xs], 64, rng):
            opt.zero_grad()
            loss_fn(model(pad([xs[i] for i in b])), torch.tensor(ys[b])).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        f1 = f1_macro_balanced(data["val"][1], predict("val"))
        print(f"    epoch {epoch + 1:2d}  val F1 {f1:.4f}", flush=True)
        if f1 > best:
            best, state = f1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return predict("test")


def main() -> None:
    random.seed(SEED)
    course = {k: read(k) for k in ("train", "val", "test")}
    correct = correct_protocol(course)

    leak = {}
    for name, parts in (("course", course), ("correct", correct)):
        leak[name] = {}
        for label, y in LABEL2ID.items():
            q = parts["test"].loc[parts["test"]["y"] == y, "text_clean"].tolist()
            c = parts["train"].loc[parts["train"]["y"] == y, "text_clean"].tolist()
            hit = max_jaccard(q, c) >= 0.8
            leak[name][label] = {"n": len(q), "near_duplicates": int(hit.sum()),
                                 "rate": float(hit.mean())}  # fmt: skip

    original = pd.concat(course.values())
    original = original[original["source"] != "augmented_eda"]
    bad = original["text"].map(corrupted_by_rules)
    result = {
        "near_duplicate_threshold": 0.8,
        "leakage": leak,
        "normalization": {
            "n": len(original), "corrupted": int(bad.sum()), "rate": float(bad.mean()),
            "by_label": original.assign(bad=bad).groupby("label")["bad"].mean().to_dict(),
        },
        "impact": {},
    }  # fmt: skip

    models = {
        "Logistic Regression": lambda: linear(
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
        "SVM": lambda: linear(
            LinearSVC(class_weight="balanced", max_iter=2000, random_state=SEED)),
        "TextCNN": lambda: textcnn,
    }  # fmt: skip
    for name, make in models.items():
        result["impact"][name] = {}
        for protocol, parts in (("course", course), ("correct", correct)):
            print(name, protocol, flush=True)
            scores = evaluate(parts["test"]["y"].to_numpy(), make()(parts))
            result["impact"][name][protocol] = {
                "f1_macro": scores["balanced"]["f1_macro"],
                "ci95": scores["f1_macro_ci95"]["balanced"],
                "f1": {c: scores["balanced"]["per_class"][c]["f1"] for c in LABELS},
            }
            print("  ", json.dumps(result["impact"][name][protocol]), flush=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    (METRIC_DIR / "audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
