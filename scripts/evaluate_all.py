"""Đánh giá mọi mô hình trên cùng bốn thước đo, rồi xuất mô hình cho web.

1. Test của nhóm (nhãn LLM, phân bố tự nhiên, không rò rỉ).
2. 500 mẫu có nhãn của hai thành viên.
3. ViHOS test: nhãn người gán, gồm cả vị trí cụm từ độc hại.
4. ViCTSD (toàn bộ 10.000 câu): không xuất hiện khi huấn luyện, đo khả năng tổng quát hóa.
"""

from __future__ import annotations

import json
import re

import numpy as np
import torch
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    cohen_kappa_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import AutoTokenizer

from train_student import predict
from train_teacher import NAME, TOXIC, Encoder, Teacher, run, softmax
from vitoxic.config import LABEL2ID, LABELS, METRIC_DIR, MODEL_DIR, ROOT, SEED
from vitoxic.data import load_human, load_split
from vitoxic.evaluation import evaluate
from vitoxic.export import export
from vitoxic.external import load_victsd, load_vihos
from vitoxic.inference import ToxicClassifier, flag_tokens
from vitoxic.neural import SubwordTable, ViToxicCNN
from vitoxic.preprocessing import normalize, tokenize

# Danh sách từ cấm đơn giản, lấy từ ví dụ trong Labeling Guideline của nhóm.
BLOCKLIST = set(
    [
        "đm",
        "đcm",
        "vcl",
        "cc",
        "cl",
        "đéo",
        "địt",
        "đụ",
        "lồn",
        "cặc",
        "buồi",
        "đĩ",
        "ngu",
        "khốn",
        "rác",
        "cứt",
        "cút",
    ]
)
SPAM = re.compile(r"<url>|<phone>|zalo|sub kênh|liên hệ|giá rẻ|inbox")


def keyword_model(token_lists):
    logits, tags = np.zeros((len(token_lists), 4), np.float32), []
    for i, tokens in enumerate(token_lists):
        hit = np.array([t in BLOCKLIST for t in tokens], np.float32)
        spam = bool(SPAM.search(" ".join(tokens)))
        logits[i, 1 if hit.any() else 3 if spam else 0] = 4.0 + hit.sum()
        tags.append(hit)
    return logits, tags


def logistic_model():
    train = load_split("train")
    vecs = [
        TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                        ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", lowercase=False, ngram_range=(2, 5), min_df=3,
                        sublinear_tf=True),
    ]  # fmt: skip
    texts = [" ".join(tokenize(t, normalized=True)) for t in train["norm"]]
    clf = LogisticRegression(C=0.3, class_weight="balanced", max_iter=1000, random_state=SEED)
    clf.fit(hstack([v.fit_transform(texts) for v in vecs]).tocsr(), train["label"].map(LABEL2ID))

    def f(token_lists):
        x = hstack([v.transform([" ".join(t) for t in token_lists]) for v in vecs]).tocsr()
        return clf.decision_function(x).astype(np.float32), None

    return f


def cnn_model(name: str):
    ckpt = torch.load(MODEL_DIR / "teacher" / f"{name}.pt", map_location="cpu")
    model = ViToxicCNN(**ckpt["config"])
    model.load_state_dict(ckpt["state"])
    table = SubwordTable(ckpt["config"]["buckets"])
    return (lambda t: predict(model, ckpt["vocab"], table, t)), ckpt


def numpy_model(clf: ToxicClassifier):
    def f(token_lists):
        out = [
            clf.forward(t) if t else (np.array([9.0, 0, 0, 0]), np.zeros(0)) for t in token_lists
        ]
        tags = []
        for tokens, (_, s) in zip(token_lists, out, strict=True):
            p = np.zeros(len(tokens), np.float32)
            p[: len(s)] = 1 / (1 + np.exp(-s))
            tags.append(p)
        return np.stack([o[0] for o in out]).astype(np.float32), tags

    return f


def teacher_model():
    model = Teacher()
    model.load_state_dict(torch.load(MODEL_DIR / "teacher" / "model.pt", map_location="cpu"))
    encoder = Encoder(AutoTokenizer.from_pretrained(NAME))
    return lambda t: run(model, encoder, t)


def boot(fn, n, times=500):
    rng = np.random.default_rng(0)
    v = [fn(rng.integers(0, n, n)) for _ in range(times)]
    return [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]


def toxic_scores(truth, logits) -> dict:
    truth, p = np.asarray(truth).astype(int), softmax(logits)[:, TOXIC].sum(1)
    pred = p > 0.5
    return {
        "n": len(truth),
        "auroc": float(roc_auc_score(truth, p)),
        "auroc_ci95": boot(lambda i: roc_auc_score(truth[i], p[i]), len(truth)),
        "f1_macro": float(f1_score(truth, pred, average="macro")),
        "precision": float(precision_score(truth, pred, zero_division=0)),
        "recall": float(recall_score(truth, pred, zero_division=0)),
    }


def flags(out, rule) -> np.ndarray:
    logits, tags = out
    toxicity = softmax(logits)[:, TOXIC].sum(1)
    return np.concatenate([flag_tokens(t, p, rule) for t, p in zip(tags, toxicity, strict=True)])


def span_scores(truth, out, rule) -> dict:
    a, b = np.concatenate(truth), flags(out, rule)
    return {"f1": float(f1_score(a, b)), "precision": float(precision_score(a, b)),
            "recall": float(recall_score(a, b)), "rule": rule}  # fmt: skip


def best_rule(f, dev) -> dict:
    """Ngưỡng tối đa hóa F0,5 trên ViHOS dev: che nhầm từ bình thường tệ hơn là bỏ sót."""
    out = f(dev["tokens"].tolist())
    truth = np.concatenate(dev["tags"].tolist())
    rules = [
        {"low": round(float(v), 2), "high": 0.6, "gate": 0.5} for v in np.arange(0.2, 0.61, 0.05)
    ]
    return max(rules, key=lambda r: fbeta_score(truth, flags(out, r), beta=0.5))


def main() -> None:
    test, human = load_split("test"), load_human()
    vihos, dev, victsd = load_vihos("test"), load_vihos("dev"), load_victsd("train")
    import pandas as pd

    victsd = pd.concat([victsd, load_victsd("valid"), load_victsd("test")], ignore_index=True)
    y = test["label"].map(LABEL2ID).to_numpy()
    sets = {
        "test": [tokenize(t, normalized=True) for t in test["norm"]],
        "human": [tokenize(t, normalized=True) for t in human["norm"]],
        "vihos": vihos["tokens"].tolist(),
        "victsd": [tokenize(normalize(t), normalized=True) for t in victsd["text"]],
    }
    p1, p2, llm = (human[c].map(LABEL2ID).to_numpy()
                   for c in ("label_person1", "label_person2", "label_llm"))  # fmt: skip
    both = p1 == p2

    student, ckpt = cnn_model("student")
    rule = best_rule(student, dev)
    size = export(
        {k: v.numpy() for k, v in ckpt["state"].items()}, ckpt["config"], ckpt["vocab"],
        ROOT / "web" / "model", span_rule=rule,
    )  # fmt: skip
    web = numpy_model(ToxicClassifier.load())
    params = sum(v.numel() for v in ckpt["state"].values())
    models = {
        "keyword": ("Danh sách từ cấm", "Luật", 0, keyword_model),
        "logreg": ("TF-IDF + Logistic Regression", "Tuyến tính", None, logistic_model()),
        "cnn_hard": ("ViToxicCNN, học nhãn gốc", "CNN", params, cnn_model("cnn_hard")[0]),
        "student": ("ViToxicCNN chưng cất (bản web)", "CNN", params, web),
        "visobert": ("ViSoBERT tinh chỉnh", "Transformer", 98_159_621, teacher_model()),
    }
    results = {
        "web_model": size | {"parameters": params, "span_rule": rule},
        "models": {},
    }
    for key, (name, family, n_params, f) in models.items():
        out = {k: f(v) for k, v in sets.items()}
        logits = out["test"][0]
        h = out["human"][0].argmax(1)
        row = {
            "name": name, "family": family, "parameters": n_params,
            "test": evaluate(y, logits.argmax(1), softmax(logits)),
            "human": {
                "kappa_person1": float(cohen_kappa_score(h, p1)),
                "kappa_person2": float(cohen_kappa_score(h, p2)),
                "consensus_accuracy": float((h[both] == p1[both]).mean()),
                "consensus_n": int(both.sum()),
                "kappa_mean_ci95": boot(lambda i, h=h: (cohen_kappa_score(h[i], p1[i])
                                        + cohen_kappa_score(h[i], p2[i])) / 2, len(h)),
            },
            "vihos": toxic_scores(vihos["toxic"], out["vihos"][0]),
            "victsd": toxic_scores(victsd["toxic"], out["victsd"][0]),
        }  # fmt: skip
        if out["vihos"][1] is not None:
            r = rule if key == "student" else best_rule(f, dev)
            row["spans"] = span_scores(vihos["tags"].tolist(), out["vihos"], r)
        results["models"][key] = row
        print(f"{name:34s} test {row['test']['balanced']['f1_macro']:.3f}  "
              f"kappa {row['human']['kappa_person1']:.3f}/{row['human']['kappa_person2']:.3f}  "
              f"đồng thuận {row['human']['consensus_accuracy']:.3f}  "
              f"ViHOS {row['vihos']['f1_macro']:.3f}/{row['vihos']['auroc']:.3f}  "
              f"ViCTSD {row['victsd']['auroc']:.3f}  "
              f"cụm {row.get('spans', {}).get('f1', float('nan')):.3f}", flush=True)  # fmt: skip

    def table(a, b):
        return [[int(((a == i) & (b == j)).sum()) for j in range(4)] for i in range(4)]

    results["annotation"] = {
        "labels": LABELS,
        "llm_vs_person1": table(llm, p1), "llm_vs_person2": table(llm, p2),
        "person1_vs_person2": table(p1, p2),
        "kappa": {"person1_person2": float(cohen_kappa_score(p1, p2)),
                  "llm_person1": float(cohen_kappa_score(llm, p1)),
                  "llm_person2": float(cohen_kappa_score(llm, p2))},
        "consensus_accuracy_llm": float((llm[both] == p1[both]).mean()),
    }  # fmt: skip
    (METRIC_DIR / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
