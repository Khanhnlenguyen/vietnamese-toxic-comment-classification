"""Đánh giá mọi mô hình trên cùng năm thước đo, rồi xuất mô hình cho web.

1. Test của nhóm (nhãn LLM, phân bố tự nhiên, không rò rỉ).
2. 500 mẫu có nhãn của hai thành viên.
3. ViHOS test: nhãn người gán, gồm cả vị trí cụm từ độc hại.
4. ViHSD test: nhãn người gán, tỷ lệ độc hại tự nhiên. Có thêm F1-macro ba mức để so với các kết
   quả đã công bố.
5. ViCTSD (toàn bộ 10.000 câu): không xuất hiện khi huấn luyện, đo khả năng tổng quát hóa.

Ngoài ra đo độ bền trước chín kiểu viết né (``vitoxic.evasion``) và đường cong đánh đổi giữa bắt
được với chặn nhầm khi đổi ngưỡng.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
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

from train_student import predict
from train_teacher import TOXIC, run_teachers, softmax
from vitoxic.config import LABEL2ID, LABELS, METRIC_DIR, MODEL_DIR, ROOT, SEED
from vitoxic.data import NEAR_DUP, load_human, load_split, max_jaccard
from vitoxic.evaluation import evaluate
from vitoxic.evasion import KINDS, TRAINED, evade
from vitoxic.export import export
from vitoxic.external import load_victsd, load_vihos, load_vihsd
from vitoxic.inference import ToxicClassifier, flag_tokens
from vitoxic.neural import SubwordTable, ViToxicCNN
from vitoxic.preprocessing import dedup_key, normalize, tokenize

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
    def f(token_lists, **kw):
        probs, tags, level = run_teachers(token_lists, **kw)
        return np.log(probs), tags, level

    return f


def macro_f1(table: np.ndarray) -> float:
    return float((2 * np.diag(table) / np.maximum(table.sum(0) + table.sum(1), 1e-9)).mean())


def calibrate(f, val, dev, hsd) -> np.ndarray:
    """Tìm độ lệch cộng vào logits của offensive, hate_speech, spam trên ba tập dev.

    Mô hình học nhãn mềm thường rụt rè với nhãn hiếm. Trong các độ lệch làm accuracy trên val giảm
    không quá 1 điểm, chọn độ lệch có tổng F1 (val, ViHOS dev, ViHSD dev) cao nhất.
    """
    y = val["label"].map(LABEL2ID).to_numpy()
    v = f([tokenize(t, normalized=True) for t in val["norm"]])[0]
    sides = [(np.asarray(t).astype(int), f(x["tokens"].tolist())[0])
             for t, x in ((dev["toxic"], dev), (hsd["level"] > 0, hsd))]  # fmt: skip

    def table(truth, pred, n):
        return np.bincount(truth * n + pred, minlength=n * n).reshape(n, n)

    base = float((v.argmax(1) == y).mean())
    best, chosen = -1.0, np.zeros(4)
    around, up = np.arange(-3, 4) / 10, np.arange(-2, 11) / 10
    for bias in itertools.product([0.0], around, up, up):
        c = table(y, (v + bias).argmax(1), 4)
        if np.trace(c) / c.sum() < base - 0.01:
            continue
        score = (macro_f1(c) + macro_f1(c / c.sum(1, keepdims=True))) / 2
        for truth, logits in sides:
            toxic = softmax(logits + bias)[:, TOXIC].sum(1) > 0.5
            score += macro_f1(table(truth, toxic.astype(int), 2))
        if score > best:
            best, chosen = score, np.array(bias)
    return chosen


def shifted(f, bias):
    def g(token_lists, **kw):
        logits, *rest = f(token_lists, **kw)
        return logits + bias.astype(np.float32), *rest

    return g


def unseen(df, keys) -> np.ndarray:
    """Đánh dấu câu không gần trùng với ViHOS train, bộ mà thầy ``a`` và bản web cũ học trọn vẹn."""
    return max_jaccard(df["text"].map(dedup_key).tolist(), keys) < NEAR_DUP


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
        "false_alarm": float(pred[truth == 0].mean()),
        "precision": float(precision_score(truth, pred, zero_division=0)),
        "recall": float(recall_score(truth, pred, zero_division=0)),
    }


def flags(out, rule) -> np.ndarray:
    logits, tags = out[:2]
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


def disguised(tokens, tags, kind: str, rng: random.Random) -> list[str]:
    words = [evade(t, kind, rng) if hit else t for t, hit in zip(tokens, tags, strict=True)]
    return tokenize(" ".join(words))


def robustness(models: dict, vihos) -> dict:
    """Tỷ lệ câu độc hại còn bị phát hiện sau khi mọi từ bị đánh dấu được viết né."""
    toxic = vihos[vihos["toxic"] & vihos["tags"].map(lambda t: t.any())]
    clean = vihos[~vihos["toxic"]]
    out = {"n": len(toxic), "seen": list(TRAINED), "models": {}, "false_alarm": {},
           "kinds": [["none", "Viết bình thường"], *([k, v] for k, v in KINDS.items())]}  # fmt: skip

    def rate(f, lists):
        return float((softmax(f(lists)[0])[:, TOXIC].sum(1) > 0.5).mean())

    for key, f in models.items():
        row, alarm = {"none": rate(f, toxic["tokens"].tolist())}, {}
        alarm["none"] = rate(f, clean["tokens"].tolist())
        for kind in KINDS:
            rng = random.Random(SEED)
            row[kind] = rate(f, [disguised(t, g, kind, rng) for t, g in
                                 zip(toxic["tokens"], toxic["tags"], strict=True)])  # fmt: skip
            # Câu bình thường bị bẻ chữ ở một từ bất kỳ không được phép thành độc hại.
            picks = [np.arange(len(t)) == rng.randrange(len(t)) for t in clean["tokens"]]
            alarm[kind] = rate(f, [disguised(t, g, kind, rng) for t, g in
                                   zip(clean["tokens"], picks, strict=True)])  # fmt: skip
        out["models"][key], out["false_alarm"][key] = row, alarm
        print(f"viết né {key:9s}", {k: round(v, 2) for k, v in row.items()}, flush=True)
    return out


def strictness(truth, logits) -> dict:
    truth, p = np.asarray(truth).astype(bool), softmax(logits)[:, TOXIC].sum(1)
    points = [{"t": round(float(t), 2), "caught": float((p[truth] >= t).mean()),
               "wrong": float((p[~truth] >= t).mean())} for t in np.arange(0.05, 0.96, 0.05)]  # fmt: skip
    return {"n": len(truth), "rate": float(truth.mean()), "points": points[::-1]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--previous", help="tên checkpoint của bản web cũ để so sánh")
    args = ap.parse_args()
    test, human = load_split("test"), load_human()
    learned = [dedup_key(t) for t in load_vihos("train")["text"]]
    vihsd, vihos = load_vihsd("test"), load_vihos("test")
    vihos = vihos[unseen(vihos, learned)].reset_index(drop=True)
    fresh = unseen(vihsd, learned)
    dev, victsd = load_vihos("dev"), load_victsd("train")
    print(f"ViHOS test {len(vihos)}, ViHSD test {len(vihsd)}, câu mới {fresh.sum()}", flush=True)
    import pandas as pd

    victsd = pd.concat([victsd, load_victsd("valid"), load_victsd("test")], ignore_index=True)
    y = test["label"].map(LABEL2ID).to_numpy()
    sets = {
        "test": [tokenize(t, normalized=True) for t in test["norm"]],
        "human": [tokenize(t, normalized=True) for t in human["norm"]],
        "vihos": vihos["tokens"].tolist(),
        "vihsd": vihsd["tokens"].tolist(),
        "victsd": [tokenize(normalize(t), normalized=True) for t in victsd["text"]],
    }
    p1, p2, llm = (human[c].map(LABEL2ID).to_numpy()
                   for c in ("label_person1", "label_person2", "label_llm"))  # fmt: skip
    both = p1 == p2

    val, hsd = load_split("val"), load_vihsd("dev")
    bias = {}

    def calibrated(key, f):
        bias[key] = calibrate(f, val, dev, hsd)
        print(f"độ lệch {key}: {bias[key].tolist()}", flush=True)
        return shifted(f, bias[key])

    student, ckpt = cnn_model("student")
    student = calibrated("student", student)
    ckpt["state"]["class_out.bias"] += torch.tensor(bias["student"], dtype=torch.float32)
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
        "cnn_hard": (
            "ViToxicCNN, học nhãn gốc",
            "CNN",
            params,
            calibrated("cnn_hard", cnn_model("cnn_hard")[0]),
        ),
        "student": ("ViToxicCNN chưng cất (bản web)", "CNN", params, web),
        "visobert": (
            "Hai ViSoBERT tinh chỉnh (thầy)",
            "Transformer",
            2 * 98_159_621,
            calibrated("visobert", teacher_model()),
        ),
    }
    results = {
        "web_model": size | {"parameters": params, "span_rule": rule},
        "class_bias": {k: v.tolist() for k, v in bias.items()},
        "models": {},
    }
    for key, (name, family, n_params, f) in models.items():
        # Riêng ViHSD chỉ dùng thầy "b", vì thầy "a" đã học nhiều câu gần trùng với tập test này.
        only = {"weights": {"b": 1.0}} if key == "visobert" else {}
        out = {k: f(v, **(only if k == "vihsd" else {})) for k, v in sets.items()}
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
            "vihsd": toxic_scores(vihsd["level"] > 0, out["vihsd"][0]),
            "victsd": toxic_scores(victsd["toxic"], out["victsd"][0]),
        }  # fmt: skip
        if out["vihos"][1] is not None:
            r = rule if key == "student" else best_rule(f, dev)
            row["spans"] = span_scores(vihos["tags"].tolist(), out["vihos"], r)
        if key == "visobert":
            level, truth = out["vihsd"][2].argmax(1), vihsd["level"]
            row["vihsd"]["three_level_f1_macro"] = float(f1_score(truth, level, average="macro"))
            row["vihsd"]["three_level_accuracy"] = float((level == truth).mean())
        if key == "student":
            results["strictness"] = strictness(vihsd["level"] > 0, out["vihsd"][0])
            row["vihsd_fresh"] = toxic_scores(vihsd["level"][fresh] > 0, out["vihsd"][0][fresh])
        results["models"][key] = row
        print(f"{name:34s} test {row['test']['balanced']['f1_macro']:.3f}  "
              f"kappa {row['human']['kappa_person1']:.3f}/{row['human']['kappa_person2']:.3f}  "
              f"đồng thuận {row['human']['consensus_accuracy']:.3f}  "
              f"ViHOS {row['vihos']['f1_macro']:.3f}/{row['vihos']['auroc']:.3f}  "
              f"ViHSD {row['vihsd']['f1_macro']:.3f}/{row['vihsd']['auroc']:.3f}  "
              f"ViCTSD {row['victsd']['auroc']:.3f}  "
              f"cụm {row.get('spans', {}).get('f1', float('nan')):.3f}", flush=True)  # fmt: skip

    results["robustness"] = robustness({k: v[3] for k, v in models.items()}, vihos)
    if args.previous:
        # Bản web trước đó, chấm bằng đúng những thước đo trên để biết bản mới hơn ở đâu.
        old = calibrated("previous", cnn_model(args.previous)[0])
        out = {k: old(v) for k, v in sets.items()}
        h = out["human"][0].argmax(1)
        results["previous"] = {
            "test": evaluate(y, out["test"][0].argmax(1), softmax(out["test"][0])),
            "kappa": [float(cohen_kappa_score(h, p)) for p in (p1, p2)],
            "vihos": toxic_scores(vihos["toxic"], out["vihos"][0]),
            "vihsd_fresh": toxic_scores(vihsd["level"][fresh] > 0, out["vihsd"][0][fresh]),
            "victsd": toxic_scores(victsd["toxic"], out["victsd"][0]),
            "spans": span_scores(vihos["tags"].tolist(), out["vihos"], best_rule(old, dev)),
            "robustness": robustness({"previous": old}, vihos),
        }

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
    (METRIC_DIR / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
