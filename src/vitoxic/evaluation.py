"""Chỉ số đánh giá.

Tập test của phiên bản 3 giữ phân bố nhãn tự nhiên, trong khi tập test ở môn học cân bằng
750 mẫu mỗi nhãn. Để so sánh được, mỗi mô hình được báo cáo hai bộ số:

* ``natural``: tính trực tiếp trên phân bố tự nhiên.
* ``balanced``: gán trọng số để mỗi nhãn đóng góp ngang nhau, tương đương một tập test cân bằng.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from .config import LABELS

IDS = list(range(len(LABELS)))


def class_weights(y: np.ndarray) -> np.ndarray:
    counts = np.bincount(y, minlength=len(LABELS)).astype(float)
    return (len(y) / np.maximum(counts, 1) / (counts > 0).sum())[y]


def _summary(y, pred, w=None) -> dict:
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, labels=IDS, sample_weight=w, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y, pred, sample_weight=w)),
        "f1_macro": float(f.mean()),
        "precision_macro": float(p.mean()),
        "recall_macro": float(r.mean()),
        "per_class": {
            name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i])}
            for i, name in enumerate(LABELS)
        },
    }


def bootstrap_f1(y, pred, n: int = 1000, seed: int = 0) -> dict:
    """Khoảng tin cậy 95% của F1-macro, lấy mẫu lại trong từng nhãn."""
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y == c) for c in IDS]
    k = len(IDS)
    cms = np.stack(
        [
            rng.multinomial(len(ix), np.bincount(pred[ix], minlength=k) / len(ix), size=n)
            for ix in by_class
        ],
        axis=1,
    ).astype(float)  # (n, nhãn thật, nhãn dự đoán)

    def f1(cm):
        tp = np.einsum("nii->ni", cm)
        return (2 * tp / np.maximum(cm.sum(1) + cm.sum(2), 1e-9)).mean(1)

    bal = cms / cms.sum(2, keepdims=True)
    return {
        "natural": [float(v) for v in np.percentile(f1(cms), [2.5, 97.5])],
        "balanced": [float(v) for v in np.percentile(f1(bal), [2.5, 97.5])],
    }


def evaluate(y, pred, prob=None) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    out = {
        "n": len(y),
        "natural": _summary(y, pred),
        "balanced": _summary(y, pred, class_weights(y)),
        "f1_macro_ci95": bootstrap_f1(y, pred),
        "confusion": confusion_matrix(y, pred, labels=IDS).tolist(),
    }
    if prob is not None:
        prob = np.asarray(prob)
        out["average_precision"] = {
            name: float(average_precision_score(y == i, prob[:, i]))
            for i, name in enumerate(LABELS)
        }
        out["ece"] = expected_calibration_error(y, prob)
    return out


def expected_calibration_error(y, prob, bins: int = 15) -> float:
    conf, hit = prob.max(1), prob.argmax(1) == y
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return float(
        sum(abs(hit[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean()
            for b in range(bins) if (idx == b).any())
    )  # fmt: skip


def f1_macro_balanced(y, pred) -> float:
    y = np.asarray(y)
    return float(f1_score(y, pred, labels=IDS, average="macro", sample_weight=class_weights(y)))
