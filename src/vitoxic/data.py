"""Đọc dữ liệu và chia tập không rò rỉ.

Quy trình của phiên bản 3:

1. Tách riêng 500 bình luận đã được hai người gán nhãn (``human``), không dùng để huấn luyện.
2. Gộp các bình luận giống nhau sau chuẩn hóa thành một nhóm; cả nhóm luôn nằm cùng một tập.
3. Chia phân tầng 80/10/10 trên phân bố nhãn tự nhiên.
4. Bỏ khỏi train những câu trùng từ 80% số từ trở lên với một câu trong val, test hoặc human.
5. Tăng cường dữ liệu (nếu dùng) chỉ diễn ra trên train.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import train_test_split

from .config import DATA_DIR, HUMAN_CSV, LABELED_CSV, SEED, SPLIT_CSV
from .preprocessing import dedup_key, normalize, tokenize

NEAR_DUP = 0.8


def load_labeled() -> pd.DataFrame:
    df = pd.read_csv(LABELED_CSV, encoding="utf-8-sig")
    df["STT"] = df["STT"].astype(int)
    df["text"] = df["text"].fillna("").astype(str)
    return df


def max_jaccard(queries: list[str], corpus: list[str], chunk: int = 1000) -> np.ndarray:
    """Độ tương đồng Jaccard lớn nhất (theo tập từ) của từng câu truy vấn với ``corpus``."""
    vocab: dict[str, int] = {}

    def matrix(texts):
        rows, cols = [], []
        for i, t in enumerate(texts):
            ids = {vocab.setdefault(w, len(vocab)) for w in t.split()}
            rows += [i] * len(ids)
            cols += ids
        return rows, cols, len(texts)

    cr, cc, cn = matrix(corpus)
    qr, qc, qn = matrix(queries)
    shape = len(vocab)
    c = sp.csr_matrix((np.ones(len(cr), np.float32), (cr, cc)), (cn, shape))
    q = sp.csr_matrix((np.ones(len(qr), np.float32), (qr, qc)), (qn, shape))
    c_size, q_size = np.asarray(c.sum(1)).ravel(), np.asarray(q.sum(1)).ravel()
    out, ct = np.zeros(qn, np.float32), c.T.tocsr()
    for s in range(0, qn, chunk):
        inter = (q[s : s + chunk] @ ct).tocsr()
        for i in range(inter.shape[0]):
            lo, hi = inter.indptr[i], inter.indptr[i + 1]
            if hi > lo:
                v, j = inter.data[lo:hi], inter.indices[lo:hi]
                out[s + i] = (v / (q_size[s + i] + c_size[j] - v)).max()
    return out


def build_splits(df: pd.DataFrame | None = None, seed: int = SEED) -> pd.DataFrame:
    df = load_labeled() if df is None else df.copy()
    df["key"] = df["text"].map(dedup_key)
    df["split"] = ""

    human = pd.read_csv(HUMAN_CSV, encoding="utf-8-sig")
    human_keys = set(human["text"].map(dedup_key))
    df.loc[df["text"].isin(set(human["text"])), "split"] = "human"
    # Bản sao gần giống của mẫu human không được lọt vào các tập khác.
    df.loc[(df["split"] == "") & df["key"].isin(human_keys), "split"] = "dropped"
    df.loc[(df["split"] == "") & (df["key"] == ""), "split"] = "dropped"

    rest = df[df["split"] == ""]
    groups = rest.groupby("key")["label"].agg(lambda s: s.mode().iat[0])
    g_train, g_tmp = train_test_split(groups, test_size=0.2, random_state=seed, stratify=groups)
    g_val, g_test = train_test_split(g_tmp, test_size=0.5, random_state=seed, stratify=g_tmp)
    where = {k: "train" for k in g_train.index}
    where |= {k: "val" for k in g_val.index} | {k: "test" for k in g_test.index}
    df.loc[rest.index, "split"] = rest["key"].map(where)
    # Trong val/test chỉ giữ một đại diện của mỗi nhóm.
    dup = df["split"].isin(["val", "test"]) & df.duplicated(["split", "key"])
    df.loc[dup, "split"] = "dropped"

    held = df[df["split"].isin(["val", "test", "human"])]
    train = df[df["split"] == "train"]
    near = max_jaccard(train["key"].tolist(), held["key"].tolist()) >= NEAR_DUP
    df.loc[train.index[near], "split"] = "dropped"
    return df[["STT", "label", "split"]]


def refresh_splits(splits: pd.DataFrame) -> pd.DataFrame:
    """Giữ nguyên val, test, human; bỏ thêm câu train vừa thành gần trùng khi luật chuẩn hóa đổi.

    Nhờ vậy điểm của các phiên bản vẫn so được với nhau trên cùng một tập test.
    """
    df = load_labeled().drop(columns="label").merge(splits, on="STT")
    keys = df["text"].map(dedup_key)
    train = df["split"] == "train"
    held = keys[df["split"].isin(["val", "test", "human"])]
    near = max_jaccard(keys[train].tolist(), held.tolist()) >= NEAR_DUP
    df.loc[df.index[train][near], "split"] = "dropped"
    return df[splits.columns]


def load_split(name: str | list[str]) -> pd.DataFrame:
    """Đọc một hoặc nhiều tập của phiên bản 3, kèm cột ``norm`` đã chuẩn hóa."""
    names = [name] if isinstance(name, str) else name
    splits = pd.read_csv(SPLIT_CSV)
    df = load_labeled().drop(columns="label").merge(splits, on="STT")
    df = df[df["split"].isin(names)].reset_index(drop=True)
    df["norm"] = df["text"].map(normalize)
    return df


def load_human() -> pd.DataFrame:
    """500 mẫu có nhãn của hai người, kèm nhãn LLM."""
    h = pd.read_csv(HUMAN_CSV, encoding="utf-8-sig")
    h["norm"] = h["text"].map(normalize)
    return h


def load_unlabeled() -> list[str]:
    """Bình luận thô bị loại ở bước lọc của môn học (quá ngắn, không dấu, trùng...).

    Chỉ dùng để chưng cất. Đã bỏ mọi câu trùng hoặc gần trùng với val, test và human.
    """
    raw = pd.concat(
        pd.read_csv(DATA_DIR / "1_raw_data" / f"raw_{name}.csv", encoding="utf-8-sig")
        for name in ("google_play", "youtube")
    )
    raw["key"] = raw["text"].map(dedup_key)
    raw = raw[raw["key"] != ""].drop_duplicates("key")
    held = load_split(["val", "test", "human"])["text"].map(dedup_key)
    known = set(held) | set(load_split("train")["text"].map(dedup_key))
    raw = raw[~raw["key"].isin(known)]
    near = max_jaccard(raw["key"].tolist(), held.tolist()) >= NEAR_DUP
    return [t for t in raw["text"][~near] if 0 < len(tokenize(t)) <= 300]
