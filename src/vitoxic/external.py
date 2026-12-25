"""Ba bộ dữ liệu do người gán nhãn, tải từ Hugging Face Hub (không phân phối lại trong repo).

* ViHOS (Hoang và cộng sự, EACL 2023, giấy phép MIT): 11k bình luận, đánh dấu từng cụm từ thù ghét
  hoặc xúc phạm. Dùng để huấn luyện: câu có cụm được đánh dấu là "độc hại", đồng thời dạy mô hình
  chỉ ra vị trí của cụm đó.
* ViHSD (Luu và cộng sự, 2021): 33k bình luận mạng xã hội, nhãn CLEAN, OFFENSIVE, HATE. Dùng để huấn
  luyện và để so với các kết quả đã công bố. ViHOS lấy câu từ chính bộ này nên hai bộ trùng nhau
  nhiều; :func:`load_human_pool` gộp lại và bỏ mọi câu gần trùng với các tập đánh giá.
* ViCTSD (Nguyen và cộng sự, 2021, chỉ dùng cho nghiên cứu): 10k bình luận báo điện tử có nhãn
  ``Toxicity``. **Không** dùng để huấn luyện, chỉ để kiểm tra khả năng tổng quát hóa.
"""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd

from .config import DATA_DIR
from .data import NEAR_DUP, load_split, max_jaccard
from .preprocessing import dedup_key, tokenize, tokenize_with_offsets

CACHE = DATA_DIR / "external"


def _csv(repo: str, path: str) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    local = hf_hub_download(repo, path, repo_type="dataset", local_dir=CACHE / repo.split("/")[1])
    return pd.read_csv(local)


def label_tokens(text: str, toxic_chars: set[int]) -> tuple[list[str], np.ndarray]:
    """Chuyển nhãn theo ký tự thành nhãn 0/1 theo token (đúng khi ít nhất nửa token bị đánh dấu)."""
    tokens = tokenize_with_offsets(text)
    tags = [
        sum(i in toxic_chars for i in range(t.start, t.end)) * 2 >= max(1, t.end - t.start)
        for t in tokens
    ]
    return [t.text for t in tokens], np.array(tags, dtype=np.int8)


def load_vihos(split: str) -> pd.DataFrame:
    """``split`` là train, dev hoặc test. Trả về cột ``text, tokens, tags, toxic``."""
    path = "test/test.csv" if split == "test" else f"train_span_extraction/{split}.csv"
    df = _csv("phusroyal/ViHOS", path)
    rows = []
    for text, spans in zip(df["content"].astype(str), df["index_spans"], strict=True):
        chars = set(ast.literal_eval(spans))
        tokens, tags = label_tokens(text, chars)
        if tokens:
            rows.append((text, tokens, tags, bool(chars)))
    return pd.DataFrame(rows, columns=["text", "tokens", "tags", "toxic"])


def load_victsd(split: str = "test") -> pd.DataFrame:
    df = _csv("tarudesu/ViCTSD", f"ViCTSD_{split}.csv")
    return pd.DataFrame({"text": df["Comment"].astype(str), "toxic": df["Toxicity"] == 1})


def load_vihsd(split: str) -> pd.DataFrame:
    """``split`` là train, dev hoặc test. ``level``: 0 CLEAN, 1 OFFENSIVE, 2 HATE."""
    df = _csv("visolex/ViHSD", "ViHSD.csv")
    df = df[df["type"] == split]
    out = pd.DataFrame({"text": df["free_text"].astype(str), "level": df["label_id"].astype(int)})
    out["tokens"] = out["text"].map(tokenize)
    return out[out["tokens"].map(len) > 0].reset_index(drop=True)


def external_held_keys() -> list[str]:
    """Khóa của mọi câu dùng để đánh giá trong ba bộ bên ngoài."""
    parts = [load_vihos(s) for s in ("dev", "test")] + [load_vihsd(s) for s in ("dev", "test")]
    parts += [load_victsd(s) for s in ("train", "valid", "test")]
    return [k for df in parts for k in df["text"].map(dedup_key) if k]


def load_human_pool() -> pd.DataFrame:
    """ViHOS train gộp với ViHSD train, không còn câu nào gần trùng với một tập đánh giá.

    Cột ``tokens, tags, toxic, level``; ``tags`` là None với câu chỉ có trong ViHSD, ``level`` là -1
    với câu chỉ có trong ViHOS.
    """
    vihos, vihsd = load_vihos("train"), load_vihsd("train")
    for df in (vihos, vihsd):
        df["key"] = df["text"].map(dedup_key)
    vihsd = vihsd[vihsd["key"] != ""].drop_duplicates("key")
    level = dict(zip(vihsd["key"], vihsd["level"], strict=True))
    vihos["level"] = [level.get(k, -1) for k in vihos["key"]]
    only = vihsd[~vihsd["key"].isin(set(vihos["key"]))].copy()
    only["tags"], only["toxic"] = None, only["level"] > 0
    columns = ["key", "tokens", "tags", "toxic", "level"]
    pool = pd.concat([vihos[columns], only[columns]], ignore_index=True)
    held = load_split(["val", "test", "human"])["text"].map(dedup_key).tolist()
    held += external_held_keys()
    near = max_jaccard(pool["key"].tolist(), held) >= NEAR_DUP
    return pool[~near].drop(columns="key").reset_index(drop=True)


def load_own_train() -> pd.DataFrame:
    """Tập train của nhóm, bỏ thêm câu gần trùng với các bộ đánh giá bên ngoài."""
    df = load_split("train")
    near = max_jaccard(df["text"].map(dedup_key).tolist(), external_held_keys()) >= NEAR_DUP
    return df[~near].reset_index(drop=True)
