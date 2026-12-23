"""Hai bộ dữ liệu do người gán nhãn, tải từ Hugging Face Hub (không phân phối lại trong repo).

* ViHOS (Hoang và cộng sự, EACL 2023, giấy phép MIT): 11k bình luận, đánh dấu từng cụm từ thù ghét
  hoặc xúc phạm. Dùng để huấn luyện: câu có cụm được đánh dấu là "độc hại", đồng thời dạy mô hình
  chỉ ra vị trí của cụm đó.
* ViCTSD (Nguyen và cộng sự, 2021, chỉ dùng cho nghiên cứu): 10k bình luận báo điện tử có nhãn
  ``Toxicity``. **Không** dùng để huấn luyện, chỉ để kiểm tra khả năng tổng quát hóa.
"""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd

from .config import DATA_DIR
from .preprocessing import tokenize_with_offsets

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
