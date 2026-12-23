"""Tạo ``data/4_leakfree_v3/splits.csv`` (cột ``STT, label, split``)."""

from __future__ import annotations

import pandas as pd

from vitoxic.config import SPLIT_CSV
from vitoxic.data import build_splits

if __name__ == "__main__":
    splits = build_splits()
    SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(SPLIT_CSV, index=False)
    print(pd.crosstab(splits["split"], splits["label"], margins=True))
