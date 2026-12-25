"""Tạo ``data/4_leakfree_v3/splits.csv`` (cột ``STT, label, split``).

``--refresh`` giữ nguyên val, test và human đã công bố, chỉ lọc lại train sau khi đổi luật chuẩn hóa.
"""

from __future__ import annotations

import argparse

import pandas as pd

from vitoxic.config import SPLIT_CSV
from vitoxic.data import build_splits, refresh_splits

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    splits = refresh_splits(pd.read_csv(SPLIT_CSV)) if args.refresh else build_splits()
    SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(SPLIT_CSV, index=False)
    print(pd.crosstab(splits["split"], splits["label"], margins=True))
