"""Hằng số dùng chung cho toàn bộ dự án."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
METRIC_DIR = REPORT_DIR / "metrics"
FIGURE_DIR = REPORT_DIR / "figures"

LABELED_CSV = DATA_DIR / "2_labeled_data" / "DATA_LABELED.csv"
HUMAN_CSV = DATA_DIR / "2_labeled_data" / "500_mau_human_review.csv"
SPLIT_CSV = DATA_DIR / "4_leakfree_v3" / "splits.csv"
COURSE_DIR = DATA_DIR / "3_processed_data"

LABELS: list[str] = ["clean", "offensive", "hate_speech", "spam"]
LABEL2ID: dict[str, int] = {name: i for i, name in enumerate(LABELS)}
ID2LABEL: dict[int, str] = dict(enumerate(LABELS))

SEED = 42
