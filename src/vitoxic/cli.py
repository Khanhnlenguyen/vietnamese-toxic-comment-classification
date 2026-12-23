"""Dòng lệnh: ``vitoxic "bình luận"`` hoặc ``vitoxic --file binh_luan.txt``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .inference import DEFAULT_MODEL, ToxicClassifier

VI = {"clean": "sạch", "offensive": "xúc phạm", "hate_speech": "thù ghét", "spam": "spam"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vitoxic", description="Chấm bình luận tiếng Việt.")
    ap.add_argument("text", nargs="*", help="bình luận; bỏ trống để đọc từ --file hoặc stdin")
    ap.add_argument("--file", type=Path, help="tệp văn bản, mỗi dòng một bình luận")
    ap.add_argument("--json", action="store_true", help="in mỗi kết quả thành một dòng JSON")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="thư mục mô hình")
    args = ap.parse_args(argv)

    if args.text:
        lines = [" ".join(args.text)]
    elif args.file:
        lines = args.file.read_text(encoding="utf-8-sig").splitlines()
    else:
        lines = sys.stdin.read().splitlines()
    lines = [s for s in lines if s.strip()]
    if not lines:
        ap.error("chưa có bình luận nào")

    clf = ToxicClassifier.load(args.model)
    for line in lines:
        r = clf.predict(line)
        if args.json:
            print(json.dumps(r.to_dict(), ensure_ascii=False))
        else:
            print(f"{VI[r.label]:<9} {r.probabilities[r.label]:>4.0%}  {r.masked}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
