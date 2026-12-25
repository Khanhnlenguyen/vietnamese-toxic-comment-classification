"""Gom số liệu dùng chung cho notebook trực quan và README: mỗi nguồn có bao nhiêu câu, dùng vào việc gì."""

from __future__ import annotations

import json

import pandas as pd

from vitoxic.config import METRIC_DIR, ROOT, SPLIT_CSV
from vitoxic.data import load_labeled, load_unlabeled
from vitoxic.external import load_human_pool, load_own_train, load_vihos, load_vihsd


def vn(value: float, digits: int = 0) -> str:
    return f"{value:,.{digits}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def gather() -> dict:
    results = json.loads((METRIC_DIR / "results.json").read_text(encoding="utf-8"))
    own, pool, raw = load_own_train(), load_human_pool(), load_unlabeled()
    df = load_labeled().drop(columns="label").merge(pd.read_csv(SPLIT_CSV), on="STT")
    kind = {"train": "train", "val": "dev", "test": "exam", "human": "exam", "dropped": "out"}
    links = df.groupby(["source", df["split"].map(kind)]).size().to_dict()
    # Phần train còn bị bỏ thêm vì gần trùng với đề thi của ba bộ bên ngoài.
    for source, n in own["source"].value_counts().items():
        extra = links[source, "train"] - int(n)
        links[source, "train"] -= extra
        links[source, "out"] = links.get((source, "out"), 0) + extra
    links["raw", "train"] = len(raw)
    n_vihos = int(pool["tags"].notna().sum())
    # Thầy "a" học trọn ViHOS train, nên câu test gần trùng với nó bị loại khỏi đề thi.
    exam = {k: results["models"]["student"][k]["n"] for k in ("vihos", "vihsd", "victsd")}
    for name, load, learn in (("vihos", load_vihos, len(load_vihos("train"))),
                              ("vihsd", load_vihsd, len(pool) - n_vihos)):  # fmt: skip
        total, dev = sum(len(load(s)) for s in ("train", "dev", "test")), len(load("dev"))
        links |= {(name, "train"): learn, (name, "dev"): dev, (name, "exam"): exam[name],
                  (name, "out"): total - learn - dev - exam[name]}  # fmt: skip
    links["victsd", "exam"] = exam["victsd"]
    web = results["web_model"]
    return {
        "own": len(own), "pool": links["vihos", "train"] + links["vihsd", "train"], "raw": len(raw), "links": links, "results": results,
        "teacher": results["models"]["visobert"]["parameters"] / 2, "student": web["parameters"],
        "bytes": sum(p.stat().st_size for p in (ROOT / "web" / "model").iterdir()),
        "exam": sum(v for (_, b), v in links.items() if b == "exam"),
    }  # fmt: skip
