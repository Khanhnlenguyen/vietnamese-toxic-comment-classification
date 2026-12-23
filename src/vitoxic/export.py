"""Xuất ViToxicCNN thành ``model.json`` + ``model.bin`` (int8) dùng chung cho Python và web."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import LABELS
from .hashing import NGRAM_SIZES
from .preprocessing import RULE_SOURCES, TOKEN_SOURCE

RENAME = {"word.weight": "word", "sub.weight": "sub"}


def export(state: dict, config: dict, vocab: dict[str, int], out: Path, **extra) -> dict:
    """Lượng tử hóa đối xứng int8 theo từng dòng; bias giữ nguyên float32."""
    out.mkdir(parents=True, exist_ok=True)
    blob, specs = bytearray(), []

    def put(raw: bytes) -> int:
        blob.extend(b"\0" * (-len(blob) % 4))
        offset = len(blob)
        blob.extend(raw)
        return offset

    for name, tensor in state.items():
        a = np.asarray(tensor, dtype=np.float32)
        spec = {"name": RENAME.get(name, name), "shape": list(a.shape)}
        if a.ndim == 1:
            spec |= {"dtype": "float32", "offset": put(a.astype("<f4").tobytes())}
        else:
            peak = np.abs(a).reshape(len(a), -1).max(1)
            scale = np.where(peak > 0, peak / 127, 1.0).astype("<f4")
            q = np.rint(a / scale.reshape(-1, *[1] * (a.ndim - 1))).astype(np.int8)
            spec |= {"dtype": "int8", "scale_offset": put(scale.tobytes())}
            spec |= {"offset": put(q.tobytes())}
        specs.append(spec)

    words = [w for w, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    meta = {
        "format": 1,
        "labels": LABELS,
        "config": config,
        "ngrams": list(NGRAM_SIZES),
        "rules": [list(r) for r in RULE_SOURCES],
        "token": TOKEN_SOURCE,
        "bytes": len(blob),
        **extra,
        "tensors": specs,
        "vocab": words,
    }
    (out / "model.bin").write_bytes(bytes(blob))
    text = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
    (out / "model.json").write_text(text, encoding="utf-8")
    return {"bytes": len(blob), "json_bytes": len(text.encode())}
