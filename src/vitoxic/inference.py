"""Suy luận chỉ bằng NumPy, đọc cùng tệp trọng số int8 với bản web.

Ví dụ::

    from vitoxic import ToxicClassifier

    clf = ToxicClassifier.load()
    r = clf.predict("App ngu vl, bug hoài không fix")
    r.label, r.probabilities, r.masked
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import LABELS, ROOT
from .hashing import subword_ids
from .preprocessing import Token, _prepare, tokenize_with_offsets

DEFAULT_MODEL = ROOT / "web" / "model"
MAX_TOKENS = 400


@dataclass
class TokenScore:
    text: str
    start: int
    end: int
    toxicity: float
    flagged: bool


@dataclass
class Prediction:
    text: str
    label: str
    probabilities: dict[str, float]
    tokens: list[TokenScore]
    masked: str

    @property
    def toxicity(self) -> float:
        return self.probabilities["offensive"] + self.probabilities["hate_speech"]

    def to_dict(self) -> dict:
        return asdict(self) | {"toxicity": self.toxicity}


def mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    """Thay chữ trong các đoạn được chọn bằng dấu ``*``, giữ lại chữ cái đầu."""
    chars = list(text)
    for start, end in dict.fromkeys(spans):  # nhiều token có thể cùng trỏ về một đoạn gốc
        letters = [i for i in range(start, end) if chars[i].isalnum()]
        for i in letters[1:] or letters:
            chars[i] = "*"
    return "".join(chars)


def flag_tokens(scores: np.ndarray, toxicity: float, rule: dict[str, float]) -> np.ndarray:
    """Chọn token cần che: rất độc hại, hoặc đáng ngờ khi cả câu cũng độc hại."""
    return (scores >= rule["high"]) | ((scores >= rule["low"]) & (toxicity >= rule["gate"]))


def _relu(x):
    return np.maximum(x, 0)


class ToxicClassifier:
    def __init__(self, meta: dict, tensors: dict[str, np.ndarray]):
        self.meta, self.t = meta, tensors
        self.vocab = {w: i for i, w in enumerate(meta["vocab"])}
        self.buckets = meta["config"]["buckets"]
        self.rule = meta["span_rule"]
        self._sub_cache: dict[str, np.ndarray] = {}

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL) -> ToxicClassifier:
        path = Path(path)
        meta = json.loads((path / "model.json").read_text(encoding="utf-8"))
        blob = (path / "model.bin").read_bytes()
        tensors = {}
        for spec in meta["tensors"]:
            shape, n = spec["shape"], int(np.prod(spec["shape"]))
            if spec["dtype"] == "float32":
                values = np.frombuffer(blob, "<f4", n, spec["offset"]).reshape(shape)
            else:  # int8, mỗi dòng của trục 0 có một hệ số riêng
                scale = np.frombuffer(blob, "<f4", shape[0], spec["scale_offset"])
                q = np.frombuffer(blob, np.int8, n, spec["offset"]).reshape(shape)
                values = q * scale.reshape(-1, *[1] * (len(shape) - 1))
            tensors[spec["name"]] = values.astype(np.float32)
        return cls(meta, tensors)

    # ------------------------------------------------------------------ mạng nơ-ron

    def _embed(self, token: str) -> np.ndarray:
        v = self._sub_cache.get(token)
        if v is None:
            word = self.t["word"][self.vocab.get(token, 1)]
            v = word + self.t["sub"][subword_ids(token, self.buckets)].mean(0)
            if len(self._sub_cache) < 50_000:
                self._sub_cache[token] = v
        return v

    def _conv(self, x: np.ndarray, name: str, step: int = 1) -> np.ndarray:
        """Tích chập giữ nguyên độ dài, giãn cách ``step``. ``x``: (n, vào); trọng số: (ra, vào, k)."""
        w, b = self.t[f"{name}.weight"], self.t[f"{name}.bias"]
        k = w.shape[2]
        half = k // 2 * step
        padded = np.pad(x, ((half, half), (0, 0)))
        windows = np.stack([padded[i * step : i * step + len(x)] for i in range(k)], 2)
        return windows.reshape(len(x), -1) @ w.reshape(w.shape[0], -1).T + b

    def trace(self, tokens: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Trả về (ma trận đặc trưng token x kênh, logit độc hại của từng token)."""
        x = np.stack([self._embed(t) for t in tokens[:MAX_TOKENS]])
        x = np.concatenate([_relu(self._conv(x, f"convs.{i}")) for i in range(3)], 1)
        x = _relu(self._conv(x, "mix"))
        for i, step in enumerate(self.meta["config"].get("wide", [])):
            x = x + _relu(self._conv(x, f"wide.{i}", step))
        return x, x @ self.t["token_out.weight"][0] + self.t["token_out.bias"][0]

    def features(self, tokens: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Trả về (véc-tơ đặc trưng của câu, logit độc hại của từng token)."""
        x, spans = self.trace(tokens)
        spot = 1 / (1 + np.exp(-spans.max()))
        return np.concatenate([x.max(0), x.mean(0), [spot]]), spans

    def forward(self, tokens: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Trả về (logits của câu, logit độc hại của từng token)."""
        pooled, spans = self.features(tokens)
        return self.t["class_out.weight"] @ pooled + self.t["class_out.bias"], spans

    # ------------------------------------------------------------------ giao diện

    def predict(self, text: str) -> Prediction:
        text = _prepare(text)
        tokens: list[Token] = tokenize_with_offsets(text)
        if not tokens:
            probs = np.array([1.0, 0, 0, 0])
            scores = np.zeros(0)
        else:
            logits, spans = self.forward([t.text for t in tokens])
            e = np.exp(logits - logits.max())
            probs = e / e.sum()
            scores = np.zeros(len(tokens))
            scores[: len(spans)] = 1 / (1 + np.exp(-spans))
        flags = flag_tokens(scores, probs[1] + probs[2], self.rule)
        return Prediction(
            text=text,
            label=LABELS[int(probs.argmax())],
            probabilities={name: float(p) for name, p in zip(LABELS, probs, strict=True)},
            tokens=[
                TokenScore(t.text, t.start, t.end, float(s), bool(f))
                for t, s, f in zip(tokens, scores, flags, strict=True)
            ],
            masked=mask_spans(
                text, [(t.start, t.end) for t, f in zip(tokens, flags, strict=True) if f]
            ),
        )

    def predict_many(self, texts: list[str]) -> list[Prediction]:
        return [self.predict(t) for t in texts]
