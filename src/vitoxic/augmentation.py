"""EDA (Wei & Zou, 2019) cho lớp thiểu số. Chỉ được gọi trên tập train, sau khi đã chia tập."""

from __future__ import annotations

import random

SYNONYMS: dict[str, list[str]] = {
    "tệ": ["tồi", "kém", "xấu", "dở"], "tồi": ["tệ", "kém", "xấu", "dở"],
    "xấu": ["tệ", "tồi", "kém", "dở"], "tốt": ["hay", "ổn", "tuyệt"],
    "hay": ["tốt", "ổn", "tuyệt"], "lừa": ["gạt", "lừa đảo", "lừa dối"],
    "ghét": ["không thích", "chán", "khinh"], "chán": ["ghét", "ngán"],
    "ngu": ["ngốc", "dốt", "khờ"], "xóa": ["gỡ", "gỡ bỏ"], "xoá": ["gỡ", "gỡ bỏ"],
    "dùng": ["xài", "sử dụng"], "xài": ["dùng", "sử dụng"], "lỗi": ["bug", "sự cố"],
    "bug": ["lỗi", "sự cố"], "rác": ["vô dụng", "vứt đi"], "cút": ["biến", "cút xéo"],
    "biến": ["cút", "đi đi"], "bọn": ["đám", "lũ", "tụi"], "đám": ["bọn", "lũ", "tụi"],
    "lũ": ["bọn", "đám", "tụi"], "tụi": ["bọn", "đám", "lũ"], "chửi": ["mắng", "lăng mạ"],
    "trộm": ["ăn cắp"], "thằng": ["tên", "gã"], "nó": ["hắn"],
}  # fmt: skip


def eda(text: str, rng: random.Random, alpha: float = 0.15) -> str:
    """Sinh một biến thể bằng một trong bốn phép: thay, chèn, hoán vị, xóa từ."""
    words = text.split()
    if len(words) < 2:
        return text
    n = max(1, int(alpha * len(words)))
    op = rng.choice(["replace", "insert", "swap", "delete"])
    known = [i for i, w in enumerate(words) if w in SYNONYMS]
    if op in ("replace", "insert") and not known:
        op = "swap"
    if op == "replace":
        for i in rng.sample(known, min(n, len(known))):
            words[i] = rng.choice(SYNONYMS[words[i]])
    elif op == "insert":
        for i in rng.choices(known, k=n):
            words.insert(rng.randint(0, len(words)), rng.choice(SYNONYMS[text.split()[i]]))
    elif op == "swap":
        for _ in range(n):
            i, j = rng.sample(range(len(words)), 2)
            words[i], words[j] = words[j], words[i]
    else:
        words = [w for w in words if rng.random() > alpha] or [rng.choice(words)]
    return " ".join(words)


def oversample(texts: list[str], target: int, seed: int) -> list[str]:
    """Trả về các mẫu *mới* cần thêm để đạt ``target`` mẫu."""
    rng = random.Random(seed)
    extra: list[str] = []
    while len(texts) + len(extra) < target:
        extra.append(eda(texts[len(extra) % len(texts)], rng))
    return extra
