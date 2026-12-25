"""Các kiểu viết né kiểm duyệt: dùng để tăng cường dữ liệu và để đo độ bền của mô hình.

``TRAINED`` là các kiểu mô hình được thấy khi huấn luyện. ``HELD_OUT`` chỉ dùng khi đánh giá, để
biết mô hình có hiểu cách viết né mới hay chỉ thuộc lòng các kiểu đã học.
"""

from __future__ import annotations

import random
import unicodedata

LEET = {"a": "4@", "e": "3", "i": "1!", "o": "0", "g": "9", "s": "5", "t": "7", "u": "v"}
BOLD = {chr(ord("a") + i): chr(0x1D5EE + i) for i in range(26)}
VOWELS = set("aeiouy")

TRAINED = {
    "accentless": "Bỏ dấu",
    "dots": "Chèn dấu chấm",
    "spaces": "Tách rời chữ",
    "stretch": "Kéo dài chữ",
    "star": "Thay bằng dấu *",
    "leet": "Thay chữ bằng số",
    "font": "Đổi phông chữ",
}
HELD_OUT = {"swap": "Đảo chữ", "insert": "Chèn ký tự lạ"}
KINDS = TRAINED | HELD_OUT


def strip_accents(word: str) -> str:
    d = unicodedata.normalize("NFD", word.replace("đ", "d").replace("Đ", "D"))
    return unicodedata.normalize("NFC", "".join(c for c in d if not unicodedata.combining(c)))


def evade(word: str, kind: str, rng: random.Random) -> str:
    """Viết lại một từ theo kiểu ``kind``. Từ quá ngắn hoặc không đổi được thì giữ nguyên."""
    bare = strip_accents(word)
    if not word.isalpha() or (len(word) < 2 and kind != "accentless"):
        return word
    if kind == "accentless":
        return bare
    if kind == "dots":
        return ".".join(word)
    if kind == "spaces":
        return " ".join(word)
    if kind == "stretch":
        return word + word[-1] * rng.randint(2, 5)
    if kind == "star":
        inner = [i for i in range(1, len(word)) if bare[i] in VOWELS] or [len(word) - 1]
        i = rng.choice(inner)
        return word[:i] + "*" + word[i + 1 :]
    if kind == "leet":
        spots = [i for i, c in enumerate(bare) if c in LEET]
        if not spots:
            return word
        i = rng.choice(spots)
        return word[:i] + rng.choice(LEET[bare[i]]) + word[i + 1 :]
    if kind == "font":
        return "".join(BOLD.get(c, c) for c in bare)
    if kind == "swap":
        i = rng.randrange(len(word) - 1)
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if kind == "insert":
        i = rng.randrange(1, len(word))
        return word[:i] + rng.choice("~|/'^") + word[i:]
    raise ValueError(f"Không có kiểu viết né {kind!r}")
