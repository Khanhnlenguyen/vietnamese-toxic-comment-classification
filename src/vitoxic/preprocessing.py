"""Tiền xử lý văn bản, phiên bản 3.

Hai nguyên tắc:

* Giữ lại tín hiệu độc hại (từ tục, teencode, emoji), chỉ chuẩn hóa cách viết né kiểm duyệt.
* Mọi phép thay thế đều xét **ranh giới từ**. Bản dùng ở môn học thay chuỗi trực tiếp, nên
  "lúc chụp" thành "lúcchụp" và "clip" chứa thêm một từ tục (xem ``reports/metrics/audit.json``).

Các luật dưới đây chỉ dùng cú pháp mà cả Python (``regex``) và JavaScript đều hiểu. Khi xuất mô
hình, chúng được ghi vào ``web/model/model.json`` để bản web dùng lại nguyên vẹn, nên không có bản
sao nào phải sửa tay. ``tests/test_parity.py`` kiểm tra hai bên cho cùng kết quả.
"""

from __future__ import annotations

import unicodedata
from typing import NamedTuple

import regex as re

_L, _LN = r"\p{L}", r"\p{L}\p{N}"

# (các cách viết, dạng chuẩn). Dấu cách trong mẫu khớp với " ", "." hoặc "*".
_VARIANTS: list[tuple[tuple[str, ...], str]] = [
    (("đ m", "d m", "đkm", "dkm"), "đm"),
    (("đ c m", "đcm", "d c m", "dcm", "đ m m", "đmm", "dmm"), "đcm"),
    (("v c l", "v l", "vl", "vkl", "vcl", "vloz"), "vcl"),
    (("c c",), "cc"),
    (("đ ụ",), "đụ"),
    (("đ é o", "đ ê o", "đếch"), "đéo"),
    (("l ồ n", "l o n"), "lồn"),
    (("c l",), "cl"),
]


# Chữ Cyrillic trông giống hệt chữ Latin.
_LOOKALIKES = [("\u0430", "a"), ("\u0435", "e"), ("\u043e", "o"), ("\u0440", "p"), ("\u0441", "c"),
               ("\u0443", "y"), ("\u0445", "x"), ("\u0456", "i")]  # fmt: skip


def _rules() -> list[tuple[str, str]]:
    rules = [
        # Ký tự điều khiển, ký tự vô hình và dấu gạch đè lên chữ (n̶g̶u̶).
        (
            r"[\u0000-\u0008\u000e-\u001f\u0085\u0334-\u0338\u200b-\u200f\ufe0e\ufe0f\u2060\ufeff]",
            "",
        ),
        *[(f"[{look}]", latin) for look, latin in _LOOKALIKES],
        (r"(?:https?://|www\.)\S+", " <url> "),
        (rf"[{_LN}_.+-]+@[{_LN}_-]+\.[{_LN}_.]+", " <email> "),
        (rf"(?<![{_LN}_])@[{_LN}_.-]+", " <user> "),
        (r"(?<!\p{N})(?:\+?84|0)(?:[ .-]?\p{N}){8,10}(?!\p{N})", " <phone> "),
    ]
    # Nối các chữ cái đứng riêng bị tách bằng dấu: "n.g.u" thành "ngu".
    # Dấu * giữ nguyên vì thường thay cho một chữ bị che ("đ*o").
    rules.append((rf"(?<=(?<![{_LN}])[{_L}])[._\-]+(?=[{_L}](?![{_LN}]))", ""))
    for forms, canonical in _VARIANTS:
        body = "|".join(f.replace(" ", "[ .*]") for f in sorted(forms, key=len, reverse=True))
        rules.append((rf"(?<![{_LN}])(?:{body})(?![{_LN}])", canonical))
    rules.append((rf"([{_L}])\1{{2,}}", r"\1"))
    rules.append((rf"([^{_LN}\s])\1{{3,}}", r"\1\1\1"))
    return rules


RULE_SOURCES = _rules()
TOKEN_SOURCE = rf"<(?:url|email|phone|user)>|[{_LN}\p{{M}}]+|[^\s{_LN}\p{{M}}]"
RULES = [(re.compile(pattern), replacement) for pattern, replacement in RULE_SOURCES]
TOKEN = re.compile(TOKEN_SOURCE)


class Token(NamedTuple):
    """Một token đã chuẩn hóa cùng vị trí ``[start, end)`` trong văn bản gốc (dạng NFC)."""

    text: str
    start: int
    end: int


def _prepare(text: object) -> str:
    if text is None or text != text:  # None hoặc NaN
        return ""
    return unicodedata.normalize("NFC", str(text))


_PLAIN = re.compile(rf"[{_LN}]+")


def fold(ch: str) -> str:
    """Chữ thường của một ký tự; phông chữ kiểu (𝗻𝗴𝘂, ⓝⓖⓤ, ｎｇｕ) được đưa về chữ thường gốc."""
    if ch > "\u2000":
        plain = unicodedata.normalize("NFKC", ch)
        if _PLAIN.fullmatch(plain):
            ch = plain
    return ch.lower()


def normalize(text: object) -> str:
    """Chuẩn hóa một bình luận về dạng dùng để tách từ."""
    s = "".join(fold(ch) for ch in _prepare(text))
    for pattern, replacement in RULES:
        s = pattern.sub(replacement, s)
    return " ".join(s.split())


def tokenize(text: object, *, normalized: bool = False) -> list[str]:
    """Tách thành từ, số, thẻ ``<url>``... và từng ký hiệu hoặc emoji riêng lẻ."""
    return TOKEN.findall(str(text) if normalized else normalize(text))


def tokenize_with_offsets(text: object) -> list[Token]:
    """Giống :func:`tokenize` nhưng giữ vị trí của từng token trong văn bản gốc."""
    chars: list[str] = []
    spans: list[tuple[int, int]] = []
    for i, ch in enumerate(_prepare(text)):
        for low in fold(ch):
            chars.append(low)
            spans.append((i, i + 1))
    s = "".join(chars)
    for pattern, replacement in RULES:
        out, new, pos = [], [], 0
        for m in pattern.finditer(s):
            out.append(s[pos : m.start()])
            new += spans[pos : m.start()]
            rep = m.expand(replacement)
            out.append(rep)
            new += [(spans[m.start()][0], spans[m.end() - 1][1])] * len(rep)
            pos = m.end()
        if pos:
            out.append(s[pos:])
            spans = new + spans[pos:]
            s = "".join(out)
    return [Token(m.group(), spans[m.start()][0], spans[m.end() - 1][1]) for m in TOKEN.finditer(s)]


def dedup_key(text: object) -> str:
    """Khóa gộp các bình luận chỉ khác nhau ở dấu câu, emoji, chữ hoa hoặc ký tự lặp."""
    return " ".join(t for t in tokenize(text) if t[0].isalnum())
