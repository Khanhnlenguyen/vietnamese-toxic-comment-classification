"""Băm n-gram ký tự. Tách riêng để phần suy luận không phụ thuộc PyTorch."""

from __future__ import annotations

NGRAM_SIZES = (2, 3, 4)


def fnv1a(text: str) -> int:
    """FNV-1a 32 bit trên các byte UTF-8 (giống hệt bản JavaScript)."""
    h = 0x811C9DC5
    for b in text.encode("utf-8", "surrogatepass"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def char_ngrams(token: str) -> list[str]:
    """Các mẩu ký tự của một từ; ``^`` và ``$`` đánh dấu đầu và cuối từ."""
    s = f"^{token[:24]}$"
    return [s[i : i + n] for n in NGRAM_SIZES for i in range(len(s) - n + 1)]


def subword_ids(token: str, buckets: int) -> list[int]:
    """Chỉ số của các n-gram ký tự; nhờ đó từ viết sai hoặc teencode mới vẫn có biểu diễn."""
    if token.startswith("<") and len(token) > 1:
        return [fnv1a(token) % buckets]
    return sorted({fnv1a(g) % buckets for g in char_ngrams(token)})
