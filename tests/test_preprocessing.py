from __future__ import annotations

import pytest

from vitoxic.preprocessing import dedup_key, normalize, tokenize, tokenize_with_offsets


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Lỗi của bản cũ: các từ bình thường này từng bị biến dạng.
        ("lúc chụp màn hình", "lúc chụp màn hình"),
        ("nhớ quay clip", "nhớ quay clip"),
        ("các cháu làm em vui", "các cháu làm em vui"),
        # Cách viết né kiểm duyệt.
        ("Đ.m app này", "đm app này"),
        ("đ*m v.c.l", "đm vcl"),
        ("ngu vl", "ngu vcl"),
        # Ký tự lặp, liên kết, số điện thoại, nhắc tên.
        ("hayyyyy quáááá!!!!!!", "hay quá!!!"),
        ("vào https://a.b/c?d=1 nhé", "vào <url> nhé"),
        ("gọi 0909 123 456 ngay", "gọi <phone> ngay"),
        ("mail a.b@c.vn", "mail <email>"),
        ("@ten_nguoi chào", "<user> chào"),
        ("năm 2026 có 113 câu", "năm 2026 có 113 câu"),
        (None, ""),
        (float("nan"), ""),
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_offsets_agree_with_tokenize(tricky):
    for text in tricky:
        assert [t.text for t in tokenize_with_offsets(text)] == tokenize(text)


def test_offsets_point_at_source():
    text = "Thằng này NGUUU v.c.l nha"
    found = {t.text: text[t.start : t.end] for t in tokenize_with_offsets(text)}
    assert found == {"thằng": "Thằng", "này": "này", "ngu": "NGUUU", "vcl": "v.c.l", "nha": "nha"}


def test_dedup_key_ignores_decoration():
    assert dedup_key("Hay QUÁÁÁ!!! 😍") == dedup_key("hay quá")
