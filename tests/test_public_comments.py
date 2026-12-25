"""Bình luận gốc hiện trên trang web không được chứa thông tin định danh."""

import importlib.util
import json

import pytest

from vitoxic.config import ROOT

spec = importlib.util.spec_from_file_location("site_data", ROOT / "scripts" / "build_site_data.py")
site_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site_data)


def public() -> list[str]:
    read = lambda name: json.loads((ROOT / "web" / "data" / name).read_text(encoding="utf-8"))  # noqa: E731
    return [q["t"] for q in read("quiz.json")] + [p[3] for p in read("map.json")["points"]]


def test_every_public_comment_passes_the_filter():
    texts = public()
    assert len(texts) > 1500
    assert [t for t in texts if not site_data.shareable(t, 8)] == []


@pytest.mark.parametrize(
    "text",
    [
        "Gọi cho mình 0909 123 456 nhé cả nhà",
        "@nguyen_a vào đây xem app này đi",
        "hỏi thử Trần Văn Bình xem app có ổn không",
        "tẩy chay app vì vụ nhạc sĩ nào đó",
        "em mới 12 tuổi mà học app này rất vui",
        "mình học lớp 7 và rất thích app này",
        "liên hệ a.b@mail.com để được hỗ trợ",
    ],
)
def test_identifying_comments_are_dropped(text):
    assert not site_data.shareable(text)


def test_ordinary_comments_are_kept():
    assert site_data.shareable("App dễ dùng nhưng hay bị lag, mong sớm được sửa")
