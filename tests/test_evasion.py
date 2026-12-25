from __future__ import annotations

import random

import pytest

from vitoxic.evasion import HELD_OUT, KINDS, TRAINED, evade, strip_accents
from vitoxic.preprocessing import normalize, tokenize


def test_kinds_do_not_overlap():
    assert not set(TRAINED) & set(HELD_OUT)


@pytest.mark.parametrize("kind", KINDS)
def test_evade_is_reproducible_and_leaves_symbols_alone(kind):
    a, b = (evade("đéo", kind, random.Random(3)) for _ in range(2))
    assert a == b != "đéo"
    assert evade("<url>", kind, random.Random(3)) == "<url>"
    assert evade("!", kind, random.Random(3)) == "!"


def test_strip_accents():
    assert strip_accents("Đồ ngớ ngẩn") == "Do ngo ngan"


@pytest.mark.parametrize(
    "text", ["n.g.u", "n_g_u", "nguuuuu", "𝗻𝗴𝘂", "ｎｇｕ", "ⓝⓖⓤ", "n̶g̶u̶", "n\u200bg\u200bu"]
)
def test_rules_undo_cheap_tricks(text):
    assert tokenize(text) == ["ngu"]


def test_rules_leave_ordinary_text_alone():
    assert normalize("Giá 3.500đ, đi TP.HCM lúc 7.30") == "giá 3.500đ, đi tp.hcm lúc 7.30"
    assert normalize("T.Anh ơi") == "t.anh ơi"
    assert tokenize("đ*o") == ["đ", "*", "o"]
