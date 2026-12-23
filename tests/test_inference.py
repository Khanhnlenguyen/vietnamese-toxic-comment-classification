from __future__ import annotations

import json

import pytest

from vitoxic.cli import main
from vitoxic.inference import ToxicClassifier, mask_spans


def test_mask_keeps_first_letter_and_length():
    assert mask_spans("đồ ngu quá", [(3, 6)]) == "đồ n** quá"
    assert mask_spans("đ.m nha", [(0, 3), (0, 3)]) == "đ.* nha"
    assert mask_spans("c", [(0, 1)]) == "*"


def test_probabilities_are_valid(tiny_model, tricky):
    for r in ToxicClassifier.load(tiny_model).predict_many(tricky):
        assert sum(r.probabilities.values()) == pytest.approx(1)
        assert r.label == max(r.probabilities, key=r.probabilities.get)
        assert len(r.masked) == len(r.text)


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("App rất hay, mình học được nhiều từ mới", "clean"),
        ("đm thằng ngu này, app như cứt", "offensive"),
        ("Đồ ngu, cút đi", "offensive"),
    ],
)
def test_shipped_model_on_clear_cases(shipped_model, text, label):
    assert ToxicClassifier.load(shipped_model).predict(text).label == label


def test_shipped_model_leaves_ordinary_words_alone(shipped_model):
    r = ToxicClassifier.load(shipped_model).predict("Lúc chụp màn hình app bị lỗi, tệ vcl")
    assert r.masked.startswith("Lúc chụp màn hình app bị lỗi, ")
    assert r.masked.endswith(" v**")


def test_cli_json(shipped_model, capsys):
    assert main(["--json", "App", "hay", "lắm"]) == 0
    assert json.loads(capsys.readouterr().out)["label"] == "clean"
