"""Bản Python và bản JavaScript phải cho cùng token, cùng xác suất và cùng văn bản đã che."""

from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pytest

from vitoxic.config import ROOT
from vitoxic.inference import ToxicClassifier

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="cần Node.js")


def run_js(model_dir, texts):
    out = subprocess.run(
        ["node", str(ROOT / "tests" / "run_model.mjs"), str(model_dir)],
        input=json.dumps(texts), capture_output=True, text=True, check=True, encoding="utf-8",
    )  # fmt: skip
    return json.loads(out.stdout)


def assert_same(model_dir, texts):
    py = ToxicClassifier.load(model_dir).predict_many(texts)
    js = run_js(model_dir, texts)
    for text, a, b in zip(texts, py, js, strict=True):
        assert [t.text for t in a.tokens] == [t["text"] for t in b["tokens"]], text
        # Vị trí của JavaScript tính theo đơn vị UTF-16, nên so nội dung thay vì chỉ số.
        utf16 = b["text"].encode("utf-16-le", "surrogatepass")
        cut = [utf16[2 * t["start"] : 2 * t["end"]].decode("utf-16-le") for t in b["tokens"]]
        assert [a.text[t.start : t.end] for t in a.tokens] == cut, text
        np.testing.assert_allclose(
            list(a.probabilities.values()), list(b["probabilities"].values()), atol=1e-4
        )
        np.testing.assert_allclose(
            [t.toxicity for t in a.tokens], [t["toxicity"] for t in b["tokens"]], atol=1e-4
        )
        assert a.label == b["label"]
        assert [t.flagged for t in a.tokens] == [t["flagged"] for t in b["tokens"]]
        assert a.masked == b["masked"]


@needs_node
def test_tiny_model(tiny_model, tricky):
    assert_same(tiny_model, tricky)


@needs_node
def test_shipped_model(shipped_model, tricky):
    assert_same(shipped_model, tricky)
