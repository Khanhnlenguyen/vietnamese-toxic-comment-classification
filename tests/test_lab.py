"""Ba phép thử trên trang web: từ nào làm mất điểm, sửa bài, viết né."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from vitoxic.config import ROOT

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="cần Node.js")

RUDE = "App này ngu vl, bug hoài mà không chịu sửa"
CLEAN = "Giao diện đẹp, học rất vui"


@pytest.fixture(scope="module")
def lab(shipped_model):
    texts = [RUDE, CLEAN, "đm vcl", "", "   "]
    out = subprocess.run(
        ["node", str(ROOT / "tests" / "run_lab.mjs"), str(shipped_model)],
        input=json.dumps(texts), capture_output=True, text=True, check=True, encoding="utf-8",
    )  # fmt: skip
    return dict(zip(texts, json.loads(out.stdout), strict=True))


def test_influence_points_at_the_rude_word(lab):
    r = lab[RUDE]
    assert r["words"][r["effects"].index(max(r["effects"]))] in ("ngu", "vl,")


def test_polish_keeps_the_complaint_and_raises_the_score(lab):
    r = lab[RUDE]
    assert r["changed"] and r["after"] < r["before"]
    assert "bug hoài mà không chịu sửa" in r["text"]
    assert "ngu" not in r["text"].split() and "vl" not in r["text"]
    # Ghép phần giữ lại và phần gạch bỏ phải ra đúng câu gốc.
    assert "".join(p["text"] for p in r["pieces"] if p["kind"] != "add") == RUDE


def test_clean_text_is_left_alone(lab):
    assert not lab[CLEAN]["changed"]
    assert lab[CLEAN]["rows"] == []


def test_evasions_change_the_text_and_stay_detected(lab):
    rows = lab[RUDE]["rows"]
    assert len(rows) >= 7
    assert all(r["text"] != RUDE for r in rows)
    assert sum(r["toxicity"] >= 0.5 for r in rows) >= len(rows) - 1


def test_nothing_left_after_polishing(lab):
    assert lab["đm vcl"]["text"] in ("", "Quá")
    assert lab[""]["text"] == lab["   "]["text"] == ""
