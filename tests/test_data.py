"""Kiểm tra cách chia tập phiên bản 3 không rò rỉ. Cần pandas và scikit-learn."""

from __future__ import annotations

import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from vitoxic.config import SPLIT_CSV
from vitoxic.data import NEAR_DUP, load_split, max_jaccard
from vitoxic.preprocessing import dedup_key

if not SPLIT_CSV.exists():
    pytest.skip("chưa có tệp chia tập", allow_module_level=True)


@pytest.fixture(scope="module")
def keys():
    return {
        s: load_split(s)["text"].map(dedup_key).tolist() for s in ("train", "val", "test", "human")
    }


def test_sizes(keys):
    assert {k: len(v) for k, v in keys.items()} == {
        "train": 32984, "val": 4101, "test": 4101, "human": 500,
    }  # fmt: skip


@pytest.mark.parametrize("held", ["val", "test", "human"])
def test_no_near_duplicates_with_train(keys, held):
    assert max_jaccard(keys[held], keys["train"]).max() < NEAR_DUP


def test_augmentation_reaches_target():
    from vitoxic.augmentation import oversample

    extra = oversample(["bọn này lừa đảo người dùng", "đồ ngu"], 9, seed=1)
    assert len(extra) == 7
    assert oversample(["a b c"], 5, 3) == oversample(["a b c"], 5, 3)
