from __future__ import annotations

import numpy as np
import pytest

from vitoxic.config import ROOT
from vitoxic.export import export

TRICKY = [
    "App này hay lắm, học được nhiều từ mới 😍😍😍😍😍",
    "Đ.m app NGUUUU vl, gọi 0909 123 456 hoặc https://a.b/c nhé!!!!!",
    "sao cứ tới lúc chụp màn hình là văng app, nhớ quay clip lại",
    "@nguyen_a: mail cho mình a.b+c@mail.com.vn nha ❤️👨‍👩‍👧",
    "",
    "   \n\t ",
    "????!!!!....",
    "hoà hòa Hoà HÒA",
    "đ*m v.c.l l o n c c",
    "một\u200bhai \ufeff ba\u00a0bốn 𝓽𝓸𝔁𝓲𝓬 ①②③ ½",
    "ΑΣ İstanbul ǅ ß",
    "a" * 500,
    "từ " * 450,
    "(+84) 912.345.678 và 113",
    "<url> <b>x</b> < >",
    "đồ n.g.u, 𝗻𝗴𝘂 quá, ｎｇｕ thật, n̶g̶u̶ và nguу với đ*o c_h_ó",
]


@pytest.fixture(scope="session")
def tricky() -> list[str]:
    return TRICKY


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    """Mô hình trọng số ngẫu nhiên, đủ để kiểm tra hai bộ suy luận khớp nhau."""
    rng = np.random.default_rng(7)
    vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "app", "hay", "đm", "vcl", ",", "!"])}
    dim, hidden, top, buckets = 8, 6, 10, 64

    def r(*shape):
        return rng.normal(0, 0.5, shape).astype(np.float32)

    state = {"word.weight": r(len(vocab), dim), "sub.weight": r(buckets, dim)}
    for i, k in enumerate((1, 3, 5)):
        state |= {f"convs.{i}.weight": r(hidden, dim, k), f"convs.{i}.bias": r(hidden)}
    state |= {"mix.weight": r(top, 3 * hidden, 3), "mix.bias": r(top)}
    for i in range(2):
        state |= {f"wide.{i}.weight": r(top, top, 3), f"wide.{i}.bias": r(top)}
    state |= {"token_out.weight": r(1, top), "token_out.bias": r(1)}
    state |= {"class_out.weight": r(4, 2 * top + 1), "class_out.bias": r(4)}
    out = tmp_path_factory.mktemp("model")
    export(
        state,
        {"dim": dim, "buckets": buckets, "wide": [2, 5]},
        vocab,
        out,
        span_rule={"low": 0.45, "high": 0.6, "gate": 0.5},
    )
    return out


@pytest.fixture(scope="session")
def shipped_model():
    path = ROOT / "web" / "model"
    if not (path / "model.bin").exists():
        pytest.skip("chưa có web/model")
    return path
