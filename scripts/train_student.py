"""Huấn luyện ViToxicCNN, mô hình nhỏ chạy được ngay trong trình duyệt.

Mặc định mô hình học theo trung bình của hai ViSoBERT (chưng cất tri thức): nhãn mềm của thầy trên tập train của
nhóm, ViHOS, ViHSD và các bình luận thô chưa gán nhãn. Thầy đọc câu gốc, còn trò đọc cả bản không
dấu và bản viết né (``n g u``, ``n*u``, ``n9u``), nhờ vậy trò hiểu được những cách gõ mà chính thầy
cũng dễ bỏ sót. Từ bình thường cũng bị viết né, để mô hình không coi cách viết lạ là độc hại.

``--no-distill`` huấn luyện cùng kiến trúc chỉ với nhãn gốc, để đo riêng tác dụng của chưng cất.
"""

from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from train_teacher import BENIGN, TOXIC, run_teachers, softmax
from vitoxic.config import LABEL2ID, METRIC_DIR, MODEL_DIR, SEED
from vitoxic.data import load_split, load_unlabeled
from vitoxic.evaluation import f1_macro_balanced
from vitoxic.evasion import TRAINED, evade, strip_accents
from vitoxic.external import load_human_pool, load_own_train, load_vihos, load_vihsd
from vitoxic.neural import SubwordTable, ViToxicCNN, bucket_batches, build_vocab, collate
from vitoxic.preprocessing import tokenize

MAX_TOKENS = 160
CACHE = MODEL_DIR / "teacher" / "soft.npz"


def disguise(tokens, tags, rng: random.Random, vocab_cache: dict):
    """Viết né một phần các từ độc hại và vài từ bình thường; nhãn theo token đi cùng từ."""
    kind = rng.choice([k for k in TRAINED if k != "accentless"])
    out, out_tags = [], []
    for token, tag in zip(tokens, tags, strict=True):
        if token.isalpha() and rng.random() < (0.8 if tag > 0.5 else 0.08):
            word = evade(token, kind, rng)
            pieces = vocab_cache.get(word)
            if pieces is None:
                pieces = vocab_cache[word] = tokenize(word)
            out += pieces
            out_tags += [tag] * len(pieces)
        else:
            out.append(token)
            out_tags.append(tag)
    return out, out_tags


def teacher_targets(token_lists, use_cache: bool = True):
    """Xác suất theo câu và theo token của thầy, có lưu đệm."""
    n = sum(map(len, token_lists))
    if use_cache and CACHE.exists():
        z = np.load(CACHE)
        if z["tags"].size == n:
            return z["probs"], np.split(z["tags"], np.cumsum([len(t) for t in token_lists])[:-1])
    probs, tags, _ = run_teachers(token_lists)
    np.savez(CACHE, probs=probs, tags=np.concatenate(tags))
    return probs, tags


def predict(model, vocab, table, token_lists, batch_size=256):
    model.eval()
    logits, tags = np.zeros((len(token_lists), 4), np.float32), [None] * len(token_lists)
    rng = np.random.default_rng(0)
    with torch.no_grad():
        for b in bucket_batches([len(t) for t in token_lists], batch_size, rng, shuffle=False):
            rows = [token_lists[i][:MAX_TOKENS] or ["<unk>"] for i in b]
            out, tok = model(*collate(rows, vocab, table))
            tok = torch.sigmoid(tok).numpy()
            for r, i in enumerate(b):
                logits[i] = out[r].numpy()
                p = np.zeros(len(token_lists[i]), np.float32)
                k = min(len(p), MAX_TOKENS)
                p[:k] = tok[r, :k]
                tags[i] = p
    return logits, tags


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-distill", dest="distill", action="store_false")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--top", type=int, default=192)
    ap.add_argument("--buckets", type=int, default=16384)
    ap.add_argument("--hard", type=float, default=0.2, help="tỷ trọng của nhãn gốc khi chưng cất")
    ap.add_argument("--accentless", type=float, default=0.3)
    ap.add_argument("--disguise", type=float, default=0.2, help="tỷ lệ câu bị viết né")
    ap.add_argument("--wide", type=int, nargs="*", default=[2, 5])
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    name = args.name or ("student" if args.distill else "cnn_hard")
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    own, human = load_own_train(), load_human_pool()
    val, dev, hsd = load_split("val"), load_vihos("dev"), load_vihsd("dev")
    tokens = [tokenize(t, normalized=True) for t in own["norm"]] + human["tokens"].tolist()
    y = np.concatenate([own["label"].map(LABEL2ID), np.where(human["toxic"], -2, -1)])
    gold_tags = [None] * len(own) + human["tags"].tolist()
    if args.distill:
        extra = [tokenize(t) for t in load_unlabeled()]
        tokens += extra
        y = np.concatenate([y, np.full(len(extra), -9)])
        gold_tags += [None] * len(extra)
        probs, t_tags = teacher_targets(tokens)
        soft = torch.tensor(probs, dtype=torch.float32)
        gold_tags = [t if g is None else 0.5 * t + 0.5 * g
                     for t, g in zip(t_tags, gold_tags, strict=True)]  # fmt: skip
    tokens = [t[:MAX_TOKENS] for t in tokens]
    bare = [[w if w[0] == "<" else strip_accents(w) for w in t] for t in tokens]
    vocab = build_vocab(tokens + bare[:: max(1, round(1 / args.accentless))], 12000, min_count=3)
    table = SubwordTable(args.buckets)
    model = ViToxicCNN(len(vocab), args.buckets, args.dim, args.hidden, args.top, wide=args.wide)
    print(f"{name}: {len(tokens)} câu, {len(vocab)} từ, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} triệu tham số", flush=True)  # fmt: skip

    counts = np.bincount(y[y >= 0], minlength=4)
    prior = torch.tensor(np.sqrt(counts.max() / counts), dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    steps = args.epochs * (len(tokens) // args.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)
    val_tokens = [tokenize(t, normalized=True) for t in val["norm"]]
    val_y = val["label"].map(LABEL2ID).to_numpy()
    pick, pieces = random.Random(SEED), {}
    history, best = [], -1.0
    out_dir = MODEL_DIR / "teacher"
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        t0, total = time.time(), 0.0
        model.train()
        batches = bucket_batches([len(t) for t in tokens], args.batch, rng)
        for b in batches:
            plain = rng.random(len(b)) < args.accentless
            rows = [bare[i] if p else tokens[i] for i, p in zip(b, plain, strict=True)]
            tags = [gold_tags[i] for i in b]
            for r in np.flatnonzero(rng.random(len(b)) < args.disguise):
                if tags[r] is not None:
                    row, tag = disguise(rows[r], tags[r][: len(rows[r])], pick, pieces)
                    rows[r], tags[r] = row[:MAX_TOKENS], np.array(tag[:MAX_TOKENS], np.float32)
            logits, tok = model(*collate(rows, vocab, table))
            logp, yb = logits.log_softmax(1), torch.tensor(y[b])
            hard = logits.new_zeros(())
            m = yb >= 0
            if m.any():
                hard = hard + nn.functional.cross_entropy(
                    logits[m], yb[m], weight=prior, label_smoothing=0.1, reduction="sum") / len(b)  # fmt: skip
            for code, group in ((-2, TOXIC), (-1, BENIGN)):
                m = yb == code
                if m.any():
                    hard = hard - logp[m][:, group].logsumexp(1).sum() / len(b)
            r_ix, c_ix, target = [], [], []
            for r, tag in enumerate(tags):
                if tag is not None:
                    n = len(rows[r])
                    r_ix += [r] * n
                    c_ix += range(n)
                    target.append(np.asarray(tag[:n], np.float32))
            loss = hard
            if args.distill:
                kd = -(soft[b] * logp).sum(1).mean()
                loss = args.hard * hard + (1 - args.hard) * kd
            if r_ix:
                loss = loss + nn.functional.binary_cross_entropy_with_logits(
                    tok[r_ix, c_ix], torch.from_numpy(np.concatenate(target)))  # fmt: skip
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        logits, _ = predict(model, vocab, table, val_tokens)
        d_logits, d_tags = predict(model, vocab, table, dev["tokens"].tolist())
        h_logits, _ = predict(model, vocab, table, hsd["tokens"].tolist())
        h_toxic = softmax(h_logits)[:, TOXIC].sum(1) > 0.5
        toxic = softmax(d_logits)[:, TOXIC].sum(1) > 0.5
        row = {
            "epoch": epoch + 1,
            "loss": total / len(batches),
            "val_f1_balanced": f1_macro_balanced(val_y, logits.argmax(1)),
            "vihos_dev_f1": float(f1_score(dev["toxic"], toxic, average="macro")),
            "vihsd_dev_f1": float(f1_score(hsd["level"] > 0, h_toxic, average="macro")),
            "vihos_dev_span_f1": float(
                f1_score(np.concatenate(dev["tags"].tolist()), np.concatenate(d_tags) > 0.5)),
            "seconds": time.time() - t0,
        }  # fmt: skip
        history.append(row)
        print(json.dumps({k: round(v, 4) for k, v in row.items()}), flush=True)
        score = row["val_f1_balanced"] + row["vihos_dev_f1"]
        if score > best:
            best = score
            torch.save({"state": model.state_dict(), "config": model.config, "vocab": vocab},
                       out_dir / f"{name}.pt")  # fmt: skip
    (METRIC_DIR / f"{name}_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
