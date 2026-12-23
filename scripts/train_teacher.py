"""Tinh chỉnh ViSoBERT (Nguyen và cộng sự, EMNLP 2023) làm mô hình "thầy".

Hai đầu ra được học đồng thời:

* Nhãn của câu, từ tập train của nhóm (nhãn LLM) và từ ViHOS. ViHOS chỉ cho biết câu có độc hại
  hay không, nên câu độc hại được học bằng tổng xác suất ``offensive + hate_speech``, câu còn lại
  bằng ``clean + spam`` (partial-label learning).
* Mức độc hại của từng token, từ các cụm được đánh dấu trong ViHOS.

Chạy: ``python scripts/train_teacher.py --epochs 2``. Khoảng 30 phút mỗi epoch trên CPU 2 nhân có
AMX, vài phút trên GPU T4.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from vitoxic.config import LABEL2ID, METRIC_DIR, MODEL_DIR, SEED
from vitoxic.data import load_split
from vitoxic.evaluation import f1_macro_balanced
from vitoxic.external import load_vihos
from vitoxic.neural import bucket_batches
from vitoxic.preprocessing import tokenize

NAME = "uitnlp/visobert"
MAX_PIECES = 128
MAX_TOKENS = 2048  # mỗi batch
TOXIC = [LABEL2ID["offensive"], LABEL2ID["hate_speech"]]
BENIGN = [LABEL2ID["clean"], LABEL2ID["spam"]]


class Teacher(nn.Module):
    def __init__(self, name: str = NAME, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name, add_pooling_layer=False)
        size = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.class_out = nn.Sequential(nn.Linear(2 * size, size), nn.Tanh(), nn.Linear(size, 4))
        self.token_out = nn.Linear(size, 1)

    def forward(self, ids, mask):
        h = self.drop(self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state)
        m = mask.unsqueeze(2).to(h.dtype)
        pooled = torch.cat([h[:, 0], (h * m).sum(1) / m.sum(1)], 1)
        return self.class_out(pooled), self.token_out(h).squeeze(2)


class Encoder:
    """Tách từng token của dự án thành mảnh SentencePiece và nhớ mảnh đầu tiên của mỗi token."""

    def __init__(self, tokenizer):
        self.tok, self.cache = tokenizer, {}

    def __call__(self, tokens: list[str]) -> tuple[list[int], list[int]]:
        ids, first = [self.tok.cls_token_id], []
        for t in tokens:
            piece = self.cache.get(t)
            if piece is None:
                piece = self.cache[t] = self.tok(t, add_special_tokens=False)["input_ids"] or [
                    self.tok.unk_token_id
                ]
            if len(ids) + len(piece) >= MAX_PIECES:
                break
            first.append(len(ids))
            ids += piece
        return [*ids, self.tok.sep_token_id], first


def pad(rows, value):
    # Bội số của 8: giảm số kích thước khác nhau mà oneDNN phải lưu đệm trên CPU.
    n = -(-max(map(len, rows)) // 8) * 8
    return torch.tensor([r + [value] * (n - len(r)) for r in rows])


def run(model, encoder, token_lists, batch_size=128):
    """Trả về logits câu và xác suất độc hại theo từng token."""
    enc = [encoder(t) for t in token_lists]
    logits, tags = np.zeros((len(enc), 4), np.float32), [None] * len(enc)
    model.eval()
    rng = np.random.default_rng(0)
    device = next(model.parameters()).device
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        for b in bucket_batches([len(e[0]) for e in enc], batch_size, rng, False, 4096):
            ids = pad([enc[i][0] for i in b], 1).to(device)
            out, tok = model(ids, (ids != 1).long())
            out, tok = out.float().cpu().numpy(), torch.sigmoid(tok.float()).cpu().numpy()
            for r, i in enumerate(b):
                logits[i] = out[r]
                p = np.zeros(len(token_lists[i]), np.float32)
                p[: len(enc[i][1])] = tok[r, enc[i][1]]
                tags[i] = p
    return logits, tags


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    args = ap.parse_args()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(NAME)
    if tokenizer.pad_token_id != 1:
        raise ValueError("ViSoBERT dùng pad id = 1")
    encoder = Encoder(tokenizer)
    own = load_split("train")
    val, dev = load_split("val"), load_vihos("dev")
    vihos = load_vihos("train")
    val_tokens = [tokenize(t, normalized=True) for t in val["norm"]]
    val_y = val["label"].map(LABEL2ID).to_numpy()

    tokens = [tokenize(t, normalized=True) for t in own["norm"]] + vihos["tokens"].tolist()
    y = np.concatenate([own["label"].map(LABEL2ID), np.where(vihos["toxic"], -2, -1)])
    tags = [None] * len(own) + vihos["tags"].tolist()
    enc = [encoder(t) for t in tokens]
    counts = np.bincount(y[y >= 0], minlength=4)
    prior = torch.tensor(np.sqrt(counts.max() / counts), dtype=torch.float32, device=device)

    model = Teacher().to(device)
    lengths = [len(e[0]) for e in enc]
    steps = args.epochs * int(
        1.02 * len(bucket_batches(lengths, args.batch, rng, True, MAX_TOKENS))
    )
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder")]
    opt = torch.optim.AdamW(
        [{"params": model.encoder.parameters(), "lr": args.lr}, {"params": head, "lr": 5e-4}],
        weight_decay=0.01,
        fused=True,
    )
    sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)
    history, best = [], -1.0
    out_dir = MODEL_DIR / "teacher"
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        t0, total = time.time(), 0.0
        batches = bucket_batches(lengths, args.batch, rng, True, MAX_TOKENS)
        model.train()
        for step, b in enumerate(batches):
            ids = pad([enc[i][0] for i in b], 1).to(device)
            with torch.autocast(device, dtype=torch.bfloat16):
                logits, tok = model(ids, (ids != 1).long())
            logp, tok = logits.float().log_softmax(1), tok.float()
            yb = torch.tensor(y[b], device=device)
            own_mask = yb >= 0
            loss = logits.new_zeros((), dtype=torch.float32)
            if own_mask.any():
                loss = loss + nn.functional.cross_entropy(
                    logp[own_mask], yb[own_mask], weight=prior, label_smoothing=0.1, reduction="sum"
                ) / len(b)
            for code, group in ((-2, TOXIC), (-1, BENIGN)):
                m = yb == code
                if m.any():
                    loss = loss - logp[m][:, group].logsumexp(1).sum() / len(b)
            rows, cols, target = [], [], []
            for r, i in enumerate(b):
                if tags[i] is not None:
                    first = enc[i][1]
                    rows += [r] * len(first)
                    cols += first
                    target += tags[i][: len(first)].tolist()
            if rows:
                loss = loss + nn.functional.binary_cross_entropy_with_logits(
                    tok[rows, cols], torch.tensor(target, dtype=torch.float32, device=device)
                )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
            if step % 100 == 0:
                rate = (time.time() - t0) / (step + 1)
                print(f"e{epoch + 1} {step}/{len(batches)} loss {total / (step + 1):.4f} "
                      f"còn {rate * (len(batches) - step) / 60:.0f} phút", flush=True)  # fmt: skip

        logits, _ = run(model, encoder, val_tokens)
        dev_logits, dev_tags = run(model, encoder, dev["tokens"].tolist())
        toxic = softmax(dev_logits)[:, TOXIC].sum(1)
        truth, guess = np.concatenate(dev["tags"].tolist()), np.concatenate(dev_tags) > 0.5
        row = {
            "epoch": epoch + 1,
            "loss": total / len(batches),
            "val_f1_balanced": f1_macro_balanced(val_y, logits.argmax(1)),
            "vihos_dev_f1": float(f1_score(dev["toxic"], toxic > 0.5, average="macro")),
            "vihos_dev_auroc": float(roc_auc_score(dev["toxic"], toxic)),
            "vihos_dev_span_f1": float(f1_score(truth, guess)),
            "minutes": (time.time() - t0) / 60,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        score = row["val_f1_balanced"] + row["vihos_dev_f1"]
        if score > best:
            best = score
            torch.save(model.state_dict(), out_dir / "model.pt")
    (METRIC_DIR / "teacher_history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
