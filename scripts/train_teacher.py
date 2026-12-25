"""Tinh chỉnh ViSoBERT (Nguyen và cộng sự, EMNLP 2023) làm mô hình "thầy".

Ba đầu ra được học đồng thời:

* Bốn nhãn của câu, từ tập train của nhóm (nhãn LLM) và từ hai bộ người gán ViHOS, ViHSD. Hai bộ
  này không có nhãn spam và định nghĩa "thù ghét" khác guideline của nhóm, nên chỉ được dùng để
  biết câu có độc hại hay không: câu độc hại học bằng tổng xác suất ``offensive + hate_speech``,
  câu còn lại bằng ``clean + spam`` (partial-label learning).
* Ba mức CLEAN, OFFENSIVE, HATE theo đúng định nghĩa của ViHSD, để so với kết quả đã công bố.
* Mức độc hại của từng token, từ các cụm được đánh dấu trong ViHOS.

Có hai thầy, khác nhau ở phần dữ liệu người gán; trung bình của hai thầy tốt hơn từng thầy trên cả
ba tập dev::

    python scripts/train_teacher.py --name a --pool vihos --epochs 2
    python scripts/train_teacher.py --name b --pool all --epochs 3

Khoảng 40 phút mỗi epoch trên CPU 2 nhân có AMX, vài phút trên GPU T4. Bị ngắt giữa chừng thì chạy
lại đúng lệnh cũ để học tiếp.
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
from vitoxic.external import load_human_pool, load_own_train, load_vihos, load_vihsd
from vitoxic.neural import bucket_batches
from vitoxic.preprocessing import tokenize

NAME = "uitnlp/visobert"
MAX_PIECES = 128
MAX_TOKENS = 2048  # mỗi batch
TOXIC = [LABEL2ID["offensive"], LABEL2ID["hate_speech"]]
BENIGN = [LABEL2ID["clean"], LABEL2ID["spam"]]
# Tỷ trọng của từng thầy, chọn theo tổng F1 trên val của nhóm, ViHOS dev và ViHSD dev.
TEACHERS = {"a": 0.6, "b": 0.4}


class Teacher(nn.Module):
    def __init__(self, name: str = NAME, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name, add_pooling_layer=False)
        size = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.class_out = nn.Sequential(nn.Linear(2 * size, size), nn.Tanh(), nn.Linear(size, 4))
        self.level_out = nn.Sequential(nn.Linear(2 * size, size), nn.Tanh(), nn.Linear(size, 3))
        self.token_out = nn.Linear(size, 1)

    def forward(self, ids, mask):
        h = self.drop(self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state)
        m = mask.unsqueeze(2).to(h.dtype)
        pooled = torch.cat([h[:, 0], (h * m).sum(1) / m.sum(1)], 1)
        return self.class_out(pooled), self.token_out(h).squeeze(2), self.level_out(pooled)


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
    """Trả về logits bốn nhãn, xác suất độc hại theo từng token và logits ba mức của ViHSD."""
    enc = [encoder(t) for t in token_lists]
    logits, tags = np.zeros((len(enc), 4), np.float32), [None] * len(enc)
    levels = np.zeros((len(enc), 3), np.float32)
    model.eval()
    rng = np.random.default_rng(0)
    device = next(model.parameters()).device
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        for b in bucket_batches([len(e[0]) for e in enc], batch_size, rng, False, 4096):
            ids = pad([enc[i][0] for i in b], 1).to(device)
            out, tok, lev = model(ids, (ids != 1).long())
            levels[b] = lev.float().cpu().numpy()
            out, tok = out.float().cpu().numpy(), torch.sigmoid(tok.float()).cpu().numpy()
            for r, i in enumerate(b):
                logits[i] = out[r]
                p = np.zeros(len(token_lists[i]), np.float32)
                p[: len(enc[i][1])] = tok[r, enc[i][1]]
                tags[i] = p
    return logits, tags, levels


def run_teachers(token_lists, weights=TEACHERS):
    """Xác suất bốn nhãn và xác suất từng token, trung bình có trọng số của các thầy.

    Kèm logits ba mức ViHSD của thầy ``b``, thầy duy nhất học đầu ra này.
    """
    encoder = Encoder(AutoTokenizer.from_pretrained(NAME))
    probs, tags, level = 0.0, None, None
    for name, weight in weights.items():
        model = Teacher()
        path = MODEL_DIR / "teacher" / f"{name}.pt"
        # Thầy "a" không học ViHSD nên có thể thiếu trọng số của đầu ra ba mức.
        model.load_state_dict(torch.load(path, map_location="cpu"), strict=name != "a")
        logits, t, level = run(model, encoder, token_lists)
        probs = probs + weight * softmax(logits)
        tags = [weight * x if tags is None else tags[i] + weight * x for i, x in enumerate(t)]
    return probs, tags, level


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", choices=TEACHERS, required=True)
    ap.add_argument("--pool", choices=["vihos", "all"], default="all")
    ap.add_argument("--epochs", type=int, default=3)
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
    own, human = load_own_train(), load_human_pool()
    if args.pool == "vihos":
        human = load_vihos("train").assign(level=-1)
    val, dev, hsd = load_split("val"), load_vihos("dev"), load_vihsd("dev")
    val_tokens = [tokenize(t, normalized=True) for t in val["norm"]]
    val_y = val["label"].map(LABEL2ID).to_numpy()

    tokens = [tokenize(t, normalized=True) for t in own["norm"]] + human["tokens"].tolist()
    y = np.concatenate([own["label"].map(LABEL2ID), np.where(human["toxic"], -2, -1)])
    level = np.concatenate([np.full(len(own), -1), human["level"]])
    tags = [None] * len(own) + human["tags"].tolist()
    enc = [encoder(t) for t in tokens]
    counts = np.bincount(y[y >= 0], minlength=4)
    prior = torch.tensor(np.sqrt(counts.max() / counts), dtype=torch.float32, device=device)
    counts = np.maximum(np.bincount(level[level >= 0], minlength=3), 1)
    level_prior = torch.tensor(np.sqrt(counts.max() / counts), dtype=torch.float32, device=device)
    print(f"{len(own)} câu của nhóm, {len(human)} câu người gán", flush=True)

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
    resume, state = out_dir / f"{args.name}_resume.pt", None
    if resume.exists():  # bị ngắt giữa chừng thì chạy lại lệnh cũ là học tiếp
        state = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        history, best = state["history"], state["best"]
        print(f"học tiếp từ epoch {state['epoch'] + 1}, bước {state['step']}", flush=True)

    def checkpoint(epoch, step, total, minutes):
        torch.save(
            {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
             "history": history, "best": best, "epoch": epoch, "step": step, "total": total,
             "minutes": minutes}, out_dir / "resume.tmp",
        )  # fmt: skip
        (out_dir / "resume.tmp").replace(resume)

    for epoch in range(state["epoch"] if state else 0, args.epochs):
        t0, total, skip = time.time(), 0.0, 0
        if state:
            skip, total, t0 = state["step"], state["total"], t0 - 60 * state["minutes"]
            state = None
        epoch_rng = np.random.default_rng(SEED + epoch)
        batches = bucket_batches(lengths, args.batch, epoch_rng, True, MAX_TOKENS)
        model.train()
        for step, b in enumerate(batches):
            if step < skip:
                continue
            ids = pad([enc[i][0] for i in b], 1).to(device)
            with torch.autocast(device, dtype=torch.bfloat16):
                logits, tok, lev = model(ids, (ids != 1).long())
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
            lb = torch.tensor(level[b], device=device)
            m = lb >= 0
            if m.any():
                loss = loss + nn.functional.cross_entropy(
                    lev.float()[m], lb[m], weight=level_prior, label_smoothing=0.05, reduction="sum"
                ) / len(b)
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
            if (step + 1) % 250 == 0:
                checkpoint(epoch, step + 1, total, (time.time() - t0) / 60)
            if step % 100 == 0:
                rate = (time.time() - t0) / (step + 1)
                print(f"e{epoch + 1} {step}/{len(batches)} loss {total / (step + 1):.4f} "
                      f"còn {rate * (len(batches) - step) / 60:.0f} phút", flush=True)  # fmt: skip

        logits = run(model, encoder, val_tokens)[0]
        dev_logits, dev_tags, _ = run(model, encoder, dev["tokens"].tolist())
        levels = run(model, encoder, hsd["tokens"].tolist())[2].argmax(1)
        toxic = softmax(dev_logits)[:, TOXIC].sum(1)
        truth, guess = np.concatenate(dev["tags"].tolist()), np.concatenate(dev_tags) > 0.5
        row = {
            "epoch": epoch + 1,
            "loss": total / len(batches),
            "val_f1_balanced": f1_macro_balanced(val_y, logits.argmax(1)),
            "vihos_dev_f1": float(f1_score(dev["toxic"], toxic > 0.5, average="macro")),
            "vihos_dev_auroc": float(roc_auc_score(dev["toxic"], toxic)),
            "vihos_dev_span_f1": float(f1_score(truth, guess)),
            "vihsd_dev_f1": float(f1_score(hsd["level"], levels, average="macro")),
            "minutes": (time.time() - t0) / 60,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        score = row["val_f1_balanced"] + row["vihos_dev_f1"] + row["vihsd_dev_f1"]
        if score > best:
            best = score
            torch.save(model.state_dict(), out_dir / f"{args.name}.pt")
        checkpoint(epoch + 1, 0, 0.0, 0.0)
    resume.unlink(missing_ok=True)
    (METRIC_DIR / f"teacher_{args.name}_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
