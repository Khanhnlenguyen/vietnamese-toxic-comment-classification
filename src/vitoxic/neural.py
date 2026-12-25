"""Các mạng nơ-ron PyTorch: TextCNN của môn học và ViToxicCNN dùng cho bản web."""

from __future__ import annotations

from collections import Counter

import numpy as np
import torch
from torch import nn

from .hashing import subword_ids

PAD, UNK = 0, 1


def build_vocab(token_lists, max_size: int, min_count: int = 1) -> dict[str, int]:
    counts = Counter(t for tokens in token_lists for t in tokens)
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for token, n in counts.most_common(max_size - 2):
        if n < min_count:
            break
        vocab[token] = len(vocab)
    return vocab


class CourseTextCNN(nn.Module):
    """Đúng kiến trúc TextCNN trong ``notebooks/Tuan4_v2.ipynb``, dùng cho phép đo rò rỉ."""

    def __init__(self, vocab_size, embed_dim=256, filters=256, sizes=(2, 3, 4, 5), dropout=0.4):
        super().__init__()
        self.min_len = max(sizes)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(embed_dim, filters, k) for k in sizes)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(filters * len(sizes), 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 4)
        )

    def forward(self, ids):
        x = self.embedding(ids).transpose(1, 2)
        pooled = [torch.relu(conv(x)).amax(2) for conv in self.convs]
        return self.fc(self.dropout(torch.cat(pooled, 1)))


# ----------------------------------------------------------------------------- ViToxicCNN


class ViToxicCNN(nn.Module):
    """Mạng tích chập nhỏ với hai đầu ra: nhãn của câu và mức độc hại của từng token.

    Biểu diễn token = embedding của từ + trung bình embedding n-gram ký tự. Các tầng tích chập
    giữ nguyên độ dài chuỗi, nên đầu ra theo token dùng chung đặc trưng với đầu ra theo câu.
    ``wide`` là các tầng giãn cách có đường tắt, giúp mỗi token thấy được ngữ cảnh ở xa.
    """

    def __init__(
        self, vocab_size, buckets=16384, dim=128, hidden=128, top=192, dropout=0.3, wide=()
    ):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, buckets=buckets, dim=dim, hidden=hidden, top=top)
        self.config["wide"] = list(wide)
        self.word = nn.Embedding(vocab_size, dim, padding_idx=PAD)
        self.sub = nn.EmbeddingBag(buckets, dim, mode="mean", include_last_offset=True)
        self.convs = nn.ModuleList(nn.Conv1d(dim, hidden, k, padding=k // 2) for k in (1, 3, 5))
        self.mix = nn.Conv1d(3 * hidden, top, 3, padding=1)
        self.wide = nn.ModuleList(nn.Conv1d(top, top, 3, padding=d, dilation=d) for d in wide)
        self.token_out = nn.Linear(top, 1)
        self.class_out = nn.Linear(2 * top + 1, 4)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.word.weight, std=0.1)
        nn.init.normal_(self.sub.weight, std=0.1)

    def forward(self, ids, index, sub_ids, sub_offsets):
        """``index`` trỏ tới dòng của từng token trong bảng n-gram của batch (dòng 0 là phần đệm)."""
        mask = (ids != PAD).unsqueeze(1).float()
        x = self.word(ids) + self.sub(sub_ids, sub_offsets)[index]
        x = self.drop(x).transpose(1, 2) * mask
        x = torch.cat([torch.relu(conv(x)) for conv in self.convs], 1) * mask
        x = torch.relu(self.mix(self.drop(x))) * mask
        for conv in self.wide:
            x = (x + torch.relu(conv(self.drop(x)))) * mask
        tokens = self.token_out(self.drop(x.transpose(1, 2))).squeeze(2)
        peak = x.amax(2)
        mean = x.sum(2) / mask.sum(2).clamp(min=1)
        spot = torch.sigmoid(tokens.masked_fill(mask.squeeze(1) == 0, -30)).amax(1, keepdim=True)
        return self.class_out(torch.cat([self.drop(torch.cat([peak, mean], 1)), spot], 1)), tokens


class SubwordTable:
    """Bảng tra n-gram dựng sẵn cho mọi token, để ghép batch nhanh."""

    def __init__(self, buckets: int):
        self.buckets, self.cache = buckets, {}

    def __getitem__(self, token: str) -> list[int]:
        ids = self.cache.get(token)
        if ids is None:
            ids = self.cache[token] = subword_ids(token, self.buckets)
        return ids


def collate(batch: list[list[str]], vocab: dict[str, int], table: SubwordTable):
    """Đệm một batch token thành các tensor đầu vào của :class:`ViToxicCNN`."""
    length = max(len(t) for t in batch)
    ids = np.zeros((len(batch), length), np.int64)
    index = np.zeros_like(ids)
    seen: dict[str, int] = {}
    for r, tokens in enumerate(batch):
        ids[r, : len(tokens)] = [vocab.get(t, UNK) for t in tokens]
        index[r, : len(tokens)] = [seen.setdefault(t, len(seen) + 1) for t in tokens]
    flat, offsets = [], [0, 0]
    for token in seen:
        flat += table[token]
        offsets.append(len(flat))
    return (
        torch.from_numpy(ids),
        torch.from_numpy(index),
        torch.tensor(flat, dtype=torch.long),
        torch.tensor(offsets),
    )


def bucket_batches(
    lengths,
    batch_size: int,
    rng: np.random.Generator,
    shuffle: bool = True,
    max_tokens: int | None = None,
):
    """Gom các câu dài gần nhau vào cùng batch để đỡ tốn phần đệm.

    ``max_tokens`` giới hạn ``số câu x độ dài lớn nhất`` để batch toàn câu dài không tràn bộ nhớ.
    """
    lengths = np.asarray(lengths)
    noise = rng.uniform(0.85, 1.15, len(lengths)) if shuffle else 1.0
    order = np.argsort(lengths * noise, kind="stable")
    batches, start = [], 0
    while start < len(order):
        size = batch_size
        if max_tokens:
            peaks = np.maximum.accumulate(lengths[order[start : start + batch_size]])
            size = int((peaks * np.arange(1, len(peaks) + 1) <= max_tokens).sum())
            size = max(1, size // 4 * 4)  # ít kích thước khác nhau thì oneDNN đỡ biên dịch lại
        batches.append(order[start : start + size])
        start += size
    if shuffle:
        rng.shuffle(batches)
    return batches
