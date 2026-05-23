"""TextCNN (Kim 2014) for Chinese rumor classification.

Uses jieba tokens + a learned embedding. Small enough to train on CPU but we
default to GPU when available.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.preprocess.text_clean import tokenize

PAD, UNK = "<pad>", "<unk>"


@dataclass
class Vocab:
    stoi: dict[str, int]
    itos: list[str]

    def encode(self, tokens: Sequence[str], max_len: int) -> list[int]:
        ids = [self.stoi.get(t, self.stoi[UNK]) for t in tokens[:max_len]]
        ids += [self.stoi[PAD]] * (max_len - len(ids))
        return ids

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, token_lists: Sequence[Sequence[str]], max_size: int = 30000,
              min_freq: int = 2) -> "Vocab":
        cnt: Counter = Counter()
        for toks in token_lists:
            cnt.update(toks)
        itos = [PAD, UNK] + [w for w, c in cnt.most_common(max_size - 2) if c >= min_freq]
        stoi = {w: i for i, w in enumerate(itos)}
        return cls(stoi=stoi, itos=itos)


class TextCNNDataset(Dataset):
    def __init__(self, texts: Sequence[str], labels: Sequence[int],
                 vocab: Vocab, max_len: int):
        self.token_lists = [tokenize(t, remove_stopwords=True, min_len=1) for t in texts]
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.token_lists)

    def __getitem__(self, i):
        ids = self.vocab.encode(self.token_lists[i], self.max_len)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(int(self.labels[i]), dtype=torch.long)


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, num_classes: int,
                 kernel_sizes: Sequence[int] = (2, 3, 4, 5),
                 num_filters: int = 128, dropout: float = 0.5, pad_idx: int = 0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, kernel_size=k) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L)
        emb = self.embed(x).transpose(1, 2)  # (B, E, L)
        pooled = []
        for conv in self.convs:
            h = F.relu(conv(emb))            # (B, F, L - k + 1)
            h = F.adaptive_max_pool1d(h, 1).squeeze(-1)
            pooled.append(h)
        h = torch.cat(pooled, dim=1)
        h = self.dropout(h)
        return self.fc(h)
