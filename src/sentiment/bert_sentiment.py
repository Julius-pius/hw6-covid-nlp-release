"""BERT-based sentiment classifier trained with weak labels from the lexicon.

Strategy:
  1. Use score_text() to assign pseudo-labels {negative, neutral, positive} to all
     COVID-related news titles.
  2. Take high-confidence examples (|score| above a threshold) and balance classes.
  3. Fine-tune Chinese RoBERTa on those pseudo-labels.
  4. Predict on ALL news to get a denoised sentiment signal.
  5. Sanity-check against a held-out manual sample (to be annotated by user).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SentimentDataset(Dataset):
    def __init__(self, texts: Sequence[str], labels: Sequence[int] | None,
                 tokenizer, max_length: int = 128):
        self.texts = list(texts)
        self.labels = list(labels) if labels is not None else None
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tokenizer(self.texts[i], truncation=True, padding="max_length",
                             max_length=self.max_length, return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(int(self.labels[i]), dtype=torch.long)
        return item


def build_weak_dataset(news: pd.DataFrame,
                       neg_thr: float = -2.0,
                       pos_thr: float = 2.0,
                       train_size: int = 50000,
                       val_size: int = 5000,
                       seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pick high-confidence examples per class, balance, and split train/val."""
    rng = np.random.default_rng(seed)
    neg = news[news["sent_score"] <= neg_thr]
    pos = news[news["sent_score"] >= pos_thr]
    neu = news[(news["sent_score"] > neg_thr) & (news["sent_score"] < pos_thr)
               & (news["sent_score"].abs() < 0.3)]

    per_class = train_size // 3
    def _sample(d, k):
        k = min(k, len(d))
        idx = rng.choice(len(d), size=k, replace=False)
        return d.iloc[idx]

    train_neg = _sample(neg, per_class); train_neg = train_neg.assign(label=0)
    train_neu = _sample(neu, per_class); train_neu = train_neu.assign(label=1)
    train_pos = _sample(pos, per_class); train_pos = train_pos.assign(label=2)
    train = pd.concat([train_neg, train_neu, train_pos]).sample(frac=1, random_state=seed).reset_index(drop=True)

    val_per = val_size // 3
    val_neg = _sample(neg.drop(train_neg.index, errors="ignore"), val_per).assign(label=0)
    val_neu = _sample(neu.drop(train_neu.index, errors="ignore"), val_per).assign(label=1)
    val_pos = _sample(pos.drop(train_pos.index, errors="ignore"), val_per).assign(label=2)
    val = pd.concat([val_neg, val_neu, val_pos]).sample(frac=1, random_state=seed).reset_index(drop=True)
    return train, val
