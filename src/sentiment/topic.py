"""BERTopic over Chinese news with sentence-transformer embeddings.

We configure BERTopic to use a multilingual sentence encoder so we don't need
a Chinese-specific one, plus a jieba-based CountVectorizer for topic word
representation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.preprocess.text_clean import tokenize


def jieba_vectorize(text: str) -> str:
    """Space-join jieba tokens so sklearn's CountVectorizer treats them as words."""
    return " ".join(tokenize(text, remove_stopwords=True, min_len=2))
