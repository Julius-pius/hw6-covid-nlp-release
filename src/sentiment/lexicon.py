"""Lexicon-based sentiment scoring for Chinese text.

Supports two formats:
  1. Minimal TSV from scripts/00_download_resources.py:  word\tpolarity\tintensity
  2. DLUT Emotion Ontology XLSX (if downloaded):
     columns include '词语' (word), '情感分类' (category), '强度' (intensity), '极性'
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import jieba

from src.paths import EXTERNAL

# Simple negation & intensifier handling
NEGATORS = {"不", "没", "无", "非", "未", "别", "莫", "勿", "否", "没有", "不是"}
INTENSIFIERS = {
    "非常": 2.0, "极其": 2.5, "极度": 2.5, "十分": 1.7, "很": 1.5, "比较": 1.2,
    "稍微": 0.7, "有点": 0.7, "相当": 1.7, "特别": 1.8, "太": 1.8, "超": 1.8,
}


@dataclass
class LexiconEntry:
    polarity: int     # +1 or -1
    intensity: float  # 1..7 (DLUT scale)


@lru_cache(maxsize=1)
def load_lexicon() -> dict[str, LexiconEntry]:
    tsv = EXTERNAL / "sentiment_lexicon.tsv"
    d: dict[str, LexiconEntry] = {}
    if tsv.exists():
        with open(tsv, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                w, pol, inten = parts[0], int(parts[1]), float(parts[2])
                d[w] = LexiconEntry(polarity=pol, intensity=inten)
    # Load DLUT if present
    xlsx = EXTERNAL / "情感词汇.xlsx"
    if xlsx.exists():
        try:
            import pandas as pd
            df = pd.read_excel(xlsx, engine="openpyxl")
            word_col = next((c for c in df.columns if "词语" in str(c)), None)
            pol_col = next((c for c in df.columns if "极性" in str(c)), None)
            intensity_col = next((c for c in df.columns if "强度" in str(c)), None)
            if word_col and pol_col and intensity_col:
                for _, r in df.iterrows():
                    w = str(r[word_col]).strip()
                    try:
                        pol = int(r[pol_col])
                        inten = float(r[intensity_col])
                    except Exception:
                        continue
                    if pol == 0:
                        continue
                    # DLUT polarity: 0=neutral, 1=positive, 2=negative, 3=both
                    if pol == 1:
                        d[w] = LexiconEntry(1, inten)
                    elif pol == 2:
                        d[w] = LexiconEntry(-1, inten)
        except Exception:
            pass
    return d


def score_text(text: str) -> float:
    """Sentiment polarity score for a string.

    Heuristic: sum over sentiment tokens of polarity * intensity, applying the
    most recent intensifier (window of 3 tokens) and flipping if a negator
    appeared in that window.
    """
    if not text:
        return 0.0
    lex = load_lexicon()
    tokens = list(jieba.cut(text))
    score = 0.0
    for i, tok in enumerate(tokens):
        entry = lex.get(tok)
        if entry is None:
            continue
        # Look back up to 3 tokens for negators / intensifiers
        mult = 1.0
        negated = False
        for j in range(max(0, i - 3), i):
            prev = tokens[j]
            if prev in NEGATORS:
                negated = not negated
            if prev in INTENSIFIERS:
                mult *= INTENSIFIERS[prev]
        s = entry.polarity * entry.intensity * mult
        if negated:
            s = -s
        score += s
    return float(score)


def score_to_label(score: float, neg_thr: float = -1.0, pos_thr: float = 1.0) -> int:
    """Map continuous score to {-1, 0, +1} then to label id {0, 1, 2}."""
    if score <= neg_thr:
        return 0   # negative
    if score >= pos_thr:
        return 2   # positive
    return 1       # neutral
