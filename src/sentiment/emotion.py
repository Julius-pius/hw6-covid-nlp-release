"""Seven-category emotion scoring using the minimal emotion lexicon."""
from __future__ import annotations

from functools import lru_cache
from typing import Dict

import jieba

from src.paths import EXTERNAL

EMOTIONS = ["joy", "anger", "sadness", "fear", "disgust", "surprise", "like"]


@lru_cache(maxsize=1)
def load_emotion_lexicon() -> Dict[str, str]:
    path = EXTERNAL / "emotion_lexicon.tsv"
    if not path.exists():
        return {}
    d: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2:
                continue
            w, emo = parts
            d[w] = emo
    return d


def score_emotions(text: str) -> Dict[str, int]:
    """Return a count per emotion category for the given text."""
    out = {e: 0 for e in EMOTIONS}
    if not text:
        return out
    lex = load_emotion_lexicon()
    for tok in jieba.cut(text):
        emo = lex.get(tok)
        if emo is not None:
            out[emo] = out.get(emo, 0) + 1
    return out


def dominant_emotion(text: str) -> str:
    counts = score_emotions(text)
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else "none"
