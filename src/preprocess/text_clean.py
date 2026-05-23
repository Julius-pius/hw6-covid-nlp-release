"""Text cleaning and tokenization for Chinese COVID-19 text."""
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import jieba

from src.paths import EXTERNAL

URL_RE = re.compile(r"https?://\S+|www\.\S+")
AT_RE = re.compile(r"@[\w一-鿿\-_]+")
HASHTAG_RE = re.compile(r"#[^#]{1,40}#")
EMOJI_RE = re.compile(r"\[[^\[\]]{1,10}\]")  # Weibo emoticons like [笑哭]
WHITESPACE_RE = re.compile(r"\s+")
HTML_RE = re.compile(r"<[^>]+>")

# Keep Chinese + alnum; drop other punctuation
KEEP_RE = re.compile(r"[^一-鿿A-Za-z0-9。！？，、；：“”‘’（）《》,.!? ]+")


def clean_text(text: str, keep_punct: bool = True) -> str:
    if text is None:
        return ""
    t = str(text)
    t = HTML_RE.sub(" ", t)
    t = URL_RE.sub(" ", t)
    t = AT_RE.sub(" ", t)
    t = HASHTAG_RE.sub(" ", t)
    t = EMOJI_RE.sub(" ", t)
    if not keep_punct:
        t = KEEP_RE.sub(" ", t)
    t = WHITESPACE_RE.sub(" ", t).strip()
    return t


@lru_cache(maxsize=1)
def load_stopwords() -> set[str]:
    path = EXTERNAL / "stopwords.txt"
    if not path.exists():
        # Minimal fallback; full list will be written by scripts/00_download_resources.py
        return {"的", "了", "是", "在", "和", "也", "就", "都", "而", "及", "与",
                "或", "一个", "没有", "这个", "那个", "他们", "我们", "你们",
                "这", "那", "有", "为", "被", "把", "所", "对", "但", "更",
                "很", "还", "从", "到", "向", "以", "又", "如", "等", "并",
                "若", "则", "使", "让", "给", "会", "能", "可", "要", "得"}
    words = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if w:
                words.add(w)
    return words


def tokenize(text: str, remove_stopwords: bool = True, min_len: int = 2) -> list[str]:
    text = clean_text(text, keep_punct=False)
    toks = jieba.lcut(text)
    sw = load_stopwords() if remove_stopwords else set()
    return [t for t in toks
            if len(t) >= min_len and t not in sw and not t.isspace()]


def tokenize_many(texts: Iterable[str], **kw) -> list[list[str]]:
    return [tokenize(t, **kw) for t in texts]
