"""Download external resources (stopwords, sentiment lexicon).

Run once before preprocessing. We use permissive fallbacks so the pipeline still
works offline, but full resources improve quality.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import EXTERNAL
from src.utils import get_logger

log = get_logger("download_resources")

# Chinese stopwords (baidu / hit style)
STOPWORDS_URLS = [
    "https://raw.githubusercontent.com/goto456/stopwords/master/cn_stopwords.txt",
    "https://raw.githubusercontent.com/goto456/stopwords/master/hit_stopwords.txt",
    "https://raw.githubusercontent.com/goto456/stopwords/master/baidu_stopwords.txt",
]

# DLUT Emotion Ontology / BosonNLP-style sentiment lexicon.
# Falls back to a minimal built-in list when offline.
DLUT_URL = "https://raw.githubusercontent.com/ZaneMuir/DLUT-Emotionontology/master/%E6%83%85%E6%84%9F%E8%AF%8D%E6%B1%87.xlsx"


def _download(url: str, dest: Path) -> bool:
    try:
        log.info(f"downloading {url}")
        urllib.request.urlretrieve(url, dest)
        return True
    except Exception as e:
        log.warning(f"failed: {e}")
        return False


def merge_stopwords() -> None:
    merged = EXTERNAL / "stopwords.txt"
    words: set[str] = set()
    for url in STOPWORDS_URLS:
        tmp = EXTERNAL / url.rsplit("/", 1)[-1]
        if _download(url, tmp):
            with open(tmp, "r", encoding="utf-8") as f:
                for line in f:
                    w = line.strip()
                    if w:
                        words.add(w)
    if not words:
        # Minimal fallback so downstream still works
        words = {"的", "了", "是", "在", "和", "也", "就", "都", "而", "及"}
    with open(merged, "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(words)))
    log.info(f"wrote {len(words)} stopwords to {merged}")


def build_minimal_sentiment_lexicon() -> None:
    """Write a small, hand-curated Chinese sentiment lexicon.

    Used as an always-available fallback if DLUT download fails.
    Format: `word\tpolarity(-1/+1)\tintensity(1-7)` per line.
    """
    path = EXTERNAL / "sentiment_lexicon.tsv"
    if path.exists():
        log.info(f"sentiment lexicon exists at {path}")
        return
    pos = [
        ("好", 4), ("赞", 5), ("棒", 5), ("优秀", 5), ("感谢", 5), ("致敬", 6),
        ("英雄", 6), ("胜利", 6), ("希望", 5), ("加油", 5), ("支持", 4),
        ("康复", 5), ("治愈", 5), ("安全", 4), ("稳定", 3), ("突破", 4),
        ("向好", 5), ("好转", 5), ("痊愈", 6), ("捐赠", 4), ("团结", 5),
        ("温暖", 4), ("鼓舞", 4), ("奇迹", 5), ("成功", 5), ("战胜", 5),
        ("欣慰", 4), ("信心", 4), ("放心", 4), ("欣喜", 5),
    ]
    neg = [
        ("坏", -4), ("差", -3), ("糟糕", -5), ("失败", -5), ("绝望", -6),
        ("死亡", -6), ("去世", -6), ("感染", -4), ("确诊", -4), ("病亡", -6),
        ("疫情", -3), ("封城", -4), ("隔离", -3), ("爆发", -5), ("肺炎", -4),
        ("危机", -5), ("恐慌", -5), ("担忧", -4), ("焦虑", -4), ("痛苦", -5),
        ("悲痛", -6), ("哀悼", -5), ("谴责", -4), ("瞒报", -5), ("误诊", -4),
        ("抢购", -3), ("哄抬", -4), ("谣言", -4), ("不实", -3), ("恐惧", -5),
        ("病危", -6), ("重症", -5), ("危重", -5), ("事故", -4), ("牺牲", -5),
    ]
    with open(path, "w", encoding="utf-8") as f:
        for w, score in pos:
            f.write(f"{w}\t1\t{abs(score)}\n")
        for w, score in neg:
            f.write(f"{w}\t-1\t{abs(score)}\n")
    log.info(f"wrote minimal sentiment lexicon ({len(pos) + len(neg)} entries) to {path}")


def build_minimal_emotion_lexicon() -> None:
    """Seven-category Chinese emotion lexicon (joy, anger, sadness, fear, disgust, surprise, like).

    Based on the DLUT emotion ontology coarse categories plus COVID-relevant
    terms observed in early Weibo / Sina comments.
    """
    path = EXTERNAL / "emotion_lexicon.tsv"
    if path.exists():
        log.info(f"emotion lexicon exists at {path}")
        return
    entries = {
        "joy":      ["高兴", "开心", "欣慰", "喜悦", "幸福", "兴奋", "欣喜", "愉快",
                     "庆祝", "笑", "哈哈", "棒", "赞", "厉害"],
        "anger":    ["愤怒", "气愤", "恼火", "生气", "愤慨", "震怒", "恼怒", "怒",
                     "骂", "谴责", "可恶", "无耻", "荒唐", "离谱", "混蛋", "蠢"],
        "sadness":  ["悲痛", "悲伤", "难过", "哀痛", "哀悼", "悲哀", "痛苦", "泪",
                     "心痛", "绝望", "伤心", "忧伤", "失望", "心碎"],
        "fear":     ["恐惧", "害怕", "担忧", "担心", "惊恐", "焦虑", "紧张", "恐慌",
                     "可怕", "怕", "忧虑", "惊吓"],
        "disgust":  ["恶心", "厌恶", "讨厌", "反感", "憎恶", "鄙视", "唾弃", "不齿",
                     "瞒报", "造谣"],
        "surprise": ["惊讶", "震惊", "吃惊", "意外", "没想到", "竟然", "居然", "不敢相信",
                     "神奇", "离奇"],
        "like":     ["喜欢", "爱", "钟爱", "偏爱", "崇拜", "敬佩", "致敬", "感谢",
                     "感激", "支持", "加油", "英雄"],
    }
    with open(path, "w", encoding="utf-8") as f:
        for emo, words in entries.items():
            for w in words:
                f.write(f"{w}\t{emo}\n")
    log.info(f"wrote emotion lexicon ({sum(len(v) for v in entries.values())} entries) to {path}")


def main():
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    merge_stopwords()
    build_minimal_sentiment_lexicon()
    build_minimal_emotion_lexicon()
    log.info("done.")


if __name__ == "__main__":
    main()
