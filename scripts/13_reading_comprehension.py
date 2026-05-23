"""Run Chinese extractive QA over news + legal corpora for a curated question set.

We don't have CMRC-style gold answers for this dataset, so we evaluate
qualitatively: each question's top-3 candidate answers are written to a CSV
along with model confidence, context_id, and a snippet of surrounding text for
sanity-check by the reader.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from tqdm import tqdm

from src.paths import PROCESSED, TABLES
from src.sentiment.mrc import answer_over_corpus, load_qa_pipeline
from src.utils import get_logger

log = get_logger("mrc")

# Curated question set. Mix of factual (news), definitional (news), and
# procedural (legal) questions so we exercise the model across corpora.
QUESTIONS_NEWS = [
    "武汉封城从什么时候开始？",
    "新冠病毒的主要传播途径是什么？",
    "钟南山院士是谁？",
    "方舱医院是什么？",
    "新冠肺炎的潜伏期是多少天？",
    "世界卫生组织何时宣布新冠为大流行？",
    "火神山医院建了多少天？",
    "新冠疫情最先在哪个城市爆发？",
    "什么是N95口罩？",
    "核酸检测是用来做什么的？",
]

QUESTIONS_LEGAL = [
    "本案的案号是什么？",
    "本案的判决结果是什么？",
    "被告被判了多少年？",
    "原告是谁？",
    "被告是谁？",
    "本案的审理法院是哪个？",
]


def pick_news_contexts(n: int = 200) -> list[tuple[str, str]]:
    """Return (url, text) for a diverse subset of COVID news articles."""
    news = pd.read_parquet(PROCESSED / "news.parquet")
    covid = news[news["is_covid"]].reset_index(drop=True)
    # Pick longest articles — they have the best chance of containing answer spans
    covid = covid.assign(_len=covid["content"].str.len())
    covid = covid.sort_values("_len", ascending=False).head(n)
    return list(zip(covid["url"].tolist(),
                    (covid["title"].fillna("") + "。 " + covid["content"].fillna("")).tolist()))


def pick_legal_contexts(n: int = 100) -> list[tuple[str, str]]:
    legal_ex = pd.read_parquet(PROCESSED / "legal_extracted.parquet") \
        if (PROCESSED / "legal_extracted.parquet").exists() else None
    legal = pd.read_parquet(PROCESSED / "legal.parquet")
    if legal_ex is not None and "is_covid" in legal_ex.columns:
        covid_ids = set(legal_ex[legal_ex["is_covid"]]["document_id"].tolist())
        legal = legal[legal["document_id"].isin(covid_ids)].copy()
    legal = legal.sort_values("content_len", ascending=False).head(n)
    return list(zip(legal["document_id"].astype(str).tolist(),
                    legal["content"].fillna("").tolist()))


def main():
    qa = load_qa_pipeline()
    log.info("QA pipeline loaded")

    news_ctx = pick_news_contexts(200)
    legal_ctx = pick_legal_contexts(100)
    log.info(f"news contexts: {len(news_ctx)}  legal contexts: {len(legal_ctx)}")

    rows = []
    for q in tqdm(QUESTIONS_NEWS, desc="news QA"):
        top = answer_over_corpus(qa, q, news_ctx, top_k=3)
        for r in top:
            rows.append({
                "corpus": "news", "question": q,
                "answer": r.answer, "score": r.score,
                "context_id": r.context_id, "start": r.start, "end": r.end,
            })
    for q in tqdm(QUESTIONS_LEGAL, desc="legal QA"):
        top = answer_over_corpus(qa, q, legal_ctx, top_k=3)
        for r in top:
            rows.append({
                "corpus": "legal", "question": q,
                "answer": r.answer, "score": r.score,
                "context_id": r.context_id, "start": r.start, "end": r.end,
            })

    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "mrc_answers.csv", index=False, encoding="utf-8-sig")
    log.info(f"wrote {len(out)} rows to mrc_answers.csv")

    summary = {
        "questions_news": len(QUESTIONS_NEWS),
        "questions_legal": len(QUESTIONS_LEGAL),
        "news_contexts": len(news_ctx),
        "legal_contexts": len(legal_ctx),
        "mean_top1_score": float(out.groupby(["corpus", "question"])["score"]
                                 .max().mean()) if len(out) else 0.0,
    }
    with open(TABLES / "mrc_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log.info(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
