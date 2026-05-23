"""Build parquet caches for rumor / news / legal datasets.

Why parquet: faster reload for downstream scripts, avoids re-parsing large JSONs.
News is big (~2GB raw) so we also write a `news_daily.parquet` aggregate
(article counts per day + sentiment-ready subset).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.paths import PROCESSED
from src.preprocess.load_legal import load_legal
from src.preprocess.load_news import load_comments_df, load_news_df
from src.preprocess.load_rumor import (
    LABEL2ID,
    build_rumor_binary,
    load_fact,
    load_forward_comment,
    load_weibo,
)
from src.utils import get_logger

log = get_logger("preprocess")


def preprocess_rumor(out: Path) -> None:
    log.info("loading rumor fact.json")
    fact_df = load_fact()
    fact_df.to_parquet(out / "rumor_fact.parquet", index=False)
    log.info(f"  fact: {len(fact_df)} rows | label counts: {fact_df['label'].value_counts().to_dict()}")

    log.info("loading rumor_weibo/")
    weibo_df = load_weibo()
    weibo_df.to_parquet(out / "rumor_weibo.parquet", index=False)
    log.info(f"  weibo: {len(weibo_df)} rows")

    log.info("loading rumor_forward_comment/")
    fc_df = load_forward_comment()
    fc_df.to_parquet(out / "rumor_forward_comment.parquet", index=False)
    log.info(f"  forward/comment: {len(fc_df)} rows")

    log.info("building rumor binary dataset (weibo+fact_false vs fact_true)")
    binary = build_rumor_binary(weibo_df, fact_df)
    binary.to_parquet(out / "rumor_binary.parquet", index=False)
    log.info(f"  binary: {len(binary)} rows | label counts: {binary['label'].value_counts().to_dict()}")


def preprocess_news(out: Path, limit: int | None = None) -> None:
    log.info("loading news articles")
    news_df = load_news_df(limit=limit)
    news_df.to_parquet(out / "news.parquet", index=False)
    log.info(f"  news: {len(news_df)} articles")

    covid_df = news_df[news_df["is_covid"]].reset_index(drop=True)
    covid_df.to_parquet(out / "news_covid.parquet", index=False)
    log.info(f"  news_covid: {len(covid_df)} articles")

    # Daily aggregates
    daily = news_df.groupby(news_df["date"].dt.date).size().rename("n_articles").reset_index()
    daily_covid = covid_df.groupby(covid_df["date"].dt.date).size().rename("n_covid_articles").reset_index()
    daily = daily.merge(daily_covid, on="date", how="left").fillna(0)
    daily.to_parquet(out / "news_daily.parquet", index=False)


def preprocess_comments(out: Path, limit: int | None = None) -> None:
    log.info("loading news comments")
    com_df = load_comments_df(limit=limit)
    com_df.to_parquet(out / "news_comments.parquet", index=False)
    log.info(f"  comments: {len(com_df)} rows")


def preprocess_legal(out: Path) -> None:
    log.info("loading legal documents")
    df = load_legal()
    df.to_parquet(out / "legal.parquet", index=False)
    log.info(f"  legal: {len(df)} rows, avg content len={df['content_len'].mean():.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-news", action="store_true")
    ap.add_argument("--skip-comments", action="store_true")
    ap.add_argument("--news-limit", type=int, default=None)
    ap.add_argument("--comments-limit", type=int, default=None)
    args = ap.parse_args()

    PROCESSED.mkdir(parents=True, exist_ok=True)
    preprocess_rumor(PROCESSED)
    preprocess_legal(PROCESSED)
    if not args.skip_news:
        preprocess_news(PROCESSED, limit=args.news_limit)
    if not args.skip_comments:
        preprocess_comments(PROCESSED, limit=args.comments_limit)
    log.info("done.")


if __name__ == "__main__":
    main()
