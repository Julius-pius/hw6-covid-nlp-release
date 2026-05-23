"""Exploratory Data Analysis.

Produces figures + summary tables for the report:
  - record counts per dataset
  - date distribution (rumor, news, legal)
  - text length distribution
  - rumor label & tag distribution
  - word clouds per dataset
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.paths import FIGURES, LOGS, PROCESSED, TABLES
from src.preprocess.text_clean import tokenize
from src.utils import get_logger

log = get_logger("eda", log_file=LOGS / "eda.log")

# CJK-capable matplotlib font — fall back if not installed
try:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass


def _savefig(name: str) -> None:
    path = FIGURES / name
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"  saved {path}")


def rumor_eda():
    fact = pd.read_parquet(PROCESSED / "rumor_fact.parquet")
    weibo = pd.read_parquet(PROCESSED / "rumor_weibo.parquet")
    fc = pd.read_parquet(PROCESSED / "rumor_forward_comment.parquet")

    log.info(f"fact: {len(fact)} | weibo: {len(weibo)} | fc: {len(fc)}")

    # Label distribution on fact.json
    fig, ax = plt.subplots(figsize=(5, 3))
    fact["label"].value_counts().plot.bar(ax=ax, color=["tab:red", "tab:gray", "tab:green"])
    ax.set_title("fact.json label distribution")
    ax.set_ylabel("# records")
    _savefig("rumor_fact_labels.png")

    # Timeline of Weibo rumors
    fig, ax = plt.subplots(figsize=(10, 3))
    weibo.groupby(weibo["publish_time"].dt.date).size().plot(ax=ax)
    ax.set_title("Weibo misinformation reports per day")
    ax.set_ylabel("# reports")
    _savefig("rumor_weibo_timeline.png")

    # Tag cloud (top-30 tags)
    tag_counts: Counter = Counter()
    for tag_str in fact["tag"]:
        for t in (tag_str or "").split("|"):
            t = t.strip()
            if t:
                tag_counts[t] += 1
    top = tag_counts.most_common(30)
    if top:
        fig, ax = plt.subplots(figsize=(8, 6))
        labels, vals = zip(*top)
        ax.barh(list(labels)[::-1], list(vals)[::-1])
        ax.set_title("fact.json top 30 tags")
        _savefig("rumor_tags_top30.png")

    # forward/comment balance
    if len(fc):
        fig, ax = plt.subplots(figsize=(5, 3))
        fc["kind"].value_counts().plot.bar(ax=ax)
        ax.set_title("forward vs comment counts")
        _savefig("rumor_fwd_comment.png")

    # Save summary table
    summary = {
        "fact_total": len(fact),
        "fact_by_label": fact["label"].value_counts().to_dict(),
        "weibo_total": len(weibo),
        "weibo_date_range": [str(weibo["publish_time"].min()), str(weibo["publish_time"].max())],
        "forward_comment_total": len(fc),
        "forward_by_kind": fc["kind"].value_counts().to_dict() if len(fc) else {},
    }
    with open(TABLES / "rumor_eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)


def news_eda():
    path = PROCESSED / "news.parquet"
    if not path.exists():
        log.warning("news.parquet not found, skipping news EDA")
        return
    news = pd.read_parquet(path)
    log.info(f"news: {len(news)}")

    # Daily article volume
    fig, ax = plt.subplots(figsize=(10, 3))
    daily = news.groupby(news["date"].dt.date).size()
    daily.plot(ax=ax, label="all news")
    covid_daily = news[news["is_covid"]].groupby(news[news["is_covid"]]["date"].dt.date).size()
    covid_daily.plot(ax=ax, label="covid-related")
    ax.set_title("Daily news article volume (Jan 1 – Mar 2020)")
    ax.set_ylabel("# articles")
    ax.legend()
    _savefig("news_daily_volume.png")

    # Title length distribution
    news["title_len"] = news["title"].str.len()
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(news["title_len"].clip(0, 100), bins=50)
    ax.set_xlabel("title length")
    ax.set_ylabel("# articles")
    ax.set_title("News title length distribution")
    _savefig("news_title_len.png")

    summary = {
        "total_articles": int(len(news)),
        "covid_related": int(news["is_covid"].sum()),
        "date_range": [str(news["date"].min()), str(news["date"].max())],
        "avg_title_len": float(news["title_len"].mean()),
        "avg_content_len": float(news["content"].str.len().mean()),
    }
    with open(TABLES / "news_eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)


def legal_eda():
    legal = pd.read_parquet(PROCESSED / "legal.parquet")
    log.info(f"legal: {len(legal)}")

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(legal["content_len"].clip(0, 20000), bins=50)
    ax.set_xlabel("document length (chars)")
    ax.set_ylabel("# documents")
    ax.set_title("Legal document length distribution")
    _savefig("legal_doc_len.png")

    summary = {
        "total_docs": len(legal),
        "avg_len": float(legal["content_len"].mean()),
        "median_len": float(legal["content_len"].median()),
        "max_len": int(legal["content_len"].max()),
    }
    with open(TABLES / "legal_eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def main():
    rumor_eda()
    news_eda()
    legal_eda()
    log.info("EDA done.")


if __name__ == "__main__":
    main()
