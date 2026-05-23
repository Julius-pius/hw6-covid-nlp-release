"""Run BERTopic on COVID-related news titles.

Produces:
  - topic_info.csv    : topic id, size, representative words
  - topics_over_time  : dynamic topic prevalence by week
  - figures/topic_*.png
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer

from src.paths import FIGURES, PROCESSED, TABLES
from src.sentiment.topic import jieba_vectorize
from src.utils import get_logger

log = get_logger("topic_model")


def main():
    news = pd.read_parquet(PROCESSED / "news_sentiment.parquet")
    covid = news[news["is_covid"]].reset_index(drop=True)
    log.info(f"covid news for topic modeling: {len(covid)}")

    docs = (covid["title"].fillna("") + " " + covid["description"].fillna("")).tolist()

    # Multilingual sentence embeddings work well for Chinese without extra setup
    embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    vectorizer = CountVectorizer(
        tokenizer=lambda t: jieba_vectorize(t).split(),
        token_pattern=None,
        min_df=5, max_df=0.9,
    )

    topic_model = BERTopic(
        embedding_model=embed_model,
        vectorizer_model=vectorizer,
        language="multilingual",
        calculate_probabilities=False,
        verbose=True,
        min_topic_size=30,
    )
    topics, _ = topic_model.fit_transform(docs)
    covid["topic"] = topics
    covid.to_parquet(PROCESSED / "news_covid_topics.parquet", index=False)

    topic_info = topic_model.get_topic_info()
    topic_info.to_csv(TABLES / "topic_info.csv", index=False)
    log.info(f"{len(topic_info)} topics found")

    # Dynamic topics: topic share by week
    covid["date"] = pd.to_datetime(covid["date"])
    tot = topic_model.topics_over_time(docs, covid["date"].tolist(), nr_bins=20)
    tot.to_csv(TABLES / "topics_over_time.csv", index=False)

    # Figure: top-10 topic prevalences
    try:
        fig = topic_model.visualize_topics_over_time(tot, top_n_topics=10)
        fig.write_html(str(FIGURES / "topics_over_time.html"))
    except Exception as e:
        log.warning(f"interactive figure failed: {e}")

    # Simple fallback static plot
    top10 = topic_info.sort_values("Count", ascending=False).head(10)["Topic"].tolist()
    tot_top = tot[tot["Topic"].isin(top10)]
    pivot = tot_top.pivot_table(index="Timestamp", columns="Topic", values="Frequency", aggfunc="sum")
    ax = pivot.plot(figsize=(10, 5))
    ax.set_title("Top-10 topics over time (BERTopic)")
    plt.tight_layout()
    plt.savefig(FIGURES / "topics_over_time.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
