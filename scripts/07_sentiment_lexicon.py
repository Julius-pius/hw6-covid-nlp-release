"""Score news titles with the sentiment lexicon and produce per-day aggregates."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

from src.paths import FIGURES, PROCESSED, TABLES
from src.sentiment.lexicon import score_text, score_to_label
from src.utils import get_logger

log = get_logger("sentiment_lexicon")

try:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass


def main():
    news = pd.read_parquet(PROCESSED / "news.parquet")
    log.info(f"loaded {len(news)} articles")

    # Score titles (fast) and descriptions combined
    tqdm.pandas(desc="scoring")
    news["sent_score"] = (news["title"].fillna("") + " "
                          + news["description"].fillna("")).progress_apply(score_text)
    news["sent_label"] = news["sent_score"].apply(score_to_label)

    # Save augmented parquet
    out = PROCESSED / "news_sentiment.parquet"
    news.to_parquet(out, index=False)
    log.info(f"wrote {out}")

    # Daily aggregate (COVID-related only)
    covid = news[news["is_covid"]].copy()
    daily = covid.groupby(covid["date"].dt.date).agg(
        n=("sent_score", "size"),
        mean_score=("sent_score", "mean"),
        pct_neg=("sent_label", lambda s: float((s == 0).mean())),
        pct_pos=("sent_label", lambda s: float((s == 2).mean())),
    ).reset_index()
    daily.to_parquet(PROCESSED / "news_sentiment_daily.parquet", index=False)

    # Timeline figure
    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax1.plot(pd.to_datetime(daily["date"]), daily["mean_score"], color="tab:blue")
    ax1.set_ylabel("mean sentiment score", color="tab:blue")
    ax1.axhline(0, color="gray", linewidth=0.5)

    ax2 = ax1.twinx()
    ax2.fill_between(pd.to_datetime(daily["date"]), daily["pct_neg"],
                     alpha=0.3, color="tab:red", label="% negative")
    ax2.set_ylabel("% negative articles", color="tab:red")

    # Annotate key dates
    for d, note in [("2020-01-23", "Wuhan lockdown"),
                    ("2020-02-07", "Li Wenliang death"),
                    ("2020-02-23", "peak cases")]:
        ax1.axvline(pd.to_datetime(d), color="black", linestyle="--", alpha=0.4)
        ax1.text(pd.to_datetime(d), ax1.get_ylim()[1], note,
                 rotation=90, fontsize=8, va="top")

    plt.title("News sentiment over COVID-19 outbreak (lexicon method)")
    plt.tight_layout()
    plt.savefig(FIGURES / "news_sentiment_timeline.png", dpi=150)
    plt.close()

    # Summary
    summary = {
        "total_news_scored": int(len(news)),
        "covid_news_scored": int(len(covid)),
        "global_mean_score": float(news["sent_score"].mean()),
        "covid_mean_score": float(covid["sent_score"].mean()),
        "label_distribution": news["sent_label"].value_counts().to_dict(),
    }
    with open(TABLES / "sentiment_lexicon_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    log.info(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
