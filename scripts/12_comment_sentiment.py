"""Score the 2.6M news comments with sentiment + emotion lexicons.

Outputs:
  - data/processed/comments_scored.parquet  (per-comment scores)
  - data/processed/comments_daily.parquet   (day-level aggregates)
  - outputs/tables/comments_region.csv      (top-20 provinces mean score)
  - outputs/figures/comments_vs_news_sentiment.png
  - outputs/figures/comments_emotion_stacked.png
  - outputs/figures/comments_regional_heatmap.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.paths import FIGURES, PROCESSED, TABLES
from src.preprocess.load_news import iter_comments
from src.sentiment.emotion import EMOTIONS, score_emotions
from src.sentiment.lexicon import score_text, score_to_label
from src.utils import get_logger

log = get_logger("comment_sentiment")

try:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass


def _score_rows():
    for r in iter_comments():
        content = r.get("content", "") or ""
        if not content:
            continue
        s = score_text(content)
        emos = score_emotions(content)
        yield {
            "date": r["date"],
            "area": r.get("area", "") or "",
            "content_len": len(content),
            "sent_score": s,
            "sent_label": score_to_label(s),
            **{f"emo_{k}": v for k, v in emos.items()},
        }


def main():
    rows = []
    pbar = tqdm(_score_rows(), desc="scoring comments")
    for r in pbar:
        rows.append(r)
    log.info(f"scored {len(rows)} comments")

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    out_parq = PROCESSED / "comments_scored.parquet"
    df.to_parquet(out_parq, index=False)
    log.info(f"wrote {out_parq}")

    # Daily aggregates
    daily = df.groupby(df["date"].dt.date).agg(
        n=("sent_score", "size"),
        mean_score=("sent_score", "mean"),
        pct_neg=("sent_label", lambda s: float((s == 0).mean())),
        pct_pos=("sent_label", lambda s: float((s == 2).mean())),
        **{f"emo_{e}_sum": (f"emo_{e}", "sum") for e in EMOTIONS},
    ).reset_index()
    daily.to_parquet(PROCESSED / "comments_daily.parquet", index=False)

    # --- Figure 1: comments vs editorial (news) sentiment over time ---
    news_daily_path = PROCESSED / "news_sentiment_daily.parquet"
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(pd.to_datetime(daily["date"]), daily["mean_score"],
            label="comments (public)", color="tab:red", linewidth=1.8)
    if news_daily_path.exists():
        nd = pd.read_parquet(news_daily_path)
        ax.plot(pd.to_datetime(nd["date"]), nd["mean_score"],
                label="news (editorial)", color="tab:blue", linewidth=1.8)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_ylabel("mean sentiment score")
    ax.set_title("Public voice (comments) vs. editorial voice (news) sentiment")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "comments_vs_news_sentiment.png", dpi=150)
    plt.close()

    # --- Figure 2: stacked emotion prevalence over time ---
    emo_cols = [f"emo_{e}_sum" for e in EMOTIONS]
    emo = daily[["date"] + emo_cols].copy()
    totals = emo[emo_cols].sum(axis=1).replace(0, np.nan)
    for c in emo_cols:
        emo[c] = emo[c] / totals
    emo = emo.fillna(0)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.stackplot(pd.to_datetime(emo["date"]),
                 [emo[c].values for c in emo_cols],
                 labels=EMOTIONS, alpha=0.85)
    ax.set_title("Daily emotion composition of news comments")
    ax.set_ylabel("share of emotion tokens")
    ax.legend(loc="upper right", ncol=4, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES / "comments_emotion_stacked.png", dpi=150)
    plt.close()

    # --- Regional analysis (top 20 provinces by volume) ---
    df["area_norm"] = df["area"].str.split().str[0].replace("", np.nan)
    region = df.dropna(subset=["area_norm"]).groupby("area_norm").agg(
        n=("sent_score", "size"),
        mean_score=("sent_score", "mean"),
        pct_neg=("sent_label", lambda s: float((s == 0).mean())),
    ).sort_values("n", ascending=False).head(20).reset_index()
    region.to_csv(TABLES / "comments_region.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8, 6))
    order = region["area_norm"].tolist()[::-1]
    colors = ["tab:red" if s < 0 else "tab:green" for s in region["mean_score"][::-1]]
    ax.barh(order, region["mean_score"][::-1], color=colors)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_title("Comment sentiment by top-20 regions")
    ax.set_xlabel("mean sentiment score (negative = more anxious/angry)")
    plt.tight_layout()
    plt.savefig(FIGURES / "comments_regional.png", dpi=150)
    plt.close()

    summary = {
        "total_comments_scored": int(len(df)),
        "mean_score": float(df["sent_score"].mean()),
        "pct_negative": float((df["sent_label"] == 0).mean()),
        "pct_positive": float((df["sent_label"] == 2).mean()),
        "top_emotions": {e: int(df[f"emo_{e}"].sum()) for e in EMOTIONS},
        "top_regions": region.to_dict(orient="records"),
    }
    with open(TABLES / "comments_sentiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log.info(json.dumps({k: v for k, v in summary.items() if k != "top_regions"},
                        ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
