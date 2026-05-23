"""Cross-dataset analysis: rumor volume vs news sentiment (+ legal context).

Outputs:
  - outputs/tables/cross_corr_matrix.csv      (Pearson)
  - outputs/tables/cross_lagged_xcorr.csv     (lagged rumor→sentiment)
  - outputs/figures/cross_timeline.png        (3-panel aligned plot)
  - outputs/figures/cross_lagged_xcorr.png
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.cross.correlate import build_signals, correlation_matrix, lagged_xcorr
from src.paths import FIGURES, PROCESSED, TABLES
from src.utils import get_logger

log = get_logger("cross_analysis")

try:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass


def main():
    prop = pd.read_parquet(PROCESSED / "rumor_propagation.parquet")

    # Prefer BERT sentiment if available, else fallback to lexicon
    bert_daily_path = PROCESSED / "news_sentiment_bert_daily.parquet"
    lex_daily_path = PROCESSED / "news_sentiment_daily.parquet"
    if bert_daily_path.exists():
        sent = pd.read_parquet(bert_daily_path)
        sent_source = "bert"
    else:
        sent = pd.read_parquet(lex_daily_path)
        sent_source = "lexicon"
    log.info(f"sentiment source: {sent_source}")

    legal = None
    legal_path = PROCESSED / "legal_extracted.parquet"
    if legal_path.exists():
        legal = pd.read_parquet(legal_path)

    signals = build_signals(prop, sent, legal)
    signals.to_csv(TABLES / "cross_signals.csv", index=False)

    cols = [c for c in ["n_rumors", "spread", "mean_score", "pct_neg", "pct_pos"] if c in signals.columns]
    corr = correlation_matrix(signals, cols)
    corr.to_csv(TABLES / "cross_corr_matrix.csv")
    log.info(f"correlation matrix:\n{corr}")

    # Lagged cross-correlation: does rumor volume predict next-day negativity?
    if "n_rumors" in signals.columns and "pct_neg" in signals.columns:
        xc = lagged_xcorr(signals["n_rumors"], signals["pct_neg"], max_lag=14)
        xc.to_csv(TABLES / "cross_lagged_xcorr.csv", index=False)

        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(xc["lag"], xc["pearson"], marker="o", label="Pearson")
        ax.plot(xc["lag"], xc["spearman"], marker="s", label="Spearman")
        ax.axhline(0, color="gray", linewidth=0.5)
        ax.axvline(0, color="gray", linewidth=0.5)
        ax.set_xlabel("lag (days, rumor leads when >0)")
        ax.set_ylabel("correlation with % negative news")
        ax.set_title("Lagged cross-correlation: rumor volume vs. news negativity")
        ax.legend()
        plt.tight_layout()
        plt.savefig(FIGURES / "cross_lagged_xcorr.png", dpi=150)
        plt.close()

    # 3-panel aligned timeline
    signals["date"] = pd.to_datetime(signals["date"])
    signals = signals.sort_values("date")
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    if "n_rumors" in signals.columns:
        axes[0].bar(signals["date"], signals["n_rumors"], color="tab:orange")
        axes[0].set_title("Daily rumor volume (new misinformation posts)")
    if "mean_score" in signals.columns:
        axes[1].plot(signals["date"], signals["mean_score"], color="tab:blue")
        axes[1].axhline(0, color="gray", linewidth=0.5)
        axes[1].set_title(f"News sentiment (mean, {sent_source})")
    if "pct_neg" in signals.columns:
        axes[2].fill_between(signals["date"], signals["pct_neg"], alpha=0.4, color="tab:red")
        axes[2].set_title("% negative news articles per day")
    plt.tight_layout()
    plt.savefig(FIGURES / "cross_timeline.png", dpi=150)
    plt.close()
    log.info("done.")


if __name__ == "__main__":
    main()
