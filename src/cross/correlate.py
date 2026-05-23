"""Align rumor volume, news sentiment, and legal cases on a shared timeline.

Produces a long-format DataFrame with one row per (date, signal) and computes:
  - Pearson / Spearman correlations between signals
  - Lagged cross-correlations (rumor leading news sentiment by k days, etc.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def build_signals(rumor_prop: pd.DataFrame,
                  sentiment_daily: pd.DataFrame,
                  legal: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return a wide df indexed by date with columns: rumor_vol, neg_pct, mean_score, [legal_count]."""
    # Rumor daily volume from propagation (forward+comment)
    rumor_prop = rumor_prop.copy()
    rumor_prop["publish_time"] = pd.to_datetime(rumor_prop["publish_time"])
    rumor_daily = rumor_prop.groupby(rumor_prop["publish_time"].dt.date).agg(
        n_rumors=("rumor_code", "count"),
        spread=("n_total", "sum"),
    ).reset_index().rename(columns={"publish_time": "date"})

    sent = sentiment_daily.copy()
    if "date" in sent.columns:
        sent["date"] = pd.to_datetime(sent["date"]).dt.date

    df = pd.merge(rumor_daily, sent, on=sent.columns[0] if sent.columns[0] == "date" else "date",
                  how="outer")

    if legal is not None and len(legal):
        legal = legal.copy()
        if "year" in legal.columns and "date" not in legal.columns:
            # Legal IE doesn't have a day — use year only for context; skip merge
            pass
    df = df.sort_values("date").reset_index(drop=True)
    return df


def correlation_matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = {}
    for a in cols:
        row = {}
        for b in cols:
            x = df[a].astype(float)
            y = df[b].astype(float)
            mask = x.notna() & y.notna()
            if mask.sum() < 5:
                row[b] = np.nan
                continue
            r, _ = pearsonr(x[mask], y[mask])
            row[b] = float(r)
        out[a] = row
    return pd.DataFrame(out)


def lagged_xcorr(x: pd.Series, y: pd.Series, max_lag: int = 14) -> pd.DataFrame:
    """Correlation of x shifted by +/- lag against y (lag>0 means x leads y)."""
    rows = []
    for lag in range(-max_lag, max_lag + 1):
        xs = x.shift(lag)
        mask = xs.notna() & y.notna()
        if mask.sum() < 5:
            rows.append({"lag": lag, "pearson": np.nan, "spearman": np.nan})
            continue
        r_p, _ = pearsonr(xs[mask], y[mask])
        r_s, _ = spearmanr(xs[mask], y[mask])
        rows.append({"lag": lag, "pearson": float(r_p), "spearman": float(r_s)})
    return pd.DataFrame(rows)
