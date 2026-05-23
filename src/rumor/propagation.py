"""Rumor propagation analysis.

Given the weibo misinformation reports and their forward/comment threads, we
compute:
  - per-rumor propagation volume (# forwards, # comments, total)
  - lifetime (earliest/latest timestamp, duration)
  - per-user activity (top spreaders)
  - cross-rumor timeline (volume vs time)
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd


CN_DATE_RE = re.compile(r"(\d{1,2})月(\d{1,2})日\s*(\d{1,2}):(\d{2})")


def parse_cn_datetime(s: str, default_year: int = 2020) -> pd.Timestamp | None:
    """Parse '1月22日 22:03' → 2020-01-22 22:03."""
    if not isinstance(s, str):
        return None
    m = CN_DATE_RE.search(s)
    if not m:
        return None
    mm, dd, hh, mi = map(int, m.groups())
    try:
        return pd.Timestamp(year=default_year, month=mm, day=dd, hour=hh, minute=mi)
    except Exception:
        return None


def annotate_forward_comment(fc_df: pd.DataFrame) -> pd.DataFrame:
    df = fc_df.copy()
    df["timestamp"] = df["date"].apply(parse_cn_datetime)
    return df


def per_rumor_stats(weibo_df: pd.DataFrame, fc_df: pd.DataFrame) -> pd.DataFrame:
    """One row per rumor_code with propagation features."""
    fc = annotate_forward_comment(fc_df)
    grouped = fc.groupby("rumor_code")
    agg = grouped.agg(
        n_total=("uid", "count"),
        n_forward=("kind", lambda s: int((s == "forward").sum())),
        n_comment=("kind", lambda s: int((s == "comment").sum())),
        n_unique_users=("uid", "nunique"),
        t_first=("timestamp", "min"),
        t_last=("timestamp", "max"),
    ).reset_index()
    agg["duration_hours"] = (
        (agg["t_last"] - agg["t_first"]).dt.total_seconds() / 3600.0
    )
    merged = weibo_df.merge(agg, on="rumor_code", how="left")
    merged["n_total"] = merged["n_total"].fillna(0).astype(int)
    merged["n_forward"] = merged["n_forward"].fillna(0).astype(int)
    merged["n_comment"] = merged["n_comment"].fillna(0).astype(int)
    merged["n_unique_users"] = merged["n_unique_users"].fillna(0).astype(int)
    return merged


def daily_volume(fc_df: pd.DataFrame) -> pd.DataFrame:
    fc = annotate_forward_comment(fc_df)
    fc = fc.dropna(subset=["timestamp"])
    fc["day"] = fc["timestamp"].dt.date
    g = fc.groupby(["day", "kind"]).size().unstack(fill_value=0).reset_index()
    for col in ("forward", "comment"):
        if col not in g.columns:
            g[col] = 0
    g["total"] = g["forward"] + g["comment"]
    return g


def top_spreaders(fc_df: pd.DataFrame, k: int = 20) -> pd.DataFrame:
    return (fc_df.groupby("uid")
                .size()
                .rename("n_posts")
                .sort_values(ascending=False)
                .head(k)
                .reset_index())
