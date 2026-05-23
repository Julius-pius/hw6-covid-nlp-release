"""Loaders for the CSDC-Rumor dataset.

We produce three pandas DataFrames:
  fact_df:    rumor/fact-checked text with 3-class label (from fact.json)
  weibo_df:   Weibo misinformation reports (from rumor_weibo/)
  comment_df: retweets/comments for those Weibo reports (from rumor_forward_comment/)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd
from tqdm import tqdm

from src.paths import RUMOR_FACT, RUMOR_FWD, RUMOR_WEIBO


# fact.json 'explain' field -> 3-class label
LABEL_MAP = {
    "伪科学": "false",
    "伪常识": "false",
    "确实如此": "true",
    "尚无定论": "uncertain",
}
LABEL2ID = {"false": 0, "uncertain": 1, "true": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def _iter_jsonl(path: Path) -> Iterable[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_fact() -> pd.DataFrame:
    """fact.json: each line is a dict with keys
    {date, explain, tag, abstract, title, rumor}."""
    rows = []
    for r in _iter_jsonl(RUMOR_FACT):
        label = LABEL_MAP.get(r.get("explain", ""), None)
        if label is None:
            continue
        rows.append({
            "date": r.get("date", ""),
            "title": r.get("title", "") or "",
            "rumor": r.get("rumor", "") or "",
            "abstract": r.get("abstract", "") or "",
            "explain": r.get("explain", ""),
            "tag": "|".join(r.get("tag", []) or []),
            "label": label,
            "label_id": LABEL2ID[label],
        })
    df = pd.DataFrame(rows)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def _extract_rumor_quote(result: str) -> str:
    """Extract the quoted rumor text from a Weibo verdict message.

    Verdicts typically read: 经查，该微博称"<rumor>"不实，...
    We extract text between the first pair of Chinese double quotes.
    Falls back to the full result string if no quotes are found.
    """
    if not result:
        return ""
    for open_q, close_q in [("“", "”"), ('"', '"'), ("「", "」")]:
        i = result.find(open_q)
        if i >= 0:
            j = result.find(close_q, i + 1)
            if j > i:
                return result[i + 1 : j].strip()
    return result.strip()


def load_weibo() -> pd.DataFrame:
    rows = []
    for p in sorted(RUMOR_WEIBO.glob("*.json")):
        with open(p, "r", encoding="utf-8") as f:
            try:
                r = json.load(f)
            except json.JSONDecodeError:
                continue
        rows.append({
            "rumor_code": r.get("rumorCode", p.stem),
            "title": r.get("title", "") or "",
            "result": r.get("result", "") or "",
            "rumor_text": _extract_rumor_quote(r.get("result", "") or ""),
            "publish_time": r.get("publishTime", ""),
            "visit_times": r.get("visitTimes", 0),
            "informer": r.get("informerName", "") or "",
            "rumormonger": r.get("rumormongerName", "") or "",
        })
    df = pd.DataFrame(rows)
    df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")
    return df


def load_forward_comment() -> pd.DataFrame:
    """One row per forward/comment entry across all rumor codes."""
    rows = []
    for p in sorted(RUMOR_FWD.glob("*.json")):
        rumor_code = p.stem.split("_", 1)[-1] if "_" in p.stem else p.stem
        with open(p, "r", encoding="utf-8") as f:
            try:
                entries = json.load(f)
            except json.JSONDecodeError:
                continue
        for e in entries or []:
            rows.append({
                "rumor_code": rumor_code,
                "uid": e.get("uid", ""),
                "text": e.get("text", "") or "",
                "date": e.get("date", ""),
                "kind": e.get("comment_or_forward", ""),
            })
    return pd.DataFrame(rows)


def build_rumor_binary(weibo_df: pd.DataFrame, fact_df: pd.DataFrame) -> pd.DataFrame:
    """A richer binary rumor/non-rumor dataset.

    Positive class (rumor=1):
      - weibo_df.rumor_text (non-empty)
      - fact_df rows with label 'false'
    Negative class (rumor=0):
      - fact_df rows with label 'true'

    Returns columns: text, label (0/1), source.
    """
    pos_weibo = weibo_df.loc[weibo_df["rumor_text"].str.len() > 8, ["rumor_text"]].rename(
        columns={"rumor_text": "text"}
    )
    pos_weibo["label"] = 1
    pos_weibo["source"] = "weibo"

    fact_false = fact_df[fact_df["label"] == "false"][["rumor"]].rename(columns={"rumor": "text"})
    fact_false["label"] = 1
    fact_false["source"] = "fact_false"

    fact_true = fact_df[fact_df["label"] == "true"][["rumor"]].rename(columns={"rumor": "text"})
    fact_true["label"] = 0
    fact_true["source"] = "fact_true"

    out = pd.concat([pos_weibo, fact_false, fact_true], ignore_index=True)
    out = out[out["text"].str.len() > 8].reset_index(drop=True)
    return out
