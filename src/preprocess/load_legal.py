"""Loader for the CSDC-Legal dataset (1,203 anonymized judgments)."""
from __future__ import annotations

import json

import pandas as pd

from src.paths import LEGAL_RAW


def load_legal() -> pd.DataFrame:
    with open(LEGAL_RAW, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = [{
        "document_id": r.get("document_id", ""),
        "title": r.get("title", "") or "",
        "content": r.get("content", "") or "",
    } for r in data]
    df = pd.DataFrame(rows)
    df["content_len"] = df["content"].str.len()
    return df
