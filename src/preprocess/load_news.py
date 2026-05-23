"""Loaders for the CSDC-News dataset.

News articles live in per-day .txt files that are JSON arrays. Each entry:
  {time, title, url, meta: {content, description, keyword, type}}

Comments live in parallel per-day files keyed by the same url:
  {time, title, url, comment: [{area, content, nickname, reply_to, time}]}
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd
from tqdm import tqdm

from src.paths import NEWS_COMMENT, NEWS_DATA

MD_RE = re.compile(r"(\d{2})-(\d{2})")  # MM-DD in filenames / timestamps

# COVID-adjacent keywords for filtering. Broad on purpose — we use them to split
# "pandemic news" from "general news" rather than for strict relevance.
COVID_KEYS = [
    "疫情", "新冠", "冠状病毒", "肺炎", "武汉",
    "复工", "复课", "口罩", "病例", "确诊", "隔离", "防控",
    "钟南山", "方舱", "COVID", "nCoV",
]
_COVID_RE = re.compile("|".join(map(re.escape, COVID_KEYS)))


def _infer_year(md: str) -> int:
    # Dataset spans Jan 1 – mid-Mar 2020, so all months 01-12 map to 2020
    return 2020


def _safe_load(path: Path) -> list:
    with open(path, "r", encoding="utf-8") as f:
        try:
            return json.load(f) or []
        except json.JSONDecodeError:
            return []


def _as_str(v) -> str:
    """Coerce values that may be str, list, dict, or None into a single string.

    Sina's schema is inconsistent: `keyword` and `type` are strings in some
    articles and lists in others. Parquet needs a uniform dtype.
    """
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)):
        return ",".join(_as_str(x) for x in v if x is not None)
    return str(v)


def iter_news(files: Iterable[Path] | None = None) -> Iterator[dict]:
    """Stream news articles one at a time across all daily files."""
    if files is None:
        files = sorted(NEWS_DATA.glob("*.txt"))
    for p in files:
        m = MD_RE.search(p.stem)
        if not m:
            continue
        mm, dd = m.group(1), m.group(2)
        for e in _safe_load(p):
            meta = e.get("meta", {}) or {}
            yield {
                "date": f"{_infer_year(mm)}-{mm}-{dd}",
                "time": _as_str(e.get("time")),
                "title": _as_str(e.get("title")),
                "url": _as_str(e.get("url")),
                "content": _as_str(meta.get("content")),
                "description": _as_str(meta.get("description")),
                "keyword": _as_str(meta.get("keyword")),
                "type": _as_str(meta.get("type")),
            }


def load_news_df(covid_only: bool = False, limit: int | None = None) -> pd.DataFrame:
    rows: list[dict] = []
    for r in tqdm(iter_news(), desc="loading news"):
        text = f"{r['title']} {r['description']} {r['content']}"
        is_covid = bool(_COVID_RE.search(text))
        if covid_only and not is_covid:
            continue
        r["is_covid"] = is_covid
        rows.append(r)
        if limit is not None and len(rows) >= limit:
            break
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def iter_comments(files: Iterable[Path] | None = None) -> Iterator[dict]:
    if files is None:
        files = sorted(NEWS_COMMENT.glob("*.txt"))
    for p in files:
        m = MD_RE.search(p.stem)
        if not m:
            continue
        mm, dd = m.group(1), m.group(2)
        for e in _safe_load(p):
            url = _as_str(e.get("url"))
            title = _as_str(e.get("title"))
            for c in e.get("comment", []) or []:
                yield {
                    "date": f"{_infer_year(mm)}-{mm}-{dd}",
                    "url": url,
                    "title": title,
                    "area": _as_str(c.get("area")),
                    "content": _as_str(c.get("content")),
                    "nickname": _as_str(c.get("nickname")),
                    "reply_to": _as_str(c.get("reply_to")),
                    "time": _as_str(c.get("time")),
                }


def load_comments_df(limit: int | None = None) -> pd.DataFrame:
    rows = []
    for r in tqdm(iter_comments(), desc="loading comments"):
        rows.append(r)
        if limit is not None and len(rows) >= limit:
            break
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df
