"""Regex-based information extraction from Chinese court judgments.

We extract:
  - court_name      (e.g. 成都市中级人民法院)
  - case_type       (民事 / 刑事 / 行政 / 执行)
  - doc_category    (判决书 / 裁定书 / 调解书 / 决定书 / 通知书 / 令)
  - year            (from case number like (2020)川01民终12608号)
  - region_code     (province/court code from case number)
  - charges         (list of criminal charges matched from CHARGE_LIST)
  - covid_flag      (document references COVID-related keywords)
"""
from __future__ import annotations

import re
from typing import List, Optional

import pandas as pd

from src.preprocess.load_news import COVID_KEYS

_COVID_RE = re.compile("|".join(re.escape(k) for k in COVID_KEYS))

COURT_RE = re.compile(r"([一-龥]{2,10}(?:高级|中级|基层)?人民法院)")
CASE_NO_RE = re.compile(r"[（(](\d{4})[)）]\s*([一-龥A-Za-z0-9]{1,8}?)"
                        r"(民|刑|行|执|赔|监|知|特|初|终|破|民初|民终|刑初|刑终|行初|行终|执恢)")
DOC_CAT_RE = re.compile(r"(判决书|裁定书|调解书|决定书|通知书|令)")
CASE_TYPE_HINT = re.compile(r"(民事|刑事|行政|执行)")

# Common PRC criminal charges that appear around COVID
CHARGE_LIST = [
    "妨害传染病防治罪", "妨害公务罪", "以危险方法危害公共安全罪",
    "生产、销售伪劣产品罪", "生产、销售不符合标准的医用器材罪",
    "非法经营罪", "诈骗罪", "寻衅滋事罪", "编造、故意传播虚假信息罪",
    "聚众扰乱公共秩序罪", "聚众扰乱社会秩序罪", "侵犯公民个人信息罪",
    "非法狩猎罪", "非法猎捕、杀害珍贵、濒危野生动物罪",
    "走私珍贵动物、珍贵动物制品罪", "非法收购、运输、出售珍贵、濒危野生动物罪",
    "假冒注册商标罪", "销售假冒注册商标的商品罪",
]
_CHARGE_RE = re.compile("|".join(map(re.escape, CHARGE_LIST)))

# Broad province list (kept short; expand as needed)
PROVINCES = ["北京", "天津", "上海", "重庆", "河北", "山西", "辽宁", "吉林",
             "黑龙江", "江苏", "浙江", "安徽", "福建", "江西", "山东", "河南",
             "湖北", "湖南", "广东", "海南", "四川", "贵州", "云南", "陕西",
             "甘肃", "青海", "台湾", "内蒙古", "广西", "西藏", "宁夏", "新疆"]
_PROVINCE_RE = re.compile("|".join(PROVINCES))


def _first(pattern: re.Pattern, text: str, group: int = 0) -> Optional[str]:
    m = pattern.search(text)
    return m.group(group) if m else None


def extract_court(text: str) -> Optional[str]:
    return _first(COURT_RE, text, 1)


def extract_province(text: str) -> Optional[str]:
    """Look in the first 200 chars where the court name usually sits."""
    return _first(_PROVINCE_RE, text[:200])


def extract_case_info(text: str) -> tuple[Optional[int], Optional[str], Optional[str]]:
    """Returns (year, region_code, case_type_char)."""
    m = CASE_NO_RE.search(text)
    if not m:
        return None, None, None
    year = int(m.group(1))
    region = m.group(2)
    case_type = m.group(3)[:1]
    return year, region, case_type


def extract_case_type(text: str) -> Optional[str]:
    return _first(CASE_TYPE_HINT, text[:500], 1)


def extract_doc_category(text: str) -> Optional[str]:
    return _first(DOC_CAT_RE, text[:200], 1)


def extract_charges(text: str) -> List[str]:
    return sorted(set(_CHARGE_RE.findall(text)))


def is_covid_doc(text: str) -> bool:
    return bool(_COVID_RE.search(text))


def extract_all(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        text = r.get("content", "") or ""
        year, region, case_type_char = extract_case_info(text)
        rows.append({
            "document_id": r.get("document_id", ""),
            "title": r.get("title", ""),
            "court": extract_court(text),
            "province": extract_province(text),
            "year": year,
            "region_code": region,
            "case_type_char": case_type_char,
            "case_type": extract_case_type(text),
            "doc_category": extract_doc_category(text),
            "charges": "|".join(extract_charges(text)),
            "is_covid": is_covid_doc(text),
            "content_len": len(text),
        })
    return pd.DataFrame(rows)
