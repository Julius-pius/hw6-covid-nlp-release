"""Extract structured fields from legal documents and save distribution plots."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.legal.extract import extract_all
from src.paths import FIGURES, PROCESSED, TABLES
from src.utils import get_logger

log = get_logger("legal_ie")

try:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass


def main():
    legal = pd.read_parquet(PROCESSED / "legal.parquet")
    log.info(f"legal: {len(legal)}")

    ex = extract_all(legal)
    ex.to_parquet(PROCESSED / "legal_extracted.parquet", index=False)
    ex.to_csv(TABLES / "legal_extracted.csv", index=False)

    # Year distribution
    if ex["year"].notna().any():
        fig, ax = plt.subplots(figsize=(8, 3))
        ex["year"].dropna().astype(int).value_counts().sort_index().plot.bar(ax=ax)
        ax.set_title("Legal documents by year")
        ax.set_xlabel("year")
        plt.tight_layout()
        plt.savefig(FIGURES / "legal_year.png", dpi=150)
        plt.close()

    # Case type
    if ex["case_type"].notna().any():
        fig, ax = plt.subplots(figsize=(6, 3))
        ex["case_type"].value_counts().plot.bar(ax=ax)
        ax.set_title("Case type distribution")
        plt.tight_layout()
        plt.savefig(FIGURES / "legal_case_type.png", dpi=150)
        plt.close()

    # Province (top-15)
    if ex["province"].notna().any():
        fig, ax = plt.subplots(figsize=(8, 3))
        ex["province"].value_counts().head(15).plot.bar(ax=ax)
        ax.set_title("Top-15 provinces by document count")
        plt.tight_layout()
        plt.savefig(FIGURES / "legal_province.png", dpi=150)
        plt.close()

    # Charges — explode
    rows = []
    for _, r in ex.iterrows():
        for c in (r["charges"] or "").split("|"):
            if c:
                rows.append({"document_id": r["document_id"], "charge": c,
                             "year": r["year"], "is_covid": r["is_covid"]})
    charges_df = pd.DataFrame(rows)
    if len(charges_df):
        charges_df.to_csv(TABLES / "legal_charges_long.csv", index=False)
        top_ch = charges_df["charge"].value_counts().head(20)
        fig, ax = plt.subplots(figsize=(8, 5))
        top_ch[::-1].plot.barh(ax=ax)
        ax.set_title("Top-20 charges across pandemic-related legal cases")
        plt.tight_layout()
        plt.savefig(FIGURES / "legal_charges_top20.png", dpi=150)
        plt.close()

    summary = {
        "total": len(ex),
        "covid_flagged": int(ex["is_covid"].sum()),
        "case_type_distribution": ex["case_type"].value_counts().to_dict(),
        "doc_category_distribution": ex["doc_category"].value_counts().to_dict(),
        "year_distribution": ex["year"].dropna().astype(int).value_counts().sort_index().to_dict(),
        "top_charges": charges_df["charge"].value_counts().head(20).to_dict() if len(charges_df) else {},
    }
    with open(TABLES / "legal_ie_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    log.info(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
