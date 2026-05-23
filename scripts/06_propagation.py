"""Run rumor propagation analysis and save plots + tables."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.paths import FIGURES, PROCESSED, TABLES
from src.rumor.propagation import daily_volume, per_rumor_stats, top_spreaders
from src.utils import get_logger

log = get_logger("propagation")

try:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass


def main():
    weibo = pd.read_parquet(PROCESSED / "rumor_weibo.parquet")
    fc = pd.read_parquet(PROCESSED / "rumor_forward_comment.parquet")

    stats = per_rumor_stats(weibo, fc)
    stats.to_parquet(PROCESSED / "rumor_propagation.parquet", index=False)
    log.info(f"per-rumor stats: {len(stats)} rumors")

    # Distribution of propagation volume
    fig, ax = plt.subplots(figsize=(7, 3))
    stats["n_total"].clip(0, 500).hist(bins=40, ax=ax)
    ax.set_xlabel("# forwards + comments (clipped 500)")
    ax.set_title("Rumor propagation volume distribution")
    plt.tight_layout()
    plt.savefig(FIGURES / "rumor_propagation_volume.png", dpi=150)
    plt.close()

    # Daily timeline
    dv = daily_volume(fc)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(pd.to_datetime(dv["day"]), dv["forward"], label="forwards")
    ax.plot(pd.to_datetime(dv["day"]), dv["comment"], label="comments")
    ax.set_title("Rumor spread volume over time")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "rumor_spread_timeline.png", dpi=150)
    plt.close()

    # Top-20 rumors by propagation
    top20 = stats.nlargest(20, "n_total")[["rumor_code", "rumor_text", "n_total",
                                            "n_forward", "n_comment",
                                            "n_unique_users", "duration_hours"]]
    top20.to_csv(TABLES / "rumor_top20_propagation.csv", index=False)

    spreaders = top_spreaders(fc, k=30)
    spreaders.to_csv(TABLES / "rumor_top_spreaders.csv", index=False)

    summary = {
        "total_rumors_with_activity": int((stats["n_total"] > 0).sum()),
        "avg_n_forward": float(stats["n_forward"].mean()),
        "avg_n_comment": float(stats["n_comment"].mean()),
        "max_volume_rumor": int(stats["n_total"].max()),
        "daily_peak": {"day": str(dv.loc[dv["total"].idxmax(), "day"]),
                       "total": int(dv["total"].max())},
    }
    with open(TABLES / "propagation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    log.info(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
