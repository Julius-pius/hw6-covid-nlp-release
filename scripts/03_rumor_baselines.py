"""Run TF-IDF + {LR, SVM, NB} baselines on both rumor tasks."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.paths import PROCESSED, TABLES
from src.rumor.baselines import run_cv
from src.utils import get_logger, set_seed

log = get_logger("rumor_baselines")


def task_fact_3class():
    df = pd.read_parquet(PROCESSED / "rumor_fact.parquet")
    # Use rumor + title for more signal
    texts = (df["title"].fillna("") + " " + df["rumor"].fillna("")).tolist()
    labels = df["label_id"].to_numpy()
    return "fact_3class", texts, labels


def task_binary():
    df = pd.read_parquet(PROCESSED / "rumor_binary.parquet")
    return "binary_rumor_vs_true", df["text"].tolist(), df["label"].to_numpy()


def main():
    set_seed(42)
    results = []
    for task_fn in [task_fact_3class, task_binary]:
        task, texts, labels = task_fn()
        log.info(f"task={task}  n={len(texts)}  classes={sorted(set(labels.tolist()))}")
        for model in ["logreg", "svm", "nb"]:
            log.info(f"  training {model}")
            r = run_cv(texts, labels, model, task)
            log.info(f"    acc={r.accuracy:.3f}  macro_f1={r.macro_f1:.3f}  "
                     f"weighted_f1={r.weighted_f1:.3f}")
            results.append(asdict(r))

    out = TABLES / "rumor_baselines.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log.info(f"wrote {out}")


if __name__ == "__main__":
    main()
