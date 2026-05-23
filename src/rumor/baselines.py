"""Classical baselines for rumor classification.

We support two tasks:
  - 3-class on fact.json (false / uncertain / true) — small but clean labels
  - binary on weibo+fact_false vs fact_true — more data, weaker labels
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.preprocess.text_clean import tokenize


def _jieba_tokenizer(text: str) -> list[str]:
    return tokenize(text, remove_stopwords=True, min_len=1)


def build_pipeline(model_name: str) -> Pipeline:
    vec = TfidfVectorizer(
        tokenizer=_jieba_tokenizer,
        token_pattern=None,
        min_df=2,
        max_df=0.95,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    if model_name == "logreg":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    elif model_name == "svm":
        clf = LinearSVC(class_weight="balanced", C=1.0)
    elif model_name == "nb":
        clf = MultinomialNB()
    else:
        raise ValueError(f"unknown model {model_name}")
    return Pipeline([("tfidf", vec), ("clf", clf)])


@dataclass
class CVResult:
    model: str
    task: str
    accuracy: float
    macro_f1: float
    weighted_f1: float
    per_class: dict
    confusion: list[list[int]]
    folds_f1: list[float]


def run_cv(
    texts: list[str],
    labels: np.ndarray,
    model_name: str,
    task: str,
    n_splits: int = 5,
    seed: int = 42,
) -> CVResult:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    all_true, all_pred = [], []
    fold_f1 = []
    for fold, (tr, va) in enumerate(skf.split(texts, labels)):
        pipe = build_pipeline(model_name)
        X_tr = [texts[i] for i in tr]
        X_va = [texts[i] for i in va]
        pipe.fit(X_tr, labels[tr])
        p = pipe.predict(X_va)
        all_true.extend(labels[va].tolist())
        all_pred.extend(p.tolist())
        fold_f1.append(f1_score(labels[va], p, average="macro"))

    all_true_a = np.array(all_true)
    all_pred_a = np.array(all_pred)
    acc = float((all_true_a == all_pred_a).mean())
    macro_f1 = f1_score(all_true_a, all_pred_a, average="macro")
    weighted_f1 = f1_score(all_true_a, all_pred_a, average="weighted")
    prec, rec, f1, support = precision_recall_fscore_support(all_true_a, all_pred_a)
    per_class = {
        int(c): {"precision": float(prec[i]), "recall": float(rec[i]),
                 "f1": float(f1[i]), "support": int(support[i])}
        for i, c in enumerate(sorted(set(all_true_a.tolist())))
    }
    cm = confusion_matrix(all_true_a, all_pred_a).tolist()
    return CVResult(
        model=model_name, task=task,
        accuracy=acc, macro_f1=float(macro_f1), weighted_f1=float(weighted_f1),
        per_class=per_class, confusion=cm, folds_f1=[float(x) for x in fold_f1],
    )
