"""Train a Chinese BERT sentiment classifier on weak labels from the lexicon,
then use it to re-score all news. Produces a BERT-based daily sentiment curve
that can be compared against the lexicon curve.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from src.paths import CONFIGS, FIGURES, LOGS, MODELS, PROCESSED, TABLES
from src.sentiment.bert_sentiment import SentimentDataset, build_weak_dataset
from src.utils import get_logger, set_seed

log = get_logger("sentiment_bert")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
    }


def main():
    set_seed(42)
    with open(CONFIGS / "sentiment_bert.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    news = pd.read_parquet(PROCESSED / "news_sentiment.parquet")
    log.info(f"news with lexicon scores: {len(news)}")

    train, val = build_weak_dataset(
        news, neg_thr=cfg["neg_threshold"], pos_thr=cfg["pos_threshold"],
        train_size=cfg["train_size"], val_size=cfg["val_size"],
    )
    log.info(f"weak train={len(train)} val={len(val)}")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    # Use title + description as the BERT input (short & clean)
    train_texts = (train["title"].fillna("") + " " + train["description"].fillna("")).tolist()
    val_texts = (val["title"].fillna("") + " " + val["description"].fillna("")).tolist()
    tr_ds = SentimentDataset(train_texts, train["label"].tolist(), tokenizer, cfg["max_length"])
    va_ds = SentimentDataset(val_texts, val["label"].tolist(), tokenizer, cfg["max_length"])

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"], num_labels=3,
    )
    args = TrainingArguments(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["num_epochs"],
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["eval_batch_size"],
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        warmup_ratio=cfg["warmup_ratio"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        save_total_limit=1,
        fp16=cfg.get("fp16", False),
        logging_dir=str(LOGS / "sentiment_bert"),
        logging_steps=50,
        report_to="none",
    )
    trainer = Trainer(model=model, args=args, train_dataset=tr_ds,
                      eval_dataset=va_ds, processing_class=tokenizer,
                      compute_metrics=compute_metrics)
    trainer.train()
    val_metrics = trainer.evaluate()
    log.info(f"val metrics: {val_metrics}")

    # Score ALL news with the trained model
    all_texts = (news["title"].fillna("") + " " + news["description"].fillna("")).tolist()
    all_ds = SentimentDataset(all_texts, None, tokenizer, cfg["max_length"])
    preds_out = trainer.predict(all_ds)
    probs = torch.softmax(torch.tensor(preds_out.predictions), dim=-1).numpy()
    bert_label = probs.argmax(axis=-1)
    # Signed score: p(positive) - p(negative)
    bert_score = probs[:, 2] - probs[:, 0]
    news["bert_label"] = bert_label
    news["bert_score"] = bert_score
    news.to_parquet(PROCESSED / "news_sentiment.parquet", index=False)

    # Daily BERT sentiment (COVID-only)
    covid = news[news["is_covid"]].copy()
    daily = covid.groupby(covid["date"].dt.date).agg(
        n=("bert_score", "size"),
        mean_score=("bert_score", "mean"),
        pct_neg=("bert_label", lambda s: float((s == 0).mean())),
        pct_pos=("bert_label", lambda s: float((s == 2).mean())),
    ).reset_index()
    daily.to_parquet(PROCESSED / "news_sentiment_bert_daily.parquet", index=False)

    # Agreement between lexicon and BERT
    agreement = float((news["sent_label"] == news["bert_label"]).mean())
    log.info(f"lexicon-BERT agreement: {agreement:.3f}")

    summary = {
        "val_metrics": {k: float(v) if isinstance(v, (int, float, np.floating)) else v
                        for k, v in val_metrics.items()},
        "lexicon_bert_agreement": agreement,
        "bert_label_counts": {int(k): int(v) for k, v in pd.Series(bert_label).value_counts().items()},
    }
    with open(TABLES / "sentiment_bert_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
