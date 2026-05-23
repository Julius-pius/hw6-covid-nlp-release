"""Fine-tune Chinese BERT / RoBERTa for rumor classification with 5-fold CV."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


class WeightedTrainer(Trainer):
    """Trainer with class-weighted cross-entropy.

    Class weights are set on the instance (``self.class_weights``) as a 1-D
    tensor of length ``num_classes`` and moved to the model device in
    ``compute_loss``. Set ``self.class_weights = None`` to disable.
    """

    class_weights: torch.Tensor | None = None

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        if self.class_weights is not None:
            w = self.class_weights.to(logits.device)
            loss_fct = nn.CrossEntropyLoss(weight=w)
        else:
            loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

from src.paths import CONFIGS, LOGS, MODELS, PROCESSED, TABLES
from src.rumor.bert_clf import BertClsDataset, compute_metrics
from src.utils import device, get_logger, set_seed

log = get_logger("rumor_bert")


def _collate(batch, tokenizer):
    keys = batch[0].keys()
    out = {k: torch.stack([b[k] for b in batch]) for k in keys if k != "labels"}
    out["labels"] = torch.stack([b["labels"] for b in batch])
    return out


def run_cv_bert(texts, labels, num_classes, cfg, task: str, seed: int = 42,
                class_weighted: bool = False):
    model_name = cfg["model_name"]
    log.info(f"task={task}  model={model_name}  n={len(texts)}  "
             f"class_weighted={class_weighted}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    skf = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=seed)
    all_true, all_pred = [], []
    fold_f1 = []

    for fold, (tr, va) in enumerate(skf.split(texts, labels)):
        tr_texts = [texts[i] for i in tr]
        va_texts = [texts[i] for i in va]
        tr_y = labels[tr]
        va_y = labels[va]

        tr_ds = BertClsDataset(tr_texts, tr_y, tokenizer, cfg["max_length"])
        va_ds = BertClsDataset(va_texts, va_y, tokenizer, cfg["max_length"])

        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_classes,
        )

        out_dir = Path(cfg["output_dir"]) / task / f"fold{fold}"
        args = TrainingArguments(
            output_dir=str(out_dir),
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
            greater_is_better=True,
            save_total_limit=1,
            fp16=cfg.get("fp16", False),
            logging_dir=str(LOGS / f"rumor_bert_{task}_fold{fold}"),
            logging_steps=20,
            report_to="none",
            seed=seed,
        )
        if class_weighted:
            classes = np.arange(num_classes)
            w = compute_class_weight("balanced", classes=classes, y=tr_y)
            cw = torch.tensor(w, dtype=torch.float32)
            log.info(f"  fold {fold} class_weights={w.tolist()}")
            trainer = WeightedTrainer(
                model=model, args=args,
                train_dataset=tr_ds, eval_dataset=va_ds,
                processing_class=tokenizer,
                compute_metrics=compute_metrics,
            )
            trainer.class_weights = cw
        else:
            trainer = Trainer(
                model=model, args=args,
                train_dataset=tr_ds, eval_dataset=va_ds,
                processing_class=tokenizer,
                compute_metrics=compute_metrics,
            )
        trainer.train()
        preds_output = trainer.predict(va_ds)
        preds = np.argmax(preds_output.predictions, axis=-1)
        all_true.extend(va_y.tolist())
        all_pred.extend(preds.tolist())
        fold_f1.append(float(f1_score(va_y, preds, average="macro")))
        log.info(f"  fold {fold} macro_f1={fold_f1[-1]:.3f}")
        del model, trainer
        torch.cuda.empty_cache()

    y_true = np.array(all_true)
    y_pred = np.array(all_pred)
    acc = float((y_true == y_pred).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred)
    per_class = {
        int(c): {"precision": float(prec[i]), "recall": float(rec[i]),
                 "f1": float(f1[i]), "support": int(sup[i])}
        for i, c in enumerate(sorted(set(y_true.tolist())))
    }
    return {
        "model": model_name,
        "task": task,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion": confusion_matrix(y_true, y_pred).tolist(),
        "folds_f1": fold_f1,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIGS / "rumor_bert.yaml"))
    ap.add_argument("--models", nargs="+",
                    default=["bert-base-chinese", "hfl/chinese-roberta-wwm-ext"],
                    help="override config.model_name with a list to run each")
    ap.add_argument("--tasks", nargs="+", default=["fact_3class", "binary"])
    ap.add_argument("--batch-size", type=int, default=None,
                    help="override config batch_size (lower if OOM)")
    ap.add_argument("--binary-batch-size", type=int, default=32,
                    help="Task B has more data; safe to raise batch")
    ap.add_argument("--output-suffix", default="",
                    help="appended to rumor_bert*.json filename to avoid clobber "
                         "when running multiple model families")
    ap.add_argument("--class-weighted", action="store_true",
                    help="train with sklearn 'balanced' class weights in "
                         "cross-entropy loss; targets minority-class recall on "
                         "the 3-class fact task")
    args = ap.parse_args()

    set_seed(42)
    with open(args.config, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    all_results = []
    for model_name in args.models:
        cfg = dict(base_cfg)
        cfg["model_name"] = model_name
        if args.batch_size is not None:
            cfg["batch_size"] = args.batch_size
        if "fact_3class" in args.tasks:
            fact = pd.read_parquet(PROCESSED / "rumor_fact.parquet")
            texts = (fact["title"].fillna("") + " " + fact["rumor"].fillna("")).tolist()
            labels = fact["label_id"].to_numpy()
            all_results.append(run_cv_bert(
                texts, labels, 3, cfg, "fact_3class",
                class_weighted=args.class_weighted,
            ))
        if "binary" in args.tasks:
            binary = pd.read_parquet(PROCESSED / "rumor_binary.parquet")
            cfg_b = dict(cfg)
            cfg_b["batch_size"] = args.binary_batch_size
            all_results.append(run_cv_bert(
                binary["text"].tolist(), binary["label"].to_numpy(), 2, cfg_b, "binary",
                class_weighted=args.class_weighted,
            ))

    suffix = f"_{args.output_suffix}" if args.output_suffix else ""
    out = TABLES / f"rumor_bert{suffix}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    log.info(f"wrote {out}")


if __name__ == "__main__":
    main()
