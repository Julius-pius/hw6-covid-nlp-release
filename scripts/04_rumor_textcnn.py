"""Train TextCNN on both rumor classification tasks with stratified CV."""
from __future__ import annotations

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
from torch.utils.data import DataLoader

from src.paths import CONFIGS, PROCESSED, TABLES
from src.preprocess.text_clean import tokenize
from src.rumor.textcnn import TextCNN, TextCNNDataset, Vocab
from src.utils import device, get_logger, set_seed

log = get_logger("rumor_textcnn")


def train_one(model, loader, optimizer, loss_fn, dev):
    model.train()
    total = 0.0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    preds, ys = [], []
    for x, y in loader:
        x = x.to(dev)
        logits = model(x)
        p = logits.argmax(dim=-1).cpu().numpy()
        preds.extend(p.tolist())
        ys.extend(y.numpy().tolist())
    return np.array(ys), np.array(preds)


def run_cv_textcnn(texts, labels, num_classes, cfg, seed=42):
    dev = device()
    log.info(f"device={dev}")
    skf = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=seed)
    all_true, all_pred = [], []
    fold_f1 = []
    for fold, (tr, va) in enumerate(skf.split(texts, labels)):
        tr_texts = [texts[i] for i in tr]
        va_texts = [texts[i] for i in va]
        tr_labels = labels[tr]
        va_labels = labels[va]

        token_lists = [tokenize(t, remove_stopwords=True, min_len=1) for t in tr_texts]
        vocab = Vocab.build(token_lists, max_size=cfg["vocab_size"])

        tr_ds = TextCNNDataset(tr_texts, tr_labels, vocab, cfg["max_length"])
        va_ds = TextCNNDataset(va_texts, va_labels, vocab, cfg["max_length"])
        tr_loader = DataLoader(tr_ds, batch_size=cfg["batch_size"], shuffle=True)
        va_loader = DataLoader(va_ds, batch_size=cfg["batch_size"])

        model = TextCNN(
            vocab_size=len(vocab),
            embed_dim=cfg["embed_dim"],
            num_classes=num_classes,
            kernel_sizes=cfg["kernel_sizes"],
            num_filters=cfg["num_filters"],
            dropout=cfg["dropout"],
            pad_idx=vocab.stoi["<pad>"],
        ).to(dev)
        optim = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
        loss_fn = nn.CrossEntropyLoss()

        best_f1 = 0.0
        best_state = None
        patience = 3
        bad = 0
        for epoch in range(cfg["num_epochs"]):
            loss = train_one(model, tr_loader, optim, loss_fn, dev)
            y_true, y_pred = evaluate(model, va_loader, dev)
            f1 = f1_score(y_true, y_pred, average="macro")
            log.info(f"  fold {fold} epoch {epoch}: loss={loss:.4f} val_macro_f1={f1:.3f}")
            if f1 > best_f1:
                best_f1 = f1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        y_true, y_pred = evaluate(model, va_loader, dev)
        all_true.extend(y_true.tolist())
        all_pred.extend(y_pred.tolist())
        fold_f1.append(f1_score(y_true, y_pred, average="macro"))

    y_true_a = np.array(all_true)
    y_pred_a = np.array(all_pred)
    acc = float((y_true_a == y_pred_a).mean())
    macro_f1 = f1_score(y_true_a, y_pred_a, average="macro")
    weighted_f1 = f1_score(y_true_a, y_pred_a, average="weighted")
    cm = confusion_matrix(y_true_a, y_pred_a).tolist()
    prec, rec, f1, sup = precision_recall_fscore_support(y_true_a, y_pred_a)
    per_class = {
        int(c): {"precision": float(prec[i]), "recall": float(rec[i]),
                 "f1": float(f1[i]), "support": int(sup[i])}
        for i, c in enumerate(sorted(set(y_true_a.tolist())))
    }
    return {
        "model": "textcnn",
        "accuracy": acc,
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
        "confusion": cm,
        "folds_f1": [float(x) for x in fold_f1],
    }


def main():
    set_seed(42)
    with open(CONFIGS / "rumor_textcnn.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    results = {}

    fact = pd.read_parquet(PROCESSED / "rumor_fact.parquet")
    texts = (fact["title"].fillna("") + " " + fact["rumor"].fillna("")).tolist()
    labels = fact["label_id"].to_numpy()
    log.info(f"fact_3class n={len(texts)}")
    results["fact_3class"] = run_cv_textcnn(texts, labels, num_classes=3, cfg=cfg)

    binary = pd.read_parquet(PROCESSED / "rumor_binary.parquet")
    log.info(f"binary n={len(binary)}")
    results["binary"] = run_cv_textcnn(
        binary["text"].tolist(), binary["label"].to_numpy(),
        num_classes=2, cfg=cfg,
    )

    out = TABLES / "rumor_textcnn.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log.info(f"wrote {out}")


if __name__ == "__main__":
    main()
