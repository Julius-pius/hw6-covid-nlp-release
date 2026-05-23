"""Chinese extractive QA (machine reading comprehension) utilities.

We use a pretrained span-extraction QA model. Default:
  uer/roberta-base-chinese-extractive-qa  (~100M params, CMRC2018 fine-tuned)

The model reads (question, context) and returns a text span from the context
that best answers the question.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch

DEFAULT_MODEL = "uer/roberta-base-chinese-extractive-qa"


@dataclass
class QAResult:
    question: str
    context_id: str
    answer: str
    score: float
    start: int
    end: int


class _ExtractiveQA:
    """Drop-in replacement for transformers' removed question-answering pipeline.

    Call as ``qa(question=..., context=...)`` and get back
    ``{"answer", "score", "start", "end"}`` — the same keys the pipeline used.
    """

    def __init__(self, model_name: str, max_answer_len: int = 64,
                 max_seq_len: int = 384, doc_stride: int = 128):
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.max_answer_len = max_answer_len
        self.max_seq_len = max_seq_len
        self.doc_stride = doc_stride

    @torch.no_grad()
    def __call__(self, question: str, context: str) -> dict:
        enc = self.tokenizer(
            question, context,
            max_length=self.max_seq_len,
            truncation="only_second",
            stride=self.doc_stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
            return_tensors="pt",
        )
        offset_mapping = enc.pop("offset_mapping")
        enc.pop("overflow_to_sample_mapping", None)
        inputs = {k: v.to(self.device) for k, v in enc.items()}
        out = self.model(**inputs)
        start_logits = out.start_logits.cpu().numpy()
        end_logits = out.end_logits.cpu().numpy()
        seq_ids_per_span = [enc.sequence_ids(i) for i in range(start_logits.shape[0])]

        best = {"answer": "", "score": -1e9, "start": 0, "end": 0}
        for i in range(start_logits.shape[0]):
            seq_ids = seq_ids_per_span[i]
            # mask out positions that aren't part of the context
            ctx_mask = np.array([1 if s == 1 else 0 for s in seq_ids], dtype=bool)
            s_log = start_logits[i].copy()
            e_log = end_logits[i].copy()
            s_log[~ctx_mask] = -1e9
            e_log[~ctx_mask] = -1e9

            # pick top starts/ends then search valid (start, end) pairs
            n_best = 20
            s_idx = np.argsort(-s_log)[:n_best]
            e_idx = np.argsort(-e_log)[:n_best]
            for si in s_idx:
                for ei in e_idx:
                    if ei < si or (ei - si + 1) > self.max_answer_len:
                        continue
                    score = float(s_log[si] + e_log[ei])
                    if score > best["score"]:
                        om = offset_mapping[i].tolist()
                        char_s, char_e = om[si][0], om[ei][1]
                        if char_e <= char_s:
                            continue
                        best = {
                            "answer": context[char_s:char_e],
                            "score": score,
                            "start": int(char_s),
                            "end": int(char_e),
                        }
        if best["score"] == -1e9:
            best["score"] = 0.0
        return best


def load_qa_pipeline(model_name: str = DEFAULT_MODEL):
    return _ExtractiveQA(model_name)


def answer_over_corpus(qa, question: str, contexts: List[tuple[str, str]],
                       top_k: int = 3, max_context_chars: int = 1500) -> List[QAResult]:
    """Run QA over a list of (context_id, context_text) pairs, return top-k spans."""
    results: List[QAResult] = []
    for cid, ctx in contexts:
        if not ctx:
            continue
        ctx = ctx[:max_context_chars]
        try:
            out = qa(question=question, context=ctx)
        except Exception:
            continue
        results.append(QAResult(
            question=question, context_id=cid,
            answer=out.get("answer", ""), score=float(out.get("score", 0.0)),
            start=int(out.get("start", 0)), end=int(out.get("end", 0)),
        ))
    results.sort(key=lambda r: r.score, reverse=True)
    return results[:top_k]
