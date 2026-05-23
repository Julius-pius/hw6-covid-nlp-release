"""Lightweight Chinese named-entity extraction using jieba POS tagging.

We extract:
  - persons   (nr)
  - places    (ns)
  - orgs      (nt)
  - proper_nouns (nz)   — catches drug names, disease names, org acronyms
and filter to tokens of length >=2 to drop noise.

This is fast (no GPU required) and good enough for cross-document linking,
where we only need rough agreement on entity surfaces.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Set

import jieba.posseg as pseg


ENTITY_TAGS = {
    "person": {"nr", "nrfg", "nrt"},
    "place":  {"ns"},
    "org":    {"nt"},
    "proper": {"nz"},
}
ALL_TAGS = set().union(*ENTITY_TAGS.values())


def extract_entities(text: str, min_len: int = 2) -> Dict[str, List[str]]:
    out = {k: [] for k in ENTITY_TAGS}
    if not text:
        return out
    for w, flag in pseg.cut(text):
        if flag not in ALL_TAGS or len(w) < min_len:
            continue
        for bucket, tags in ENTITY_TAGS.items():
            if flag in tags:
                out[bucket].append(w)
                break
    return out


def unique_entity_set(text: str) -> Set[str]:
    ents = extract_entities(text)
    return set().union(*ents.values())


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class LinkedPair:
    rumor_code: str
    document_id: str
    overlap: List[str]
    jaccard: float


def link_rumors_to_legal(
    rumor_texts: Dict[str, str],
    legal_texts: Dict[str, str],
    min_overlap: int = 2,
    top_k: int = 50,
) -> List[LinkedPair]:
    """Return top-k rumor-legal pairs by |shared entities| (ties broken by Jaccard).

    min_overlap: need at least this many shared entities for a candidate pair.
    """
    rumor_sets = {rc: unique_entity_set(t) for rc, t in rumor_texts.items()}
    legal_sets = {did: unique_entity_set(t) for did, t in legal_texts.items()}

    pairs: List[LinkedPair] = []
    for rc, rset in rumor_sets.items():
        if not rset:
            continue
        for did, lset in legal_sets.items():
            overlap = rset & lset
            if len(overlap) < min_overlap:
                continue
            pairs.append(LinkedPair(
                rumor_code=rc, document_id=str(did),
                overlap=sorted(overlap),
                jaccard=jaccard(rset, lset),
            ))
    pairs.sort(key=lambda p: (len(p.overlap), p.jaccard), reverse=True)
    return pairs[:top_k]


def topic_to_charge_matrix(rumor_tags: Iterable[Iterable[str]],
                           charges_per_doc: Iterable[Iterable[str]]) -> Counter:
    """Co-occurrence counter of (rumor_tag, legal_charge) over the whole corpora.

    Not strictly a per-document linkage — useful as a descriptive statistic to
    answer 'what kinds of rumors tend to co-occur with what charges'.
    """
    c: Counter = Counter()
    for tags in rumor_tags:
        for t in tags:
            if not t:
                continue
            for charges in charges_per_doc:
                for ch in charges:
                    if not ch:
                        continue
                    c[(t, ch)] += 1
    return c
