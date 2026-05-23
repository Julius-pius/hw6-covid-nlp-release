"""Extract entities from rumor and legal documents, then link them.

Outputs:
  - outputs/tables/rumor_legal_entity_links.csv   (top rumor-legal pairs)
  - outputs/tables/entity_counts_rumor.csv         (entity frequency in rumors)
  - outputs/tables/entity_counts_legal.csv
  - outputs/figures/rumor_legal_entity_network.png (bipartite graph)
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.cross.entity import (
    extract_entities,
    link_rumors_to_legal,
    unique_entity_set,
)
from src.paths import FIGURES, PROCESSED, TABLES
from src.utils import get_logger

log = get_logger("entity_linking")

try:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass


def build_rumor_texts() -> dict[str, str]:
    """Combine fact.json and weibo rumors into a single {code → text} map."""
    out: dict[str, str] = {}
    fact = pd.read_parquet(PROCESSED / "rumor_fact.parquet")
    for i, r in fact.iterrows():
        out[f"fact_{i}"] = (r.get("title", "") or "") + " " + (r.get("rumor", "") or "")
    weibo = pd.read_parquet(PROCESSED / "rumor_weibo.parquet")
    for _, r in weibo.iterrows():
        out[f"weibo_{r['rumor_code']}"] = r.get("rumor_text", "") or r.get("result", "") or ""
    return out


def build_legal_texts(covid_only: bool = True) -> dict[str, str]:
    legal = pd.read_parquet(PROCESSED / "legal.parquet")
    if covid_only and (PROCESSED / "legal_extracted.parquet").exists():
        ex = pd.read_parquet(PROCESSED / "legal_extracted.parquet")
        covid_ids = set(ex[ex["is_covid"]]["document_id"].tolist())
        legal = legal[legal["document_id"].astype(str).isin({str(x) for x in covid_ids})]
    return {str(r["document_id"]): (r.get("content", "") or "")
            for _, r in legal.iterrows()}


def entity_frequency(texts: dict[str, str]) -> Counter:
    c: Counter = Counter()
    for t in texts.values():
        c.update(unique_entity_set(t))
    return c


def draw_bipartite(pairs, out_path: Path, max_nodes: int = 30):
    if not pairs:
        return
    try:
        import networkx as nx
    except ImportError:
        log.warning("networkx not installed, skipping network figure")
        return

    G = nx.Graph()
    for p in pairs[:max_nodes]:
        G.add_node(f"R:{p.rumor_code}", kind="rumor")
        G.add_node(f"L:{p.document_id[:12]}", kind="legal")
        G.add_edge(f"R:{p.rumor_code}", f"L:{p.document_id[:12]}",
                   weight=len(p.overlap))

    pos = nx.spring_layout(G, k=0.6, iterations=50, seed=42)
    colors = ["tab:red" if G.nodes[n]["kind"] == "rumor" else "tab:blue"
              for n in G.nodes]
    sizes = [200 + 50 * G.degree(n) for n in G.nodes]
    plt.figure(figsize=(11, 8))
    nx.draw_networkx_edges(G, pos, alpha=0.3,
                           width=[G[u][v]["weight"] for u, v in G.edges])
    nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=sizes, alpha=0.85)
    nx.draw_networkx_labels(G, pos, font_size=7)
    plt.title("Rumor ↔ legal entity-sharing graph (red=rumor, blue=legal case)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    log.info("building rumor + legal text maps")
    rumor_texts = build_rumor_texts()
    legal_texts = build_legal_texts(covid_only=True)
    log.info(f"rumors: {len(rumor_texts)}  legal (covid-flagged): {len(legal_texts)}")

    # Frequency tables (descriptive)
    rumor_freq = entity_frequency(rumor_texts).most_common(50)
    pd.DataFrame(rumor_freq, columns=["entity", "count"]) \
        .to_csv(TABLES / "entity_counts_rumor.csv", index=False, encoding="utf-8-sig")
    legal_freq = entity_frequency(legal_texts).most_common(50)
    pd.DataFrame(legal_freq, columns=["entity", "count"]) \
        .to_csv(TABLES / "entity_counts_legal.csv", index=False, encoding="utf-8-sig")

    # Linking
    log.info("linking rumors to legal docs via entity overlap")
    pairs = link_rumors_to_legal(rumor_texts, legal_texts, min_overlap=2, top_k=100)
    log.info(f"found {len(pairs)} candidate pairs")
    if pairs:
        rows = []
        for p in pairs:
            rows.append({
                "rumor_code": p.rumor_code,
                "document_id": p.document_id,
                "n_shared": len(p.overlap),
                "jaccard": round(p.jaccard, 4),
                "shared_entities": " | ".join(p.overlap),
            })
        pd.DataFrame(rows).to_csv(TABLES / "rumor_legal_entity_links.csv",
                                   index=False, encoding="utf-8-sig")

    # Network figure
    draw_bipartite(pairs, FIGURES / "rumor_legal_entity_network.png", max_nodes=30)

    summary = {
        "rumor_docs": len(rumor_texts),
        "legal_docs": len(legal_texts),
        "linked_pairs": len(pairs),
        "top_rumor_entities": rumor_freq[:15],
        "top_legal_entities": legal_freq[:15],
    }
    with open(TABLES / "entity_linking_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
