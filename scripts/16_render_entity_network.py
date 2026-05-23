"""Re-render the rumor <-> legal entity-sharing graph with working CJK labels.

The original figure was built on a headless Linux box that lacked a CJK font,
so Chinese characters appeared as empty boxes. This script rebuilds the same
figure locally using Microsoft YaHei (shipped with Windows 11).

Output: outputs/figures/rumor_legal_entity_network_cjk.png
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from src.paths import FIGURES, TABLES
from src.utils import get_logger

log = get_logger("entity_network_cjk")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main(max_nodes: int = 30):
    df = pd.read_csv(TABLES / "rumor_legal_entity_links.csv")
    df = df.sort_values(["n_shared", "jaccard"], ascending=False).head(max_nodes)
    if df.empty:
        log.warning("no rumor-legal pairs to draw")
        return

    G = nx.Graph()
    for _, row in df.iterrows():
        r = f"R:{row['rumor_code']}"
        l = f"L:{str(row['document_id'])[:14]}"
        G.add_node(r, kind="rumor")
        G.add_node(l, kind="legal")
        G.add_edge(r, l, weight=int(row["n_shared"]),
                   label=str(row["shared_entities"]))

    pos = nx.spring_layout(G, k=0.65, iterations=60, seed=42)
    colors = ["#d62728" if G.nodes[n]["kind"] == "rumor" else "#1f77b4"
              for n in G.nodes]
    sizes = [260 + 70 * G.degree(n) for n in G.nodes]

    plt.figure(figsize=(12, 8.5))
    widths = [G[u][v]["weight"] for u, v in G.edges]
    nx.draw_networkx_edges(G, pos, alpha=0.35, width=widths)
    nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=sizes, alpha=0.9)
    nx.draw_networkx_labels(G, pos, font_size=7.5, font_family="Microsoft YaHei")

    edge_labels = {}
    for u, v, d in G.edges(data=True):
        ents = d["label"].split(" | ")[:2]
        edge_labels[(u, v)] = " / ".join(ents)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels,
                                 font_size=6.5, font_family="Microsoft YaHei",
                                 alpha=0.75,
                                 bbox=dict(boxstyle="round,pad=0.15",
                                           fc="white", ec="none", alpha=0.7))

    plt.title("Rumor <-> Legal entity-sharing graph (red = rumor, blue = legal case)",
              fontsize=12, fontfamily="Microsoft YaHei")
    plt.axis("off")
    plt.tight_layout()
    out = FIGURES / "rumor_legal_entity_network_cjk.png"
    plt.savefig(out, dpi=160)
    plt.close()
    log.info(f"wrote {out}")


if __name__ == "__main__":
    main()
