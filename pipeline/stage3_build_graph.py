"""
QAKGR v2 — Stage 3: Knowledge Graph Construction
===================================================
Membangun qualifier-aware knowledge graph dari canonical APTs.
- Node = entitas kanonik dengan tipe
- Edge = relasi dengan qualifier dict + precomputed weights
- w_quant = percentile ranking per unit group
- edge_embedding = sentence-transformer encoding

Output: stage3_qakgr_graph.json, stage3_graph_stats.json
"""

import json
import logging
import numpy as np
from collections import defaultdict
from pathlib import Path

import networkx as nx
from sentence_transformers import SentenceTransformer

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [S3] %(message)s")
log = logging.getLogger(__name__)


# ── Quantitative normalization ────────────────────────────

def compute_percentile_rank(value: float, all_values: list[float]) -> float:
    """Hitung percentile rank: proporsi nilai yang <= value."""
    if not all_values or value is None:
        return 0.0
    sorted_vals = sorted(all_values)
    rank = sum(1 for v in sorted_vals if v <= value)
    return rank / len(sorted_vals)


def compute_all_wquant(edges: list[dict]) -> dict[int, float]:
    """Compute w_quant untuk semua edge berdasarkan percentile ranking per unit group."""
    # Group numeric values by qualifier key
    unit_groups: dict[str, list[tuple[int, float]]] = defaultdict(list)

    for idx, edge in enumerate(edges):
        quals = edge.get("qualifiers", {})
        for key in config.NUMERIC_QUALIFIER_KEYS:
            val = quals.get(key)
            if val is not None and isinstance(val, (int, float)):
                unit_groups[key].append((idx, float(val)))

    # Compute percentile rank per group
    wquant_map: dict[int, float] = {}
    for key, pairs in unit_groups.items():
        all_vals = [v for _, v in pairs]
        for idx, val in pairs:
            prank = compute_percentile_rank(val, all_vals)
            # Take max w_quant across all qualifier keys for this edge
            if idx not in wquant_map or prank > wquant_map[idx]:
                wquant_map[idx] = prank

    return wquant_map


# ── Edge text for embedding ───────────────────────────────

def edge_to_text(apt: dict) -> str:
    """Buat representasi teks dari edge untuk embedding."""
    h = apt["head"]
    r = apt["relation"].replace("_", " ")
    t = apt["tail"]
    quals = apt.get("qualifiers", {})

    parts = [f"{h} {r} {t}"]

    # Add key qualifiers to text representation
    for key in ["status", "village_status", "facility_type",
                "intensity", "sector", "destination_type"]:
        if quals.get(key):
            parts.append(str(quals[key]))

    for key in config.NUMERIC_QUALIFIER_KEYS:
        val = quals.get(key)
        if val is not None:
            parts.append(f"{key.replace('_', ' ')}={val}")

    return " ".join(parts)


# ── Graph builder ─────────────────────────────────────────

def build_graph(apts: list[dict]) -> nx.MultiDiGraph:
    """Bangun nx.MultiDiGraph dari canonical APTs."""
    G = nx.MultiDiGraph()

    # Precompute w_quant
    wquant_map = compute_all_wquant(apts)

    # Load embedding model
    log.info(f"Loading embedding model: {config.EMBEDDING_MODEL}")
    embedder = SentenceTransformer(config.EMBEDDING_MODEL)

    # Generate edge texts and compute embeddings in batch
    log.info("Computing edge embeddings...")
    edge_texts = [edge_to_text(apt) for apt in apts]
    embeddings = embedder.encode(edge_texts, show_progress_bar=True,
                                 batch_size=64, normalize_embeddings=True)

    # Add edges to graph
    for idx, apt in enumerate(apts):
        h = apt["head"]
        t = apt["tail"]
        h_type = apt["head_type"]
        t_type = apt["tail_type"]
        rel = apt["relation"]
        quals = apt.get("qualifiers", {})

        # Add nodes with type
        if not G.has_node(h):
            G.add_node(h, entity_type=h_type)
        if not G.has_node(t):
            G.add_node(t, entity_type=t_type)

        # Compute edge weights (qualifier values may be lists after dedup merge)
        def _scalar(v, default):
            if isinstance(v, list):
                nums = [x for x in v if isinstance(x, (int, float))]
                return float(nums[0]) if nums else default
            return float(v) if v is not None else default

        w_int = _scalar(quals.get("w_int_llm"), 0.5)
        w_quant = wquant_map.get(idx, 0.0)
        w_conf = _scalar(quals.get("confidence"), 0.5)

        # Build edge attributes
        edge_attrs = {
            "relation": rel,
            "qualifiers": quals,
            "w_int": w_int,
            "w_quant": w_quant,
            "w_conf": w_conf,
            "edge_embedding": embeddings[idx].tolist(),
            "edge_text": edge_texts[idx],
            "source_doc": apt.get("_source_doc", ""),
            "source_chunk": apt.get("_source_chunk", 0),
            "source_text": apt.get("source_text", ""),
            "head_type": h_type,
            "tail_type": t_type,
        }

        G.add_edge(h, t, key=rel, **edge_attrs)

    return G


def compute_graph_stats(G: nx.MultiDiGraph) -> dict:
    """Compute graph topology stats for validation."""
    from collections import Counter

    # Node stats
    node_types = Counter(
        G.nodes[n].get("entity_type", "unknown") for n in G.nodes()
    )

    # Edge stats
    rel_types = Counter()
    qual_fill = defaultdict(int)
    total_edges = G.number_of_edges()

    for u, v, data in G.edges(data=True):
        rel_types[data.get("relation", "unknown")] += 1
        quals = data.get("qualifiers", {})
        for key in config.NUMERIC_QUALIFIER_KEYS + [
            "status", "village_status", "intensity", "facility_type"
        ]:
            if quals.get(key) is not None:
                qual_fill[key] += 1

    # Topology
    out_nodes = set()
    in_nodes = set()
    for u, v, _ in G.edges(keys=True):
        if u != v:  # exclude self-loops
            out_nodes.add(u)
            in_nodes.add(v)

    bridge = out_nodes & in_nodes
    pure_leaf = in_nodes - out_nodes

    stats = {
        "total_nodes": G.number_of_nodes(),
        "total_edges": total_edges,
        "self_loop_edges": sum(1 for u, v in G.edges() if u == v),
        "node_type_distribution": dict(node_types.most_common()),
        "relation_type_distribution": dict(rel_types.most_common()),
        "qualifier_fill_rates": {
            k: f"{v}/{total_edges} ({100*v/max(1,total_edges):.1f}%)"
            for k, v in sorted(qual_fill.items(), key=lambda x: -x[1])
        },
        "topology": {
            "bridge_nodes": len(bridge),
            "bridge_ratio": f"{100*len(bridge)/max(1,G.number_of_nodes()):.1f}%",
            "pure_leaf_nodes": len(pure_leaf),
            "pure_leaf_ratio": f"{100*len(pure_leaf)/max(1,G.number_of_nodes()):.1f}%",
            "nodes_with_outgoing": len(out_nodes),
            "nodes_with_incoming": len(in_nodes),
        },
        "connectivity": {
            "is_weakly_connected": nx.is_weakly_connected(G),
            "num_weakly_components": nx.number_weakly_connected_components(G),
            "avg_out_degree": f"{sum(dict(G.out_degree()).values()) / max(1, G.number_of_nodes()):.2f}",
        },
    }
    return stats


def export_graph(G: nx.MultiDiGraph, path: Path):
    """Export graph ke JSON (networkx node-link format)."""
    data = nx.node_link_data(G)

    # Convert numpy arrays in edge embeddings to lists
    for link in data.get("links", []):
        if "edge_embedding" in link and hasattr(link["edge_embedding"], "tolist"):
            link["edge_embedding"] = link["edge_embedding"].tolist()

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


# ── Main ──────────────────────────────────────────────────

def run(input_file: str | Path = None):
    """Jalankan Stage 3: Graph Construction."""
    input_file = input_file or config.CANONICAL_APT_FILE

    log.info(f"Loading canonical APTs from {input_file}")
    with open(input_file, "r", encoding="utf-8") as f:
        apts = json.load(f)
    log.info(f"Loaded {len(apts)} canonical APTs")

    # Build graph
    G = build_graph(apts)

    # Compute stats
    stats = compute_graph_stats(G)
    log.info(f"Graph built: {stats['total_nodes']} nodes, {stats['total_edges']} edges")
    log.info(f"Topology: bridge={stats['topology']['bridge_ratio']}, "
             f"pure_leaf={stats['topology']['pure_leaf_ratio']}")

    # Export
    export_graph(G, config.GRAPH_FILE)
    with open(config.GRAPH_STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    log.info(f"Stage 3 complete: graph → {config.GRAPH_FILE}")
    log.info(f"Stage 3 complete: stats → {config.GRAPH_STATS_FILE}")

    return G, stats


if __name__ == "__main__":
    run()
