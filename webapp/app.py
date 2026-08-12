# -*- coding: utf-8 -*-
"""
QAKGR graph-test web demo — retrieval only, NO LLM answer synthesis.

This intentionally does NOT import or construct AnswerSynthesizer, so it
never needs a Gemini API key. It shows exactly what QCMHBS/MDQW/EQP/PCT/QDR
(or the deterministic GraphQueryExecutor) retrieve for a query, before any
language-model realization step would happen.

Run:
    cd webapp
    python app.py
    # open http://localhost:5000
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
from flask import Flask, jsonify, render_template, request
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
PIPELINE_DIR = ROOT / "pipeline"
sys.path.insert(0, str(PIPELINE_DIR))

import config  # noqa: E402
from stage4_engine import (  # noqa: E402
    GraphQueryExecutor,
    MDQW,
    PathVerbalizer,
    QCMHBS,
    QueryParser,
    _format_gqe_result,
)

app = Flask(__name__)

_STATE: dict = {}


def _load_engine_components() -> None:
    """Load graph + embedder + the pre-LLM pipeline components once."""
    print(f"[webapp] Loading graph from {config.GRAPH_FILE} ...")
    with open(config.GRAPH_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    G = nx.node_link_graph(data, edges="links")
    print(f"[webapp] Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    print(f"[webapp] Loading embedder ({config.EMBEDDING_MODEL}) ...")
    embedder = SentenceTransformer(config.EMBEDDING_MODEL, local_files_only=True)

    mdqw = MDQW()
    _STATE["G"] = G
    _STATE["parser"] = QueryParser(G, embedder)
    _STATE["mdqw"] = mdqw
    _STATE["searcher"] = QCMHBS(G, mdqw, embedder)
    _STATE["executor"] = GraphQueryExecutor(G)
    _STATE["verbalizer"] = PathVerbalizer()
    print("[webapp] Ready (no LLM realizer loaded — retrieval only).")


def _clean(value):
    """Recursively convert numpy scalars/arrays to plain Python for JSON,
    and drop the raw embedding vectors (too large / not human-readable)."""
    if isinstance(value, dict):
        return {
            k: _clean(v)
            for k, v in value.items()
            if k not in ("edge_embedding", "query_embedding")
        }
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return None  # embeddings are not shown in the demo
    return value


def _serialize_paths(paths, mdqw: MDQW, query_embedding) -> list[dict]:
    out = []
    for p in paths:
        edge_breakdown = []
        for edge_data in p.edges:
            vec = mdqw.score_vector(edge_data, query_embedding)
            edge_breakdown.append({
                "relation": edge_data.get("relation"),
                "qualifiers": _clean(edge_data.get("qualifiers", {})),
                "mdqw_components": {k: round(float(v), 4) for k, v in vec.items()},
            })
        out.append({
            "nodes": p.nodes,
            "relations": p.relations,
            "hops": p.length,
            "path_score": round(float(p.score), 4),
            "qualifier_signature": _clean(p.qualifier_signature),
            "edges": edge_breakdown,
        })
    return out


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/query", methods=["POST"])
def api_query():
    payload = request.get_json(force=True, silent=True) or {}
    query = (payload.get("question") or "").strip()
    if not query:
        return jsonify({"error": "Missing 'question'."}), 400

    t0 = time.perf_counter()
    parser = _STATE["parser"]
    executor = _STATE["executor"]
    searcher = _STATE["searcher"]
    verbalizer = _STATE["verbalizer"]
    mdqw = _STATE["mdqw"]

    parsed = parser.parse(query)

    gqe_result = executor.execute(parsed)

    if gqe_result is not None:
        routing = "deterministic_graph_query_executor"
        evidence_text = _format_gqe_result(gqe_result)
        paths_out = []
        raw_result = _clean(gqe_result)
    else:
        routing = "qcmhbs_beam_search"
        paths = searcher.search(parsed)
        evidence_text = verbalizer.verbalize_all(paths, mdqw=mdqw, query_embedding=parsed.query_embedding)
        paths_out = _serialize_paths(paths, mdqw, parsed.query_embedding)
        raw_result = None

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    response = {
        "query": query,
        "routing": routing,
        "note": "Retrieval only — LLM answer synthesis is disabled in this demo.",
        "parsed": {
            "seed_entities": parsed.seed_entities,
            "target_types": parsed.target_types,
            "constraints": [
                {"field": c.field, "operator": c.operator, "value": c.value,
                 "reference": c.reference}
                for c in parsed.constraints
            ],
            "adjective_ops": parsed.adjective_ops,
            "count_intent": parsed.count_intent,
        },
        "deterministic_result": raw_result,
        "paths": paths_out,
        "evidence_text": evidence_text,
        "latency_ms": elapsed_ms,
    }
    return jsonify(response)


@app.route("/api/answer", methods=["POST"])
def api_answer():
    """
    Optional, explicit opt-in step: actually call the LLM realizer
    (AnswerSynthesizer) to generate the final natural-language answer from
    the same retrieval this demo already shows. Requires a real
    GEMINI_API_KEY in pipeline/.env — imported lazily here so the rest of
    the demo (and app startup) never needs one.
    """
    payload = request.get_json(force=True, silent=True) or {}
    query = (payload.get("question") or "").strip()
    if not query:
        return jsonify({"error": "Missing 'question'."}), 400

    try:
        from stage4_engine import AnswerSynthesizer  # lazy: only needs API key now
    except Exception as exc:
        return jsonify({"error": f"Could not load answer synthesizer: {exc}"}), 500

    parser = _STATE["parser"]
    executor = _STATE["executor"]
    searcher = _STATE["searcher"]
    verbalizer = _STATE["verbalizer"]
    mdqw = _STATE["mdqw"]

    parsed = parser.parse(query)
    gqe_result = executor.execute(parsed)
    if gqe_result is not None:
        evidence_text = _format_gqe_result(gqe_result)
    else:
        paths = searcher.search(parsed)
        evidence_text = verbalizer.verbalize_all(paths, mdqw=mdqw, query_embedding=parsed.query_embedding)

    try:
        synthesizer = AnswerSynthesizer()
        result = synthesizer.synthesize(query, evidence_text, parsed)
    except Exception as exc:
        return jsonify({
            "error": f"LLM call failed — is GEMINI_API_KEY set in pipeline/.env? ({exc})"
        }), 502

    if result.get("synthesis_error"):
        return jsonify({"error": result["synthesis_error"]}), 502

    return jsonify({"answer": result.get("answer", "")})


@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok" if _STATE else "loading",
        "nodes": _STATE["G"].number_of_nodes() if _STATE else None,
        "edges": _STATE["G"].number_of_edges() if _STATE else None,
    })


if __name__ == "__main__":
    _load_engine_components()
    app.run(host="127.0.0.1", port=5000, debug=False)
