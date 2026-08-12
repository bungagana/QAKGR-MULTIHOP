"""
QAKGR v2 — Pipeline Orchestrator
==================================
Jalankan seluruh pipeline secara berurutan:
  Stage 1: APT Extraction (Gemini)
  Stage 2: Entity Canonicalization
  Stage 3: Graph Construction + Embeddings
  Stage 4: Engine ready (interactive/batch)

Usage:
  python run_pipeline.py                 # Run semua stage
  python run_pipeline.py --stage 1       # Run stage tertentu
  python run_pipeline.py --stage 4       # Langsung ke engine (skip construction)
  python run_pipeline.py --query "..."   # Single query mode
  python run_pipeline.py --batch qa.json # Batch evaluation mode

Catatan:
  - Setiap stage menyimpan output ke JSON (config.OUTPUT_DIR)
  - Jika output stage sudah ada, stage di-skip (gunakan --force untuk ulang)
  - API key Gemini di-set via env var GEMINI_API_KEY atau config.py
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
)
log = logging.getLogger("PIPELINE")

# Suppress noisy SDK loggers
logging.getLogger("google.genai").setLevel(logging.WARNING)
logging.getLogger("google.ai").setLevel(logging.WARNING)
logging.getLogger("google_genai").setLevel(logging.WARNING)
logging.getLogger("google_genai.models").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)


def check_prerequisites():
    """Cek apakah semua dependency tersedia."""
    missing = []
    # IMPORTANT: sentence_transformers MUST be imported before google.genai
    # to avoid DLL conflict crash on Windows (0xC0000005 access violation)
    try:
        import sentence_transformers
    except ImportError:
        missing.append("sentence-transformers")
    try:
        import numpy
    except ImportError:
        missing.append("numpy")
    try:
        import networkx
    except ImportError:
        missing.append("networkx")
    try:
        from thefuzz import fuzz
    except ImportError:
        missing.append("thefuzz[speedup]")
    try:
        from google import genai
    except ImportError:
        missing.append("google-genai")

    if missing:
        log.error(f"Missing packages: {', '.join(missing)}")
        log.error(f"Install with: pip install {' '.join(missing)}")
        sys.exit(1)

    if config.GEMINI_API_KEY == "YOUR_GEMINI_API_KEY_HERE":
        log.error("Set GEMINI_API_KEY di config.py atau env var")
        sys.exit(1)

    if not config.CHUNK_FILE.exists():
        log.error(f"Chunk file not found: {config.CHUNK_FILE}")
        log.error(f"Salin chunk-kawasan.json ke {config.DATA_DIR}/")
        sys.exit(1)


def run_stage1(force: bool = False):
    """Stage 1: APT Extraction."""
    if config.RAW_APT_FILE.exists() and not force:
        log.info(f"Stage 1 output exists: {config.RAW_APT_FILE} (skip, use --force)")
        return

    log.info("=" * 60)
    log.info("STAGE 1: APT Extraction")
    log.info("=" * 60)

    import stage1_extract
    start = time.time()
    apts = stage1_extract.run()
    elapsed = time.time() - start
    log.info(f"Stage 1 done in {elapsed:.1f}s — {len(apts)} APTs extracted")


def run_stage2(force: bool = False):
    """Stage 2: Entity Canonicalization."""
    if config.CANONICAL_APT_FILE.exists() and not force:
        log.info(f"Stage 2 output exists: {config.CANONICAL_APT_FILE} (skip)")
        return

    if not config.RAW_APT_FILE.exists():
        log.error("Stage 1 output not found. Run stage 1 first.")
        sys.exit(1)

    log.info("=" * 60)
    log.info("STAGE 2: Entity Canonicalization")
    log.info("=" * 60)

    import stage2_canonicalize
    start = time.time()
    apts, registry = stage2_canonicalize.run()
    elapsed = time.time() - start
    log.info(f"Stage 2 done in {elapsed:.1f}s — {len(apts)} canonical APTs, "
             f"{len(registry)} entities")


def run_stage3(force: bool = False):
    """Stage 3: Graph Construction."""
    if config.GRAPH_FILE.exists() and not force:
        log.info(f"Stage 3 output exists: {config.GRAPH_FILE} (skip)")
        return

    if not config.CANONICAL_APT_FILE.exists():
        log.error("Stage 2 output not found. Run stage 2 first.")
        sys.exit(1)

    log.info("=" * 60)
    log.info("STAGE 3: Graph Construction")
    log.info("=" * 60)

    import stage3_build_graph
    start = time.time()
    G, stats = stage3_build_graph.run()
    elapsed = time.time() - start
    log.info(f"Stage 3 done in {elapsed:.1f}s")
    log.info(f"  Nodes: {stats['total_nodes']}, Edges: {stats['total_edges']}")
    log.info(f"  Bridge ratio: {stats['topology']['bridge_ratio']}")
    log.info(f"  Pure leaf ratio: {stats['topology']['pure_leaf_ratio']}")


def run_stage4_interactive():
    """Stage 4: Interactive QA."""
    if not config.GRAPH_FILE.exists():
        log.error("Graph file not found. Run stages 1-3 first.")
        sys.exit(1)

    log.info("=" * 60)
    log.info("STAGE 4: QAKGR Engine (Interactive)")
    log.info("=" * 60)

    from stage4_engine import run_interactive
    run_interactive()


def run_single_query(query: str):
    """Answer a single query."""
    if not config.GRAPH_FILE.exists():
        log.error("Graph file not found. Run stages 1-3 first.")
        sys.exit(1)

    from stage4_engine import QAKGREngine
    engine = QAKGREngine()
    result = engine.answer(query, verbose=True)

    print(f"\nQuery: {query}")
    print(f"Answer: {result['answer']}")
    print(f"\nEvidence ({result['num_paths']} paths, max {result['max_hops']} hops):")
    print(result['evidence'])
    return result


def run_batch(batch_file: str):
    """Batch evaluation mode."""
    if not config.GRAPH_FILE.exists():
        log.error("Graph file not found. Run stages 1-3 first.")
        sys.exit(1)

    with open(batch_file, "r", encoding="utf-8") as f:
        qa_pairs = json.load(f)

    from stage4_engine import QAKGREngine
    engine = QAKGREngine()

    results = []
    for i, qa in enumerate(qa_pairs):
        query = qa.get("question", qa.get("query", ""))
        log.info(f"[{i+1}/{len(qa_pairs)}] {query[:80]}...")

        start = time.time()
        result = engine.answer(query, verbose=False)
        latency = (time.time() - start) * 1000

        result["latency_ms"] = latency
        result["gold_answer"] = qa.get("answer", qa.get("gold", ""))
        results.append(result)

    # Save results
    output = config.OUTPUT_DIR / "batch_results.json"
    with open(output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    log.info(f"Batch results saved: {output}")
    log.info(f"Average latency: {sum(r['latency_ms'] for r in results)/len(results):.0f}ms")

    return results


# ── Main ──────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="QAKGR v2 Pipeline — Qualifier-Aware Graph Reasoning"
    )
    parser.add_argument("--stage", type=int, choices=[1, 2, 3, 4],
                        help="Run specific stage only")
    parser.add_argument("--force", action="store_true",
                        help="Force re-run even if output exists")
    parser.add_argument("--query", type=str,
                        help="Single query mode")
    parser.add_argument("--batch", type=str,
                        help="Batch evaluation from JSON file")

    args = parser.parse_args()

    check_prerequisites()

    if args.query:
        run_single_query(args.query)
        return

    if args.batch:
        # Ensure graph exists
        if not config.GRAPH_FILE.exists():
            run_stage1(args.force)
            run_stage2(args.force)
            run_stage3(args.force)
        run_batch(args.batch)
        return

    if args.stage:
        if args.stage == 1:
            run_stage1(args.force)
        elif args.stage == 2:
            run_stage2(args.force)
        elif args.stage == 3:
            run_stage3(args.force)
        elif args.stage == 4:
            run_stage4_interactive()
        return

    # Default: run all stages
    log.info("Running full pipeline...")
    run_stage1(args.force)
    run_stage2(args.force)
    run_stage3(args.force)
    run_stage4_interactive()


if __name__ == "__main__":
    main()
