# QAKGR — Qualifier-Aware Knowledge Graph Retrieval for Multi-Hop QA

Reference implementation accompanying the paper *"QAKGR: Qualifier-Aware
Knowledge Graph Retrieval for Multi-Hop Question Answering"*. QAKGR answers
multi-hop, qualifier-constrained questions over a knowledge graph through
three components:

- **QAKGC** — Qualifier-Aware Knowledge Graph Construction. Extracts
  Attributed Predicate Tuples `(h, r, t, Q)` from source documents, where
  `Q` captures quantitative values, categorical labels, linguistic
  intensity, and extraction confidence as explicit edge attributes.
- **MDQW** — Multi-Dimensional Qualifier Weighting. A query-time edge
  scoring function `s(e,q) = α·w_int + β·w_quant + γ·w_sem + δ·w_conf`
  combining relation intensity, quantitative significance, semantic
  relevance, and extraction confidence.
- **QCMHBS** — Qualifier-Constrained Multi-Hop Beam Search. Beam search
  integrating Early Qualifier Pruning (EQP), Progressive Constraint
  Tightening (PCT), and Qualifier Diversity Re-ranking (QDR).

## What's in this repository

```
pipeline/    the QAKGR pipeline: graph construction (Stages 1-3) + the
             QCMHBS/MDQW reasoning engine (Stage 4)
graph/       the qualifier-aware knowledge graph (see note below)
webapp/      a local web demo that runs live queries through the engine
```

This is a focused copy of the core QAKGR method — graph construction plus
the retrieval/reasoning engine and a way to interact with it. It does not
include the benchmark evaluation harness or baseline comparisons.

## Note on the shipped graph

`graph/stage3_qakgr_graph.json` (1,032 nodes / 2,255 edges) is a
qualifier-corrected version of the extracted knowledge graph, independently
re-validated by a two-reviewer protocol at 89.8% edge correctness
(Cohen's κ = 0.873).

## Setup

```bash
git clone <this-repo-url> qakgr
cd qakgr
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and set GEMINI_API_KEY=<your key from https://aistudio.google.com/apikey>
```

### Embedding model

The engine loads `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
with `local_files_only=True`, i.e. it expects the model already in your
local Hugging Face cache. On first use, either:

```bash
huggingface-cli download sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

or temporarily remove `local_files_only=True` in `pipeline/stage4_engine.py`
/ `webapp/app.py` to allow an automatic download (requires internet,
~470MB).

## Running the pipeline

```bash
cd pipeline

# Ask a single question against the shipped graph:
python run_pipeline.py --query "Berapa nilai IPKT kawasan transmigrasi 'KT Tampolore'?"

# Interactive query mode:
python run_pipeline.py --stage 4

# Rebuild the graph from scratch (chunks -> APT extraction -> canonicalization -> graph):
python run_pipeline.py
# NOTE: this OVERWRITES graph/stage3_qakgr_graph.json. Back it up first if
# you want to keep the shipped, validated graph.
```

## Web demo

A local page for interacting with the QCMHBS/MDQW engine directly:

```bash
cd webapp
python app.py
# open http://localhost:5000
```

By default it shows retrieval only (evidence paths, per-edge MDQW score
breakdown, detected constraints) without calling the LLM. There is a
separate, explicit "Get Final Answer" action that calls the Gemini API to
generate the final natural-language answer — this is opt-in and requires
`GEMINI_API_KEY` to be set.

## Citation

If you use this code, please cite the accompanying paper.
