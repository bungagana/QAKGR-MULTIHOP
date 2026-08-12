"""
QAKGR v2 — Configuration
=========================
Semua hyperparameter dan path terpusat di sini.
"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=Path(__file__).parent / ".env")
    load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")
except ImportError:
    pass

# ── API Keys ──────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
GEMINI_MODEL   = "gemini-2.5-flash-lite"

# ── Paths ─────────────────────────────────────────────────
BASE_DIR       = Path(__file__).parent
REPO_ROOT      = BASE_DIR.parent
DATA_DIR       = BASE_DIR / "data"
OUTPUT_DIR     = BASE_DIR / "outputs"
CACHE_DIR      = BASE_DIR / "cache"
GRAPH_DIR      = REPO_ROOT / "graph"

CHUNK_FILE     = DATA_DIR / "chunk-kawasan.json"

# Stage outputs (setiap stage simpan hasil ke JSON)
RAW_APT_FILE       = OUTPUT_DIR / "stage1_raw_apts.json"
CANONICAL_APT_FILE  = OUTPUT_DIR / "stage2_canonical_apts.json"
ENTITY_REGISTRY     = OUTPUT_DIR / "stage2_entity_registry.json"
# NOTE: GRAPH_FILE points at the top-level graph/ folder (same location
# evaluation/ and webapp/ read from) rather than pipeline/outputs/, so
# there is a single source of truth for "the" graph. This repo ships a
# pre-built graph/stage3_qakgr_graph.json — if you rebuild it from scratch
# via `run_pipeline.py --stage 3`, it will OVERWRITE that shipped file.
# Back it up first if you want to keep it.
GRAPH_FILE          = GRAPH_DIR / "stage3_qakgr_graph.json"
GRAPH_STATS_FILE    = GRAPH_DIR / "stage3_graph_stats.json"

# ── Extraction (Stage 1) ─────────────────────────────────
EXTRACTION_TEMPERATURE   = 0.0
EXTRACTION_MAX_TOKENS    = 65536
EXTRACTION_RETRY         = 3
EXTRACTION_RETRY_DELAY   = 5   # seconds

# ── Canonicalization (Stage 2) ────────────────────────────
CANON_BATCH_SIZE     = 30      # entities per LLM batch
CANON_FUZZY_THRESH   = 85      # fuzzywuzzy threshold (0-100)

# ── Embedding (Stage 3) ──────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# ── MDQW Weights (Stage 4) ───────────────────────────────
# s(e,q) = alpha*w_int + beta*w_quant + gamma*w_sem + delta*w_conf ; sums to 1.0
MDQW_ALPHA = 0.20   # w_int   (relational intensity)
MDQW_BETA  = 0.25   # w_quant (quantitative significance)
MDQW_GAMMA = 0.35   # w_sem   (semantic relevance)
MDQW_DELTA = 0.20   # w_conf  (confidence)

# ── QCMHBS (Stage 4) ─────────────────────────────────────
BEAM_WIDTH          = 10     # B
MAX_HOPS            = 5      # T
DECAY_LAMBDA        = 0.85   # lambda: path length decay
PCT_BASE            = 0.5    # theta_base: initial constraint strictness
PCT_INCREMENT       = 0.1    # delta_pct: tightening per hop
QDR_PENALTY         = 0.15   # eta: diversity penalty for overlapping qualifiers
PATH_SCORE_EPSILON  = 0.01   # epsilon: minimum path-score threshold (early stop)
TOP_K_PATHS         = 5      # K: final paths returned

# ── Answer Synthesis ──────────────────────────────────────
ANSWER_TEMPERATURE  = 0.0
ANSWER_MAX_TOKENS   = 1024

# ── Adjective Operator Map ────────────────────────────────
ADJECTIVE_OPERATORS = {
    # Comparative (>)
    "lebih tinggi": ">", "lebih besar": ">", "lebih banyak": ">",
    "lebih luas": ">", "lebih jauh": ">", "lebih lama": ">",
    "melebihi": ">", "di atas": ">", "melampaui": ">",
    "lebih dari": ">", "lebih produktif": ">",
    # Comparative (<)
    "lebih rendah": "<", "lebih kecil": "<", "lebih sedikit": "<",
    "lebih sempit": "<", "lebih dekat": "<", "lebih pendek": "<",
    "di bawah": "<", "kurang dari": "<",
    # Superlative (argmax)
    "paling tinggi": "argmax", "tertinggi": "argmax",
    "paling besar": "argmax", "terbesar": "argmax",
    "paling banyak": "argmax", "terbanyak": "argmax",
    "paling luas": "argmax", "terluas": "argmax",
    "paling jauh": "argmax", "terjauh": "argmax",
    "paling produktif": "argmax",
    # Superlative (argmin)
    "paling rendah": "argmin", "terendah": "argmin",
    "paling kecil": "argmin", "terkecil": "argmin",
    "paling sedikit": "argmin", "tersedikit": "argmin",
    "paling sempit": "argmin", "tersempit": "argmin",
    "paling dekat": "argmin", "terdekat": "argmin",
    # Aggregation
    "rata-rata": "mean", "rerata": "mean",
    "total": "sum", "jumlah seluruh": "sum",
    "seluruh": "all", "semua": "all",
}

# ── Qualifier keys ────────────────────────────────────────
NUMERIC_QUALIFIER_KEYS = [
    "productivity_ton_ha", "total_ton_year", "distance_km",
    "travel_time_minutes", "ipkt_value", "luas_ha",
    "penduduk_jiwa", "pendapatan_per_kapita", "count",
    "jumlah_kecamatan", "jumlah_desa", "quantitative_value",
    "penduduk_usia_muda", "penduduk_usia_produktif", "penduduk_usia_lansia",
    "jumlah_desa_mandiri", "jumlah_desa_maju",
    "jumlah_desa_berkembang", "jumlah_desa_tertinggal",
    "jumlah_petani", "shm_terbit", "shm_belum",
]

STATUS_VALUES = ["mandiri", "berkembang", "maju", "tertinggal"]

# ── Ensure directories exist ─────────────────────────────
for d in [DATA_DIR, OUTPUT_DIR, CACHE_DIR, GRAPH_DIR]:
    d.mkdir(parents=True, exist_ok=True)
