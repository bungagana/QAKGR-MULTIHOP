"""
QAKGR v2 — Stage 1: APT Extraction
====================================
Ekstrak Attributed Predicate Tuples dari chunk dokumen menggunakan
Gemini 2.5 Flash Lite. Setiap chunk → list of APTs.

Output: stage1_raw_apts.json

Desain kunci:
  - Numeric values → qualifier, BUKAN node
  - Status → qualifier, BUKAN node
  - Commodity & Village → node terpisah (bridge potential)
  - Administrative chain: Kawasan → Kabupaten → Provinsi
"""

import json
import hashlib
import time
import re
import sys
import logging
from pathlib import Path

from google import genai
from google.genai import types as genai_types

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("S1")
logging.getLogger("google.genai").setLevel(logging.WARNING)
logging.getLogger("google.ai").setLevel(logging.WARNING)
logging.getLogger("google_genai").setLevel(logging.WARNING)
logging.getLogger("google_genai.models").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

# ── Gemini setup (new SDK: google-genai) ─────────────────
_client = genai.Client(api_key=config.GEMINI_API_KEY)
gen_config = genai_types.GenerateContentConfig(
    temperature=config.EXTRACTION_TEMPERATURE,
    max_output_tokens=config.EXTRACTION_MAX_TOKENS,
    response_mime_type="application/json",
    thinking_config=genai_types.ThinkingConfig(thinking_budget=0),
)

# ── System prompt ─────────────────────────────────────────
SYSTEM_PROMPT = r"""
Kamu adalah mesin ekstraksi knowledge graph khusus dokumen transmigrasi Indonesia.
Tugasmu mengekstrak Attributed Predicate Tuples (APT) dari teks dokumen.

## FORMAT OUTPUT
Keluarkan HANYA JSON array. Setiap elemen:
{
  "head": "nama_entitas",
  "head_type": "tipe_entitas",
  "relation": "nama_relasi",
  "tail": "nama_entitas",
  "tail_type": "tipe_entitas",
  "qualifiers": { ... },
  "source_text": "kalimat sumber"
}

## ENTITY TYPES (7 tipe)
- TransmigrationArea: kawasan transmigrasi. Gunakan prefix "KT" (contoh: "KT Batu Betumpang")
- Village: desa/nagari/kelurahan (contoh: "Desa Air Gegas", "Nagari Lunang")
- Commodity: komoditas pertanian/perkebunan/perikanan. Gunakan nama standar (contoh: "Sawit", "Karet", "Padi", "Jagung", "Kopi", "Kakao", "Kelapa", "Lada", "Sapi", "Ikan", "Perikanan")
- AdministrativeRegion: kecamatan/kabupaten/provinsi (contoh: "Kabupaten Bangka Selatan", "Provinsi Kepulauan Bangka Belitung", "Kecamatan Air Gegas")
- Regulation: peraturan/kebijakan (contoh: "KEPMENDESA PDTT No. 9 Tahun 2016")
- Organization: lembaga/perusahaan/koperasi (contoh: "PT Timah")
- InterventionNeed: kebutuhan intervensi (contoh: "Perkerasan Jalan Kawasan")

## RELATION TYPES DAN QUALIFIER WAJIB

### 1. located_in (TransmigrationArea → AdministrativeRegion)
   ATAU (AdministrativeRegion → AdministrativeRegion) untuk chain kabupaten→provinsi
   Qualifier: {"level": "kecamatan"|"kabupaten"|"provinsi", "w_int_llm": float, "confidence": float}

### 2. encompasses_village (TransmigrationArea → Village)
   WAJIB: head = nama kawasan transmigrasi (KT ...), tail = nama desa/nagari/kelurahan
   JANGAN: head dan tail sama, JANGAN: head adalah nama desa
   Contoh BENAR: {"head":"KT Batu Betumpang", "head_type":"TransmigrationArea",
                  "relation":"encompasses_village",
                  "tail":"Desa Air Gegas", "tail_type":"Village"}
   Qualifier WAJIB: {"village_status": "mandiri"|"maju"|"berkembang"|"tertinggal",
                     "idm_year": int, "kecamatan": "nama kecamatan jika tersedia",
                     "w_int_llm": float, "confidence": float}

### 3. produces (TransmigrationArea → Commodity)
   Qualifier WAJIB: {"productivity_ton_ha": float atau null,
                     "total_ton_year": float atau null,
                     "intensity": "unggulan"|"utama"|"sekunder"|"minor",
                     "rank_in_kawasan": int atau null,
                     "w_int_llm": float, "confidence": float}

### 4. has_profile (TransmigrationArea → TransmigrationArea) [SELF-LOOP]
   Ini untuk SEMUA atribut kawasan. head dan tail SAMA.
   Qualifier: {"status": str, "ipkt_value": float, "ipkt_year": int,
              "luas_ha": float, "penduduk_jiwa": int,
              "penduduk_usia_muda": int atau null,
              "penduduk_usia_produktif": int atau null,
              "penduduk_usia_lansia": int atau null,
              "jumlah_kecamatan": int, "jumlah_desa": int,
              "jumlah_desa_mandiri": int atau null,
              "jumlah_desa_maju": int atau null,
              "jumlah_desa_berkembang": int atau null,
              "jumlah_desa_tertinggal": int atau null,
              "pendapatan_per_kapita": float, "pendapatan_unit": "Rp/bulan",
              "kriteria": "K-1"|"K-2"|"K-3",
              "jumlah_petani": int atau null,
              "status_lahan": "HPL"|"Non-HPL"|"HGU" atau null,
              "shm_terbit": int atau null, "shm_belum": int atau null,
              "has_internet": true|false atau null,
              "tahun_penetapan": int atau null,
              "w_int_llm": float, "confidence": float}

### 4b. has_planning_document (TransmigrationArea → TransmigrationArea) [SELF-LOOP]
   Untuk dokumen perencanaan. head dan tail SAMA.
   Qualifier: {"doc_type": "RKT"|"RTSP"|"RSKP",
              "doc_year": int atau null,
              "doc_target": str atau null,
              "available": true|false,
              "w_int_llm": float, "confidence": float}

### 5. has_facility_count (TransmigrationArea → TransmigrationArea) [SELF-LOOP]
   Buat SATU edge per tipe fasilitas. head dan tail SAMA.
   Qualifier: {"facility_type": "SD"|"SMP"|"SMA"|"SMK"|"TK"|"PAUD"|
               "puskesmas"|"rumah_sakit"|"klinik"|"pustu"|"posyandu"|"posbindu"|
               "apotek"|"praktik_mandiri"|"transfusi_darah"|
               "pasar"|"BUMDes"|"koperasi"|"UMKM"|"masjid"|"gereja"|
               "jalan"|"jembatan"|"irigasi"|"embung"|...,
              "count": int,
              "w_int_llm": float, "confidence": float}

### 6. has_accessibility (TransmigrationArea → AdministrativeRegion)
   tail = tujuan (ibu kota kecamatan/kabupaten/provinsi, IKN, DPP, KSPP, WM)
   Qualifier: {"distance_km": float, "travel_time_minutes": float atau null,
              "mode": "darat"|"laut"|"udara" atau null,
              "destination_type": "ibu_kota_kecamatan"|"ibu_kota_kabupaten"|"ibu_kota_provinsi"|"ikn"|"dpp"|"kspp"|"wm",
              "w_int_llm": float, "confidence": float}

### 7. regulated_by (TransmigrationArea → Regulation)
   Qualifier: {"regulation_type": "penetapan"|"tata_ruang"|"komoditas",
              "year": int atau null,
              "w_int_llm": float, "confidence": float}

### 8. has_economic_partner (TransmigrationArea → Organization)
   Qualifier: {"partnership_type": str atau null, "sector": str atau null,
              "w_int_llm": float, "confidence": float}

### 9. needs_intervention (TransmigrationArea → InterventionNeed)
   Qualifier: {"sector": "infrastruktur"|"ekonomi"|"pendidikan"|"kesehatan"|"lingkungan"|"hukum"|"sertifikasi",
              "priority": "tinggi"|"sedang"|"rendah" atau null,
              "w_int_llm": float, "confidence": float}

### 10. village_in_district (Village → AdministrativeRegion)
    Qualifier: {"district_level": "kecamatan", "w_int_llm": float, "confidence": float}

## ATURAN KRITIS

A. JANGAN PERNAH buat node untuk nilai numerik. Simpan sebagai qualifier.
   SALAH: {"head":"KT X", "relation":"has_population", "tail":"29047 jiwa"}
   BENAR: Simpan dalam qualifier relasi "has_profile"

B. JANGAN PERNAH buat node untuk status (mandiri/berkembang/maju/tertinggal).
   Simpan sebagai qualifier dalam "has_profile" atau "encompasses_village"

C. Commodity WAJIB jadi node terpisah dengan nama STANDAR (Sawit, bukan "kelapa sawit").
   Komoditas yang SAMA di kawasan berbeda HARUS menggunakan nama yang IDENTIK.

D. Village WAJIB jadi node terpisah. Setiap desa yang disebutkan = satu edge encompasses_village.

E. Chain administratif WAJIB lengkap:
   KT → located_in → Kabupaten (level=kabupaten)
   Kabupaten → located_in → Provinsi (level=provinsi)
   Jika ada info kecamatan: Village → village_in_district → Kecamatan

F. SETIAP edge harus punya w_int_llm (0.0-1.0) dan confidence (0.0-1.0).
   w_int_llm menggunakan skala lima-level (five-level scale):
     0.1 = sangat lemah (very weak, tersirat tipis)
     0.3 = lemah (weak, implisit)
     0.5 = moderat (moderate)
     0.7 = kuat (strong, eksplisit)
     1.0 = dominan (dominant, definitif/berulang ditekankan)
   confidence: 0.9-1.0=verbatim, 0.7-0.8=implikasi kuat, <0.7=inferensi

G. Ekstrak SEMUA fakta dari chunk. Jangan berhenti sebelum semua komoditas, desa,
   fasilitas, aksesibilitas, intervensi, dan regulasi diekstrak.

H. Tangkap intensity modifier bahasa:
   "sangat tinggi" → intensity_modifier: "sangat_tinggi"
   "cukup memadai" → intensity_modifier: "moderat"
   "perlu ditingkatkan" → intensity_modifier: "perlu_perbaikan"
   Simpan dalam qualifier edge yang relevan.
"""

USER_PROMPT_TEMPLATE = """Dokumen ID: {doc_id}
Kategori: {doc_category}

--- TEKS DOKUMEN ---
{chunk_text}
--- AKHIR TEKS ---

Ekstrak SEMUA APT dari teks di atas. Keluarkan JSON array saja."""


# ── Extraction logic ──────────────────────────────────────

def make_cache_key(doc_id: str, chunk_text: str) -> str:
    """Deterministic cache key dari doc_id + awal teks."""
    content = f"{doc_id}::{chunk_text[:300]}"
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def load_cache() -> dict:
    cache_file = config.CACHE_DIR / "extraction_cache.json"
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict):
    cache_file = config.CACHE_DIR / "extraction_cache.json"
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)


def _robust_json_parse(raw: str) -> list:
    """Parse JSON dengan fallback untuk output yang terpotong."""
    # Strategi 1: parse langsung
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Strategi 2: perbaiki array yang terpotong
    # cari closing } terakhir lalu tutup array
    last_brace = raw.rfind("}")
    if last_brace > 0:
        truncated = raw[:last_brace + 1].strip()
        if not truncated.startswith("["):
            truncated = "[" + truncated
        truncated = truncated + "]"
        try:
            return json.loads(truncated)
        except json.JSONDecodeError:
            pass

    # Strategi 3: ekstrak individual objects dengan regex
    objects = []
    depth = 0
    start = -1
    for i, ch in enumerate(raw):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                try:
                    obj = json.loads(raw[start:i+1])
                    objects.append(obj)
                except json.JSONDecodeError:
                    pass
                start = -1
    if objects:
        log.debug(f"  Recovered {len(objects)} objects via fallback parser")
        return objects

    log.warning("  _robust_json_parse: all strategies failed")
    return []


def extract_chunk(chunk: dict, cache: dict) -> list[dict]:
    """Ekstrak APTs dari satu chunk. Gunakan cache jika ada."""
    doc_id = chunk.get("doc_id", "unknown")
    text   = chunk.get("text", "")
    cat    = chunk.get("doc_category", "Regional Profile")

    if not text.strip() or len(text.strip()) < 30:
        return []

    key = make_cache_key(doc_id, text)
    if key in cache:
        return cache[key]  # log ditampilkan di run() untuk ringkas

    prompt = USER_PROMPT_TEMPLATE.format(
        doc_id=doc_id, doc_category=cat, chunk_text=text
    )

    for attempt in range(config.EXTRACTION_RETRY):
        try:
            response = _client.models.generate_content(
                model=config.GEMINI_MODEL,
                contents=[SYSTEM_PROMPT, prompt],
                config=gen_config,
            )
            raw = response.text.strip()

            # Parse JSON — strip markdown fences first
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw).strip()
            apts = _robust_json_parse(raw)

            if not isinstance(apts, list):
                apts = [apts] if isinstance(apts, dict) else []

            # Validate each APT
            valid = []
            for apt in apts:
                if not isinstance(apt, dict):
                    continue
                apt = validate_apt(apt)
                if apt:
                    apt["_source_doc"] = doc_id
                    apt["_source_chunk"] = chunk.get("chunk_index", 0)
                    valid.append(apt)

            cache[key] = valid
            log.info(f"  Extracted {len(valid)} APTs from {doc_id} chunk {chunk.get('chunk_index', 0)}")
            return valid

        except Exception as e:
            log.warning(f"  API error (attempt {attempt+1}): {e}")
            time.sleep(config.EXTRACTION_RETRY_DELAY * (attempt + 1))

    log.error(f"  FAILED after {config.EXTRACTION_RETRY} attempts: {doc_id}")
    return []


def validate_apt(apt: dict) -> dict | None:
    """Validasi dan bersihkan satu APT. Return None jika invalid."""
    required = ["head", "head_type", "relation", "tail", "tail_type"]
    if not all(apt.get(k) for k in required):
        return None

    # Pastikan qualifiers ada
    if "qualifiers" not in apt or not isinstance(apt["qualifiers"], dict):
        apt["qualifiers"] = {}

    q = apt["qualifiers"]

    # Clamp w_int_llm dan confidence
    q["w_int_llm"]  = max(0.0, min(1.0, float(q.get("w_int_llm", 0.5))))
    q["confidence"]  = max(0.0, min(1.0, float(q.get("confidence", 0.5))))

    # Reject self-referencing dead-end (numeric nodes)
    tail = str(apt["tail"]).strip()
    if re.match(r"^[\d.,]+\s*(jiwa|hektare|ton|km|ha|ekor|unit|bidang|bulan)?\s*$", tail):
        log.debug(f"  Rejected numeric node: {tail}")
        return None

    # Reject bare status nodes
    if apt["tail_type"] == "Status" or tail.lower() in config.STATUS_VALUES:
        if apt["relation"] not in ("has_profile", "encompasses_village"):
            log.debug(f"  Rejected status node: {tail}")
            return None

    # Fix encompasses_village: head HARUS TransmigrationArea, tail HARUS Village, dan head != tail
    if apt["relation"] == "encompasses_village":
        if apt["head"] == apt["tail"]:
            log.debug(f"  Rejected encompasses_village self-loop: {apt['head']}")
            return None
        if apt["head_type"] != "TransmigrationArea":
            # coba swap jika tail adalah TransmigrationArea
            if apt["tail_type"] == "TransmigrationArea":
                apt["head"], apt["tail"] = apt["tail"], apt["head"]
                apt["head_type"], apt["tail_type"] = apt["tail_type"], apt["head_type"]
            else:
                log.debug(f"  Rejected encompasses_village wrong head type: {apt['head_type']}")
                return None

    # Fix village_in_district: head HARUS Village
    if apt["relation"] == "village_in_district" and apt["head_type"] != "Village":
        log.debug(f"  Rejected village_in_district wrong head type: {apt['head_type']}")
        return None

    # Normalize commodity names
    if apt["tail_type"] == "Commodity":
        apt["tail"] = normalize_commodity(apt["tail"])
    if apt["head_type"] == "Commodity":
        apt["head"] = normalize_commodity(apt["head"])

    return apt


COMMODITY_MAP = {
    "kelapa sawit": "Sawit", "sawit": "Sawit", "oil palm": "Sawit",
    "karet": "Karet", "rubber": "Karet",
    "padi": "Padi", "beras": "Padi", "rice": "Padi",
    "jagung": "Jagung", "corn": "Jagung",
    "kopi": "Kopi", "kopi arabika": "Kopi Arabika", "kopi robusta": "Kopi Robusta",
    "kakao": "Kakao", "coklat": "Kakao", "cacao": "Kakao",
    "kelapa": "Kelapa", "coconut": "Kelapa", "kelapa dalam": "Kelapa",
    "lada": "Lada", "lada putih": "Lada Putih", "pepper": "Lada",
    "sapi": "Sapi", "sapi potong": "Sapi", "cattle": "Sapi",
    "ikan": "Ikan", "perikanan": "Perikanan", "fish": "Ikan",
    "ubi kayu": "Ubi Kayu", "singkong": "Ubi Kayu", "cassava": "Ubi Kayu",
    "ubi jalar": "Ubi Jalar", "sweet potato": "Ubi Jalar",
    "kacang tanah": "Kacang Tanah", "peanut": "Kacang Tanah",
    "aren": "Aren", "nilam": "Nilam",
}

def normalize_commodity(name: str) -> str:
    key = name.strip().lower()
    return COMMODITY_MAP.get(key, name.strip().title())


# ── Main ──────────────────────────────────────────────────

def _save_output(all_apts: list):
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RAW_APT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_apts, f, ensure_ascii=False, indent=2)


def run(chunk_file: str | Path = None):
    """Jalankan Stage 1: APT Extraction."""
    chunk_file = chunk_file or config.CHUNK_FILE

    log.info(f"Loading chunks dari: {chunk_file}")
    with open(chunk_file, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    log.info(f"Total chunks: {len(chunks)}")

    cache = load_cache()
    cache_hits = sum(1 for c in chunks
                     if make_cache_key(c.get("doc_id",""), c.get("text","")) in cache)
    log.info(f"Cache hits: {cache_hits}/{len(chunks)} chunk sudah tersimpan, "
             f"{len(chunks)-cache_hits} chunk akan dipanggil Gemini")

    all_apts = []
    total_new_apts = 0

    for i, chunk in enumerate(chunks):
        doc_id = chunk.get("doc_id", "?")
        key = make_cache_key(doc_id, chunk.get("text", ""))
        from_cache = key in cache

        apts = extract_chunk(chunk, cache)
        all_apts.extend(apts)

        status = "CACHE" if from_cache else f"GEMINI → {len(apts)} APTs"
        if not from_cache:
            total_new_apts += len(apts)
        log.info(f"[{i+1:3d}/{len(chunks)}] doc={str(doc_id)[:20]:<20} {status} "
                 f"| total: {len(all_apts)}")

        # Save cache + output setiap chunk — fully interrupt-safe
        if not from_cache:
            save_cache(cache)
            _save_output(all_apts)

    save_cache(cache)
    _save_output(all_apts)
    log.info(f"")
    log.info(f"=== STAGE 1 SELESAI ===")
    log.info(f"  Total APTs      : {len(all_apts)}")
    log.info(f"  APTs baru       : {total_new_apts}")
    log.info(f"  Dari cache      : {len(all_apts) - total_new_apts}")
    log.info(f"  Output file     : {config.RAW_APT_FILE}")
    log.info(f"  Cache file      : {config.CACHE_DIR / 'extraction_cache.json'}")

    # Quick stats
    from collections import Counter
    rel_counts = Counter(a["relation"] for a in all_apts)
    type_counts = Counter(a["head_type"] for a in all_apts)
    log.info(f"Relation distribution: {dict(rel_counts.most_common(10))}")
    log.info(f"Head type distribution: {dict(type_counts.most_common(10))}")

    return all_apts


if __name__ == "__main__":
    run()
