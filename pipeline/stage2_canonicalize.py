"""
QAKGR v2 — Stage 2: Entity Canonicalization
=============================================
Menggabungkan entitas yang secara semantik sama tapi ditulis berbeda.
Contoh: "KT Batu Betumpang" = "Kawasan Transmigrasi Betumpang"

Strategi hierarkis:
  1. Exact match (lowercase)
  2. Commodity map (built-in)
  3. Fuzzy string matching (per entity type)
  4. LLM-based grouping (untuk ambiguous cases)

Output: stage2_canonical_apts.json, stage2_entity_registry.json
"""

import json
import logging
import re
from collections import defaultdict
from pathlib import Path

from thefuzz import fuzz, process as fuzz_process

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [S2] %(message)s")
log = logging.getLogger(__name__)

# ── Optional LLM for hard cases (new SDK: google-genai) ──
try:
    from google import genai as _genai
    from google.genai import types as _genai_types
    _llm_client = _genai.Client(api_key=config.GEMINI_API_KEY)
    LLM_AVAILABLE = True
except Exception:
    _llm_client = None
    _genai_types = None
    LLM_AVAILABLE = False
    log.warning("Gemini not available; using fuzzy-only canonicalization")


# ── Built-in canonical forms ──────────────────────────────

# Prefix normalization for TransmigrationArea
KT_PREFIXES = [
    "kawasan transmigrasi", "kt ", "kt. ", "kws. trans. ",
    "kws trans ", "kawasan trans ",
]

def normalize_kt_name(name: str) -> str:
    """Normalize TransmigrationArea name ke bentuk 'KT Xxx'."""
    low = name.strip().lower()
    for prefix in KT_PREFIXES:
        if low.startswith(prefix):
            core = name.strip()[len(prefix):].strip()
            return f"KT {core.title()}"
    if not low.startswith("kt "):
        return f"KT {name.strip().title()}"
    return name.strip()


def normalize_admin_region(name: str) -> str:
    """Normalize AdministrativeRegion name."""
    name = name.strip()
    # Standardize prefix
    name = re.sub(r"^Prov\.?\s*", "Provinsi ", name)
    name = re.sub(r"^Kab\.?\s*", "Kabupaten ", name)
    name = re.sub(r"^Kec\.?\s*", "Kecamatan ", name)
    return name.strip().title()


def normalize_village(name: str) -> str:
    """Normalize Village name."""
    name = name.strip()
    if not re.match(r"^(Desa|Nagari|Kelurahan)\s", name, re.I):
        name = f"Desa {name}"
    return name.strip().title()


def normalize_regulation(name: str) -> str:
    """Normalize Regulation name."""
    name = name.strip()
    # Standardize numbering: No. → No., Nomor → No.
    name = re.sub(r"Nomor\s+", "No. ", name)
    name = re.sub(r"No\s+", "No. ", name)
    return name


# ── Canonicalization engine ───────────────────────────────

class EntityCanonicalizer:
    def __init__(self):
        self.registry: dict[str, dict] = {}   # canonical_name → {type, aliases}
        self.mapping: dict[str, str] = {}      # raw_name_lower → canonical_name
        self.type_groups: dict[str, list] = defaultdict(list)

    def _normalize_by_type(self, name: str, etype: str) -> str:
        if etype == "TransmigrationArea":
            return normalize_kt_name(name)
        elif etype == "AdministrativeRegion":
            return normalize_admin_region(name)
        elif etype == "Village":
            return normalize_village(name)
        elif etype == "Regulation":
            return normalize_regulation(name)
        elif etype == "Commodity":
            from stage1_extract import normalize_commodity
            return normalize_commodity(name)
        return name.strip().title()

    def resolve(self, name: str, etype: str) -> str:
        """Resolve entity name ke canonical form."""
        # Step 1: Type-specific normalization
        normalized = self._normalize_by_type(name, etype)
        key = normalized.lower()

        # Step 2: Check existing mapping
        if key in self.mapping:
            return self.mapping[key]

        # Step 3: Fuzzy match against existing entries of same type
        candidates = [
            (cname, info)
            for cname, info in self.registry.items()
            if info["type"] == etype
        ]
        if candidates:
            names = [c[0] for c in candidates]
            match, score = fuzz_process.extractOne(
                normalized, names, scorer=fuzz.token_sort_ratio
            )
            if score >= config.CANON_FUZZY_THRESH:
                self.mapping[key] = match
                self.registry[match]["aliases"].add(normalized)
                return match

        # Step 4: Register as new entity
        self.registry[normalized] = {
            "type": etype,
            "aliases": {name.strip(), normalized},
        }
        self.mapping[key] = normalized
        return normalized

    def canonicalize_apts(self, apts: list[dict]) -> list[dict]:
        """Canonicalize all entities in APT list."""
        result = []
        seen_edges = set()

        for apt in apts:
            h = self.resolve(apt["head"], apt["head_type"])
            t = self.resolve(apt["tail"], apt["tail_type"])

            # Update APT
            apt["head_original"] = apt["head"]
            apt["tail_original"] = apt["tail"]
            apt["head"] = h
            apt["tail"] = t

            # Deduplicate edges (same h, r, t)
            edge_key = (h, apt["relation"], t)
            if edge_key in seen_edges:
                # Merge qualifiers: keep higher confidence version
                # For now, skip duplicate
                continue
            seen_edges.add(edge_key)

            # Reject self-loops that aren't intentional
            if h == t and apt["relation"] not in (
                "has_profile", "has_facility_count"
            ):
                continue

            result.append(apt)

        return result

    def llm_group_entities(self, entities: list[str], etype: str) -> dict:
        """Use LLM to group ambiguous entity names."""
        if not LLM_AVAILABLE or len(entities) < 2:
            return {}

        prompt = f"""Kelompokkan nama-nama entitas berikut yang merujuk ke hal yang sama.
Tipe entitas: {etype}

Nama-nama:
{json.dumps(entities, ensure_ascii=False)}

Keluarkan JSON object dimana key = nama canonical, value = list of aliases.
Jika nama sudah unik, masukkan sebagai key dengan list berisi dirinya sendiri.
Keluarkan JSON saja, tanpa teks lain."""

        try:
            response = _llm_client.models.generate_content(
                model=config.GEMINI_MODEL,
                contents=prompt,
                config=_genai_types.GenerateContentConfig(
                    temperature=0, max_output_tokens=4096,
                    response_mime_type="application/json",
                    thinking_config=_genai_types.ThinkingConfig(thinking_budget=0),
                ),
            )
            raw = response.text.strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            groups = json.loads(raw)
            return groups
        except Exception as e:
            log.warning(f"LLM grouping failed for {etype}: {e}")
            return {}

    def run_llm_pass(self, apts: list[dict]):
        """Optional LLM pass for hard canonicalization cases."""
        # Collect all entities by type
        type_entities = defaultdict(set)
        for apt in apts:
            type_entities[apt["head_type"]].add(apt["head"])
            type_entities[apt["tail_type"]].add(apt["tail"])

        for etype in ["TransmigrationArea", "Commodity", "AdministrativeRegion"]:
            entities = sorted(type_entities.get(etype, []))
            if len(entities) < 2:
                continue

            log.info(f"LLM canonicalization for {etype}: {len(entities)} entities")

            # Process in batches
            for i in range(0, len(entities), config.CANON_BATCH_SIZE):
                batch = entities[i:i + config.CANON_BATCH_SIZE]
                if len(batch) < 2:
                    continue

                groups = self.llm_group_entities(batch, etype)
                for canonical, aliases in groups.items():
                    canonical = self._normalize_by_type(canonical, etype)
                    if canonical not in self.registry:
                        self.registry[canonical] = {
                            "type": etype, "aliases": set()
                        }
                    for alias in aliases:
                        norm_alias = self._normalize_by_type(alias, etype)
                        self.mapping[norm_alias.lower()] = canonical
                        self.registry[canonical]["aliases"].add(norm_alias)

    def export_registry(self) -> dict:
        """Export registry as JSON-serializable dict."""
        return {
            name: {
                "type": info["type"],
                "aliases": sorted(info["aliases"]),
            }
            for name, info in self.registry.items()
        }


# ── Main ──────────────────────────────────────────────────

def run(input_file: str | Path = None):
    """Jalankan Stage 2: Entity Canonicalization."""
    input_file = input_file or config.RAW_APT_FILE

    log.info(f"Loading raw APTs from {input_file}")
    with open(input_file, "r", encoding="utf-8") as f:
        raw_apts = json.load(f)
    log.info(f"Loaded {len(raw_apts)} raw APTs")

    canon = EntityCanonicalizer()

    # Optional: LLM pass first for hard cases
    if LLM_AVAILABLE:
        canon.run_llm_pass(raw_apts)

    # Canonicalize all APTs
    canonical_apts = canon.canonicalize_apts(raw_apts)

    # Save outputs
    with open(config.CANONICAL_APT_FILE, "w", encoding="utf-8") as f:
        json.dump(canonical_apts, f, ensure_ascii=False, indent=2)

    registry = canon.export_registry()
    with open(config.ENTITY_REGISTRY, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)

    log.info(f"Stage 2 complete: {len(canonical_apts)} canonical APTs")
    log.info(f"  Entity registry: {len(registry)} unique entities")

    # Stats
    from collections import Counter
    type_counts = Counter(v["type"] for v in registry.values())
    log.info(f"  Entity type distribution: {dict(type_counts)}")

    return canonical_apts, registry


if __name__ == "__main__":
    run()
