"""
QAKGR v2 — Stage 4: QAKGR Reasoning Engine
=============================================
Komponen inti:
  1. QueryParser      — parse query → entities, constraints, operators
  2. MDQW             — multi-dimensional qualifier-aware edge scoring
  3. QCMHBS           — constraint-aware multi-hop beam search
  4. PathVerbalizer    — evidence paths → natural language
  5. AnswerSynthesizer — LLM generates answer from evidence

Ini adalah GRAPH REASONER — semua reasoning di sini.
LLM hanya untuk language realization (step 5).
"""

import json
import re
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import networkx as nx
from sentence_transformers import SentenceTransformer

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [S4] %(message)s")
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# 1. QUERY PARSER
# ═══════════════════════════════════════════════════════════

@dataclass
class ParsedConstraint:
    """Satu constraint yang diekstrak dari query."""
    field: str            # qualifier key (e.g., "productivity_ton_ha", "status")
    operator: str         # ">", "<", "==", "argmax", "argmin", "mean", etc.
    value: object = None  # threshold value; None for argmax/argmin
    reference: str = None # dynamic reference (e.g., "kawasan mandiri di Kalimantan")
    hop_level: int = -1   # which hop this constraint applies to (-1 = any)


@dataclass
class ParsedQuery:
    """Hasil parsing query."""
    raw_text: str
    seed_entities: list[str] = field(default_factory=list)
    target_types: list[str] = field(default_factory=list)
    constraints: list[ParsedConstraint] = field(default_factory=list)
    adjective_ops: list[tuple[str, str]] = field(default_factory=list)
    query_embedding: np.ndarray = None
    reference_subqueries: list[str] = field(default_factory=list)
    count_intent: str = ""   # "village" if counting desa/villages


class QueryParser:
    """Parse natural language query → structured constraints."""

    def __init__(self, graph: nx.MultiDiGraph, embedder: SentenceTransformer):
        self.G = graph
        self.embedder = embedder
        self.all_entities = {n: d.get("entity_type", "")
                            for n, d in graph.nodes(data=True)}

    def parse(self, query: str) -> ParsedQuery:
        pq = ParsedQuery(raw_text=query)

        # Step 1: Detect adjective operators
        pq.adjective_ops = self._extract_adjective_ops(query)

        # Step 2: Extract seed entities (entities mentioned in query)
        pq.seed_entities = self._extract_entities(query)

        # Step 3: Detect target entity types
        pq.target_types = self._detect_target_types(query)

        # Step 4: Extract qualifier constraints
        pq.constraints = self._extract_constraints(query, pq.adjective_ops)

        # Step 5: Detect reference subqueries (for cross-subgraph)
        pq.reference_subqueries = self._extract_references(query)

        # Step 6: Detect village count intent ("berapa desa", "total desa")
        q_lower = query.lower()
        _village_triggers = ["total desa", "berapa desa", "jumlah desa",
                              "banyak desa", "berapa jumlah desa"]
        if any(t in q_lower for t in _village_triggers):
            pq.count_intent = "village"

        # Step 7: Compute query embedding
        pq.query_embedding = self.embedder.encode(query, normalize_embeddings=True)

        return pq

    def _extract_adjective_ops(self, query: str) -> list[tuple[str, str]]:
        """Deteksi adjective operators dalam query."""
        found = []
        q_lower = query.lower()
        # Sort by length descending so longer phrases match first
        for phrase, op in sorted(config.ADJECTIVE_OPERATORS.items(),
                                 key=lambda x: -len(x[0])):
            if phrase in q_lower:
                found.append((phrase, op))
                # Remove matched phrase to avoid double-matching
                q_lower = q_lower.replace(phrase, " ", 1)
        return found

    def _extract_entities(self, query: str) -> list[str]:
        """Temukan entitas graph yang disebut di query."""
        found = []
        q_lower = query.lower()
        # Sort by name length descending for longest match first
        for entity, etype in sorted(self.all_entities.items(),
                                     key=lambda x: -len(x[0])):
            if entity.lower() in q_lower:
                found.append(entity)
        return found

    def _detect_target_types(self, query: str) -> list[str]:
        """Deteksi tipe entitas yang menjadi target jawaban."""
        q_lower = query.lower()
        targets = []
        type_triggers = {
            "TransmigrationArea": ["kawasan", "transmigrasi", "kt "],
            "Village": ["desa", "nagari", "kelurahan"],
            "Commodity": ["komoditas", "produksi", "produktivitas"],
            "AdministrativeRegion": ["provinsi", "kabupaten", "kecamatan", "wilayah"],
        }
        for etype, triggers in type_triggers.items():
            if any(t in q_lower for t in triggers):
                targets.append(etype)
        return targets or ["TransmigrationArea"]  # default

    def _extract_constraints(self, query: str,
                              adj_ops: list[tuple[str, str]]) -> list[ParsedConstraint]:
        """Ekstrak qualifier constraints dari query."""
        constraints = []
        q_lower = query.lower()

        # Status constraints
        for status in config.STATUS_VALUES:
            if status in q_lower:
                constraints.append(ParsedConstraint(
                    field="status", operator="==", value=status
                ))

        # Numeric threshold patterns: "> X ton/ha", "di atas X"
        num_patterns = [
            (r"(?:lebih dari|di atas|melebihi|>)\s*([\d.,]+)\s*(ton/ha|ton|km|ha|jiwa|persen|%|menit|jam)",
             ">"),
            (r"(?:kurang dari|di bawah|<|dalam waktu(?:\s+kurang dari)?)\s*([\d.,]+)\s*(ton/ha|ton|km|ha|jiwa|persen|%|menit|jam)",
             "<"),
            (r"([\d.,]+)\s*(ton/ha|ton|km|ha|jiwa|menit|jam)\s*(?:atau lebih|ke atas)",
             ">="),
        ]

        unit_to_field = {
            "ton/ha": "productivity_ton_ha",
            "ton": "total_ton_year",
            "km": "distance_km",
            "ha": "luas_ha",
            "hektare": "luas_ha",
            "jiwa": "penduduk_jiwa",
            "menit": "travel_time_minutes",
            "jam": "travel_time_minutes",
            "persen": "percentage",
            "%": "percentage",
        }

        for pattern, op in num_patterns:
            matches = re.findall(pattern, q_lower)
            for val_str, unit in matches:
                val = float(val_str.replace(",", "."))
                # Convert jam → menit so travel_time_minutes is always in minutes
                if unit == "jam":
                    val = val * 60
                field_name = unit_to_field.get(unit, "quantitative_value")
                constraints.append(ParsedConstraint(
                    field=field_name, operator=op, value=val
                ))

        # Adjective-based constraints
        for phrase, op in adj_ops:
            if op in ("argmax", "argmin"):
                # Detect which field the superlative applies to
                field_name = self._detect_superlative_field(query, phrase)
                constraints.append(ParsedConstraint(
                    field=field_name, operator=op
                ))
            elif op == "mean":
                # "rata-rata kawasan X" → reference subquery
                pass  # handled in reference extraction

        # Geographic constraints
        geo_patterns = [
            (r"di\s+(sumatera|kalimantan|sulawesi|papua|jawa|maluku|bali|nusa tenggara)",
             "geographic_scope"),
        ]
        for pattern, field_name in geo_patterns:
            match = re.search(pattern, q_lower)
            if match:
                constraints.append(ParsedConstraint(
                    field=field_name, operator="contains",
                    value=match.group(1).title()
                ))

        # Commodity constraints
        commodity_names = ["sawit", "karet", "padi", "jagung", "kopi",
                           "kakao", "kelapa", "lada", "sapi", "ikan"]
        for comm in commodity_names:
            if comm in q_lower:
                constraints.append(ParsedConstraint(
                    field="commodity", operator="==",
                    value=comm.title()
                ))

        return constraints

    def _detect_superlative_field(self, query: str, phrase: str) -> str:
        """Deteksi field yang dimaksud oleh superlative."""
        q_lower = query.lower()
        context = q_lower[max(0, q_lower.index(phrase) - 50):
                          q_lower.index(phrase) + 50]

        field_triggers = {
            "productivity_ton_ha": ["produktivitas", "produksi", "ton/ha"],
            "ipkt_value": ["ipkt", "indeks"],
            "distance_km": ["jarak", "akses", "km"],
            "luas_ha": ["luas", "hektare", "ha"],
            "penduduk_jiwa": ["penduduk", "jiwa", "populasi"],
            "pendapatan_per_kapita": ["pendapatan", "income", "kapita"],
            "count": ["jumlah", "banyak", "fasilitas"],
        }

        for field_name, triggers in field_triggers.items():
            if any(t in context for t in triggers):
                return field_name
        return "quantitative_value"

    def _extract_references(self, query: str) -> list[str]:
        """Ekstrak reference subqueries (untuk dynamic threshold)."""
        refs = []
        patterns = [
            r"rata-rata\s+(kawasan\s+\w+(?:\s+di\s+\w+)?)",
            r"dibanding(?:kan)?\s+(?:dengan\s+)?(kawasan\s+\w+(?:\s+di\s+\w+)?)",
            r"melebihi\s+(kawasan\s+\w+(?:\s+di\s+\w+)?)",
        ]
        for pattern in patterns:
            matches = re.findall(pattern, query.lower())
            refs.extend(matches)
        return refs


# ═══════════════════════════════════════════════════════════
# 2. MDQW — Multi-Dimensional Qualifier Weighting
# ═══════════════════════════════════════════════════════════

class MDQW:
    """Compute query-dependent edge relevance score."""

    def __init__(self, alpha=None, beta=None, gamma=None, delta=None):
        self.alpha = alpha or config.MDQW_ALPHA
        self.beta  = beta  or config.MDQW_BETA
        self.gamma = gamma or config.MDQW_GAMMA
        self.delta = delta or config.MDQW_DELTA

    def score(self, edge_data: dict, query_embedding: np.ndarray) -> float:
        """
        Hitung MDQW score untuk satu edge.

        w(e,q) = α·w_int + β·w_quant + γ·w_sem + δ·w_conf
        """
        w_int  = float(edge_data.get("w_int", 0.0))
        w_quant = float(edge_data.get("w_quant", 0.0))
        w_conf = float(edge_data.get("w_conf", 0.5))

        # Semantic relevance (cosine similarity)
        edge_emb = edge_data.get("edge_embedding")
        if edge_emb is not None and query_embedding is not None:
            edge_emb = np.array(edge_emb)
            w_sem = float(np.dot(query_embedding, edge_emb))
            w_sem = max(0.0, w_sem)  # clamp negative similarities
        else:
            w_sem = 0.0

        score = (self.alpha * w_int +
                 self.beta  * w_quant +
                 self.gamma * w_sem +
                 self.delta * w_conf)

        return score

    def score_vector(self, edge_data: dict, query_embedding: np.ndarray) -> dict:
        """Return full MDQW vector for diagnostics."""
        w_int  = float(edge_data.get("w_int", 0.0))
        w_quant = float(edge_data.get("w_quant", 0.0))
        w_conf = float(edge_data.get("w_conf", 0.5))

        edge_emb = edge_data.get("edge_embedding")
        if edge_emb is not None and query_embedding is not None:
            w_sem = float(np.dot(query_embedding, np.array(edge_emb)))
            w_sem = max(0.0, w_sem)
        else:
            w_sem = 0.0

        return {"w_int": w_int, "w_quant": w_quant,
                "w_sem": w_sem, "w_conf": w_conf}


# ═══════════════════════════════════════════════════════════
# 3. QCMHBS — Qualifier-Constrained Multi-Hop Beam Search
# ═══════════════════════════════════════════════════════════

@dataclass
class BeamPath:
    """Satu path dalam beam search."""
    nodes: list[str]
    edges: list[dict]           # edge data per hop
    relations: list[str]
    score: float = 0.0
    qualifier_signature: dict = field(default_factory=dict)

    @property
    def last_node(self) -> str:
        return self.nodes[-1]

    @property
    def length(self) -> int:
        return len(self.edges)

    def contains_node(self, node: str) -> bool:
        return node in self.nodes


class QCMHBS:
    """
    Qualifier-Constrained Multi-Hop Beam Search.
    
    Tiga mekanisme utama:
      EQP  — Early Qualifier Pruning: eliminate edges violating constraints
      PCT  — Progressive Constraint Tightening: stricter thresholds per hop
      QDR  — Qualifier Diversity Re-ranking: penalize homogeneous beams
    """

    def __init__(self, graph: nx.MultiDiGraph, mdqw: MDQW, embedder: SentenceTransformer):
        self.G = graph
        self.mdqw = mdqw
        self.embedder = embedder

    def search(self, parsed_query: ParsedQuery) -> list[BeamPath]:
        """Jalankan QCMHBS dari seed entities."""
        # Step 0: Resolve reference subqueries (for Level 4 queries)
        dynamic_thresholds = self._resolve_references(parsed_query)

        # Step 1: Initialize beam dari seed entities
        seed_nodes = self._find_seed_nodes(parsed_query)
        if not seed_nodes:
            log.warning("No seed nodes found for query")
            return []

        beam = []
        for node in seed_nodes:
            beam.append(BeamPath(nodes=[node], edges=[], relations=[]))

        # Step 2: Multi-hop expansion
        for hop in range(config.MAX_HOPS):
            if not beam:
                break

            candidates = []
            # PCT: constraint strictness increases with hop depth
            pct_threshold = config.PCT_BASE + hop * config.PCT_INCREMENT

            for path in beam:
                # Expand from last node
                neighbors = self._get_neighbor_edges(path.last_node)

                for neighbor_node, edge_data, relation in neighbors:
                    # Avoid cycles
                    if path.contains_node(neighbor_node):
                        continue

                    # EQP: Early Qualifier Pruning
                    if not self._passes_eqp(edge_data, parsed_query.constraints,
                                            pct_threshold, dynamic_thresholds):
                        continue

                    # Score edge with MDQW
                    edge_score = self.mdqw.score(
                        edge_data, parsed_query.query_embedding
                    )

                    # Compute path score (multiplicative with decay)
                    if path.edges:
                        new_score = path.score * edge_score * config.DECAY_LAMBDA
                    else:
                        new_score = edge_score

                    # Create new path
                    new_path = BeamPath(
                        nodes=path.nodes + [neighbor_node],
                        edges=path.edges + [edge_data],
                        relations=path.relations + [relation],
                        score=new_score,
                        qualifier_signature=self._merge_qualifier_sig(
                            path.qualifier_signature, edge_data
                        ),
                    )
                    candidates.append(new_path)

            # Beam selection: keep top-B
            candidates.sort(key=lambda p: p.score, reverse=True)
            beam = candidates[:config.BEAM_WIDTH]

            # Early stop if beam is empty or all paths have low score
            if not beam or beam[0].score < config.PATH_SCORE_EPSILON:
                break

        # Step 3: QDR — Qualifier Diversity Re-ranking
        final_paths = self._qdr_rerank(beam)

        return final_paths[:config.TOP_K_PATHS]

    def _find_seed_nodes(self, pq: ParsedQuery) -> list[str]:
        """Temukan starting nodes dari query."""
        seeds = []

        # Use explicitly mentioned entities
        for entity in pq.seed_entities:
            if self.G.has_node(entity):
                seeds.append(entity)

        # If no specific entities, use constraint-based seeds
        if not seeds:
            for constraint in pq.constraints:
                if constraint.field == "status" and constraint.operator == "==":
                    # Find all kawasan with matching status
                    for u, v, data in self.G.edges(data=True):
                        if (data.get("relation") == "has_profile" and
                            data.get("qualifiers", {}).get("status") == constraint.value):
                            seeds.append(u)

                elif constraint.field == "commodity" and constraint.operator == "==":
                    # Find the commodity node, then trace back to kawasan
                    comm_node = constraint.value
                    if self.G.has_node(comm_node):
                        for pred in self.G.predecessors(comm_node):
                            seeds.append(pred)

                elif constraint.field == "geographic_scope":
                    # Find kawasan in geographic region
                    seeds.extend(self._find_nodes_in_region(constraint.value))

        # If still no seeds, use all TransmigrationArea nodes
        if not seeds:
            seeds = [n for n, d in self.G.nodes(data=True)
                     if d.get("entity_type") == "TransmigrationArea"]

        return list(set(seeds))

    def _find_nodes_in_region(self, region_name: str) -> list[str]:
        """Find kawasan in a geographic region via graph traversal."""
        result = []
        for node, data in self.G.nodes(data=True):
            if data.get("entity_type") != "TransmigrationArea":
                continue
            # Check if any outgoing located_in edge leads to region
            for _, target, edata in self.G.out_edges(node, data=True):
                if edata.get("relation") == "located_in":
                    if region_name.lower() in target.lower():
                        result.append(node)
                        break
                    # Check transitive: kabupaten → provinsi
                    for _, prov, edata2 in self.G.out_edges(target, data=True):
                        if (edata2.get("relation") == "located_in" and
                            region_name.lower() in prov.lower()):
                            result.append(node)
                            break
        return result

    def _get_neighbor_edges(self, node: str) -> list[tuple[str, dict, str]]:
        """Get all outgoing AND incoming edges (bidirectional traversal)."""
        neighbors = []

        # Outgoing
        for _, target, data in self.G.out_edges(node, data=True):
            neighbors.append((target, data, data.get("relation", "")))

        # Incoming (reverse traversal for bridge nodes)
        for source, _, data in self.G.in_edges(node, data=True):
            if source != node:  # skip self-loops
                neighbors.append((source, data, f"inv_{data.get('relation', '')}"))

        return neighbors

    def _passes_eqp(self, edge_data: dict, constraints: list[ParsedConstraint],
                     pct_threshold: float, dynamic_thresholds: dict) -> bool:
        """
        Early Qualifier Pruning: does this edge pass all applicable constraints?
        PCT adjusts strictness based on hop depth.
        """
        quals = edge_data.get("qualifiers", {})

        for constraint in constraints:
            # Status constraint
            if constraint.field == "status":
                edge_status = quals.get("status") or quals.get("village_status")
                if edge_status and constraint.operator == "==" and edge_status != constraint.value:
                    # Only prune if this edge is a status-bearing edge
                    if edge_data.get("relation") in ("has_profile", "encompasses_village"):
                        return False

            # Numeric threshold constraints
            elif constraint.field in config.NUMERIC_QUALIFIER_KEYS:
                val = quals.get(constraint.field)
                if val is not None:
                    threshold = constraint.value
                    # Check if dynamic threshold available
                    if constraint.reference and constraint.reference in dynamic_thresholds:
                        threshold = dynamic_thresholds[constraint.reference]

                    if threshold is not None:
                        # Apply PCT: threshold * pct_threshold
                        adjusted = threshold * pct_threshold
                        if constraint.operator == ">" and val <= adjusted:
                            return False
                        elif constraint.operator == "<" and val >= adjusted:
                            return False
                        elif constraint.operator == ">=" and val < adjusted:
                            return False

            # Geographic constraint
            elif constraint.field == "geographic_scope":
                if edge_data.get("relation") == "located_in":
                    target = edge_data.get("tail", "")
                    # This is soft: don't prune non-location edges
                    pass

        return True

    def _resolve_references(self, pq: ParsedQuery) -> dict:
        """
        Resolve dynamic reference subqueries.
        e.g., "rata-rata kawasan mandiri di Kalimantan" → compute mean productivity.
        """
        thresholds = {}

        for ref in pq.reference_subqueries:
            ref_lower = ref.lower()

            # Parse reference: "kawasan {status} di {region}"
            status_match = re.search(r"kawasan\s+(mandiri|berkembang|maju|tertinggal)", ref_lower)
            region_match = re.search(r"di\s+(\w+)", ref_lower)

            if not status_match:
                continue

            target_status = status_match.group(1)
            target_region = region_match.group(1).title() if region_match else None

            # Collect values from matching kawasan
            values = []
            for u, v, data in self.G.edges(data=True):
                if data.get("relation") != "has_profile":
                    continue
                quals = data.get("qualifiers", {})
                if quals.get("status") != target_status:
                    continue

                # Check geographic filter
                if target_region:
                    in_region = False
                    for _, tgt, edata in self.G.out_edges(u, data=True):
                        if edata.get("relation") == "located_in":
                            if target_region.lower() in tgt.lower():
                                in_region = True
                                break
                            for _, prov, ed2 in self.G.out_edges(tgt, data=True):
                                if target_region.lower() in prov.lower():
                                    in_region = True
                                    break
                    if not in_region:
                        continue

                # Collect numeric values from this kawasan's edges
                for _, _, pdata in self.G.out_edges(u, data=True):
                    pquals = pdata.get("qualifiers", {})
                    for key in config.NUMERIC_QUALIFIER_KEYS:
                        val = pquals.get(key)
                        if val is not None:
                            values.append(float(val))

            if values:
                # Check if "rata-rata" in any adjective op
                if any(op == "mean" for _, op in pq.adjective_ops):
                    thresholds[ref] = sum(values) / len(values)
                else:
                    thresholds[ref] = sum(values) / len(values)

            log.info(f"Resolved reference '{ref}' → {thresholds.get(ref, 'N/A')}")

        return thresholds

    def _merge_qualifier_sig(self, existing: dict, edge_data: dict) -> dict:
        """Merge qualifier signatures for QDR diversity check."""
        sig = dict(existing)
        quals = edge_data.get("qualifiers", {})
        for key in ["status", "village_status", "facility_type",
                     "intensity", "commodity"]:
            if quals.get(key):
                sig[key] = quals[key]
        rel = edge_data.get("relation", "")
        sig[f"rel_{len(sig)}"] = rel
        return sig

    def _qdr_rerank(self, paths: list[BeamPath]) -> list[BeamPath]:
        """
        Qualifier Diversity Re-ranking:
        Penalize paths that have too-similar qualifier signatures.
        """
        if len(paths) <= 1:
            return paths

        reranked = []
        for i, path in enumerate(paths):
            penalty = 0.0
            for j, selected in enumerate(reranked):
                overlap = self._qualifier_overlap(
                    path.qualifier_signature, selected.qualifier_signature
                )
                penalty += overlap * config.QDR_PENALTY

            path.score = max(0.0, path.score - penalty)
            reranked.append(path)

        reranked.sort(key=lambda p: p.score, reverse=True)
        return reranked

    def _qualifier_overlap(self, sig_a: dict, sig_b: dict) -> float:
        """Compute overlap between two qualifier signatures."""
        if not sig_a or not sig_b:
            return 0.0
        common_keys = set(sig_a.keys()) & set(sig_b.keys())
        if not common_keys:
            return 0.0
        matches = sum(1 for k in common_keys if sig_a[k] == sig_b[k])
        return matches / max(len(sig_a), len(sig_b))


# ═══════════════════════════════════════════════════════════
# 4. PATH VERBALIZER
# ═══════════════════════════════════════════════════════════

class PathVerbalizer:
    """Convert structured evidence paths → natural language sentences."""

    RELATION_TEMPLATES = {
        "produces": "{head} memproduksi {tail}",
        "located_in": "{head} terletak di {tail}",
        "encompasses_village": "{head} mencakup {tail}",
        "has_profile": "{head} memiliki profil",
        "has_facility_count": "{head} memiliki fasilitas",
        "has_accessibility": "{head} dapat diakses dari {tail}",
        "regulated_by": "{head} diatur oleh {tail}",
        "has_economic_partner": "{head} bermitra dengan {tail}",
        "needs_intervention": "{head} membutuhkan {tail}",
        "village_in_district": "{head} berada di {tail}",
        # Inverse relations
        "inv_produces": "{head} diproduksi oleh {tail}",
        "inv_located_in": "{head} merupakan lokasi dari {tail}",
        "inv_encompasses_village": "{head} merupakan bagian dari {tail}",
    }

    def verbalize_path(self, path: BeamPath, mdqw: "MDQW | None" = None,
                        query_embedding=None) -> str:
        """Verbalize satu path menjadi evidence string.

        Each head-relation-tail-qualifiers tuple is annotated with its MDQW
        composite score when ``mdqw``/``query_embedding`` are provided
        (Section 3.4: evidence rendered as tuples with their MDQW scores).
        """
        sentences = []
        for i, (edge_data, relation) in enumerate(zip(path.edges, path.relations)):
            head = path.nodes[i]
            tail = path.nodes[i + 1]

            # Base sentence from template
            template = self.RELATION_TEMPLATES.get(
                relation,
                f"{{head}} {relation.replace('_', ' ')} {{tail}}"
            )
            sentence = template.format(head=head, tail=tail)

            # Add qualifier details
            quals = edge_data.get("qualifiers", {})
            qual_parts = []

            for key, val in quals.items():
                if key in ("w_int_llm", "confidence", "w_int", "w_quant", "w_conf"):
                    continue
                if val is None:
                    continue
                if key == "productivity_ton_ha":
                    qual_parts.append(f"produktivitas {val} ton/ha")
                elif key == "total_ton_year":
                    qual_parts.append(f"total {val} ton/tahun")
                elif key == "distance_km":
                    qual_parts.append(f"jarak {val} km")
                elif key == "travel_time_minutes":
                    qual_parts.append(f"waktu tempuh {val} menit")
                elif key == "status" or key == "village_status":
                    qual_parts.append(f"berstatus {val}")
                elif key == "ipkt_value":
                    qual_parts.append(f"IPKT {val}")
                elif key == "count":
                    ftype = quals.get("facility_type", "unit")
                    qual_parts.append(f"{val} {ftype}")
                elif key == "intensity":
                    qual_parts.append(f"intensitas {val}")
                elif key == "luas_ha":
                    qual_parts.append(f"luas {val} hektare")
                elif key == "penduduk_jiwa":
                    qual_parts.append(f"penduduk {val} jiwa")
                elif key == "pendapatan_per_kapita":
                    qual_parts.append(f"pendapatan Rp {val}/bulan")

            if qual_parts:
                sentence += f" ({', '.join(qual_parts)})"

            if mdqw is not None:
                edge_score = mdqw.score(edge_data, query_embedding)
                sentence += f" [MDQW={edge_score:.3f}]"

            sentences.append(sentence)

        return ". ".join(sentences) + "."

    def verbalize_all(self, paths: list[BeamPath], mdqw: "MDQW | None" = None,
                       query_embedding=None) -> str:
        """Verbalize semua paths menjadi evidence context, satu blok per path
        (dengan skor path keseluruhan bila tersedia)."""
        evidence_parts = []
        for i, path in enumerate(paths):
            text = self.verbalize_path(path, mdqw=mdqw, query_embedding=query_embedding)
            header = f"[Evidence {i+1} | path_score={path.score:.3f}]"
            evidence_parts.append(f"{header} {text}")
        return "\n".join(evidence_parts)


# ═══════════════════════════════════════════════════════════
# 5. ANSWER SYNTHESIZER
# ═══════════════════════════════════════════════════════════

class AnswerSynthesizer:
    """Generate final answer using LLM as language realizer ONLY."""

    SYSTEM_PROMPT = """Kamu adalah asisten yang menjawab pertanyaan HANYA berdasarkan evidence
yang diberikan. ATURAN KETAT:
1. JANGAN menambah informasi di luar evidence
2. JANGAN melakukan reasoning tambahan
3. Jika evidence tidak cukup, jawab: "Informasi tidak tersedia dalam knowledge graph."
4. Jawab dalam bahasa Indonesia yang natural dan ringkas
5. Sebutkan sumber data (nama kawasan, nilai spesifik) dari evidence
6. Untuk pertanyaan komparatif, bandingkan nilai spesifik dari evidence"""

    def __init__(self):
        import gemini_llm as _gemini_llm
        self._llm = _gemini_llm

    def synthesize(self, query: str, evidence: str,
                    parsed_query: ParsedQuery) -> dict:
        """Generate answer from evidence using the configured Gemini wrapper."""
        prompt = f"""{self.SYSTEM_PROMPT}

PERTANYAAN: {query}

EVIDENCE DARI KNOWLEDGE GRAPH:
{evidence}

CONSTRAINTS YANG TERDETEKSI:
{self._format_constraints(parsed_query)}

Berdasarkan HANYA evidence di atas, jawab pertanyaan tersebut."""

        synthesis_error = None
        answer = None
        try:
            answer = self._llm.generate(prompt)
            if not answer:
                synthesis_error = "Gemini wrapper returned an empty answer."
        except Exception as e:
            synthesis_error = str(e)

        return {
            "query": query,
            "answer": answer or "",
            "evidence": evidence,
            "synthesis_error": synthesis_error,
            "constraints": [
                {"field": c.field, "operator": c.operator, "value": c.value}
                for c in parsed_query.constraints
            ],
            "adjective_ops": parsed_query.adjective_ops,
            "seed_entities": parsed_query.seed_entities,
        }

    def _format_constraints(self, pq: ParsedQuery) -> str:
        parts = []
        for c in pq.constraints:
            parts.append(f"  {c.field} {c.operator} {c.value}")
        for phrase, op in pq.adjective_ops:
            parts.append(f"  Adjective: '{phrase}' → {op}")
        return "\n".join(parts) if parts else "  (none)"


# ═══════════════════════════════════════════════════════════
# 6. GRAPH QUERY EXECUTOR — Deterministic reasoning layer
# ═══════════════════════════════════════════════════════════

class GraphQueryExecutor:
    """
    Deterministic qualifier-aware graph query executor.
    Semua reasoning ada di sini — ZERO LLM involvement.

    Query types yang ditangani:
      SUPERLATIVE : argmax/argmin + optional filters (mandiri + tertinggi)
      FILTER      : filter by status/geo/commodity, return matching KTs
      FACTOID     : direct attribute lookup (di mana X? berapa IPKT X?)
      MULTIHOP    : explicit multi-hop chain dengan constraint per hop
      COMPARATIVE : compare qualifier values across multiple KTs
      AGGREGATE   : rata-rata/total across a filtered set of KTs
    """

    def __init__(self, graph: nx.MultiDiGraph):
        self.G = graph

    # ── Internal helpers ──────────────────────────────────────

    def _profile(self, kt: str) -> dict:
        for _, _, e in self.G.out_edges(kt, data=True):
            if e.get("relation") == "has_profile":
                return e.get("qualifiers", {})
        return {}

    def _produces(self, kt: str) -> list[dict]:
        rows = []
        for _, tail, e in self.G.out_edges(kt, data=True):
            if e.get("relation") == "produces":
                # Put qualifiers first so "commodity": tail always wins over any qualifier key
                row = {**e.get("qualifiers", {}), "commodity": tail}
                rows.append(row)
        return rows

    def _located_in(self, kt: str) -> list[str]:
        return [tail for _, tail, e in self.G.out_edges(kt, data=True)
                if e.get("relation") == "located_in"]

    def _villages(self, kt: str) -> list[dict]:
        rows = []
        for _, tail, e in self.G.out_edges(kt, data=True):
            if e.get("relation") == "encompasses_village":
                # Put qualifiers first so "village": tail always wins
                row = {**e.get("qualifiers", {}), "village": tail}
                rows.append(row)
        return rows

    def _all_kts(self) -> list[str]:
        return [n for n, d in self.G.nodes(data=True)
                if d.get("entity_type") == "TransmigrationArea"]

    def _scalar(self, v, default=None):
        if isinstance(v, list):
            nums = [x for x in v if isinstance(x, (int, float))]
            return float(nums[0]) if nums else default
        try:
            return float(v) if v is not None else default
        except (TypeError, ValueError):
            return default

    def _status_match(self, profile: dict, wanted: str) -> bool:
        status = str(profile.get("status", "")).lower()
        return wanted.lower() in status if status else False

    def _geo_match(self, kt: str, region: str) -> bool:
        # Hop 1: KT → Kabupaten/Provinsi
        direct = self._located_in(kt)
        if any(region.lower() in loc.lower() for loc in direct):
            return True
        # Hop 2: KT → Kabupaten → Provinsi (inferred edges)
        for kab in direct:
            if not self.G.has_node(kab):
                continue
            for _, prov, e in self.G.out_edges(kab, data=True):
                if e.get("relation") == "located_in":
                    if region.lower() in prov.lower():
                        return True
        return False

    # ── Query type classifier ─────────────────────────────────

    def _classify(self, pq: ParsedQuery) -> str:
        adj_ops = {op for _, op in pq.adjective_ops}
        has_argop   = bool(adj_ops & {"argmax", "argmin"})
        has_compare = bool(adj_ops & {"mean", "sum"})
        has_status  = any(c.field == "status" for c in pq.constraints)
        has_geo     = any(c.field == "geographic_scope" for c in pq.constraints)
        has_numeric = any(c.field in config.NUMERIC_QUALIFIER_KEYS for c in pq.constraints)
        has_commodity = any(c.field == "commodity" for c in pq.constraints)
        has_travel  = any(c.field == "travel_time_minutes" for c in pq.constraints)

        # Detect specific seed KT (not a broad search)
        seed_kts = [e for e in pq.seed_entities
                    if self.G.has_node(e) and
                    self.G.nodes[e].get("entity_type") == "TransmigrationArea"]
        has_specific_kt = bool(seed_kts)

        q_lower = pq.raw_text.lower()

        # Nearest/farthest destination from a specific KT (argmin/argmax on accessibility)
        if has_specific_kt and has_argop:
            argop_phrases = {phrase for phrase, op in pq.adjective_ops
                             if op in ("argmax", "argmin")}
            dest_phrases = {"paling dekat", "terdekat", "paling jauh", "terjauh",
                            "paling cepat", "tercepat", "paling lambat", "terlambat"}
            if argop_phrases & dest_phrases:
                return "NEAREST_DEST"

        # ── BROADCAST: multi-KT global comparison/aggregation ──────────────────
        # Must be checked BEFORE SUPERLATIVE to intercept multi-criteria queries.
        # Triggers:
        #   a) supply-chain / multi-criteria keywords (paling strategis pemasok, kombinasi)
        #   b) non-KT region seed (Kabupaten/Provinsi) + commodity or desa
        #   c) ranking query among a class of KTs
        _non_kt_non_dest_seeds = [
            e for e in pq.seed_entities
            if self.G.has_node(e)
            and self.G.nodes[e].get("entity_type") not in ("TransmigrationArea",)
            and "KI " not in e and "PKSN" not in e
            and "kawasan industri" not in e.lower()
        ]
        _broadcast_kws = ["pemasok", "supply chain", "gabungan kriteria",
                          "kombinasi kriteria", "multi-kriteria"]
        _has_broadcast_kw  = any(kw in q_lower for kw in _broadcast_kws)
        _has_region_seed   = bool(_non_kt_non_dest_seeds)
        _has_region_query  = _has_region_seed and (
            has_commodity or "desa" in q_lower or "total" in q_lower
        )
        _is_ranking_query  = "peringkat ke" in q_lower or "urutan ke-" in q_lower

        # Ranking queries need BROADCAST even with specific KT (comparison against all)
        # For all other BROADCAST triggers, only fire when NO specific KT is named
        if _is_ranking_query or (not has_specific_kt and (_has_broadcast_kw or _has_region_query)):
            return "BROADCAST"

        # ── COMPOSITE_PROFILE: specific KT + multiple attribute types ──────────
        # Triggers when ONE seed KT is named but the query asks for 2+ attribute types
        # (IPKT + desa, intervention, dual commodities, or KI/PKSN destination).
        if has_specific_kt:
            _ki_dest_seeds = [
                e for e in pq.seed_entities
                if any(prefix in e for prefix in ("KI ", "PKSN", "Kawasan Industri"))
            ]
            _comm_count = sum(1 for c in pq.constraints if c.field == "commodity")
            _composite_trigger = (
                "intervensi" in q_lower
                or _comm_count >= 2
                or ("ipkt" in q_lower and ("desa" in q_lower or "komoditas" in q_lower))
                or bool(_ki_dest_seeds)
            )
            if _composite_trigger:
                return "COMPOSITE_PROFILE"

        if has_argop:
            return "SUPERLATIVE"

        # Village count takes priority over AGGREGATE ("berapa total desa di KT X")
        if has_specific_kt and (has_status or pq.count_intent == "village"):
            return "VILLAGE_COUNT"

        if has_compare:
            return "AGGREGATE"
        # Accessibility: reachable destinations within travel/distance threshold
        if has_specific_kt and has_travel:
            return "ACCESSIBILITY"
        # Direct commodity productivity lookup for a specific KT
        if has_specific_kt and has_commodity:
            return "COMMODITY_PROD"

        # Region TA list: seed entity is a Kabupaten/Provinsi (not a KT), query asks for KT list
        if pq.seed_entities and not seed_kts:
            region_list_triggers = ["kawasan transmigrasi", "kawasan-kawasan",
                                    "daftar kawasan", "sebutkan kawasan", "ada kawasan"]
            if any(t in q_lower for t in region_list_triggers):
                return "REGION_TA_LIST"

        if has_status or has_geo or has_numeric:
            return "FILTER"
        if pq.seed_entities and not pq.constraints and not adj_ops:
            return "FACTOID"
        return "MULTIHOP"

    # ── Main entry point ──────────────────────────────────────

    def execute(self, pq: ParsedQuery) -> dict | None:
        """
        Execute deterministically. Returns structured result or None
        if this executor cannot handle the query (fall back to QCMHBS).
        """
        qtype = self._classify(pq)
        log.info(f"[GQE] Query type: {qtype}")

        if qtype == "COMPOSITE_PROFILE":
            return self._composite_profile(pq)
        if qtype == "BROADCAST":
            return self._broadcast(pq)
        if qtype == "SUPERLATIVE":
            return self._superlative(pq)
        if qtype == "VILLAGE_COUNT":
            return self._village_count(pq)
        if qtype == "ACCESSIBILITY":
            return self._accessibility(pq)
        if qtype == "NEAREST_DEST":
            return self._nearest_dest(pq)
        if qtype == "COMMODITY_PROD":
            return self._commodity_prod(pq)
        if qtype == "REGION_TA_LIST":
            return self._region_ta_list(pq)
        if qtype == "FILTER":
            return self._filter_query(pq)
        if qtype == "FACTOID":
            return self._factoid(pq)
        if qtype == "AGGREGATE":
            return self._aggregate(pq)
        # MULTIHOP: delegate to QCMHBS
        return None

    # ── SUPERLATIVE (argmax / argmin + filters) ───────────────

    def _superlative(self, pq: ParsedQuery) -> dict:
        direction = next((op for _, op in pq.adjective_ops if op in ("argmax", "argmin")), "argmax")

        # What field to optimize?
        argop_field = next(
            (c.field for c in pq.constraints if c.operator == direction),
            None
        )
        if not argop_field:
            # Detect from remaining constraints
            argop_field = next(
                (c.field for c in pq.constraints
                 if c.field in config.NUMERIC_QUALIFIER_KEYS and c.operator in ("argmax", "argmin")),
                "productivity_ton_ha"  # default for commodity queries
            )

        status_c  = next((c for c in pq.constraints if c.field == "status"), None)
        geo_c     = next((c for c in pq.constraints if c.field == "geographic_scope"), None)
        commodity_c = next((c for c in pq.constraints if c.field == "commodity"), None)
        numeric_cs = [c for c in pq.constraints
                      if c.field in config.NUMERIC_QUALIFIER_KEYS
                      and c.operator not in ("argmax", "argmin")]

        # Seed can also be commodity
        seed_commodity = pq.seed_entities[0] if pq.seed_entities else None
        target_comm = commodity_c.value if commodity_c else seed_commodity

        candidates = []
        total_kts = 0

        for kt in self._all_kts():
            total_kts += 1
            profile = self._profile(kt)

            # --- HARD FILTERS ---
            if status_c and not self._status_match(profile, status_c.value):
                continue
            if geo_c and not self._geo_match(kt, geo_c.value):
                continue

            # Numeric threshold filters (NOT argop)
            failed = False
            for nc in numeric_cs:
                # Check profile first, then produces
                v = self._scalar(profile.get(nc.field))
                if v is None:
                    for p in self._produces(kt):
                        v = self._scalar(p.get(nc.field))
                        if v is not None:
                            break
                if v is None:
                    continue
                if nc.operator == ">" and v <= nc.value:
                    failed = True; break
                if nc.operator == "<" and v >= nc.value:
                    failed = True; break
                if nc.operator == ">=" and v < nc.value:
                    failed = True; break
                if nc.operator == "<=" and v > nc.value:
                    failed = True; break
            if failed:
                continue

            # --- GATHER RELEVANT VALUE ---
            if target_comm:
                # argop over produces edge matching commodity
                best_val, best_row = None, None
                for row in self._produces(kt):
                    comm = (row.get("commodity") or "")
                    if target_comm.lower() not in comm.lower():
                        continue
                    v = self._scalar(row.get(argop_field))
                    if v is not None:
                        if best_val is None or (direction == "argmax" and v > best_val) \
                                            or (direction == "argmin" and v < best_val):
                            best_val, best_row = v, row
                if best_val is None:
                    # Has the commodity but no value for argop_field
                    # Still include with val=None if commodity matches
                    has_it = any(target_comm.lower() in (r.get("commodity") or "").lower()
                                 for r in self._produces(kt))
                    if not has_it:
                        continue
                    # Include but mark as unranked
                    best_val = -1 if direction == "argmax" else float("inf")
                    best_row = next((r for r in self._produces(kt)
                                    if target_comm.lower() in (r.get("commodity") or "").lower()), {})

                candidates.append({
                    "kt": kt,
                    "profile": profile,
                    "value": best_val,
                    "field": argop_field,
                    "edge_data": best_row,
                    "commodity": best_row.get("commodity") if best_row else target_comm,
                    "locations": self._located_in(kt),
                })
            else:
                # argop over profile field
                v = self._scalar(profile.get(argop_field))
                if v is None:
                    continue
                candidates.append({
                    "kt": kt,
                    "profile": profile,
                    "value": v,
                    "field": argop_field,
                    "edge_data": {},
                    "commodity": None,
                    "locations": self._located_in(kt),
                })

        # --- RANK ---
        valid = [c for c in candidates if c["value"] is not None and c["value"] >= 0]
        valid.sort(key=lambda x: x["value"], reverse=(direction == "argmax"))
        top_k = valid[:config.TOP_K_PATHS]

        return {
            "query_type":     f"SUPERLATIVE_{direction.upper()}",
            "direction":      direction,
            "optimize_field": argop_field,
            "commodity":      target_comm,
            "status_filter":  status_c.value if status_c else None,
            "geo_filter":     geo_c.value if geo_c else None,
            "total_kts":      total_kts,
            "after_filter":   len(candidates),
            "results":        top_k,
            "winner":         top_k[0] if top_k else None,
        }

    # ── FILTER (equality / range, no argop) ──────────────────

    def _filter_query(self, pq: ParsedQuery) -> dict:
        status_c  = next((c for c in pq.constraints if c.field == "status"), None)
        geo_c     = next((c for c in pq.constraints if c.field == "geographic_scope"), None)
        comm_c    = next((c for c in pq.constraints if c.field == "commodity"), None)
        numeric_cs = [c for c in pq.constraints
                      if c.field in config.NUMERIC_QUALIFIER_KEYS
                      and c.operator not in ("argmax", "argmin")]

        matching = []
        for kt in self._all_kts():
            profile = self._profile(kt)

            if status_c and not self._status_match(profile, status_c.value):
                continue
            if geo_c and not self._geo_match(kt, geo_c.value):
                continue
            if comm_c:
                target = (comm_c.value or "").lower()
                if not any(target in (r.get("commodity") or "").lower() for r in self._produces(kt)):
                    continue

            failed = False
            for nc in numeric_cs:
                v = self._scalar(profile.get(nc.field))
                if v is None:
                    continue
                if nc.operator == ">" and v <= nc.value:
                    failed = True; break
                if nc.operator == "<" and v >= nc.value:
                    failed = True; break
            if failed:
                continue

            matching.append({
                "kt": kt,
                "profile": profile,
                "locations": self._located_in(kt),
                "commodities": [r.get("commodity") for r in self._produces(kt)],
            })

        return {
            "query_type":     "FILTER",
            "status_filter":  status_c.value if status_c else None,
            "geo_filter":     geo_c.value if geo_c else None,
            "commodity_filter": comm_c.value if comm_c else None,
            "total_matching": len(matching),
            "results":        matching[:10],
            "winner":         None,
        }

    # ── FACTOID (direct lookup) ───────────────────────────────

    def _factoid(self, pq: ParsedQuery) -> dict:
        results = []
        for seed in pq.seed_entities:
            if not self.G.has_node(seed):
                continue
            node_type = self.G.nodes[seed].get("entity_type", "unknown")
            profile = self._profile(seed) if node_type == "TransmigrationArea" else {}
            produces = self._produces(seed) if node_type == "TransmigrationArea" else []
            locations = self._located_in(seed)
            villages  = self._villages(seed) if node_type == "TransmigrationArea" else []

            results.append({
                "kt": seed,
                "node_type": node_type,
                "profile": profile,
                "produces": produces,
                "locations": locations,
                "villages": villages[:5],
            })

        return {
            "query_type": "FACTOID",
            "results": results,
            "winner": None,
        }

    # ── AGGREGATE (mean / sum over a filtered set) ────────────

    def _aggregate(self, pq: ParsedQuery) -> dict:
        # Reuse filter to get matching set
        base = self._filter_query(pq)
        matching = base["results"]

        # Find which field to aggregate
        agg_op = next((op for _, op in pq.adjective_ops if op in ("mean", "sum")), "mean")
        num_c  = next((c for c in pq.constraints if c.field in config.NUMERIC_QUALIFIER_KEYS), None)
        agg_field = num_c.field if num_c else "ipkt_value"

        values = []
        for row in matching:
            v = self._scalar(row["profile"].get(agg_field))
            if v is not None:
                values.append(v)

        result_val = None
        if values:
            if agg_op == "mean":
                result_val = sum(values) / len(values)
            elif agg_op == "sum":
                result_val = sum(values)

        return {
            "query_type": f"AGGREGATE_{agg_op.upper()}",
            "agg_field":   agg_field,
            "n_samples":   len(values),
            "result":      result_val,
            "status_filter": base.get("status_filter"),
            "geo_filter":    base.get("geo_filter"),
            "results":     matching[:5],
            "winner":      None,
        }

    # ── VILLAGE_COUNT (count desa with status within a specific KT) ──────────

    def _village_count(self, pq: ParsedQuery) -> dict:
        """Count villages with specified village_status inside a specific KT."""
        status_c = next((c for c in pq.constraints if c.field == "status"), None)
        target_status = status_c.value if status_c else None

        results = []
        for kt in pq.seed_entities:
            if not (self.G.has_node(kt) and
                    self.G.nodes[kt].get("entity_type") == "TransmigrationArea"):
                continue

            all_villages = self._villages(kt)
            if target_status:
                matching = [v for v in all_villages
                            if str(v.get("village_status", "")).lower() == target_status.lower()]
            else:
                matching = all_villages

            # Count by status
            from collections import Counter
            status_counts = Counter(
                str(v.get("village_status", "unknown")).lower()
                for v in all_villages
            )

            results.append({
                "kt": kt,
                "total_villages": len(all_villages),
                "target_status": target_status,
                "count_matching": len(matching),
                "status_breakdown": dict(status_counts),
                "matching_villages": [v["village"] for v in matching[:10]],
            })

        winner = results[0] if results else None
        return {
            "query_type":    "VILLAGE_COUNT",
            "target_status": target_status,
            "results":       results,
            "winner":        winner,
        }

    # ── ACCESSIBILITY (destinations reachable within travel/distance) ─────────

    def _accessibility(self, pq: ParsedQuery) -> dict:
        """Find destinations reachable from a specific KT within travel/distance threshold."""
        travel_c  = next((c for c in pq.constraints if c.field == "travel_time_minutes"), None)
        dist_c    = next((c for c in pq.constraints if c.field == "distance_km"), None)

        results = []
        for kt in pq.seed_entities:
            if not (self.G.has_node(kt) and
                    self.G.nodes[kt].get("entity_type") == "TransmigrationArea"):
                continue

            reachable = []
            for _, dest, edata in self.G.out_edges(kt, data=True):
                if edata.get("relation") != "has_accessibility":
                    continue
                quals = edata.get("qualifiers", {})

                # Check travel_time constraint (value is always in minutes after parser conversion)
                if travel_c:
                    tt = self._scalar(quals.get("travel_time_minutes"))
                    if tt is not None:
                        val = travel_c.value
                        if travel_c.operator == "<" and tt >= val:
                            continue
                        if travel_c.operator == ">" and tt <= val:
                            continue

                # Check distance constraint
                if dist_c:
                    d = self._scalar(quals.get("distance_km"))
                    if d is not None and dist_c.value is not None:
                        if dist_c.operator == "<" and d >= dist_c.value:
                            continue
                        if dist_c.operator == ">" and d <= dist_c.value:
                            continue

                reachable.append({
                    "destination": dest,
                    "distance_km": quals.get("distance_km"),
                    "travel_time_minutes": quals.get("travel_time_minutes"),
                    "mode": quals.get("mode"),
                    "destination_type": quals.get("destination_type"),
                })

            results.append({
                "kt": kt,
                "reachable": reachable,
                "count": len(reachable),
            })

        winner = results[0] if results else None
        return {
            "query_type":    "ACCESSIBILITY",
            "travel_constraint": f"{travel_c.operator} {travel_c.value} menit" if travel_c else None,
            "dist_constraint": f"{dist_c.operator} {dist_c.value} km" if dist_c else None,
            "results":       results,
            "winner":        winner,
        }

    # ── NEAREST_DEST (nearest/farthest accessibility destination from a KT) ─────

    def _nearest_dest(self, pq: ParsedQuery) -> dict:
        """Find nearest/farthest destination from a specific KT via has_accessibility edges."""
        direction = next((op for _, op in pq.adjective_ops
                          if op in ("argmax", "argmin")), "argmin")

        # Determine sort field from query context
        argop_phrases = [phrase for phrase, op in pq.adjective_ops]
        if any("cepat" in p or "waktu" in p or "menit" in p for p in argop_phrases):
            sort_field = "travel_time_minutes"
        else:
            sort_field = "distance_km"  # default: nearest by distance

        results = []
        for kt in pq.seed_entities:
            if not (self.G.has_node(kt) and
                    self.G.nodes[kt].get("entity_type") == "TransmigrationArea"):
                continue

            dests = []
            for _, dest, edata in self.G.out_edges(kt, data=True):
                if edata.get("relation") != "has_accessibility":
                    continue
                quals = edata.get("qualifiers", {})
                val   = self._scalar(quals.get(sort_field))
                dests.append({
                    "destination":         dest,
                    "distance_km":         quals.get("distance_km"),
                    "travel_time_minutes": quals.get("travel_time_minutes"),
                    "mode":                quals.get("mode"),
                    "destination_type":    quals.get("destination_type"),
                    "_sort_val":           val if val is not None else
                                          (float("inf") if direction == "argmin" else -1),
                })

            dests.sort(key=lambda x: x["_sort_val"],
                       reverse=(direction == "argmax"))

            results.append({
                "kt":         kt,
                "sort_field": sort_field,
                "direction":  direction,
                "all_dests":  dests,
                "nearest":    dests[0] if dests else None,
            })

        winner = results[0] if results else None
        return {
            "query_type": "NEAREST_DEST",
            "sort_field": sort_field,
            "direction":  direction,
            "results":    results,
            "winner":     winner,
        }

    # ── REGION_TA_LIST (list all KTs in a Kabupaten/Provinsi) ────────────────

    def _region_ta_list(self, pq: ParsedQuery) -> dict:
        """List all TransmigrationArea nodes located in a given region (Kabupaten/Provinsi)."""
        # Seed entities that are NOT TransmigrationArea are the region nodes
        region_seeds = [e for e in pq.seed_entities
                        if self.G.has_node(e) and
                        self.G.nodes[e].get("entity_type") != "TransmigrationArea"]

        if not region_seeds:
            # Fallback: try to match any seed entity by name substring in located_in targets
            region_seeds = pq.seed_entities

        all_kts = []
        for region in region_seeds:
            for kt in self._all_kts():
                if self._geo_match(kt, region):
                    profile = self._profile(kt)
                    all_kts.append({
                        "kt":        kt,
                        "profile":   profile,
                        "locations": self._located_in(kt),
                    })

        # Deduplicate
        seen = set()
        unique_kts = []
        for item in all_kts:
            if item["kt"] not in seen:
                seen.add(item["kt"])
                unique_kts.append(item)

        region_label = region_seeds[0] if region_seeds else "?"
        return {
            "query_type": "REGION_TA_LIST",
            "region":     region_label,
            "total":      len(unique_kts),
            "results":    unique_kts,
            "winner":     None,
        }

    # ── COMMODITY_PROD (productivity lookup for specific KT + commodity) ──────

    def _commodity_prod(self, pq: ParsedQuery) -> dict:
        """Look up commodity productivity/production for a specific KT."""
        comm_c = next((c for c in pq.constraints if c.field == "commodity"), None)
        # Also check seed entities that are commodities
        seed_commodity = None
        if comm_c:
            seed_commodity = comm_c.value
        else:
            for e in pq.seed_entities:
                if self.G.has_node(e) and self.G.nodes[e].get("entity_type") == "Commodity":
                    seed_commodity = e
                    break

        results = []
        for kt in pq.seed_entities:
            if not (self.G.has_node(kt) and
                    self.G.nodes[kt].get("entity_type") == "TransmigrationArea"):
                continue

            productions = self._produces(kt)
            if seed_commodity:
                target = (seed_commodity or "").lower()
                productions = [p for p in productions
                               if target in (p.get("commodity") or "").lower()]

            results.append({
                "kt": kt,
                "productions": productions,
                "commodity_filter": seed_commodity,
            })

        winner = results[0] if results else None
        return {
            "query_type":       "COMMODITY_PROD",
            "commodity_filter": seed_commodity,
            "results":          results,
            "winner":           winner,
        }


    # ── COMPOSITE_PROFILE (single KT, multi-attribute collection) ────────────

    def _composite_profile(self, pq: ParsedQuery) -> dict:
        """
        Collect ALL attributes for a specific KT in one pass.
        Covers: low_ipkt_bottleneck, dual_commodity_sum, ipkt_interv_paradox,
                ki_access_check, production_mandiri_ki, papua_* subtypes.
        """
        from collections import Counter
        results = []
        for kt in pq.seed_entities:
            if not (self.G.has_node(kt) and
                    self.G.nodes[kt].get("entity_type") == "TransmigrationArea"):
                continue

            profile      = self._profile(kt)
            productions  = self._produces(kt)
            villages     = self._villages(kt)
            locations    = self._located_in(kt)

            # Village breakdown
            village_status_counts = dict(Counter(
                str(v.get("village_status", "unknown")).lower()
                for v in villages
            ))

            # All accessibility edges
            accessibility = []
            for _, dest, edata in self.G.out_edges(kt, data=True):
                if edata.get("relation") == "has_accessibility":
                    quals = edata.get("qualifiers", {})
                    accessibility.append({
                        "destination":         dest,
                        "distance_km":         quals.get("distance_km"),
                        "travel_time_minutes": quals.get("travel_time_minutes"),
                        "mode":                quals.get("mode"),
                        "destination_type":    quals.get("destination_type"),
                    })

            # Intervention edges
            interventions = []
            for _, dest, edata in self.G.out_edges(kt, data=True):
                if edata.get("relation") == "needs_intervention":
                    quals = edata.get("qualifiers", {})
                    interventions.append({
                        "sector": dest,
                        **{k: v for k, v in quals.items() if v is not None}
                    })

            # Dual-commodity sum
            comm_constraints = [c for c in pq.constraints if c.field == "commodity"]
            commodity_totals = {}
            for cc in comm_constraints:
                target = cc.value.lower()
                for prod in productions:
                    if target in (prod.get("commodity") or "").lower():
                        tty = self._scalar(prod.get("total_ton_year"))
                        if tty is not None:
                            commodity_totals[cc.value] = tty
            dual_sum = sum(commodity_totals.values()) if len(commodity_totals) >= 2 else None

            results.append({
                "kt":                     kt,
                "profile":                profile,
                "productions":            productions,
                "total_villages":         len(villages),
                "village_status_breakdown": village_status_counts,
                "locations":              locations,
                "accessibility":          accessibility,
                "interventions":          interventions,
                "commodity_totals":       commodity_totals,
                "dual_commodity_sum":     dual_sum,
            })

        winner = results[0] if results else None
        return {
            "query_type": "COMPOSITE_PROFILE",
            "results":    results,
            "winner":     winner,
        }

    # ── BROADCAST (QCMHBS multi-seed aggregation mode) ────────────────────────

    def _broadcast(self, pq: ParsedQuery) -> dict:
        """
        QCMHBS BROADCAST: enumerate all candidate KTs, compute MDQW-weighted
        composite scores, aggregate for multi-criteria ranking/sum/comparison.

        Novel extension of QCMHBS: uses MDQW path quality as candidate weight
        in cross-KT aggregation (supply_chain_ki, optimal_ta_selection, etc.).
        """
        from collections import Counter
        q_lower = pq.raw_text.lower()

        comm_c   = next((c for c in pq.constraints if c.field == "commodity"), None)
        status_c = next((c for c in pq.constraints if c.field == "status"), None)

        # Target KI/PKSN destination (for supply-chain queries)
        target_dest = None
        for e in pq.seed_entities:
            if self.G.has_node(e):
                etype = self.G.nodes[e].get("entity_type", "")
                if etype in ("KawasanIndustri", "PKSN") or "KI " in e or "PKSN" in e:
                    target_dest = e
                    break

        # Non-KT region seeds for regional filter
        region_seeds = [
            e for e in pq.seed_entities
            if self.G.has_node(e)
            and self.G.nodes[e].get("entity_type") not in ("TransmigrationArea", "Commodity")
            and e != target_dest
        ]

        # Detect aggregation mode
        is_sum_query   = "total" in q_lower and ("produksi" in q_lower or "desa" in q_lower)
        is_rank_query  = "peringkat ke" in q_lower or "urutan ke-" in q_lower
        specific_kt_for_rank = None
        if is_rank_query:
            _seed_kts = [e for e in pq.seed_entities
                         if self.G.has_node(e) and
                         self.G.nodes[e].get("entity_type") == "TransmigrationArea"]
            specific_kt_for_rank = _seed_kts[0] if _seed_kts else None

        # Target village status for sum queries
        _target_vs = next(
            (s for s in ["sangat tertinggal", "tertinggal", "berkembang", "maju", "mandiri"]
             if s in q_lower), None
        )

        candidates = []
        for kt in self._all_kts():
            profile = self._profile(kt)

            if status_c and not self._status_match(profile, status_c.value):
                continue
            if region_seeds:
                if not any(self._geo_match(kt, r) for r in region_seeds):
                    continue

            productions = self._produces(kt)
            if comm_c:
                relevant_prods = [p for p in productions
                                  if comm_c.value.lower() in (p.get("commodity") or "").lower()]
                if not relevant_prods and not is_sum_query:
                    continue
            else:
                relevant_prods = productions

            ipkt = self._scalar(profile.get("ipkt_value"))

            # Village data (for sum/ranking by village status)
            village_data = None
            if "desa" in q_lower:
                villages = self._villages(kt)
                vd = dict(Counter(
                    str(v.get("village_status", "unknown")).lower()
                    for v in villages
                ))
                vd["_total"] = len(villages)
                village_data = vd

            # Accessibility to target destination
            access_to_dest = None
            if target_dest:
                for _, dest, edata in self.G.out_edges(kt, data=True):
                    if edata.get("relation") == "has_accessibility" and dest == target_dest:
                        quals = edata.get("qualifiers", {})
                        access_to_dest = {
                            "destination":         target_dest,
                            "distance_km":         self._scalar(quals.get("distance_km")),
                            "travel_time_minutes": self._scalar(quals.get("travel_time_minutes")),
                            "mode":                quals.get("mode"),
                        }
                        break

            # MDQW-weighted composite score (α·production + β·IPKT + γ·proximity)
            prod_val   = max((self._scalar(p.get("total_ton_year"), 0) or 0)
                             for p in relevant_prods) if relevant_prods else 0
            prod_norm  = min(prod_val / 5000.0, 1.0)
            ipkt_norm  = (ipkt or 0) / 100.0
            prox_norm  = 0.0
            if access_to_dest and access_to_dest.get("distance_km"):
                d = access_to_dest["distance_km"]
                if d and d > 0:
                    prox_norm = min(500.0 / d, 1.0)
            composite_score = 0.4 * prod_norm + 0.4 * ipkt_norm + 0.2 * prox_norm

            candidates.append({
                "kt":                  kt,
                "profile":             profile,
                "relevant_productions": relevant_prods[:4],
                "ipkt":                ipkt,
                "locations":           self._located_in(kt)[:2],
                "access_to_dest":      access_to_dest,
                "village_data":        village_data,
                "composite_score":     composite_score,
            })

        candidates.sort(key=lambda x: x["composite_score"], reverse=True)

        # Rank result
        rank_result = None
        if is_rank_query and specific_kt_for_rank:
            for i, c in enumerate(candidates, 1):
                if c["kt"] == specific_kt_for_rank:
                    rank_result = {
                        "kt": specific_kt_for_rank,
                        "rank": i,
                        "total": len(candidates),
                    }
                    break

        # Sum result
        sum_result = None
        if is_sum_query:
            if "desa" in q_lower:
                total = sum(
                    c.get("village_data", {}).get(_target_vs, 0)
                    for c in candidates if c.get("village_data")
                )
                sum_result = {
                    "field": "desa_" + (_target_vs or "total"),
                    "value": total,
                    "n_kawasan": len(candidates),
                }
            else:
                total_prod = sum(
                    max((self._scalar(p.get("total_ton_year"), 0) or 0)
                        for p in c["relevant_productions"])
                    if c["relevant_productions"] else 0
                    for c in candidates
                )
                sum_result = {
                    "field":    "total_ton_year",
                    "value":    total_prod,
                    "commodity": comm_c.value if comm_c else None,
                    "n_kawasan": len(candidates),
                }

        return {
            "query_type":      "BROADCAST",
            "n_candidates":    len(candidates),
            "commodity_filter": comm_c.value if comm_c else None,
            "status_filter":   status_c.value if status_c else None,
            "region_filter":   region_seeds[0] if region_seeds else None,
            "target_dest":     target_dest,
            "rank_result":     rank_result,
            "sum_result":      sum_result,
            "results":         candidates[:10],
            "winner":          candidates[0] if candidates else None,
        }


def _format_gqe_result(result: dict) -> str:
    """
    Convert GraphQueryExecutor structured result → evidence string for LLM realizer.
    Semua reasoning sudah selesai; ini hanya format untuk dibaca LLM.
    """
    qtype = result.get("query_type", "")
    lines = [f"[HASIL REASONING GRAPH — {qtype}]"]

    if qtype.startswith("SUPERLATIVE"):
        direction = result["direction"]
        field     = result["optimize_field"]
        status    = result.get("status_filter")
        comm      = result.get("commodity")
        lines.append(
            f"Mencari kawasan dengan {field} {'tertinggi' if direction=='argmax' else 'terendah'}"
            + (f" untuk komoditas {comm}" if comm else "")
            + (f", filter: status={status}" if status else "")
        )
        lines.append(f"Kandidat setelah filter: {result['after_filter']} dari {result['total_kts']} kawasan")
        lines.append("")

        for i, r in enumerate(result["results"], 1):
            profile = r.get("profile", {})
            edge    = r.get("edge_data", {})
            locs    = ", ".join(r.get("locations", [])[:2]) or "—"
            status_val = profile.get("status", "—")
            ipkt   = profile.get("ipkt_value", "—")
            val    = r.get("value")
            val_str = f"{val}" if val is not None and val >= 0 else "—"

            lines.append(f"  #{i} {r['kt']}")
            lines.append(f"      {field} = {val_str} | status = {status_val} | IPKT = {ipkt}")
            lines.append(f"      lokasi: {locs}")
            if edge.get("intensity"):
                lines.append(f"      intensitas: {edge['intensity']}")
            if edge.get("total_ton_year") is not None:
                lines.append(f"      total produksi: {edge['total_ton_year']} ton/tahun")

    elif qtype == "FILTER":
        status = result.get("status_filter")
        geo    = result.get("geo_filter")
        comm   = result.get("commodity_filter")
        lines.append(f"Kawasan yang memenuhi: status={status}, geo={geo}, komoditas={comm}")
        lines.append(f"Total ditemukan: {result['total_matching']}")
        for r in result["results"][:5]:
            profile = r["profile"]
            locs    = ", ".join(r.get("locations", [])[:2]) or "—"
            ipkt    = profile.get("ipkt_value", "—")
            status_val = profile.get("status", "—")
            lines.append(f"  - {r['kt']} | status={status_val} | IPKT={ipkt} | lokasi={locs}")

    elif qtype == "FACTOID":
        for r in result["results"]:
            lines.append(f"Entitas: {r['kt']} ({r['node_type']})")
            profile = r.get("profile", {})
            if profile:
                lines.append(f"  Profile: {profile}")
            if r.get("locations"):
                lines.append(f"  Lokasi: {', '.join(r['locations'])}")
            if r.get("produces"):
                for p in r["produces"][:5]:
                    lines.append(f"  Produksi: {p}")

    elif "AGGREGATE" in qtype:
        lines.append(f"Aggregasi {result['agg_field']}: {result.get('result')}")
        lines.append(f"Dari {result['n_samples']} kawasan yang memenuhi filter")
        lines.append(f"Filter: status={result.get('status_filter')}, geo={result.get('geo_filter')}")

    elif qtype == "VILLAGE_COUNT":
        target = result.get("target_status", "semua")
        for r in result.get("results", []):
            lines.append(f"Kawasan: {r['kt']}")
            lines.append(f"  Total desa: {r['total_villages']}")
            lines.append(f"  Desa berstatus '{target}': {r['count_matching']}")
            breakdown = r.get("status_breakdown", {})
            for s, cnt in sorted(breakdown.items(), key=lambda x: -x[1]):
                lines.append(f"    {s}: {cnt} desa")
            if r.get("matching_villages"):
                lines.append(f"  Contoh desa {target}: {', '.join(r['matching_villages'][:5])}")

    elif qtype == "ACCESSIBILITY":
        lines.append(f"Batasan: {result.get('travel_constraint') or result.get('dist_constraint')}")
        for r in result.get("results", []):
            lines.append(f"Kawasan: {r['kt']}")
            lines.append(f"  Destinasi yang dapat dicapai ({r['count']} total):")
            for dest in r.get("reachable", []):
                tt  = dest.get("travel_time_minutes")
                km  = dest.get("distance_km")
                mode = dest.get("mode", "—")
                dtype = dest.get("destination_type", "")
                lines.append(
                    f"    {dest['destination']} ({dtype}) | "
                    f"jarak={km} km | waktu={tt} menit | moda={mode}"
                )

    elif qtype == "COMMODITY_PROD":
        comm = result.get("commodity_filter", "semua")
        for r in result.get("results", []):
            lines.append(f"Kawasan: {r['kt']}")
            lines.append(f"  Komoditas (filter: {comm}):")
            for p in r.get("productions", []):
                c   = p.get("commodity", "—")
                pth = p.get("productivity_ton_ha")
                tty = p.get("total_ton_year")
                its = p.get("intensity", "")
                line = f"    {c}"
                if pth is not None:
                    line += f" | produktivitas: {pth} ton/ha"
                if tty is not None:
                    line += f" | total: {tty} ton/tahun"
                if its:
                    line += f" | intensitas: {its}"
                lines.append(line)

    elif qtype == "NEAREST_DEST":
        sort_f = result.get("sort_field", "distance_km")
        dirn   = result.get("direction", "argmin")
        label  = "terdekat" if dirn == "argmin" else "terjauh"
        for r in result.get("results", []):
            lines.append(f"Kawasan: {r['kt']}")
            nearest = r.get("nearest")
            if nearest:
                km   = nearest.get("distance_km")
                tt   = nearest.get("travel_time_minutes")
                mode = nearest.get("mode", "—")
                dtype = nearest.get("destination_type", "")
                lines.append(
                    f"  Destinasi {label}: {nearest['destination']} ({dtype})"
                )
                lines.append(f"    jarak={km} km | waktu={tt} menit | moda={mode}")
            else:
                lines.append("  Tidak ada data aksesibilitas ditemukan.")
            # Show top-3 for context
            for dest in r.get("all_dests", [])[:3]:
                km   = dest.get("distance_km")
                tt   = dest.get("travel_time_minutes")
                dtype = dest.get("destination_type", "")
                lines.append(
                    f"  - {dest['destination']} ({dtype}) | "
                    f"jarak={km} km | waktu={tt} menit"
                )

    elif qtype == "REGION_TA_LIST":
        region = result.get("region", "?")
        total  = result.get("total", 0)
        lines.append(f"Kawasan transmigrasi di {region}: {total} kawasan ditemukan")
        for r in result.get("results", []):
            profile = r.get("profile", {})
            ipkt    = profile.get("ipkt_value", "—")
            status  = profile.get("status", "—")
            lines.append(f"  - {r['kt']} | IPKT={ipkt} | status={status}")

    elif qtype == "COMPOSITE_PROFILE":
        for r in result.get("results", []):
            kt      = r["kt"]
            profile = r.get("profile", {})
            lines.append(f"=== Profil Lengkap: {kt} ===")
            ipkt   = profile.get("ipkt_value", "—")
            status = profile.get("status", "—")
            lines.append(f"  IPKT: {ipkt} | Status: {status}")

            prods = r.get("productions", [])
            if prods:
                lines.append(f"  Produksi ({len(prods)} komoditas):")
                for p in prods[:6]:
                    c   = p.get("commodity", "—")
                    pth = p.get("productivity_ton_ha")
                    tty = p.get("total_ton_year")
                    line = f"    - {c}"
                    if pth is not None: line += f" | produktivitas: {pth} ton/ha"
                    if tty is not None: line += f" | total: {tty} ton/tahun"
                    lines.append(line)

            if r.get("dual_commodity_sum") is not None:
                totals = r.get("commodity_totals", {})
                lines.append(f"  Total gabungan {' + '.join(totals.keys())}: "
                             f"{r['dual_commodity_sum']} ton/tahun")
                for comm, val in totals.items():
                    lines.append(f"    {comm}: {val} ton/tahun")

            vbd = r.get("village_status_breakdown", {})
            if vbd:
                lines.append(f"  Desa (total: {r['total_villages']}):")
                for s, cnt in sorted(vbd.items(), key=lambda x: -x[1]):
                    lines.append(f"    - {s}: {cnt} desa")

            access = r.get("accessibility", [])
            if access:
                lines.append(f"  Aksesibilitas ({len(access)} destinasi):")
                for a in access[:6]:
                    km    = a.get("distance_km")
                    tt    = a.get("travel_time_minutes")
                    mode  = a.get("mode", "—")
                    dtype = a.get("destination_type", "")
                    lines.append(
                        f"    - {a['destination']} ({dtype}) | "
                        f"jarak={km} km | waktu={tt} menit | moda={mode}"
                    )

            intervs = r.get("interventions", [])
            if intervs:
                lines.append(f"  Sektor Intervensi:")
                for iv in intervs:
                    lines.append(f"    - {iv.get('sector', '—')}")

    elif qtype == "BROADCAST":
        n      = result.get("n_candidates", 0)
        comm   = result.get("commodity_filter")
        status = result.get("status_filter")
        region = result.get("region_filter")
        dest   = result.get("target_dest")

        lines.append(f"BROADCAST multi-KT: {n} kandidat dievaluasi")
        if comm:   lines.append(f"  Komoditas: {comm}")
        if status: lines.append(f"  Status filter: {status}")
        if region: lines.append(f"  Region filter: {region}")
        if dest:   lines.append(f"  Target destinasi: {dest}")

        if result.get("sum_result"):
            sr = result["sum_result"]
            lines.append(f"\nHasil agregasi: {sr['field']} = {sr['value']}"
                        f" (dari {sr['n_kawasan']} kawasan)")

        if result.get("rank_result"):
            rr = result["rank_result"]
            lines.append(f"\nPeringkat {rr['kt']}: #{rr['rank']} dari {rr['total']} kawasan")

        lines.append(f"\nTop kandidat (skor komposit MDQW — produksi 40% + IPKT 40% + proximity 20%):")
        for i, c in enumerate(result.get("results", [])[:8], 1):
            profile   = c.get("profile", {})
            ipkt      = c.get("ipkt") or profile.get("ipkt_value", "—")
            status_v  = profile.get("status", "—")
            locs      = ", ".join(c.get("locations", [])[:2]) or "—"
            score     = c.get("composite_score", 0)
            lines.append(f"  #{i} {c['kt']} (skor={score:.3f})")
            lines.append(f"      IPKT={ipkt} | status={status_v} | lokasi={locs}")

            for p in c.get("relevant_productions", [])[:2]:
                cn  = p.get("commodity", "—")
                tty = p.get("total_ton_year")
                pth = p.get("productivity_ton_ha")
                pl  = f"      produksi {cn}"
                if tty: pl += f": {tty} ton/tahun"
                if pth: pl += f" ({pth} ton/ha)"
                lines.append(pl)

            acc = c.get("access_to_dest")
            if acc:
                km   = acc.get("distance_km")
                tt   = acc.get("travel_time_minutes")
                mode = acc.get("mode", "—")
                lines.append(f"      akses ke {dest}: {km} km, {tt} menit, {mode}")

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════
# 7. QAKGR ENGINE — Orchestrates everything
# ═══════════════════════════════════════════════════════════

class QAKGREngine:
    """
    Main engine: Query → Parse → MDQW → QCMHBS → Verbalize → Answer.
    Semua reasoning terjadi di graph layer. LLM hanya language realizer.
    """

    def __init__(self, graph_path: str | Path = None):
        graph_path = graph_path or config.GRAPH_FILE

        # Load graph
        log.info(f"Loading graph from {graph_path}")
        with open(graph_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.G = nx.node_link_graph(data, edges="links")
        log.info(f"Graph loaded: {self.G.number_of_nodes()} nodes, "
                 f"{self.G.number_of_edges()} edges")

        # Load embedding model
        log.info(f"Loading embedder from local cache: {config.EMBEDDING_MODEL}")
        self.embedder = SentenceTransformer(
            config.EMBEDDING_MODEL,
            local_files_only=True,
        )

        # Initialize components
        self.parser    = QueryParser(self.G, self.embedder)
        self.mdqw      = MDQW()
        self.searcher  = QCMHBS(self.G, self.mdqw, self.embedder)
        self.executor  = GraphQueryExecutor(self.G)   # deterministic layer
        self.verbalizer = PathVerbalizer()
        self.synthesizer = AnswerSynthesizer()

        log.info("QAKGR Engine ready")

    def answer(self, query: str, verbose: bool = False) -> dict:
        """
        Full pipeline: query → answer.

        Returns dict with: query, answer, evidence, paths, constraints, diagnostics
        """
        # Step 1: Parse query
        parsed = self.parser.parse(query)
        if verbose:
            log.info(f"Parsed: seeds={parsed.seed_entities}, "
                     f"constraints={len(parsed.constraints)}, "
                     f"adj_ops={parsed.adjective_ops}")

        # Step 2: Try deterministic GraphQueryExecutor first
        gqe_result = self.executor.execute(parsed)

        if gqe_result is not None:
            # Deterministic path: graph reasoned the answer
            evidence = _format_gqe_result(gqe_result)
            if verbose:
                log.info(f"[GQE] {gqe_result['query_type']} | "
                         f"winner={gqe_result.get('winner', {}).get('kt') if gqe_result.get('winner') else 'N/A'}")
            paths = []  # no beam paths in deterministic mode
        else:
            # QCMHBS beam search for complex/open-ended queries
            paths = self.searcher.search(parsed)
            if verbose:
                log.info(f"Found {len(paths)} evidence paths")
                for i, p in enumerate(paths):
                    log.info(f"  Path {i+1}: {' → '.join(p.nodes)} "
                             f"(score={p.score:.4f}, hops={p.length})")

            evidence = self.verbalizer.verbalize_all(
                paths, mdqw=self.mdqw, query_embedding=parsed.query_embedding
            )

            # Enrich KT nodes with profile data
            kt_nodes_in_paths = set()
            for p in paths:
                for node in p.nodes:
                    if self.G.has_node(node) and self.G.nodes[node].get("entity_type") == "TransmigrationArea":
                        kt_nodes_in_paths.add(node)

            profile_parts = []
            for kt in sorted(kt_nodes_in_paths):
                profile_data = {}
                for _, _, edata in self.G.out_edges(kt, data=True):
                    if edata.get("relation") == "has_profile":
                        profile_data = edata.get("qualifiers", {})
                        break
                if profile_data:
                    parts = []
                    if profile_data.get("status"):
                        parts.append(f"status={profile_data['status']}")
                    if profile_data.get("ipkt_value") is not None:
                        parts.append(f"IPKT={profile_data['ipkt_value']}")
                    if profile_data.get("luas_ha") is not None:
                        parts.append(f"luas={profile_data['luas_ha']} ha")
                    if profile_data.get("penduduk_jiwa") is not None:
                        parts.append(f"penduduk={profile_data['penduduk_jiwa']} jiwa")
                    if parts:
                        profile_parts.append(f"  {kt}: {', '.join(parts)}")
            if profile_parts:
                evidence += "\n\n[Profil Kawasan]\n" + "\n".join(profile_parts)
            gqe_result = None

        # Step 4: LLM answer synthesis (realizer only — reasoning DONE by graph)
        result = self.synthesizer.synthesize(query, evidence, parsed)

        # Add diagnostics
        result["paths"] = [
            {
                "nodes": p.nodes,
                "relations": p.relations,
                "score": p.score,
                "hops": p.length,
                "qualifier_sig": p.qualifier_signature,
            }
            for p in paths
        ]
        result["gqe_result"] = gqe_result   # structured result for inspection
        result["num_paths"] = len(paths)
        result["max_hops"] = max((p.length for p in paths), default=0)

        return result

    def batch_answer(self, queries: list[str], verbose: bool = False) -> list[dict]:
        """Answer multiple queries."""
        results = []
        for i, query in enumerate(queries):
            log.info(f"Query {i+1}/{len(queries)}: {query[:80]}...")
            result = self.answer(query, verbose=verbose)
            results.append(result)
        return results


# ═══════════════════════════════════════════════════════════
# MAIN — Interactive or batch mode
# ═══════════════════════════════════════════════════════════

def run_interactive():
    """Mode interaktif: tanya jawab via terminal."""
    engine = QAKGREngine()

    print("\n" + "=" * 60)
    print("QAKGR v2 — Qualifier-Aware Graph Reasoning Engine")
    print("=" * 60)
    print("Ketik pertanyaan, atau 'quit' untuk keluar.\n")

    while True:
        query = input("Query: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue

        result = engine.answer(query, verbose=True)

        print(f"\n{'─'*50}")
        print(f"Answer: {result['answer']}")
        print(f"\nEvidence paths: {result['num_paths']}")
        print(f"Max hops: {result['max_hops']}")
        print(f"Constraints: {result['constraints']}")
        print(f"{'─'*50}\n")


if __name__ == "__main__":
    run_interactive()
