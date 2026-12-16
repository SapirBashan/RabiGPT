#!/usr/bin/env python3
"""Phase 3 & V6.1: Genuine hybrid search (BM25 + BGE-M3 Dense + Weighted RRF) for RebbeGPT.

Features:
- Configurable depths (top 100 lexical, top 100 dense, top 50 rerank)
- Letter-level candidate deduplication before document limits
- Multi-passage support (up to 3 supporting passages per document)
- Weighted Reciprocal Rank Fusion (lexical_weight, dense_weight)
- Exact phrase preservation and deterministic tie-breaking
"""

import logging
import math
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Add src/rebbegpt to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src" / "rebbegpt"))

from query_expansion import expand_query, normalize_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("retrieval_v6")

RRF_K = 60
BM25_TOP_K = 100
DENSE_TOP_K = 100
RERANK_TOP_K = 50
FINAL_TOP_K = 3


def tokenize(text: str) -> List[str]:
    """Normalize and tokenize Hebrew/multilingual text."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.findall(r"[^\W_]+", text)


class BM25Index:
    """Precomputed and reusable BM25 index over chunk variants."""

    def __init__(self, index_entries: List[Dict]):
        self.entries = index_entries
        self.num_docs = len(index_entries)
        if self.num_docs == 0:
            raise ValueError("Cannot initialize BM25Index with empty entries.")

        self.doc_term_freqs = [Counter(tokenize(e["text"])) for e in index_entries]
        self.doc_lens = [sum(tf.values()) for tf in self.doc_term_freqs]
        self.avg_doc_len = sum(self.doc_lens) / max(1, self.num_docs)

        # Calculate document frequencies
        df: Dict[str, int] = Counter()
        for tf in self.doc_term_freqs:
            for term in tf:
                df[term] += 1

        # Precompute IDF
        self.idf: Dict[str, float] = {}
        for term, freq in df.items():
            self.idf[term] = math.log(1 + (self.num_docs - freq + 0.5) / (freq + 0.5))

    def score(self, query: str) -> List[float]:
        q_tokens = set(tokenize(query))
        scores = [0.0] * self.num_docs
        for term in q_tokens:
            if term not in self.idf:
                continue
            idf_val = self.idf[term]
            for i, tf_map in enumerate(self.doc_term_freqs):
                tf = tf_map.get(term, 0)
                if tf > 0:
                    num = idf_val * tf * 2.2
                    denom = tf + 1.2 * (0.25 + 0.75 * self.doc_lens[i] / self.avg_doc_len)
                    scores[i] += num / denom
        return scores


def check_exact_phrase(query: str, text: str) -> bool:
    """Check if an exact multi-word phrase occurs in the target text."""
    q_norm = " ".join(tokenize(query))
    if len(q_norm.split()) < 2:
        return False
    t_norm = " ".join(tokenize(text))
    return f" {q_norm} " in f" {t_norm} "


def reciprocal_rank_fusion(
    lexical_candidates: List[Dict],
    dense_candidates: List[Dict],
    rrf_k: int = RRF_K,
    lexical_weight: float = 1.0,
    dense_weight: float = 1.0
) -> List[Dict]:
    """
    Fuse lexical and semantic candidate rankings at the letter level using Weighted RRF.
    Preserves up to 3 best supporting passages per document.
    """
    # Map letter_id -> best rank in lexical list
    lex_ranks: Dict[str, Tuple[int, Dict]] = {}
    lex_passages_by_doc: Dict[str, List[Dict]] = {}
    for r, item in enumerate(lexical_candidates, 1):
        lid = item["letter_id"]
        if lid not in lex_ranks or r < lex_ranks[lid][0]:
            lex_ranks[lid] = (r, item)
        if lid not in lex_passages_by_doc:
            lex_passages_by_doc[lid] = []
        lex_passages_by_doc[lid].append(item)

    # Map letter_id -> best rank in dense list
    dense_ranks: Dict[str, Tuple[int, Dict]] = {}
    dense_passages_by_doc: Dict[str, List[Dict]] = {}
    for r, item in enumerate(dense_candidates, 1):
        lid = item["letter_id"]
        if lid not in dense_ranks or r < dense_ranks[lid][0]:
            dense_ranks[lid] = (r, item)
        if lid not in dense_passages_by_doc:
            dense_passages_by_doc[lid] = []
        dense_passages_by_doc[lid].append(item)

    all_letters = set(lex_ranks.keys()) | set(dense_ranks.keys())
    fused = []

    for lid in all_letters:
        rrf_score = 0.0
        bm25_rank = None
        bm25_score = 0.0
        dense_rank = None
        dense_score = None
        best_item = None

        if lid in lex_ranks:
            r, item = lex_ranks[lid]
            bm25_rank = r
            bm25_score = item["bm25_score"]
            rrf_score += lexical_weight / (rrf_k + r)
            best_item = item

        if lid in dense_ranks:
            r, item = dense_ranks[lid]
            dense_rank = r
            dense_score = item["dense_score"]
            rrf_score += dense_weight / (rrf_k + r)
            if best_item is None or ((item.get("dense_score") or 0) > (best_item.get("dense_score") or 0)):
                best_item = item

        # Collect and deduplicate up to 3 supporting passages for this letter
        seen_chunks = set()
        supporting_passages = []
        combined_passages = dense_passages_by_doc.get(lid, []) + lex_passages_by_doc.get(lid, [])
        # Prioritize exact phrase matches, then dense score, then bm25 score
        combined_passages.sort(key=lambda x: (
            -int(x.get("exact_phrase", False)),
            -(x.get("dense_score") or -1e9),
            -x.get("bm25_score", 0.0)
        ))

        for p_item in combined_passages:
            cid = p_item["chunk_id"]
            if cid not in seen_chunks:
                seen_chunks.add(cid)
                supporting_passages.append({
                    "chunk_id": cid,
                    "text": p_item.get("text", ""),
                    "dense_score": p_item.get("dense_score"),
                    "bm25_score": p_item.get("bm25_score", 0.0),
                    "exact_phrase": p_item.get("exact_phrase", False),
                    "start": p_item.get("start"),
                    "end": p_item.get("end"),
                    "source_hash": p_item.get("source_hash")
                })
                if len(supporting_passages) >= 3:
                    break

        fused.append({
            "document_id": lid,
            "letter_id": lid,
            "collection": best_item.get("collection", "igrot_kodesh"),
            "collection_name_he": best_item.get("collection_name_he", "אגרות קודש"),
            "chunk_id": best_item["chunk_id"],
            "supporting_chunks": [p["chunk_id"] for p in supporting_passages],
            "supporting_passages": supporting_passages,
            "bm25_score": round(bm25_score, 6),
            "bm25_rank": bm25_rank,
            "dense_score": round(dense_score, 6) if dense_score is not None else None,
            "dense_rank": dense_rank,
            "rrf_score": rrf_score,
            "exact_phrase": any(p.get("exact_phrase", False) for p in supporting_passages),
            "source_metadata": best_item.get("metadata", {}),
            "text": supporting_passages[0]["text"] if supporting_passages else best_item.get("text", "")
        })

    # Deterministic tie-breaking: RRF score -> Dense score -> BM25 score -> Document ID
    fused.sort(key=lambda x: (
        -x["rrf_score"],
        -(x["dense_score"] or -1e9),
        -x["bm25_score"],
        x["letter_id"]
    ))

    # Assign final RRF ranks
    for rank, item in enumerate(fused, 1):
        item["rrf_rank"] = rank
        item["rrf_score"] = round(item["rrf_score"], 6)

    return fused


class HybridRetrieverV6:
    """Production V6 Hybrid Retriever combining BM25, BGE-M3 Dense, and RRF."""

    def __init__(self, docs: List[Dict], chunks: List[Dict], index_entries: List[Dict], vectors=None, encoder=None):
        self.docs = docs
        self.chunks = chunks
        self.index_entries = index_entries
        self.vectors = vectors
        self.encoder = encoder

        self.docmap = {d["id"]: d for d in docs}
        self.chunkmap = {c["chunk_id"]: c for c in chunks}

        # Verify corpus and index integrity
        if len(self.docmap) != len(docs):
            raise ValueError("Duplicate letter IDs detected in corpus.")
        if vectors is not None and len(vectors) != len(index_entries):
            raise ValueError(f"Corpus and embedding row mismatch: {len(vectors)} vectors vs {len(index_entries)} entries.")

        log.info("Indexing %d entries into BM25...", len(index_entries))
        self.bm25_index = BM25Index(index_entries)

    def retrieve(
        self,
        query: str,
        bm25_top_k: int = BM25_TOP_K,
        dense_top_k: int = DENSE_TOP_K,
        enable_query_expansion: bool = True,
        lexical_weight: float = 1.0,
        dense_weight: float = 1.0
    ) -> Dict:
        """Execute genuine hybrid retrieval and return top candidates with diagnostics."""
        clean_q = normalize_text(query)
        if not tokenize(clean_q):
            raise ValueError("Empty search query provided to retrieve().")

        # Query Expansion
        expansion_info = expand_query(query, enabled=enable_query_expansion)
        effective_query = expansion_info["search_variants"][-1] if enable_query_expansion else clean_q

        # 1. Lexical retrieval
        bm25_raw_scores = self.bm25_index.score(effective_query) if bm25_top_k > 0 else []

        lexical_items = []
        for i, sc in enumerate(bm25_raw_scores):
            if sc > 0:
                entry = self.index_entries[i]
                cid = entry["chunk_id"]
                c = self.chunkmap[cid]
                d = self.docmap[c["letter_id"]]
                exact = check_exact_phrase(clean_q, entry["text"])
                lexical_items.append({
                    "chunk_id": cid,
                    "letter_id": d["id"],
                    "bm25_score": sc,
                    "dense_score": None,
                    "exact_phrase": exact,
                    "text": c["original"],
                    "start": c.get("start"),
                    "end": c.get("end"),
                    "source_hash": c.get("source_hash"),
                    "metadata": {
                        "volume": d["volume"],
                        "letter": d["letter"],
                        "printed_page": d["printed_page"],
                        "source_url": d.get("text_url"),
                        "language": c.get("language")
                    }
                })
        lexical_items.sort(key=lambda x: -x["bm25_score"])
        lexical_top = lexical_items[:bm25_top_k] if bm25_top_k > 0 else []

        # 2. Semantic retrieval (BGE-M3)
        dense_top = []
        if self.encoder is not None and self.vectors is not None and dense_top_k > 0:
            q_emb = self.encoder.encode([clean_q], normalize_embeddings=True, convert_to_numpy=True)[0]
            dense_raw_scores = self.vectors @ q_emb

            dense_items = []
            for i, sc in enumerate(dense_raw_scores):
                entry = self.index_entries[i]
                cid = entry["chunk_id"]
                c = self.chunkmap[cid]
                d = self.docmap[c["letter_id"]]
                exact = check_exact_phrase(clean_q, entry["text"])
                dense_items.append({
                    "chunk_id": cid,
                    "letter_id": d["id"],
                    "bm25_score": 0.0,
                    "dense_score": float(sc),
                    "exact_phrase": exact,
                    "text": c["original"],
                    "start": c.get("start"),
                    "end": c.get("end"),
                    "source_hash": c.get("source_hash"),
                    "metadata": {
                        "volume": d["volume"],
                        "letter": d["letter"],
                        "printed_page": d["printed_page"],
                        "source_url": d.get("text_url"),
                        "language": c.get("language")
                    }
                })
            dense_items.sort(key=lambda x: -x["dense_score"])
            dense_top = dense_items[:dense_top_k]

        # 3. Reciprocal Rank Fusion
        fused_candidates = reciprocal_rank_fusion(
            lexical_top,
            dense_top,
            rrf_k=RRF_K,
            lexical_weight=lexical_weight,
            dense_weight=dense_weight
        )

        return {
            "query": query,
            "effective_query": effective_query,
            "expansion_info": expansion_info,
            "lexical_candidates_count": len(lexical_top),
            "dense_candidates_count": len(dense_top),
            "fused_candidates_count": len(fused_candidates),
            "candidates": fused_candidates
        }
