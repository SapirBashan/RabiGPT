#!/usr/bin/env python3
"""Phase 19 & V7: Multi-Source Cross-Collection Retrieval and Deduplication Pipeline."""

import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Add src/rebbegpt to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from multi_source_index import MultiSourceIndex, normalize_fingerprint
from query_expansion import expand_query, normalize_text
from relevance import filter_and_partition_results
from reranker import MultilingualRerankerV6
from retrieval_v6 import BM25Index, check_exact_phrase, reciprocal_rank_fusion
from source_registry import SOURCES

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("multi_source_retrieval")


class MultiSourceRetrieverV7:
    """Production V7 Multi-Source Retriever supporting cross-collection search and deduplication."""

    def __init__(self, index_manager: MultiSourceIndex, encoder=None, reranker=None):
        self.idx = index_manager
        self.encoder = encoder
        self.reranker = reranker

        log.info("Building consolidated multi-source BM25 index over %d entries...", len(self.idx.index_entries))
        self.bm25_index = BM25Index(self.idx.index_entries)

    def retrieve(
        self,
        query: str,
        sources: Optional[List[str]] = None,
        bm25_top_k: int = 100,
        dense_top_k: int = 100,
        rerank_top_k: int = 50,
        final_top_k: int = 3,
        enable_query_expansion: bool = True
    ) -> Dict:
        """Executes cross-collection hybrid search, multi-passage reranking, and duplicate suppression."""
        clean_q = normalize_text(query)

        # 1. Query expansion
        expansion_info = expand_query(query, enabled=enable_query_expansion)
        effective_query = expansion_info["search_variants"][-1] if enable_query_expansion else clean_q

        # 2. Lexical scoring
        bm25_raw_scores = self.bm25_index.score(effective_query) if bm25_top_k > 0 else []

        lexical_items = []
        for i, sc in enumerate(bm25_raw_scores):
            if sc > 0:
                entry = self.idx.index_entries[i]
                cid = entry["chunk_id"]
                col = entry.get("collection")
                if sources and col not in sources and "all" not in sources:
                    continue

                c = self.idx.chunkmap[cid]
                d = self.idx.docmap[c.get("document_id") or c.get("letter_id")]
                exact = check_exact_phrase(clean_q, entry["text"])
                lexical_items.append({
                    "chunk_id": cid,
                    "letter_id": d["id"],
                    "document_id": d["id"],
                    "collection": col,
                    "collection_name_he": SOURCES.get(col, {}).get("name_he", col),
                    "document_type": d.get("document_type", "document"),
                    "bm25_score": sc,
                    "dense_score": None,
                    "exact_phrase": exact,
                    "text": c["original"],
                    "start": c.get("start"),
                    "end": c.get("end"),
                    "source_hash": c.get("source_hash"),
                    "metadata": {
                        "volume": d.get("volume"),
                        "reference": d.get("printed_reference") or d.get("letter"),
                        "page": d.get("printed_page"),
                        "title": d.get("title"),
                        "source_url": d.get("source_url") or d.get("text_url"),
                        "language": c.get("language")
                    }
                })

        lexical_items.sort(key=lambda x: -x["bm25_score"])
        lexical_top = lexical_items[:bm25_top_k] if bm25_top_k > 0 else []

        # 3. Dense scoring across consolidated vectors
        dense_top = []
        if self.encoder is not None and self.idx.vectors is not None and dense_top_k > 0:
            q_emb = self.encoder.encode([clean_q], normalize_embeddings=True, convert_to_numpy=True)[0]
            dense_raw_scores = self.idx.vectors @ q_emb

            dense_items = []
            for i, sc in enumerate(dense_raw_scores):
                entry = self.idx.index_entries[i]
                cid = entry["chunk_id"]
                col = entry.get("collection")
                if sources and col not in sources and "all" not in sources:
                    continue

                c = self.idx.chunkmap[cid]
                d = self.idx.docmap[c.get("document_id") or c.get("letter_id")]
                exact = check_exact_phrase(clean_q, entry["text"])
                dense_items.append({
                    "chunk_id": cid,
                    "letter_id": d["id"],
                    "document_id": d["id"],
                    "collection": col,
                    "collection_name_he": SOURCES.get(col, {}).get("name_he", col),
                    "document_type": d.get("document_type", "document"),
                    "bm25_score": 0.0,
                    "dense_score": float(sc),
                    "exact_phrase": exact,
                    "text": c["original"],
                    "start": c.get("start"),
                    "end": c.get("end"),
                    "source_hash": c.get("source_hash"),
                    "metadata": {
                        "volume": d.get("volume"),
                        "reference": d.get("printed_reference") or d.get("letter"),
                        "page": d.get("printed_page"),
                        "title": d.get("title"),
                        "source_url": d.get("source_url") or d.get("text_url"),
                        "language": c.get("language")
                    }
                })

            dense_items.sort(key=lambda x: -x["dense_score"])
            dense_top = dense_items[:dense_top_k]

        # 4. Multi-passage Weighted RRF
        fused = reciprocal_rank_fusion(lexical_top, dense_top, rrf_k=60, lexical_weight=1.0, dense_weight=1.2)

        # 5. Cross-Collection Near-Duplicate Suppression (Section 20)
        seen_fingerprints: Dict[str, str] = {}
        unique_fused = []
        for cand in fused:
            fp = normalize_fingerprint(cand["text"][:300])
            if fp in seen_fingerprints:
                # Mark as near-duplicate and suppress duplicate from dominating top ranks
                cand["near_duplicate_of"] = seen_fingerprints[fp]
                continue
            seen_fingerprints[fp] = cand["letter_id"]
            unique_fused.append(cand)

        # 6. Multi-Passage Cross-Encoder Reranking
        if self.reranker is not None and self.reranker.is_available:
            rerank_res = self.reranker.rerank(
                clean_q, unique_fused,
                top_k_candidates=rerank_top_k,
                aggregation_strategy="max"
            )
            reranked = rerank_res["ranked_candidates"]
        else:
            reranked = unique_fused

        # 7. Multi-Signal Relevance Assessment & Calibrated Abstention
        partition_res = filter_and_partition_results(reranked, clean_q, max_accepted=final_top_k)

        return {
            "query": query,
            "effective_query": effective_query,
            "sources_searched": sources or self.idx.collections_loaded,
            "total_candidates_pooled": len(fused),
            "unique_candidates_after_dedup": len(unique_fused),
            "partition_results": partition_res
        }
