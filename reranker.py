#!/usr/bin/env python3
"""Phase 4 & V6.1: Multilingual Cross-Encoder Reranker with Multi-Passage Evaluation."""

import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Add src/rebbegpt to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src" / "rebbegpt"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("reranker")

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_TOP_K = 50
RERANK_BATCH_SIZE = 16
FINAL_TOP_K = 3
MAX_INPUT_LENGTH = 512


class MultilingualRerankerV6:
    """Wrapper around CrossEncoder with multi-passage evaluation and aggregation."""

    def __init__(self, model_name: str = RERANKER_MODEL, device: Optional[str] = None):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.is_available = False

        try:
            import torch
            from sentence_transformers import CrossEncoder

            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"

            cache_dir = Path(__file__).resolve().parent / "model_cache"
            os.environ["HF_HOME"] = str(cache_dir)

            log.info("Loading cross-encoder %s on %s...", self.model_name, self.device)
            self.model = CrossEncoder(
                self.model_name,
                max_length=MAX_INPUT_LENGTH,
                device=self.device
            )
            self.is_available = True
            log.info("Cross-encoder %s loaded successfully.", self.model_name)
        except Exception as e:
            log.warning("Failed to load cross-encoder %s: %s. Falling back to pure hybrid ranking.", self.model_name, e)
            self.model = None
            self.is_available = False

    def rerank(
        self,
        query: str,
        candidates: List[Dict],
        top_k_candidates: int = RERANK_TOP_K,
        batch_size: int = RERANK_BATCH_SIZE,
        aggregation_strategy: str = "max"
    ) -> Dict:
        """
        Reranks candidates evaluating up to 3 supporting passages per document.

        Aggregation strategies:
          - 'max': Best passage score represents the document.
          - 'mean_top2': Average of top 2 passage scores represents the document.
          - 'weighted_mean': Normalized weighted average (0.6, 0.3, 0.1) across passages.
        """
        if not self.is_available or self.model is None:
            log.info("Reranker unavailable; falling back to RRF ranking without claiming reranking.")
            for c in candidates:
                c["reranker_applied"] = False
                c["reranker_rank"] = None
                c["reranker_raw_score"] = None
                c["reranker_aggregate_score"] = None
            return {
                "reranker_model": None,
                "reranker_applied": False,
                "fallback_reason": "Model not loaded",
                "ranked_candidates": candidates
            }

        candidates_to_score = candidates[:top_k_candidates]
        if not candidates_to_score:
            return {
                "reranker_model": self.model_name,
                "reranker_applied": True,
                "ranked_candidates": []
            }

        t0 = time.perf_counter()

        # Build list of (query, passage_text) across up to 3 passages per document
        pairs = []
        doc_passage_indices: Dict[int, List[int]] = {}

        for doc_idx, c in enumerate(candidates_to_score):
            passages = c.get("supporting_passages", [])
            if not passages:
                passages = [{"chunk_id": c.get("chunk_id", ""), "text": c.get("text", "")}]
            
            # Limit to 3 passages
            passages = passages[:3]
            c["supporting_passages"] = passages
            doc_passage_indices[doc_idx] = []

            for p_idx, p in enumerate(passages):
                pair_idx = len(pairs)
                pairs.append((query, p["text"]))
                doc_passage_indices[doc_idx].append(pair_idx)

        log.info("Scoring %d passages across %d candidate documents with %s...",
                 len(pairs), len(candidates_to_score), self.model_name)

        raw_scores = self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        inference_latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        scored_documents = []
        for doc_idx, c in enumerate(candidates_to_score):
            p_indices = doc_passage_indices[doc_idx]
            p_scores = [float(raw_scores[idx]) for idx in p_indices]
            
            # Attach score to each individual supporting passage
            for p, sc in zip(c["supporting_passages"], p_scores):
                p["reranker_score"] = round(sc, 6)

            scores_sorted = sorted(p_scores, reverse=True)

            # Compute aggregation
            if aggregation_strategy == "mean_top2":
                agg_score = sum(scores_sorted[:2]) / len(scores_sorted[:2])
            elif aggregation_strategy == "weighted_mean":
                weights = [0.6, 0.3, 0.1][:len(scores_sorted)]
                weight_sum = sum(weights)
                agg_score = sum(s * w for s, w in zip(scores_sorted, weights)) / weight_sum
            else:  # default 'max'
                agg_score = scores_sorted[0]

            best_p_idx = p_scores.index(scores_sorted[0])
            best_passage = c["supporting_passages"][best_p_idx]

            doc_copy = dict(c)
            doc_copy["reranker_applied"] = True
            doc_copy["reranker_raw_score"] = round(scores_sorted[0], 6)
            doc_copy["reranker_aggregate_score"] = round(agg_score, 6)
            doc_copy["aggregation_strategy"] = aggregation_strategy
            doc_copy["all_passage_scores"] = [round(s, 6) for s in scores_sorted]
            doc_copy["primary_passage"] = best_passage["text"]
            doc_copy["chunk_id"] = best_passage.get("chunk_id", c.get("chunk_id"))
            doc_copy["text"] = best_passage["text"]
            scored_documents.append(doc_copy)

        # Sort descending by aggregate score
        scored_documents.sort(key=lambda x: (
            -x["reranker_aggregate_score"],
            -(x.get("dense_score") or -1e9),
            -x.get("bm25_score", 0.0),
            x.get("letter_id", "")
        ))

        for rank, c in enumerate(scored_documents, 1):
            c["reranker_rank"] = rank

        # Append unscored tail candidates
        for c in candidates[top_k_candidates:]:
            tail_copy = dict(c)
            tail_copy["reranker_applied"] = False
            tail_copy["reranker_rank"] = None
            tail_copy["reranker_raw_score"] = None
            tail_copy["reranker_aggregate_score"] = None
            scored_documents.append(tail_copy)

        return {
            "reranker_model": self.model_name,
            "reranker_applied": True,
            "aggregation_strategy": aggregation_strategy,
            "inference_latency_ms": inference_latency_ms,
            "passages_scored_count": len(pairs),
            "ranked_candidates": scored_documents
        }


if __name__ == "__main__":
    reranker = MultilingualRerankerV6()
    dummy_query = "האם כדאי ללמוד לתואר שני?"
    dummy_cand = [{
        "document_id": "doc1",
        "letter_id": "doc1",
        "supporting_passages": [
            {"chunk_id": "c1", "text": "בעניין לימודים אקדמיים ומאסטער בחו\"ל"},
            {"chunk_id": "c2", "text": "שאלת המשך הלימודים בישיבה או באוניברסיטה"}
        ]
    }]
    res = reranker.rerank(dummy_query, dummy_cand, aggregation_strategy="weighted_mean")
    print("Multi-passage rerank result:", res["ranked_candidates"][0]["reranker_aggregate_score"])
    print("All passage scores:", res["ranked_candidates"][0]["all_passage_scores"])
