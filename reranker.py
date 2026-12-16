#!/usr/bin/env python3
"""Phase 4: Multilingual Cross-Encoder Reranker for RebbeGPT V6 using BAAI/bge-reranker-v2-m3."""

import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Add src/rebbegpt to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src" / "rebbegpt"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("reranker")

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_TOP_K = 40
RERANK_BATCH_SIZE = 16
FINAL_TOP_K = 3
MAX_INPUT_LENGTH = 512


class MultilingualRerankerV6:
    """Wrapper around CrossEncoder with letter-level score aggregation and fallback handling."""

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
            log.warning("Failed to load cross-encoder %s: %s. Will fallback to pure hybrid ranking.", self.model_name, e)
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
        Reranks candidates using the cross-encoder.
        
        Aggregation strategies:
          - 'max': Best passage score represents the letter.
          - 'mean_top2': Average of top 2 passage scores represents the letter.
        """
        if not self.is_available or self.model is None:
            log.info("Reranker unavailable; falling back to RRF hybrid ranking without claiming reranking.")
            for r, c in enumerate(candidates, 1):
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

        # Prepare pairs: (query, candidate_passage_text)
        pairs = [(query, c["text"]) for c in candidates_to_score]
        
        log.info("Scoring %d candidate pairs with %s (batch_size=%d)...", len(pairs), self.model_name, batch_size)
        raw_scores = self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        
        # Attach raw reranker scores
        for c, score in zip(candidates_to_score, raw_scores):
            c["reranker_raw_score"] = float(score)
            c["passage_used_for_reranking"] = c["text"][:300] + "..." if len(c["text"]) > 300 else c["text"]

        # Aggregate at letter level (grouping supporting chunks if present)
        letter_groups: Dict[str, List[Dict]] = {}
        for c in candidates_to_score:
            lid = c["letter_id"]
            if lid not in letter_groups:
                letter_groups[lid] = []
            letter_groups[lid].append(c)

        scored_letters = []
        for lid, items in letter_groups.items():
            scores = [x["reranker_raw_score"] for x in items]
            scores_sorted = sorted(scores, reverse=True)
            
            if aggregation_strategy == "mean_top2":
                agg_score = sum(scores_sorted[:2]) / len(scores_sorted[:2])
            else:  # default 'max'
                agg_score = scores_sorted[0]
                
            # Pick the highest scoring chunk as primary representation
            primary_item = next(x for x in items if x["reranker_raw_score"] == scores_sorted[0])
            item_copy = dict(primary_item)
            item_copy["reranker_applied"] = True
            item_copy["reranker_aggregate_score"] = round(agg_score, 6)
            item_copy["aggregation_strategy"] = aggregation_strategy
            item_copy["all_passage_scores"] = [round(s, 6) for s in scores_sorted]
            scored_letters.append(item_copy)

        # Sort descending by reranker_aggregate_score
        scored_letters.sort(key=lambda x: -x["reranker_aggregate_score"])
        
        for rank, c in enumerate(scored_letters, 1):
            c["reranker_rank"] = rank

        # Append remaining candidates that were not reranked (beyond top_k_candidates)
        remaining = candidates[top_k_candidates:]
        for c in remaining:
            c["reranker_applied"] = False
            c["reranker_rank"] = None
            c["reranker_raw_score"] = None
            c["reranker_aggregate_score"] = None
            scored_letters.append(c)

        return {
            "reranker_model": self.model_name,
            "reranker_applied": True,
            "aggregation_strategy": aggregation_strategy,
            "ranked_candidates": scored_letters
        }


if __name__ == "__main__":
    print("Testing MultilingualRerankerV6 initialization...")
    reranker = MultilingualRerankerV6()
    dummy_query = "האם כדאי ללמוד לתואר שני?"
    dummy_candidates = [
        {"letter_id": "l1", "chunk_id": "c1", "text": "בעניין לימודים אקדמיים ומאסטער", "dense_score": 0.6},
        {"letter_id": "l2", "chunk_id": "c2", "text": "על מזג האוויר בתל אביב ורוחות השמיים", "dense_score": 0.5}
    ]
    res = reranker.rerank(dummy_query, dummy_candidates)
    print("Reranked results:")
    for c in res["ranked_candidates"]:
        print(f"Letter: {c['letter_id']} | Score: {c['reranker_aggregate_score']} | Rank: {c['reranker_rank']}")
