#!/usr/bin/env python3
"""Phase 5: Relevance assessment and abstention mechanism for RebbeGPT V6.

Distinguishes:
  - Accepted relevant source (מאומת / סבירות גבוהה)
  - Possible relevant candidate (מקורות אפשריים לבדיקה — לא תשובות מאומתות)
  - Insufficient evidence (דחייה / אין מענה מבוסס במקורות)
"""

import logging
from typing import Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("relevance")

# Configurable calibration thresholds (marked experimental per project specification)
MIN_RERANKER_HIGH_CONFIDENCE = 0.005
MIN_RERANKER_MODERATE = 0.0005
MIN_DENSE_HIGH_CONFIDENCE = 0.58
MIN_DENSE_MODERATE = 0.50


def assess_candidate_relevance(candidate: Dict, query: str) -> Dict:
    """
    Evaluates multi-signal evidence for a single candidate.
    Signals:
      - reranker_aggregate_score (Cross-Encoder)
      - dense_score (BGE-M3 cosine similarity)
      - bm25_rank & bm25_score (Lexical match)
      - exact_phrase (Direct verbatim quote)
      - method_agreement (present in both lexical and dense top tiers)
    """
    reasons = []
    
    dense_sc = candidate.get("dense_score") or 0.0
    bm25_sc = candidate.get("bm25_score") or 0.0
    bm25_rk = candidate.get("bm25_rank")
    dense_rk = candidate.get("dense_rank")
    rerank_sc = candidate.get("reranker_aggregate_score")
    exact = candidate.get("exact_phrase", False)

    # 1. Exact multi-word phrase match
    if exact and (rerank_sc is None or rerank_sc > 1e-4):
        reasons.append("Exact multi-word phrase match confirmed in text.")
        return {
            "category": "ACCEPTED",
            "category_label": "מקור מאומת",
            "confidence": "HIGH",
            "reasons": reasons
        }

    # 2. Strong reranker confirmation
    if rerank_sc is not None:
        if rerank_sc >= MIN_RERANKER_HIGH_CONFIDENCE and dense_sc >= MIN_DENSE_MODERATE:
            reasons.append(f"High cross-encoder score ({rerank_sc:.6f}) with strong semantic similarity ({dense_sc:.4f}).")
            return {
                "category": "ACCEPTED",
                "category_label": "מקור מאומת",
                "confidence": "HIGH",
                "reasons": reasons
            }
        elif rerank_sc >= MIN_RERANKER_MODERATE:
            reasons.append(f"Moderate cross-encoder support ({rerank_sc:.6f}).")
            return {
                "category": "POSSIBLE",
                "category_label": "מקור אפשרי לבדיקה",
                "confidence": "MODERATE",
                "reasons": reasons
            }

    # 3. Dual-method top agreement (in top 10 of both BM25 and Dense)
    if bm25_rk is not None and dense_rk is not None and bm25_rk <= 10 and dense_rk <= 10:
        reasons.append(f"Strong dual-method consensus: BM25 rank #{bm25_rk} and Dense rank #{dense_rk}.")
        return {
            "category": "ACCEPTED",
            "category_label": "מקור מאומת",
            "confidence": "HIGH",
            "reasons": reasons
        }

    # 4. Moderate semantic similarity without cross-encoder rejection
    if dense_sc >= MIN_DENSE_HIGH_CONFIDENCE and (rerank_sc is None or rerank_sc > 1e-4):
        reasons.append(f"Elevated dense similarity ({dense_sc:.4f}).")
        return {
            "category": "POSSIBLE",
            "category_label": "מקור אפשרי לבדיקה",
            "confidence": "MODERATE",
            "reasons": reasons
        }

    # 5. Fallback: Insufficient evidence
    reasons.append("Signals below acceptance thresholds; insufficient evidence for relevance.")
    return {
        "category": "INSUFFICIENT_EVIDENCE",
        "category_label": "ראיות בלתי מספקות",
        "confidence": "LOW",
        "reasons": reasons
    }


def filter_and_partition_results(
    ranked_candidates: List[Dict],
    query: str,
    max_accepted: int = 3,
    max_possible: int = 3
) -> Dict:
    """
    Partitions candidates into Accepted, Possible, and Rejected categories.
    Enforces abstention when zero candidates meet the acceptance bar.
    """
    accepted = []
    possible = []
    rejected = []

    for c in ranked_candidates:
        eval_res = assess_candidate_relevance(c, query)
        annotated_c = dict(c)
        annotated_c["relevance_category"] = eval_res["category"]
        annotated_c["relevance_label"] = eval_res["category_label"]
        annotated_c["relevance_confidence"] = eval_res["confidence"]
        annotated_c["relevance_reasons"] = eval_res["reasons"]

        if eval_res["category"] == "ACCEPTED":
            if len(accepted) < max_accepted:
                accepted.append(annotated_c)
        elif eval_res["category"] == "POSSIBLE":
            if len(possible) < max_possible:
                possible.append(annotated_c)
        else:
            rejected.append(annotated_c)

    abstention = len(accepted) == 0

    return {
        "is_experimental": True,
        "query": query,
        "abstention": abstention,
        "accepted_sources_count": len(accepted),
        "possible_sources_count": len(possible),
        "rejected_sources_count": len(rejected),
        "accepted_sources": accepted,
        "possible_sources": possible,
        "summary": "ACCEPTED" if not abstention else ("POSSIBLE_ONLY" if possible else "ABSTAINED")
    }


if __name__ == "__main__":
    test_cases = [
        {"letter_id": "doc1", "exact_phrase": True, "dense_score": 0.58, "reranker_aggregate_score": 0.05},
        {"letter_id": "doc2", "exact_phrase": False, "dense_score": 0.56, "reranker_aggregate_score": 0.008},
        {"letter_id": "doc3", "exact_phrase": False, "dense_score": 0.51, "reranker_aggregate_score": 0.0006},
        {"letter_id": "doc4", "exact_phrase": False, "dense_score": 0.42, "bm25_score": 0.0, "reranker_aggregate_score": 1e-6}
    ]
    res = filter_and_partition_results(test_cases, "שאלה לבדיקה")
    print(f"Abstention: {res['abstention']}")
    print(f"Accepted: {res['accepted_sources_count']}, Possible: {res['possible_sources_count']}, Rejected: {res['rejected_sources_count']}")
    for a in res["accepted_sources"]:
        print("Accepted ID:", a["letter_id"], a["relevance_reasons"])
