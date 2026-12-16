#!/usr/bin/env python3
"""Phase 5 & V7.2: Calibrated Relevance Decision System with Corruption Filtering."""

import logging
from typing import Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("relevance")

# Calibrated cross-encoder thresholds
MIN_RERANKER_DIRECT = 0.0025       # Clear semantic alignment
MIN_RERANKER_ACCEPTABLE = 0.0012   # Lower boundary for exact-phrase support
MIN_RERANKER_RELATED = 0.0005      # Relevant contextual evidence
MIN_DENSE_HIGH_CONFIDENCE = 0.58


def is_corrupted_text(text: str) -> Tuple[bool, str]:
    """Detects text corruption (empty, Unicode replacement char, excessive question marks)."""
    if not text or not text.strip():
        return True, "empty_or_whitespace_text"
    if "\ufffd" in text:
        return True, "unicode_replacement_character_detected"
    q_count = text.count("?")
    if q_count / max(1, len(text)) > 0.15:
        return True, "excessive_question_mark_corruption"
    return False, ""


def assess_candidate_relevance(candidate: Dict, query: str) -> Dict:
    """
    Evaluates multi-signal evidence for a single candidate.
    Categories:
      - DIRECT: Directly addresses the user dilemma.
      - RELATED: Useful contextual or thematic evidence.
      - REJECTED: Superficial, unrelated, or corrupted match.
    """
    text = candidate.get("text", "")
    corrupted, reason = is_corrupted_text(text)
    if corrupted:
        return {
            "category": "REJECTED",
            "category_label": "דחייה — טקסט משובש או ריק",
            "confidence": "NONE",
            "reasons": [f"Corrupted text excluded from retrieval: {reason}."]
        }

    dense_sc = candidate.get("dense_score") or 0.0
    bm25_sc = candidate.get("bm25_score") or 0.0
    bm25_rk = candidate.get("bm25_rank")
    dense_rk = candidate.get("dense_rank")
    rerank_sc = candidate.get("reranker_aggregate_score")
    exact = candidate.get("exact_phrase", False)
    reasons = []

    # Hard rejection for low cross-encoder scores (Noise / Negative Controls)
    if rerank_sc is not None and rerank_sc < MIN_RERANKER_RELATED:
        return {
            "category": "REJECTED",
            "category_label": "דחייה / ראיות בלתי מספקות",
            "confidence": "LOW",
            "reasons": [f"Cross-encoder rejected candidate with negligible score ({rerank_sc:.6f})."]
        }

    # 1. Exact multi-word phrase match with positive cross-encoder confirmation
    if exact and (rerank_sc is None or rerank_sc >= MIN_RERANKER_ACCEPTABLE):
        reasons.append("Exact multi-word phrase match confirmed in text.")
        return {
            "category": "DIRECT",
            "category_label": "מקור ישיר (חישוב אוטומטי)",
            "confidence": "HIGH",
            "reasons": reasons
        }

    # 2. High cross-encoder score directly addressing the question
    # Priority 5 fix: Do NOT reject or demote solely because dense similarity narrowly missed 0.50!
    if rerank_sc is not None and rerank_sc >= MIN_RERANKER_DIRECT:
        reasons.append(f"Strong cross-encoder alignment ({rerank_sc:.6f}) with question intent (dense={dense_sc:.4f}).")
        return {
            "category": "DIRECT",
            "category_label": "מקור ישיר (חישוב אוטומטי)",
            "confidence": "HIGH",
            "reasons": reasons
        }

    # 3. Dual-method agreement confirmed by cross-encoder
    if (bm25_rk is not None and dense_rk is not None and bm25_rk <= 10 and dense_rk <= 10 and
            (rerank_sc is None or rerank_sc >= MIN_RERANKER_ACCEPTABLE)):
        reasons.append(f"Dual-method consensus (BM25 #{bm25_rk}, Dense #{dense_rk}) with cross-encoder support ({rerank_sc}).")
        return {
            "category": "DIRECT",
            "category_label": "מקור ישיר (חישוב אוטומטי)",
            "confidence": "HIGH",
            "reasons": reasons
        }

    # 4. Moderate cross-encoder or elevated dense similarity -> RELATED
    if (rerank_sc is not None and rerank_sc >= MIN_RERANKER_RELATED) or (dense_sc >= MIN_DENSE_HIGH_CONFIDENCE and (rerank_sc is None or rerank_sc >= MIN_RERANKER_RELATED)):
        reasons.append(f"Moderate contextual evidence (reranker={rerank_sc}, dense={dense_sc:.4f}).")
        return {
            "category": "RELATED",
            "category_label": "מקור קשור (חישוב אוטומטי)",
            "confidence": "MODERATE",
            "reasons": reasons
        }

    # 5. Default rejection
    reasons.append(f"Signals below acceptance thresholds (reranker={rerank_sc}, dense={dense_sc:.4f}).")
    return {
        "category": "REJECTED",
        "category_label": "דחייה / ראיות בלתי מספקות",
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
    Partitions candidates into DIRECT, RELATED, and REJECTED categories.
    Enforces abstention when zero candidates qualify as DIRECT.
    """
    direct_list = []
    related_list = []
    rejected_list = []
    corrupted_list = []

    for c in ranked_candidates:
        eval_res = assess_candidate_relevance(c, query)
        annotated_c = dict(c)
        cat = eval_res["category"]
        annotated_c["relevance_category"] = cat
        annotated_c["relevance_label"] = eval_res["category_label"]
        annotated_c["relevance_confidence"] = eval_res["confidence"]
        annotated_c["relevance_reasons"] = eval_res["reasons"]

        if "טקסט משובש" in eval_res["category_label"]:
            corrupted_list.append(annotated_c)
            continue

        if cat == "DIRECT":
            if len(direct_list) < max_accepted:
                direct_list.append(annotated_c)
        elif cat == "RELATED":
            if len(related_list) < max_possible:
                related_list.append(annotated_c)
        else:
            rejected_list.append(annotated_c)

    abstention = len(direct_list) == 0

    return {
        "is_experimental": True,
        "query": query,
        "abstention": abstention,
        "accepted_sources_count": len(direct_list),
        "possible_sources_count": len(related_list),
        "rejected_sources_count": len(rejected_list),
        "corrupted_sources_count": len(corrupted_list),
        "accepted_sources": direct_list,
        "possible_sources": related_list,
        "rejected_sources": rejected_list,
        "corrupted_sources": corrupted_list,
        "summary": "DIRECT" if not abstention else ("RELATED_ONLY" if related_list else "ABSTAINED")
    }


if __name__ == "__main__":
    # Test rh-sdk1bnew failure scenario from Section 5:
    # Dense was 0.495620, but reranker score was 0.008 (high relevance to job transition)
    sdk_doc = {
        "letter_id": "rh-sdk1bnew",
        "exact_phrase": False,
        "dense_score": 0.495620,
        "bm25_score": 4.5,
        "reranker_aggregate_score": 0.008,
        "text": "בעניין עזיבת מקום העבודה בשביל משרה אחרת עם שכר גבוה יותר"
    }
    res = assess_candidate_relevance(sdk_doc, "האם כדאי לעזוב עבודה יציבה בשביל משכורת גבוהה יותר?")
    print(f"rh-sdk1bnew classification: {res['category']} ({res['category_label']})")
    assert res["category"] == "DIRECT", f"Expected DIRECT, got {res['category']}"
    print("Priority 5 fix for rh-sdk1bnew verified successfully!")
