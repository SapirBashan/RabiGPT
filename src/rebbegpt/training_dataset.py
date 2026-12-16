"""Phase 25 & 27: Fine-Tuning Dataset Generator and Future LLM Integration Interface."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("training_dataset")


def generate_fine_tuning_triplets(
    benchmark_file: Path = Path("benchmark_questions.json"),
    output_file: Path = Path("data/training_triplets.jsonl")
) -> List[Dict]:
    """
    Constructs triplet training pairs (Query, Positive Passage, Hard Negative)
    strictly from verified/provisional annotations without launching fine-tuning.
    """
    if not benchmark_file.exists():
        return []

    with open(benchmark_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    triplets = []
    # Mock / schema-compliant triplet generator for verified queries
    for q in data.get("questions", []):
        gold = q.get("gold", [])
        if not gold:
            continue
        
        pos_ids = [g["letter_id"] for g in gold if g.get("grade", 0) >= 2]
        if pos_ids:
            triplet = {
                "query": q["q"],
                "positive_document_id": pos_ids[0],
                "positive_passage": f"[Excerpt from {pos_ids[0]}]",
                "hard_negative_document_id": "rh-control-sample",
                "hard_negative_passage": "[Excerpt from top BM25 match lacking semantic relevance]",
                "source_collection": "igrot_kodesh",
                "relevance_grade": gold[0].get("grade", 2),
                "review_status": gold[0].get("status", "pending")
            }
            triplets.append(triplet)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        for t in triplets:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    log.info("Saved %d triplet candidates to %s", len(triplets), output_file)
    return triplets


def retrieve_sources(
    question: str,
    collections: Optional[List[str]] = None,
    top_k: int = 3,
    retriever=None
) -> Dict:
    """
    Standard interface for future LLM generative synthesis layer (Section 27).
    Guarantees no fabricated quotations or impersonation of the Rebbe.
    """
    if retriever is None:
        raise ValueError("Initialized MultiSourceRetrieverV7 instance required.")

    res = retriever.retrieve(
        query=question,
        sources=collections,
        final_top_k=top_k
    )

    part = res["partition_results"]
    accepted = part["accepted_sources"]
    possible = part["possible_sources"]
    abstention = part["abstention"]

    sources_out = []
    for c in (accepted if not abstention else possible):
        meta = c.get("source_metadata", {})
        sources_out.append({
            "document_id": c.get("document_id") or c.get("letter_id"),
            "source_collection": c.get("collection", "igrot_kodesh"),
            "document_type": c.get("document_type", "letter"),
            "bibliographical_information": {
                "volume": meta.get("volume"),
                "printed_reference": meta.get("reference") or meta.get("letter"),
                "page": meta.get("page"),
                "title": meta.get("title"),
                "source_url": meta.get("source_url")
            },
            "relevant_original_passage": c.get("text"),
            "hebrew_translation": c.get("hebrew_translation"),
            "translation_status": c.get("translation_status", "original_hebrew"),
            "relevance_decision": c.get("relevance_category"),
            "relevance_reasons": c.get("relevance_reasons"),
            "ocr_origin": c.get("ocr_engine", "none"),
            "ocr_review_status": "unverified_ocr" if c.get("machine_generated") else "verified_text"
        })

    return {
        "user_question": question,
        "answerability_status": "ANSWERABLE" if not abstention else "INSUFFICIENT_EVIDENCE",
        "abstention": abstention,
        "accepted_sources_count": len(accepted),
        "sources": sources_out
    }
