#!/usr/bin/env python3
"""Phase 22: RebbeGPT V7 Multi-Source Execution & Pipeline Handlers."""

import html
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from multi_source_index import MultiSourceIndex
from multi_source_retrieval import MultiSourceRetrieverV7
from reranker import MultilingualRerankerV6
from source_registry import SOURCES
from translation_v6 import TranslationPipelineV6

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("v7_pipeline")


def format_and_display_v7_answer(
    query: str,
    ret_res: Dict,
    show_full: bool = False
) -> Dict:
    part = ret_res["partition_results"]
    accepted = part["accepted_sources"]
    possible = part["possible_sources"]
    abstention = part["abstention"]
    sources_searched = ", ".join(ret_res.get("sources_searched", []))

    print("\n" + "=" * 60)
    print("RebbeGPT V7 — Multi-Source Teachings Consultation")
    print("=" * 60)
    print(f"\nQuestion:\n{query}")
    print(f"\nSources searched:\n{sources_searched}")
    print("\nRetrieval method:\nMulti-Source BM25 + BGE-M3 + Weighted RRF + Cross-Encoder Reranker")

    candidate_count = ret_res["total_candidates_pooled"]
    print(f"\nCandidate documents:\n{candidate_count} pooled, {ret_res['unique_candidates_after_dedup']} unique after duplicate suppression.")

    if abstention:
        print("\nAccepted documents:\n0 (אין מענה מובהק ומאומת במקורות לשאלה זו — הימנעות ממענה שגוי)")
    else:
        accepted_ids = ", ".join(f"{c.get('document_id', c.get('letter_id'))} [{c.get('collection_name_he')}]" for c in accepted)
        print(f"\nAccepted documents:\n{accepted_ids}")

    target_list = accepted if not abstention else possible
    section_title = "Accepted Sources" if not abstention else "מקורות אפשריים לבדיקה — לא תשובות מאומתות"

    display_results = []
    for idx, c in enumerate(target_list, 1):
        doc_id = c.get("document_id") or c.get("letter_id")
        col_name = c.get("collection_name_he", c.get("collection"))
        meta = c.get("source_metadata", {})
        doc_type = c.get("document_type", "document")
        orig_text = c.get("text", "")
        lang = c.get("language") or meta.get("language") or "he"

        print("\n" + "=" * 60)
        print(f"Result {idx} of {len(target_list)} [{col_name}] ({section_title})")
        print(f"\nCollection:\n{col_name} ({c.get('collection')})")
        print(f"Document type:\n{doc_type}")
        print(f"Volume / Part:\n{meta.get('volume', '')}")
        print(f"Printed reference:\n{meta.get('reference', '')}")
        print(f"Page:\n{meta.get('page', '')}")
        print(f"Document ID:\n{doc_id}")
        print(f"Original language:\n{lang}")

        print(f"\nBM25 score:\n{c.get('bm25_score', 0.0)}")
        print(f"Dense score:\n{c.get('dense_score')}")
        print(f"RRF score:\n{c.get('rrf_score')}")
        print(f"Reranker score:\n{c.get('reranker_aggregate_score')}")

        print(f"\nRelevance status:\n{c.get('relevance_label')} ({c.get('relevance_category')}) — {'; '.join(c.get('relevance_reasons', []))}")

        print(f"\nOriginal passage:\n{orig_text}")

        if lang == "he":
            print("\nTranslation status:\nOriginal Hebrew — no translation required.")
        else:
            if c.get("hebrew_translation"):
                print(f"\nHebrew translation:\n{c.get('hebrew_translation')}")
            print(f"Translation status:\n{c.get('translation_status', 'yiddish_review_required')}")

        print(f"\nSource URL:\n{meta.get('source_url', '')}")
        print("=" * 60)

        display_results.append({
            "rank": idx,
            "document_id": doc_id,
            "collection": c.get("collection"),
            "collection_name_he": col_name,
            "document_type": doc_type,
            "volume": meta.get("volume"),
            "reference": meta.get("reference"),
            "page": meta.get("page"),
            "source_url": meta.get("source_url"),
            "language": lang,
            "relevance_category": c.get("relevance_category"),
            "relevance_reasons": c.get("relevance_reasons"),
            "bm25_score": c.get("bm25_score"),
            "dense_score": c.get("dense_score"),
            "rrf_score": c.get("rrf_score"),
            "reranker_score": c.get("reranker_aggregate_score"),
            "original_passage": orig_text,
            "hebrew_translation": c.get("hebrew_translation"),
            "translation_status": c.get("translation_status", "original_hebrew")
        })

    return {
        "query": query,
        "abstention": abstention,
        "results": display_results
    }


def execute_v7_query(
    query: str,
    retriever: MultiSourceRetrieverV7,
    sources: Optional[List[str]] = None,
    top_k: int = 3,
    show_full: bool = False
) -> Dict:
    ret_res = retriever.retrieve(
        query=query,
        sources=sources,
        final_top_k=top_k
    )
    return format_and_display_v7_answer(query, ret_res, show_full=show_full)
