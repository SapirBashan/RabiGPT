#!/usr/bin/env python3
"""Phase 11 & V6.1: Production Question-Answering Pipeline, Translation Integration & Result Formatter."""

import html
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from query_expansion import expand_query, normalize_text
from relevance import filter_and_partition_results
from reranker import MultilingualRerankerV6
from retrieval_v6 import HybridRetrieverV6
from translation_v6 import TranslationPipelineV6

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("v6_pipeline")


def format_and_display_v6_answer(
    query: str,
    partition_res: Dict,
    docmap: Dict,
    show_full: bool = False,
    output_dir: Optional[Path] = None,
    translation_pipeline: Optional[TranslationPipelineV6] = None
) -> Dict:
    accepted = partition_res["accepted_sources"]
    possible = partition_res["possible_sources"]
    abstention = partition_res["abstention"]

    print("\n" + "=" * 52)
    print("RebbeGPT V6.1")
    print("=" * 52)
    print(f"\nQuestion:\n{query}")
    print("\nRetrieval method:\nBM25 + BGE-M3 + Weighted RRF + Cross-Encoder Reranker")

    candidate_count = partition_res["accepted_sources_count"] + partition_res["possible_sources_count"] + partition_res["rejected_sources_count"]
    print(f"\nCandidate letters:\n{candidate_count} evaluated across lexical and semantic rankings.")

    if abstention:
        print("\nAccepted letters:\n0 (אין מענה מובהק ומאומת במקורות לשאלה זו — הימנעות ממענה שגוי)")
    else:
        accepted_ids = ", ".join(f"{c['letter_id']} (כרך {c['source_metadata'].get('volume')}, אגרת {c['source_metadata'].get('letter')})" for c in accepted)
        print(f"\nAccepted letters:\n{accepted_ids}")

    display_results = []

    # Primary Display: Accepted Letters (or possible if abstained)
    target_list = accepted if not abstention else possible
    section_title = "Accepted Results" if not abstention else "מקורות אפשריים לבדיקה — לא תשובות מאומתות"

    for idx, c in enumerate(target_list, 1):
        lid = c["letter_id"]
        d = docmap.get(lid, {})
        meta = c.get("source_metadata", {})

        orig_text = c.get("text", "")
        lang = c.get("language") or meta.get("language") or "he"
        notes = d.get("notes", "")

        # Citation boundary verification
        start = c.get("start")
        end = c.get("end")
        doc_text = d.get("text", "")
        citation_verified = None
        if start is not None and end is not None and doc_text:
            citation_verified = (doc_text[start:end] == orig_text)

        # On-demand translation integration (Section 10)
        hebrew_trans = None
        trans_status = "original_hebrew"
        trans_notice = None

        if translation_pipeline is not None:
            t_res = translation_pipeline.translate_passage(
                text=orig_text,
                source_lang=lang,
                content_hash=c.get("source_hash"),
                published_translation=d.get("published_hebrew_translation")
            )
            hebrew_trans = t_res.get("hebrew_translation")
            trans_status = t_res.get("translation_status", "original_hebrew")
            trans_notice = t_res.get("notice")

        print("\n" + "=" * 52)
        print(f"Result {idx} of {len(target_list)} ({section_title})")
        print(f"\nVolume:\n{d.get('volume', meta.get('volume', ''))}")
        print(f"Printed letter number:\n{d.get('letter', meta.get('letter', ''))}")
        print(f"Page:\n{d.get('printed_page', meta.get('printed_page', ''))}")
        print(f"Letter ID:\n{lid}")
        print(f"Original language:\n{lang}")

        print(f"\nBM25 score:\n{c.get('bm25_score', 0.0)}")
        print(f"Dense score:\n{c.get('dense_score')}")
        print(f"RRF score:\n{c.get('rrf_score')}")
        print(f"Reranker score:\n{c.get('reranker_aggregate_score')}")

        print(f"\nRelevance status:\n{c.get('relevance_label')} ({c.get('relevance_category')}) — {'; '.join(c.get('relevance_reasons', []))}")

        if citation_verified is not None:
            print(f"Citation integrity:\n{'VERIFIED (exact match to letter character offsets)' if citation_verified else 'OFFSET MISMATCH'}")

        print(f"\nOriginal passage:\n{orig_text}")

        if lang == "he":
            print("\nTranslation status:\nOriginal Hebrew — no translation required.")
        else:
            if hebrew_trans:
                print(f"\nHebrew translation:\n{hebrew_trans}")
            print(f"Translation status:\n{trans_status}")
            if trans_notice:
                print(f"Translation notice:\n{trans_notice}")

        if show_full and doc_text:
            print(f"\nFull original letter:\n{doc_text}")

        if notes:
            print(f"\nEditorial notes:\n{notes}")

        print(f"\nSource URL:\n{d.get('text_url', meta.get('source_url', ''))}")
        print("=" * 52)

        display_results.append({
            "rank": idx,
            "letter_id": lid,
            "volume": d.get("volume"),
            "letter": d.get("letter"),
            "printed_page": d.get("printed_page"),
            "source_url": d.get("text_url"),
            "language": lang,
            "relevance_category": c.get("relevance_category"),
            "relevance_reasons": c.get("relevance_reasons"),
            "citation_verified": citation_verified,
            "bm25_score": c.get("bm25_score"),
            "dense_score": c.get("dense_score"),
            "rrf_score": c.get("rrf_score"),
            "reranker_score": c.get("reranker_aggregate_score"),
            "all_passage_scores": c.get("all_passage_scores"),
            "original_passage": orig_text,
            "hebrew_translation": hebrew_trans,
            "translation_status": trans_status,
            "translation_notice": trans_notice,
            "full_text": doc_text if show_full else None,
            "editorial_notes": notes
        })

    # Save to data/full/last_answer_v6.json and data/full/last_answer_v6.html
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_file = output_dir / "last_answer_v6.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump({
                "query": query,
                "abstention": abstention,
                "accepted_count": len(accepted),
                "possible_count": len(possible),
                "results": display_results
            }, f, indent=2, ensure_ascii=False)

        # Generate RTL Hebrew HTML
        html_file = output_dir / "last_answer_v6.html"
        html_content = [
            "<!DOCTYPE html>",
            "<html lang='he' dir='rtl'>",
            "<head><meta charset='utf-8'><title>RebbeGPT V6.1</title>",
            "<style>",
            "body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif; max-width: 900px; margin: 30px auto; padding: 20px; line-height: 1.6; background-color: #fcfcfc; color: #222; }",
            "h1 { color: #1a365d; border-bottom: 2px solid #2b6cb0; padding-bottom: 10px; }",
            ".card { background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 20px; margin-bottom: 25px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }",
            ".meta { color: #4a5568; font-size: 0.95em; margin-bottom: 12px; }",
            ".badge { display: inline-block; padding: 3px 8px; border-radius: 4px; font-size: 0.85em; font-weight: bold; }",
            ".badge-accepted { background: #c6f6d5; color: #22543d; }",
            ".badge-possible { background: #feebc8; color: #744210; }",
            ".passage { background: #edf2f7; padding: 15px; border-right: 4px solid #3182ce; margin: 15px 0; border-radius: 4px; font-size: 1.05em; }",
            ".translation { background: #fefcbf; padding: 15px; border-right: 4px solid #d69e2e; margin: 15px 0; border-radius: 4px; }",
            ".notice { font-size: 0.9em; color: #c53030; background: #fff5f5; padding: 10px; border-radius: 4px; margin: 10px 0; }",
            ".notes { font-size: 0.9em; color: #718096; border-top: 1px dashed #cbd5e0; padding-top: 10px; margin-top: 15px; }",
            "</style></head><body>",
            f"<h1>RebbeGPT V6.1 — תשובת המערכת</h1>",
            f"<p><strong>שאילתא:</strong> {html.escape(query)}</p>",
            f"<p><strong>סטטוס מענה:</strong> {'נמצאו מקורות מאומתים' if not abstention else 'הימנעות / מקורות אפשריים בלבד'}</p>"
        ]

        for r in display_results:
            b_class = "badge-accepted" if r["relevance_category"] == "ACCEPTED" else "badge-possible"
            html_content.append("<div class='card'>")
            html_content.append(f"<div class='meta'><strong>כרך {r['volume']} · אגרת {r['letter']} · עמוד {r['printed_page']}</strong> | <span class='badge {b_class}'>{r['relevance_category']}</span></div>")
            html_content.append(f"<p><small>ID: {r['letter_id']} | BM25: {r['bm25_score']} | BGE-M3: {r['dense_score']} | Cross-Encoder Reranker: {r['reranker_score']}</small></p>")
            html_content.append(f"<div class='passage'><strong>קטע רלוונטי במקור:</strong><br>{html.escape(r['original_passage'])}</div>")
            if r["language"] != "he":
                if r["hebrew_translation"]:
                    html_content.append(f"<div class='translation'><strong>תרגום עברי:</strong><br>{html.escape(r['hebrew_translation'])}</div>")
                if r["translation_notice"]:
                    html_content.append(f"<div class='notice'><strong>הודעת תרגום:</strong> {html.escape(r['translation_notice'])}</div>")
            if r["editorial_notes"]:
                html_content.append(f"<div class='notes'><strong>הערות עורכים:</strong><br>{html.escape(r['editorial_notes'])}</div>")
            html_content.append(f"<p><a href='{r['source_url']}' target='_blank'>צפייה במקור המלא באתר חב\"ד אונליין</a></p>")
            html_content.append("</div>")

        html_content.append("</body></html>")
        with open(html_file, "w", encoding="utf-8") as f:
            f.write("\n".join(html_content))

        log.info("Saved V6.1 answers to %s and %s", json_file, html_file)

    return {
        "query": query,
        "abstention": abstention,
        "display_results": display_results
    }


def execute_v6_pipeline(
    query: str,
    retriever: HybridRetrieverV6,
    reranker: MultilingualRerankerV6,
    docmap: Dict,
    top_k: int = 3,
    show_full: bool = False,
    output_dir: Optional[Path] = None,
    translation_pipeline: Optional[TranslationPipelineV6] = None
) -> Dict:
    """End-to-end execution of V6.1 architecture."""
    # Step 1: Hybrid retrieval (BM25 + BGE-M3 + Weighted RRF) with Query Expansion
    ret_res = retriever.retrieve(query, bm25_top_k=100, dense_top_k=100, enable_query_expansion=True)
    candidates = ret_res["candidates"]

    # Step 2: Multi-Passage Cross-Encoder Reranker
    rerank_res = reranker.rerank(query, candidates, top_k_candidates=50, aggregation_strategy="max")
    reranked_candidates = rerank_res["ranked_candidates"]

    # Step 3: Relevance Assessment & Abstention
    partition_res = filter_and_partition_results(reranked_candidates, query, max_accepted=top_k)

    # Step 4: Display and Save with on-demand Translation
    if translation_pipeline is None:
        translation_pipeline = TranslationPipelineV6(mode="full")

    return format_and_display_v6_answer(
        query=query,
        partition_res=partition_res,
        docmap=docmap,
        show_full=show_full,
        output_dir=output_dir,
        translation_pipeline=translation_pipeline
    )
