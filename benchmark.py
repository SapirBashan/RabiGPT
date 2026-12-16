#!/usr/bin/env python3
"""Phase 11 & V7.1: Academic Benchmark Manager, Multi-Source Blind Review Pooling, and Annotation Schema."""

import csv
import json
import logging
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

# Add src/rebbegpt to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src" / "rebbegpt"))

from multi_source_index import MultiSourceIndex
from multi_source_retrieval import MultiSourceRetrieverV7
from source_registry import SOURCES

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("benchmark")


def load_benchmark_questions(filepath: Path = Path("benchmark_questions.json")) -> Dict:
    if not filepath.exists():
        raise FileNotFoundError(f"Benchmark questions file not found: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def build_blind_review_pool(
    sample_questions_count: int = 50,
    pool_size_per_query: int = 5,
    output_csv: Path = Path("reports/V7_1_human_review.csv")
):
    """
    Pools candidate documents retrieved across all collections, randomizes their presentation order
    to enable unbiased blind human relevance grading without revealing algorithm identities.
    """
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_dir = Path("model_cache")

    log.info("Loading MultiSourceIndex across all available collections...")
    idx = MultiSourceIndex(base_dir=Path("."))
    idx.load_collections()

    log.info("Loading BGE-M3 encoder on %s...", device)
    encoder = SentenceTransformer("BAAI/bge-m3", device=device)
    retriever = MultiSourceRetrieverV7(idx, encoder=encoder)

    bench_data = load_benchmark_questions()
    questions = bench_data["questions"][:sample_questions_count]

    review_rows = []
    random.seed(42)

    log.info("Generating blind multi-source review pool for %d questions...", len(questions))

    for q_item in questions:
        qid = q_item["id"]
        q_text = q_item["q"]
        split = "calibration/dev" if q_item["split"] == "dev" else "held-out/test"
        cat = q_item["cat"]

        # Run cross-collection retrieval
        ret_res = retriever.retrieve(q_text, sources=["all"], bm25_top_k=25, dense_top_k=25, final_top_k=pool_size_per_query)
        candidates = ret_res["partition_results"]["accepted_sources"] + ret_res["partition_results"]["possible_sources"]
        if not candidates:
            candidates = ret_res["partition_results"]["rejected_sources"]

        candidates = candidates[:pool_size_per_query]

        # Shuffle candidates so rank order does not bias the reviewer
        shuffled = list(candidates)
        random.shuffle(shuffled)

        for item in shuffled:
            lid = item.get("document_id") or item.get("letter_id")
            d = idx.docmap.get(lid, {})
            meta = item.get("source_metadata", {})
            col = item.get("collection", "igrot_kodesh")
            col_name = SOURCES.get(col, {}).get("name_he", col)
            text_excerpt = item.get("text", "")[:350].replace("\n", " ").strip()

            # Check existing gold label if verified
            existing_grade = ""
            rev_status = "pending"
            for g in q_item.get("gold", []):
                if g["letter_id"] == lid:
                    existing_grade = str(g["grade"])
                    rev_status = g.get("status", "provisional")

            review_rows.append({
                "Question ID": qid,
                "Split": split,
                "Category": cat,
                "Question Text": q_text,
                "Blind Candidate ID": lid,
                "Collection": col_name,
                "Volume / Part": d.get("volume") or meta.get("volume", ""),
                "Printed Reference": d.get("printed_reference") or d.get("letter") or meta.get("reference", ""),
                "Page": d.get("printed_page") or meta.get("page", ""),
                "Passage Excerpt": text_excerpt,
                "Relevance Grade (0=Irrelevant, 1=Weak, 2=Relevant, 3=Direct)": existing_grade,
                "Review Status": rev_status,
                "Review Notes": ""
            })

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(review_rows[0].keys()))
        writer.writeheader()
        writer.writerows(review_rows)

    # Also write benchmark_review.csv for compatibility
    with open("benchmark_review.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(review_rows[0].keys()))
        writer.writeheader()
        writer.writerows(review_rows)

    log.info("Saved %d blind review items to %s and benchmark_review.csv", len(review_rows), output_csv)


if __name__ == "__main__":
    build_blind_review_pool(sample_questions_count=50)
