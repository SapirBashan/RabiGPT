#!/usr/bin/env python3
"""Phase 8: Academic benchmark manager, blind candidate pooling, and review workflow for RebbeGPT V6."""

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

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("benchmark")


def load_benchmark_questions(filepath: Path = Path("benchmark_questions.json")) -> Dict:
    if not filepath.exists():
        raise FileNotFoundError(f"Benchmark questions file not found: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def build_blind_review_pool(mode: str = "full", sample_questions_count: int = 15, pool_size_per_query: int = 5):
    """
    Pools candidate letters retrieved across algorithms, randomizes their presentation order
    to enable unbiased blind human relevance grading without revealing algorithm identities.
    """
    from retrieval_v6 import HybridRetrieverV6
    from utils import read_rows
    from ml_worker import imports, load
    from config import DATA, EMBED_MODEL
    from search import entries
    
    root = DATA / mode
    log.info("Loading corpus from %s...", root)
    docs = read_rows(root / "originals.jsonl")
    chunks = read_rows(root / "chunks.jsonl")
    index = entries(chunks)
    docmap = {d["id"]: d for d in docs}

    np, torch, Model, Tokenizer, Encoder, langdetect, device, versions = imports()
    log.info("Loading encoder %s on %s...", EMBED_MODEL, device)
    _, _, encoder, vectors = load(root, np, Encoder, device)

    retriever = HybridRetrieverV6(docs, chunks, index, vectors=vectors, encoder=encoder)

    bench_data = load_benchmark_questions()
    questions = bench_data["questions"][:sample_questions_count]

    review_rows = []
    random.seed(42)

    log.info("Generating blind candidate review pool for %d questions...", len(questions))

    for q_item in questions:
        qid = q_item["id"]
        q_text = q_item["q"]
        split = q_item["split"]
        cat = q_item["cat"]

        # Run hybrid retrieval
        ret_res = retriever.retrieve(q_text, bm25_top_k=pool_size_per_query, dense_top_k=pool_size_per_query)
        candidates = ret_res["candidates"][:pool_size_per_query]

        # Shuffle candidates so rank order does not bias the reviewer
        shuffled = list(candidates)
        random.shuffle(shuffled)

        for item in shuffled:
            lid = item["letter_id"]
            d = docmap.get(lid, {})
            text_excerpt = item.get("text", "")[:350].replace("\n", " ").strip()
            
            # Check existing gold label if verified
            existing_grade = ""
            for g in q_item.get("gold", []):
                if g["letter_id"] == lid:
                    existing_grade = str(g["grade"])

            review_rows.append({
                "Question ID": qid,
                "Split": split,
                "Category": cat,
                "Question Text": q_text,
                "Blind Candidate ID": lid,
                "Volume": d.get("volume", ""),
                "Letter": d.get("letter", ""),
                "Printed Page": d.get("printed_page", ""),
                "Passage Excerpt": text_excerpt,
                "Relevance Grade (0=Irrelevant, 1=Weak, 2=Relevant, 3=Direct)": existing_grade,
                "Review Notes": ""
            })

    # Save to CSV
    csv_path = Path("benchmark_review.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(review_rows[0].keys()))
        writer.writeheader()
        writer.writerows(review_rows)

    log.info("Blind review pool with %d candidate items exported to %s", len(review_rows), csv_path)


if __name__ == "__main__":
    build_blind_review_pool()
