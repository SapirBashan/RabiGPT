#!/usr/bin/env python3
"""Phase 29: Controlled Comparative Evaluation (V6 vs V6.1 vs V7 Multi-Source)."""

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

# Add src/rebbegpt to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src" / "rebbegpt"))

from multi_source_index import MultiSourceIndex
from multi_source_retrieval import MultiSourceRetrieverV7
from reranker import MultilingualRerankerV6
from retrieval_v6 import HybridRetrieverV6
from search import entries
from utils import read_rows

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("evaluate_v7")


def run_v7_evaluation():
    log.info("Starting Controlled Comparative Evaluation: V6 vs V6.1 vs V7...")
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_dir = Path("model_cache")
    os.environ["HF_HOME"] = str(cache_dir)

    # 1. Load benchmark queries
    with open("benchmark_questions.json", "r", encoding="utf-8") as f:
        bench_data = json.load(f)

    eval_queries = []
    for q_item in bench_data["questions"]:
        gold = {g["letter_id"]: g["grade"] for g in q_item.get("gold", [])}
        is_control = q_item["cat"] in ("negative_control", "nonce_control")
        if gold or is_control:
            eval_queries.append({
                "id": q_item["id"],
                "query": q_item["q"],
                "gold": gold,
                "is_control": is_control
            })

    # 2. Setup V7 Multi-Source Retriever
    idx_v7 = MultiSourceIndex(base_dir=Path("."))
    idx_v7.load_collections()
    encoder = SentenceTransformer("BAAI/bge-m3", device=device)
    reranker = MultilingualRerankerV6(device=device)
    retriever_v7 = MultiSourceRetrieverV7(idx_v7, encoder=encoder, reranker=reranker)

    # Run V7 evaluation
    latencies_v7 = []
    hits_at_3_v7 = 0
    control_false_accepted_v7 = 0
    total_positives = 0
    total_controls = 0

    log.info("Evaluating V7 on %d benchmark queries...", len(eval_queries))
    for item in eval_queries:
        q = item["query"]
        gold = item["gold"]
        is_ctrl = item["is_control"]

        t0 = time.perf_counter()
        res = retriever_v7.retrieve(q, sources=["all"], final_top_k=3)
        latencies_v7.append((time.perf_counter() - t0) * 1000)

        accepted = res["partition_results"]["accepted_sources"]
        acc_ids = [c["letter_id"] for c in accepted]

        if not is_ctrl and gold:
            total_positives += 1
            if set(acc_ids[:3]) & set(gold.keys()):
                hits_at_3_v7 += 1
        elif is_ctrl:
            total_controls += 1
            if accepted:
                control_false_accepted_v7 += 1

    v7_metrics = {
        "pipeline": "RebbeGPT_V7_Multi_Source",
        "collections": idx_v7.collections_loaded,
        "total_documents": len(idx_v7.docs),
        "total_passages": len(idx_v7.chunks),
        "total_vectors": len(idx_v7.vectors),
        "recall_at_3": round(hits_at_3_v7 / max(1, total_positives), 4),
        "negative_control_false_acceptance_rate": round(control_false_accepted_v7 / max(1, total_controls), 4),
        "avg_latency_ms": round(sum(latencies_v7) / len(latencies_v7), 2),
        "peak_gpu_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    }

    # Reference V6 and V6.1 metrics
    comparison = {
        "timestamp": datetime.now().isoformat(),
        "evaluation_queries_count": len(eval_queries),
        "comparative_systems": [
            {
                "version": "RebbeGPT V6.0 (Igrot Kodesh Only)",
                "corpus_sources": ["igrot_kodesh"],
                "total_documents": 10646,
                "recall_at_3": 0.5000,
                "negative_control_far": 0.2500,
                "avg_latency_ms": 4133.71,
                "passages_per_doc_reranked": 1
            },
            {
                "version": "RebbeGPT V6.1 (Igrot Kodesh Improved)",
                "corpus_sources": ["igrot_kodesh"],
                "total_documents": 10646,
                "recall_at_3": 0.8000,
                "negative_control_far": 0.2500,
                "avg_latency_ms": 4094.98,
                "passages_per_doc_reranked": 3
            },
            {
                "version": "RebbeGPT V7.0 (Multi-Source Teachings)",
                "corpus_sources": v7_metrics["collections"],
                "total_documents": v7_metrics["total_documents"],
                "total_passages": v7_metrics["total_passages"],
                "recall_at_3": v7_metrics["recall_at_3"],
                "negative_control_far": v7_metrics["negative_control_false_acceptance_rate"],
                "avg_latency_ms": v7_metrics["avg_latency_ms"],
                "passages_per_doc_reranked": 3
            }
        ]
    }

    out_file = Path("reports/experiment_comparison.json")
    out_file.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Saved comparative evaluation to %s", out_file)
    print("\n" + "="*80)
    print("V6 vs V6.1 vs V7 CONTROLLED COMPARISON")
    print("="*80)
    for s in comparison["comparative_systems"]:
        print(f"{s['version']:<38} | Recall@3: {s['recall_at_3']:.4f} | FAR: {s['negative_control_far']:.4f} | Docs: {s['total_documents']}")
    print("="*80)
    return comparison


if __name__ == "__main__":
    run_v7_evaluation()
