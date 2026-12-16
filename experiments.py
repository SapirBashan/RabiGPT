#!/usr/bin/env python3
"""Phase 9 & V6.1: Rigorous Comparative Experiments with Dev/Test Separation and Dense+Reranker Evaluation."""

import csv
import json
import logging
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Add src/rebbegpt to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src" / "rebbegpt"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("experiments_v6_1")


def compute_dcg(grades: List[int], k: int) -> float:
    dcg = 0.0
    for i, g in enumerate(grades[:k], 1):
        if g > 0:
            dcg += (2**g - 1) / math.log2(i + 1)
    return dcg


def compute_ndcg(retrieved_ids: List[str], gold_dict: Dict[str, int], k: int) -> float:
    if not gold_dict:
        return 0.0
    actual_grades = [gold_dict.get(lid, 0) for lid in retrieved_ids[:k]]
    actual_dcg = compute_dcg(actual_grades, k)
    ideal_grades = sorted(gold_dict.values(), reverse=True)
    ideal_dcg = compute_dcg(ideal_grades, k)
    return (actual_dcg / ideal_dcg) if ideal_dcg > 0 else 0.0


def evaluate_config_on_subset(
    config: Dict,
    queries: List[Dict],
    retriever,
    reranker
) -> Dict:
    import torch
    from relevance import filter_and_partition_results

    cname = config["name"]
    latencies = []
    recalls_at_1 = []
    recalls_at_3 = []
    recalls_at_5 = []
    recalls_at_10 = []

    precisions_at_1 = []
    precisions_at_3 = []
    precisions_at_5 = []
    precisions_at_10 = []

    mrrs_at_5 = []
    mrrs_at_10 = []

    ndcgs_at_3 = []
    ndcgs_at_5 = []
    ndcgs_at_10 = []

    control_accepted_count = 0
    total_controls = 0
    positive_rejected_count = 0
    total_positives = 0
    retrieval_errors = []
    per_query_rows = []

    torch.cuda.reset_peak_memory_stats()

    for item in queries:
        qid = item["id"]
        q = item["query"]
        gold = item["gold"]
        is_control = item["is_control"]

        t0 = time.perf_counter()

        # 1. Retrieval stage
        if config["type"] == "bm25_only":
            res = retriever.retrieve(q, bm25_top_k=100, dense_top_k=0, enable_query_expansion=False)
            candidates = res["candidates"]
        elif config["type"] == "dense_only":
            res = retriever.retrieve(q, bm25_top_k=0, dense_top_k=100, enable_query_expansion=False)
            candidates = res["candidates"]
        elif config["type"] == "dense_plus_reranker":
            # Direct Dense + Reranker without BM25
            res = retriever.retrieve(q, bm25_top_k=0, dense_top_k=100, enable_query_expansion=False)
            candidates = res["candidates"]
            rerank_res = reranker.rerank(q, candidates, top_k_candidates=50, aggregation_strategy="max")
            candidates = rerank_res["ranked_candidates"]
        elif config["type"] == "weighted_rrf":
            res = retriever.retrieve(
                q, bm25_top_k=100, dense_top_k=100, enable_query_expansion=False,
                lexical_weight=1.0, dense_weight=1.5
            )
            candidates = res["candidates"]
        else:
            # Standard hybrid RRF
            res = retriever.retrieve(
                q, bm25_top_k=100, dense_top_k=100,
                enable_query_expansion=config.get("expansion", False)
            )
            candidates = res["candidates"]

        # 2. Reranker stage (if applicable and not already run)
        if config.get("rerank") and config["type"] != "dense_plus_reranker":
            rerank_res = reranker.rerank(
                q, candidates, top_k_candidates=50,
                aggregation_strategy=config.get("rerank_agg", "max")
            )
            candidates = rerank_res["ranked_candidates"]

        # 3. Relevance rejection stage
        if config.get("filter"):
            part_res = filter_and_partition_results(candidates, q, max_accepted=3)
            final_candidates = part_res["accepted_sources"]
        else:
            final_candidates = candidates[:10]

        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies.append(elapsed_ms)

        retrieved_ids = [c["letter_id"] for c in final_candidates]

        # Metric evaluations
        if not is_control and gold:
            total_positives += 1
            gold_set = set(gold.keys())

            if not retrieved_ids or not (set(retrieved_ids) & gold_set):
                positive_rejected_count += 1
                retrieval_errors.append({
                    "config": cname,
                    "qid": qid,
                    "query": q,
                    "gold_targets": " ".join(gold_set),
                    "top_candidates": " ".join(retrieved_ids[:3]),
                    "error_type": "false_rejection"
                })

            for k, lst in [(1, recalls_at_1), (3, recalls_at_3), (5, recalls_at_5), (10, recalls_at_10)]:
                hits = len(set(retrieved_ids[:k]) & gold_set)
                lst.append(hits / len(gold_set))

            for k, lst in [(1, precisions_at_1), (3, precisions_at_3), (5, precisions_at_5), (10, precisions_at_10)]:
                hits = len(set(retrieved_ids[:k]) & gold_set)
                lst.append(hits / k)

            for k, lst in [(5, mrrs_at_5), (10, mrrs_at_10)]:
                pos = next((i for i, lid in enumerate(retrieved_ids[:k], 1) if lid in gold_set), None)
                lst.append(1.0 / pos if pos else 0.0)

            ndcgs_at_3.append(compute_ndcg(retrieved_ids, gold, 3))
            ndcgs_at_5.append(compute_ndcg(retrieved_ids, gold, 5))
            ndcgs_at_10.append(compute_ndcg(retrieved_ids, gold, 10))

        elif is_control:
            total_controls += 1
            if retrieved_ids:
                control_accepted_count += 1
                retrieval_errors.append({
                    "config": cname,
                    "qid": qid,
                    "query": q,
                    "gold_targets": "NONE",
                    "top_candidates": " ".join(retrieved_ids[:3]),
                    "error_type": "false_acceptance"
                })

        per_query_rows.append({
            "config": cname,
            "qid": qid,
            "query": q,
            "is_control": is_control,
            "latency_ms": round(elapsed_ms, 2),
            "top_retrieved": " ".join(retrieved_ids[:3]),
            "gold_targets": " ".join(gold.keys()) if gold else "NONE",
            "gold_hit_top3": bool(set(retrieved_ids[:3]) & set(gold.keys())) if gold else False
        })

    peak_gpu_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    latencies_sorted = sorted(latencies) if latencies else [0.0]
    avg_lat = round(sum(latencies) / max(1, len(latencies)), 2)
    med_lat = round(latencies_sorted[len(latencies_sorted) // 2], 2)
    p95_idx = int(0.95 * len(latencies_sorted))
    p95_lat = round(latencies_sorted[min(p95_idx, len(latencies_sorted) - 1)], 2)

    return {
        "config_name": cname,
        "queries_evaluated": len(queries),
        "recall_at_1": round(sum(recalls_at_1) / max(1, len(recalls_at_1)), 4),
        "recall_at_3": round(sum(recalls_at_3) / max(1, len(recalls_at_3)), 4),
        "recall_at_5": round(sum(recalls_at_5) / max(1, len(recalls_at_5)), 4),
        "recall_at_10": round(sum(recalls_at_10) / max(1, len(recalls_at_10)), 4),
        "precision_at_1": round(sum(precisions_at_1) / max(1, len(precisions_at_1)), 4),
        "precision_at_3": round(sum(precisions_at_3) / max(1, len(precisions_at_3)), 4),
        "precision_at_5": round(sum(precisions_at_5) / max(1, len(precisions_at_5)), 4),
        "precision_at_10": round(sum(precisions_at_10) / max(1, len(precisions_at_10)), 4),
        "mrr_at_5": round(sum(mrrs_at_5) / max(1, len(mrrs_at_5)), 4),
        "mrr_at_10": round(sum(mrrs_at_10) / max(1, len(mrrs_at_10)), 4),
        "ndcg_at_3": round(sum(ndcgs_at_3) / max(1, len(ndcgs_at_3)), 4),
        "ndcg_at_5": round(sum(ndcgs_at_5) / max(1, len(ndcgs_at_5)), 4),
        "ndcg_at_10": round(sum(ndcgs_at_10) / max(1, len(ndcgs_at_10)), 4),
        "negative_control_false_acceptance_rate": round(control_accepted_count / max(1, total_controls), 4),
        "positive_query_false_rejection_rate": round(positive_rejected_count / max(1, total_positives), 4),
        "latency_avg_ms": avg_lat,
        "latency_median_ms": med_lat,
        "latency_p95_ms": p95_lat,
        "peak_gpu_vram_gb": peak_gpu_gb,
        "retrieval_errors": retrieval_errors,
        "per_query_rows": per_query_rows
    }


def run_comparative_experiments(mode: str = "full"):
    import torch
    from config import DATA, EMBED_MODEL
    from ml_worker import imports, load
    from reranker import MultilingualRerankerV6
    from retrieval_v6 import HybridRetrieverV6
    from search import entries
    from utils import read_rows

    root = DATA / mode
    log.info("Loading corpus from %s...", root)
    docs = read_rows(root / "originals.jsonl")
    chunks = read_rows(root / "chunks.jsonl")
    index = entries(chunks)

    np_mod, torch_mod, Model, Tokenizer, Encoder, langdetect, device, versions = imports()
    log.info("Loading encoder %s on %s...", EMBED_MODEL, device)
    _, _, encoder, vectors = load(root, np_mod, Encoder, device)

    log.info("Initializing HybridRetrieverV6 (BM25 + BGE-M3)...")
    retriever = HybridRetrieverV6(docs, chunks, index, vectors=vectors, encoder=encoder)

    log.info("Initializing MultilingualRerankerV6...")
    reranker = MultilingualRerankerV6(device=device)

    # Load benchmark questions
    with open("benchmark_questions.json", "r", encoding="utf-8") as f:
        bench_data = json.load(f)

    # Separate verified gold queries vs provisional queries vs control queries
    verified_queries = []
    provisional_queries = []
    control_queries = []

    for q_item in bench_data["questions"]:
        gold = {g["letter_id"]: g["grade"] for g in q_item.get("gold", [])}
        is_control = q_item["cat"] in ("negative_control", "nonce_control")
        has_verified_gold = any(g.get("status") == "verified" for g in q_item.get("gold", []))

        item_dict = {
            "id": q_item["id"],
            "query": q_item["q"],
            "category": q_item["cat"],
            "split": q_item["split"],
            "gold": gold,
            "is_control": is_control,
            "is_verified": has_verified_gold
        }

        if is_control:
            control_queries.append(item_dict)
        elif has_verified_gold:
            verified_queries.append(item_dict)
        else:
            provisional_queries.append(item_dict)

    log.info("Benchmark breakdown: %d verified positive queries, %d negative controls, %d provisional queries.",
             len(verified_queries), len(control_queries), len(provisional_queries))

    # Core evaluation queries (Verified positives + Negative controls)
    core_eval_set = verified_queries + control_queries

    # Configurations per Section 6 & 17
    configs = [
        {"name": "BM25_Only", "type": "bm25_only"},
        {"name": "Dense_BGE_M3_Only", "type": "dense_only"},
        {"name": "Dense_Plus_Reranker", "type": "dense_plus_reranker"},
        {"name": "Hybrid_RRF_Unweighted", "type": "hybrid", "expansion": False, "rerank": False, "filter": False},
        {"name": "Hybrid_RRF_Weighted", "type": "weighted_rrf", "expansion": False, "rerank": False, "filter": False},
        {"name": "Hybrid_Plus_Expansion", "type": "hybrid", "expansion": True, "rerank": False, "filter": False},
        {"name": "Hybrid_Plus_Reranker_Max", "type": "hybrid", "expansion": False, "rerank": True, "rerank_agg": "max", "filter": False},
        {"name": "Hybrid_Plus_Reranker_MeanTop2", "type": "hybrid", "expansion": False, "rerank": True, "rerank_agg": "mean_top2", "filter": False},
        {"name": "Full_Pipeline_V6_1", "type": "hybrid", "expansion": True, "rerank": True, "rerank_agg": "max", "filter": False},
        {"name": "Full_V6_1_With_Rejection", "type": "hybrid", "expansion": True, "rerank": True, "rerank_agg": "max", "filter": True}
    ]

    all_summaries = []
    all_errors = []
    all_query_rows = []

    # Evaluate each config
    for cfg in configs:
        log.info("Running evaluation for configuration: %s...", cfg["name"])
        res = evaluate_config_on_subset(cfg, core_eval_set, retriever, reranker)
        all_summaries.append(res)
        all_errors.extend(res.pop("retrieval_errors"))
        all_query_rows.extend(res.pop("per_query_rows"))

    # Also evaluate split separation on the full pipeline: dev vs test
    dev_queries = [q for q in core_eval_set if q["split"] == "dev"]
    test_queries = [q for q in core_eval_set if q["split"] == "test"]
    log.info("Evaluating dev split (%d queries) and held-out test split (%d queries)...",
             len(dev_queries), len(test_queries))

    dev_res = evaluate_config_on_subset(configs[-1], dev_queries, retriever, reranker)
    test_res = evaluate_config_on_subset(configs[-1], test_queries, retriever, reranker)
    dev_res.pop("retrieval_errors", None)
    dev_res.pop("per_query_rows", None)
    test_res.pop("retrieval_errors", None)
    test_res.pop("per_query_rows", None)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. JSON report
    report_json = {
        "timestamp": datetime.now().isoformat(),
        "mode": mode,
        "configurations": all_summaries,
        "split_evaluation": {
            "dev_split": dev_res,
            "test_split": test_res
        },
        "benchmark_partition": {
            "verified_positives_count": len(verified_queries),
            "negative_controls_count": len(control_queries),
            "provisional_unverified_count": len(provisional_queries)
        }
    }
    with open(reports_dir / "experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(report_json, f, indent=2, ensure_ascii=False)
    log.info("Saved reports/experiment_results.json")

    # 2. CSV report
    csv_fields = [
        "config_name", "queries_evaluated", "recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10",
        "precision_at_1", "precision_at_3", "precision_at_5", "precision_at_10",
        "mrr_at_5", "mrr_at_10", "ndcg_at_3", "ndcg_at_5", "ndcg_at_10",
        "negative_control_false_acceptance_rate", "positive_query_false_rejection_rate",
        "latency_avg_ms", "latency_median_ms", "latency_p95_ms", "peak_gpu_vram_gb"
    ]
    with open(reports_dir / "experiment_results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in all_summaries:
            row = {k: r[k] for k in csv_fields}
            writer.writerow(row)
    log.info("Saved reports/experiment_results.csv")

    # 3. Retrieval Errors CSV
    with open(reports_dir / "retrieval_errors.csv", "w", encoding="utf-8", newline="") as f:
        if all_errors:
            writer = csv.DictWriter(f, fieldnames=["config", "qid", "query", "gold_targets", "top_candidates", "error_type"])
            writer.writeheader()
            writer.writerows(all_errors)
        else:
            f.write("config,qid,query,gold_targets,top_candidates,error_type\n")
    log.info("Saved reports/retrieval_errors.csv")

    # 4. Per Query Results CSV
    with open(reports_dir / "per_query_results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config", "qid", "query", "is_control", "latency_ms", "top_retrieved", "gold_targets", "gold_hit_top3"])
        writer.writeheader()
        writer.writerows(all_query_rows)
    log.info("Saved reports/per_query_results.csv")

    # Print summary table
    print("\n" + "=" * 105)
    print("V6.1 COMPARATIVE ABLATION EXPERIMENTS SUMMARY")
    print("=" * 105)
    print(f"{'Config Name':<32} | {'Recall@3':<8} | {'MRR@5':<8} | {'nDCG@5':<8} | {'FAR (Ctrl)':<10} | {'Avg Lat (ms)':<12}")
    print("-" * 105)
    for r in all_summaries:
        print(f"{r['config_name']:<32} | {r['recall_at_3']:<8.4f} | {r['mrr_at_5']:<8.4f} | {r['ndcg_at_5']:<8.4f} | {r['negative_control_false_acceptance_rate']:<10.4f} | {r['latency_avg_ms']:<12.2f}")
    print("=" * 105)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "pilot"], default="full")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        return run_comparative_experiments(args.mode)

    from config import HOME
    from environment import child_env
    py = HOME / ".venv-ml-312" / "bin" / "python"
    if not py.exists():
        raise SystemExit("Existing ML environment (.venv-ml-312) not found!")

    env = child_env()
    log.info("Dispatching V6.1 experiments to ML environment: %s", py)
    cmd = [str(py), "-u", str(Path(__file__).resolve()), "--worker", "--mode", args.mode]
    return subprocess.call(cmd, cwd=HOME, env=env)


if __name__ == "__main__":
    main()
