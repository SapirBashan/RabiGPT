#!/usr/bin/env python3
"""Phase 9: Scientific comparative experiments (A-G) and ablation evaluation for RebbeGPT V6."""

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
log = logging.getLogger("experiments")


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


def run_comparative_experiments(mode: str = "full"):
    import numpy as np
    import torch
    from config import DATA, EMBED_MODEL
    from ml_worker import imports, load
    from relevance import filter_and_partition_results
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

    log.info("Initializing HybridRetrieverV6...")
    retriever = HybridRetrieverV6(docs, chunks, index, vectors=vectors, encoder=encoder)

    log.info("Initializing MultilingualRerankerV6...")
    reranker = MultilingualRerankerV6(device=device)

    # Load benchmark questions
    with open("benchmark_questions.json", "r", encoding="utf-8") as f:
        bench_data = json.load(f)

    # Use all questions having verified gold labels or acting as negative/nonce controls
    eval_queries = []
    for q_item in bench_data["questions"]:
        gold = {g["letter_id"]: g["grade"] for g in q_item.get("gold", [])}
        is_control = q_item["cat"] in ("negative_control", "nonce_control")
        if gold or is_control:
            eval_queries.append({
                "id": q_item["id"],
                "query": q_item["q"],
                "category": q_item["cat"],
                "split": q_item["split"],
                "gold": gold,
                "is_control": is_control
            })

    log.info("Evaluating %d queries (%d with gold/controls) across 7 configurations...",
             len(eval_queries), len(eval_queries))

    # Configurations A through G
    configs = [
        {"name": "Exp_A_BM25_Only", "bm25": True, "dense": False, "expansion": False, "rerank": False, "filter": False},
        {"name": "Exp_B_Dense_Only", "bm25": False, "dense": True, "expansion": False, "rerank": False, "filter": False},
        {"name": "Exp_C_Hybrid_RRF", "bm25": True, "dense": True, "expansion": False, "rerank": False, "filter": False},
        {"name": "Exp_D_Hybrid_Expansion", "bm25": True, "dense": True, "expansion": True, "rerank": False, "filter": False},
        {"name": "Exp_E_Hybrid_Reranker", "bm25": True, "dense": True, "expansion": False, "rerank": True, "filter": False},
        {"name": "Exp_F_Full_Pipeline", "bm25": True, "dense": True, "expansion": True, "rerank": True, "filter": False},
        {"name": "Exp_G_Full_Relevance_Rejection", "bm25": True, "dense": True, "expansion": True, "rerank": True, "filter": True}
    ]

    aggregate_results = []
    per_query_rows = []
    retrieval_errors = []

    for cfg in configs:
        cname = cfg["name"]
        log.info("Executing Configuration: %s...", cname)
        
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

        torch.cuda.reset_peak_memory_stats()

        for item in eval_queries:
            qid = item["id"]
            q = item["query"]
            gold = item["gold"]
            is_control = item["is_control"]

            t0 = time.perf_counter()

            # Execute pipeline steps according to configuration
            if cfg["name"] == "Exp_A_BM25_Only":
                # Pure lexical
                res = retriever.retrieve(q, bm25_top_k=50, dense_top_k=0, enable_query_expansion=False)
                candidates = res["candidates"]
            elif cfg["name"] == "Exp_B_Dense_Only":
                # Pure semantic
                res = retriever.retrieve(q, bm25_top_k=0, dense_top_k=50, enable_query_expansion=False)
                candidates = res["candidates"]
            else:
                # Hybrid RRF
                res = retriever.retrieve(q, bm25_top_k=50, dense_top_k=50, enable_query_expansion=cfg["expansion"])
                candidates = res["candidates"]

            # Optional reranking
            if cfg["rerank"]:
                rerank_res = reranker.rerank(q, candidates, top_k_candidates=40)
                candidates = rerank_res["ranked_candidates"]

            # Optional relevance rejection
            if cfg["filter"]:
                part_res = filter_and_partition_results(candidates, q, max_accepted=3)
                final_candidates = part_res["accepted_sources"]
            else:
                final_candidates = candidates[:10]

            elapsed_ms = (time.perf_counter() - t0) * 1000
            latencies.append(elapsed_ms)

            retrieved_ids = [c["letter_id"] for c in final_candidates]

            # Metric calculations
            if not is_control and gold:
                total_positives += 1
                gold_set = set(gold.keys())
                
                # Check rejection
                if not retrieved_ids or not (set(retrieved_ids) & gold_set):
                    positive_rejected_count += 1
                    if cfg["name"] == "Exp_G_Full_Relevance_Rejection":
                        retrieval_errors.append({
                            "config": cname,
                            "qid": qid,
                            "query": q,
                            "gold_targets": " ".join(gold_set),
                            "top_candidates": " ".join(retrieved_ids[:3]),
                            "error_type": "false_rejection"
                        })

                # Recall @ K
                for k, lst in [(1, recalls_at_1), (3, recalls_at_3), (5, recalls_at_5), (10, recalls_at_10)]:
                    hits = len(set(retrieved_ids[:k]) & gold_set)
                    lst.append(hits / len(gold_set))

                # Precision @ K
                for k, lst in [(1, precisions_at_1), (3, precisions_at_3), (5, precisions_at_5), (10, precisions_at_10)]:
                    hits = len(set(retrieved_ids[:k]) & gold_set)
                    lst.append(hits / k)

                # MRR @ K
                for k, lst in [(5, mrrs_at_5), (10, mrrs_at_10)]:
                    pos = next((i for i, lid in enumerate(retrieved_ids[:k], 1) if lid in gold_set), None)
                    lst.append(1.0 / pos if pos else 0.0)

                # nDCG @ K
                ndcgs_at_3.append(compute_ndcg(retrieved_ids, gold, 3))
                ndcgs_at_5.append(compute_ndcg(retrieved_ids, gold, 5))
                ndcgs_at_10.append(compute_ndcg(retrieved_ids, gold, 10))

            elif is_control:
                total_controls += 1
                if retrieved_ids:
                    control_accepted_count += 1
                    if cfg["name"] == "Exp_G_Full_Relevance_Rejection":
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
        latencies_sorted = sorted(latencies)
        avg_lat = round(sum(latencies) / len(latencies), 2)
        med_lat = round(latencies_sorted[len(latencies_sorted) // 2], 2)
        p95_idx = int(0.95 * len(latencies_sorted))
        p95_lat = round(latencies_sorted[min(p95_idx, len(latencies_sorted) - 1)], 2)

        cfg_summary = {
            "config_name": cname,
            "queries_evaluated": len(eval_queries),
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
            "peak_gpu_vram_gb": peak_gpu_gb
        }
        aggregate_results.append(cfg_summary)
        log.info("Finished %s: Recall@3=%.4f, MRR@5=%.4f, Latency avg=%.2f ms, Peak GPU=%.2f GB",
                 cname, cfg_summary["recall_at_3"], cfg_summary["mrr_at_5"], avg_lat, peak_gpu_gb)

    # Save reports
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    # 1. JSON report
    json_path = reports_dir / "experiment_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "mode": mode,
            "configs": aggregate_results,
            "notes": "Evaluated against verified queries and negative/nonce controls."
        }, f, indent=2, ensure_ascii=False)
    log.info("Saved %s", json_path)

    # 2. Experiment Results CSV
    csv_path = reports_dir / "experiment_results.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(aggregate_results[0].keys()))
        writer.writeheader()
        writer.writerows(aggregate_results)
    log.info("Saved %s", csv_path)

    # 3. Per Query Results CSV
    per_q_path = reports_dir / "per_query_results.csv"
    with open(per_q_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_query_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_query_rows)
    log.info("Saved %s", per_q_path)

    # 4. Retrieval Errors CSV
    err_path = reports_dir / "retrieval_errors.csv"
    with open(err_path, "w", encoding="utf-8", newline="") as f:
        if retrieval_errors:
            writer = csv.DictWriter(f, fieldnames=list(retrieval_errors[0].keys()))
            writer.writeheader()
            writer.writerows(retrieval_errors)
        else:
            f.write("config,qid,query,error_type\n")
    log.info("Saved %s", err_path)

    # Print summary table
    print("\n" + "=" * 95)
    print("COMPARATIVE ABLATION EXPERIMENTS SUMMARY (PHASE 9)")
    print("=" * 95)
    print(f"{'Config Name':<32} | {'Recall@3':<8} | {'MRR@5':<8} | {'nDCG@5':<8} | {'FAR (Ctrl)':<10} | {'Avg Lat (ms)':<12}")
    print("-" * 95)
    for r in aggregate_results:
        print(f"{r['config_name']:<32} | {r['recall_at_3']:<8.4f} | {r['mrr_at_5']:<8.4f} | {r['ndcg_at_5']:<8.4f} | {r['negative_control_false_acceptance_rate']:<10.4f} | {r['latency_avg_ms']:<12.2f}")
    print("=" * 95)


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
    envs = [
        HOME / ".venv-ml-312",
        HOME / ".venv-ml-311",
        HOME / (".venv-ml-" + str(sys.version_info.major) + str(sys.version_info.minor))
    ]
    py = next((d / ("Scripts/python.exe" if os.name == "nt" else "bin/python") for d in envs if (d / ("Scripts/python.exe" if os.name == "nt" else "bin/python")).exists()), None)
    if py is None:
        raise SystemExit("Existing ML environment (.venv-ml-312) not found!")

    env = child_env()
    log.info("Dispatching experiments to ML environment: %s", py)
    cmd = [str(py), "-u", str(Path(__file__).resolve()), "--worker", "--mode", args.mode]
    return subprocess.call(cmd, cwd=HOME, env=env)


if __name__ == "__main__":
    sys.exit(main())
