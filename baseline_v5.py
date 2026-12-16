#!/usr/bin/env python3
"""Phase 1: Scientific baseline evaluation for V5 production retrieval logic."""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# Add src/rebbegpt to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src" / "rebbegpt"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("baseline_v5")

def evaluate_baseline(mode="full"):
    from config import HOME, DATA, DENSE_MIN, EMBED_MODEL
    from utils import read_rows, read, save
    from ml_worker import imports, load
    from search import bm25, search, tokens, entries

    root = DATA / mode
    log.info("Loading corpus for mode=%s from %s", mode, root)
    docs = read_rows(root / "originals.jsonl")
    chunks = read_rows(root / "chunks.jsonl")
    index = entries(chunks)
    docmap = {d["id"]: d for d in docs}
    
    np, torch, Model, Tokenizer, Encoder, langdetect, device, versions = imports()
    log.info("Loading cached embeddings and %s on %s...", EMBED_MODEL, device)
    _, _, encoder, vectors = load(root, np, Encoder, device)
    
    # Target queries and known IDs
    test_queries = [
        {
            "qid": "astronomy_riga",
            "query": "חכמת התכונה",
            "type": "known_positive",
            "target_ids": ["rh-3qz5136p"]
        },
        {
            "qid": "masters_degree",
            "query": "האם כדאי ללמוד לתואר שני?",
            "type": "known_positive",
            "target_ids": ["rh-3dh947ej"]
        },
        {
            "qid": "job_change_salary",
            "query": "האם כדאי לעזוב עבודה יציבה בשביל עבודה עם יותר כסף?",
            "type": "known_positive",
            "target_ids": ["rh-5j0wjj7n", "rh-f5m25k4j", "rh-fd83rsh8"]
        },
        {
            "qid": "weather_control",
            "query": "מה יהיה מזג האוויר בתל אביב מחר?",
            "type": "negative_control",
            "target_ids": []
        }
    ]
    
    # Verify known target IDs in corpus
    verification = {}
    for item in test_queries:
        for tid in item["target_ids"]:
            exists = tid in docmap
            verification[tid] = {
                "in_corpus": exists,
                "volume": docmap[tid].get("volume") if exists else None,
                "letter": docmap[tid].get("letter") if exists else None,
                "char_length": len(docmap[tid].get("text", "")) if exists else 0
            }
            if not exists:
                log.warning("Target ID %s not found in corpus!", tid)

    def rank_letter_level(scores, min_threshold=-float("inf")):
        best = {}
        for e, s in zip(index, scores):
            s = float(s)
            if s >= min_threshold:
                ident = e["chunk_id"].split(":", 1)[0]
                best[ident] = max(s, best.get(ident, -float("inf")))
        return sorted(best.items(), key=lambda x: (-x[1], x[0]))

    results = []
    
    for q_item in test_queries:
        q = q_item["query"]
        qid = q_item["qid"]
        targets = set(q_item["target_ids"])
        log.info("Evaluating query [%s]: %s", qid, q)
        
        t0 = time.perf_counter()
        
        # 1. BM25 scoring
        sparse_scores = bm25(q, index)
        bm25_ranked = rank_letter_level(sparse_scores, min_threshold=1e-12)
        
        # 2. Dense scoring
        q_vec = encoder.encode([q], normalize_embeddings=True, convert_to_numpy=True)[0]
        dense_scores = vectors @ q_vec
        dense_ranked = rank_letter_level(dense_scores)
        
        # 3. Production search call
        prod_hits = search(q, docs, chunks, index, dense=dense_scores, top_k=20, dense_min=DENSE_MIN)
        
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        
        # Analyze acceptance / rejection under DENSE_MIN = 0.62
        accepted_letters = [h["letter_id"] for h in prod_hits]
        dense_candidates_above_thresh = sum(1 for _, s in dense_ranked if s >= DENSE_MIN)
        
        # Check target ranks
        target_eval = {}
        for tid in targets:
            bm25_pos = next((i for i, (ident, _) in enumerate(bm25_ranked, 1) if ident == tid), None)
            bm25_sc = next((s for ident, s in bm25_ranked if ident == tid), None)
            dense_pos = next((i for i, (ident, _) in enumerate(dense_ranked, 1) if ident == tid), None)
            dense_sc = next((s for ident, s in dense_ranked if ident == tid), None)
            prod_pos = next((i for i, ident in enumerate(accepted_letters, 1) if ident == tid), None)
            
            target_eval[tid] = {
                "bm25_rank": bm25_pos,
                "bm25_score": round(bm25_sc, 6) if bm25_sc is not None else None,
                "dense_rank": dense_pos,
                "dense_score": round(dense_sc, 6) if dense_sc is not None else None,
                "prod_hybrid_rank": prod_pos,
                "accepted_by_prod": prod_pos is not None
            }
            
        results.append({
            "qid": qid,
            "query": q,
            "query_type": q_item["type"],
            "latency_ms": latency_ms,
            "targets": target_eval,
            "production_summary": {
                "dense_min_threshold": DENSE_MIN,
                "letters_above_dense_threshold": dense_candidates_above_thresh,
                "accepted_count": len(accepted_letters),
                "top_5_accepted_ids": accepted_letters[:5]
            },
            "top20_bm25": [{"id": ident, "score": round(sc, 6)} for ident, sc in bm25_ranked[:20]],
            "top20_dense": [{"id": ident, "score": round(sc, 6)} for ident, sc in dense_ranked[:20]],
            "top20_prod_hybrid": [
                {
                    "letter_id": h["letter_id"],
                    "bm25": round(h["bm25"], 6),
                    "dense": round(h["dense"], 6) if h["dense"] is not None else None,
                    "rrf": round(h["rrf"], 6)
                }
                for h in prod_hits[:20]
            ]
        })
        
    report = {
        "timestamp": datetime.now().isoformat(),
        "baseline_version": "V5_production",
        "parameters": {
            "mode": mode,
            "dense_min": DENSE_MIN,
            "embedding_model": EMBED_MODEL,
            "device": device
        },
        "target_id_corpus_verification": verification,
        "query_results": results
    }
    
    out_path = Path("reports/baseline_v5.json")
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        
    log.info("Baseline report saved to %s", out_path)
    
    # Print summary table
    print("\n" + "=" * 80)
    print("V5 BASELINE EVALUATION SUMMARY")
    print("=" * 80)
    for res in results:
        print(f"\nQuery [{res['qid']}]: {res['query']}")
        print(f"Latency: {res['latency_ms']} ms | Accepted in Production (dense >= {DENSE_MIN}): {res['production_summary']['accepted_count']}")
        if res["targets"]:
            for tid, tinfo in res["targets"].items():
                print(f"  Target {tid}: BM25 Rank={tinfo['bm25_rank']} (sc={tinfo['bm25_score']}), "
                      f"Dense Rank={tinfo['dense_rank']} (sc={tinfo['dense_score']}), "
                      f"Prod Rank={tinfo['prod_hybrid_rank']}")
        else:
            print("  Control query (expected 0 hits):", "PASS (0 accepted)" if res['production_summary']['accepted_count'] == 0 else f"FAIL ({res['production_summary']['accepted_count']} accepted)")
    print("=" * 80)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "pilot"], default="full")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    
    if args.worker:
        return evaluate_baseline(args.mode)
        
    # Dispatch through isolated ML venv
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
    env["HF_HUB_OFFLINE"] = "1"
    log.info("Executing baseline in ML environment: %s", py)
    cmd = [str(py), "-u", str(Path(__file__).resolve()), "--worker", "--mode", args.mode]
    return subprocess.call(cmd, cwd=HOME, env=env)

if __name__ == "__main__":
    sys.exit(main())
