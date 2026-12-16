#!/usr/bin/env python3
"""Phase 6 & V7.1: Robust Incremental Embedding Generation with Dynamic GPU Batching and OOM Recovery."""

import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

# Add src/rebbegpt to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from source_registry import SOURCES, PRIORITY_NEW_SOURCES

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("incremental_embeddings")

EXPECTED_MODEL = "BAAI/bge-m3"
EXPECTED_DIM = 1024
DEFAULT_BATCH_SIZE = 32


def generate_embeddings_for_collection(
    source_key: str,
    encoder=None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str = "cuda"
) -> Dict[str, Any]:
    """
    Generates 1024-dim BGE-M3 embeddings incrementally only for new collection passages.
    Strictly reuses and preserves existing Igrot Kodesh embeddings.
    """
    if source_key == "igrot_kodesh":
        log.info("Igrot Kodesh embeddings are strictly preserved (24,834 vectors). Skipping generation.")
        return {"status": "skipped", "reason": "existing_embeddings_preserved", "reused_vectors": 24834}

    if source_key not in SOURCES:
        raise ValueError(f"Unknown source key: {source_key}")

    meta = SOURCES[source_key]
    data_dir = Path(meta["data_dir"])
    chunks_file = data_dir / "chunks.jsonl"
    emb_dir = data_dir / "embeddings"
    index_file = data_dir / "active_index.json"

    if not chunks_file.exists():
        log.info("No chunks file for %s at %s. Skipping.", source_key, chunks_file)
        return {"status": "skipped", "reason": "no_chunks_file"}

    with open(chunks_file, "r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    total_chunks = len(chunks)
    if total_chunks == 0:
        log.info("Chunks file for %s is empty. Skipping.", source_key)
        return {"status": "skipped", "reason": "empty_chunks"}

    emb_dir.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import torch

    # Check existing embeddings
    existing_vectors = []
    shard_files = sorted(emb_dir.rglob("*.npy"))
    for sf in shard_files:
        try:
            existing_vectors.append(np.load(sf))
        except Exception as e:
            log.warning("Could not read shard %s: %s", sf, e)

    reused_count = 0
    if existing_vectors:
        cat_existing = np.concatenate(existing_vectors, axis=0)
        reused_count = len(cat_existing)
        if reused_count == total_chunks and index_file.exists():
            log.info("Embeddings for %s are completely up to date (%d vectors reused).", source_key, reused_count)
            return {
                "source_key": source_key,
                "reused_vectors": reused_count,
                "new_passages_encoded": 0,
                "status": "already_up_to_date"
            }

    # Only encode missing passages beyond reused_count
    passages_to_encode = chunks[reused_count:]
    log.info("[%s] Existing vectors reused: %d | New passages to encode: %d (Total: %d)",
             source_key, reused_count, len(passages_to_encode), total_chunks)

    if not passages_to_encode:
        return {"status": "completed", "reused_vectors": reused_count, "new_passages_encoded": 0}

    if encoder is None:
        from sentence_transformers import SentenceTransformer
        cache_dir = Path(__file__).resolve().parent.parent.parent / "model_cache"
        os.environ["HF_HOME"] = str(cache_dir)
        log.info("Loading %s on %s...", EXPECTED_MODEL, device)
        encoder = SentenceTransformer(EXPECTED_MODEL, device=device)

    t0 = time.perf_counter()
    new_vectors_list = []
    current_batch_size = batch_size

    # Resumable GPU batching with OOM recovery
    idx = 0
    while idx < len(passages_to_encode):
        batch = [p["original"] for p in passages_to_encode[idx:idx + current_batch_size]]
        try:
            batch_vecs = encoder.encode(
                batch,
                batch_size=current_batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True
            )
            new_vectors_list.append(batch_vecs)
            idx += len(batch)

            elapsed_batch = time.perf_counter() - t0
            speed = idx / max(0.1, elapsed_batch)
            eta_s = (len(passages_to_encode) - idx) / max(0.1, speed)
            vram_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

            if idx % (current_batch_size * 2) == 0 or idx == len(passages_to_encode):
                log.info("[%s] Encoded %d/%d passages | Speed: %.1f pass/s | ETA: %.1fs | GPU VRAM: %.2f GB",
                         source_key, idx, len(passages_to_encode), speed, eta_s, vram_gb)

        except (torch.cuda.OutOfMemoryError, RuntimeError) as oom:
            if "out of memory" in str(oom).lower() and current_batch_size > 4:
                torch.cuda.empty_cache()
                current_batch_size //= 2
                log.warning("CUDA OOM detected! Halving batch size to %d and retrying...", current_batch_size)
            else:
                raise

    all_new_vectors = np.concatenate(new_vectors_list, axis=0) if new_vectors_list else np.empty((0, EXPECTED_DIM))

    # Combine with existing vectors
    if reused_count > 0:
        combined_vectors = np.concatenate([cat_existing, all_new_vectors], axis=0)
    else:
        combined_vectors = all_new_vectors

    if combined_vectors.shape != (total_chunks, EXPECTED_DIM):
        raise ValueError(f"Vector shape mismatch: {combined_vectors.shape} vs ({total_chunks}, {EXPECTED_DIM})")

    # Save as chunked shards
    shard_size = 256
    for start_idx in range(0, total_chunks, shard_size):
        end_idx = min(start_idx + shard_size, total_chunks)
        shard_path = emb_dir / f"{start_idx:08d}.npy"
        np.save(shard_path, combined_vectors[start_idx:end_idx].astype(np.float32))

    total_time_s = round(time.perf_counter() - t0, 2)

    # Save active_index.json manifest
    idx_meta = {
        "model": EXPECTED_MODEL,
        "rows": total_chunks,
        "dimension": EXPECTED_DIM,
        "collection": source_key,
        "timestamp": datetime.now().isoformat(),
        "elapsed_seconds": total_time_s,
        "input_chunks_hash": hashlib.sha256(chunks_file.read_bytes()).hexdigest()[:16]
    }
    index_file.write_text(json.dumps(idx_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    log.info("Incremental embedding complete for %s: %d total vectors saved in %.2fs.",
             source_key, total_chunks, total_time_s)
    return {
        "source_key": source_key,
        "total_vectors": total_chunks,
        "reused_vectors": reused_count,
        "new_passages_encoded": len(passages_to_encode),
        "dimension": EXPECTED_DIM,
        "elapsed_seconds": total_time_s,
        "status": "completed"
    }


def build_incremental_embeddings_all():
    log.info("Executing Incremental Embedding Generation across all collections...")
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_dir = Path(__file__).resolve().parent.parent.parent / "model_cache"
    os.environ["HF_HOME"] = str(cache_dir)
    log.info("Loading %s on %s...", EXPECTED_MODEL, device)
    encoder = SentenceTransformer(EXPECTED_MODEL, device=device)

    results = {}
    for skey in PRIORITY_NEW_SOURCES:
        results[skey] = generate_embeddings_for_collection(skey, encoder=encoder, device=device)

    summary_file = Path("reports/incremental_embedding_summary.json")
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps({
        "timestamp": datetime.now().isoformat(),
        "model": EXPECTED_MODEL,
        "dimension": EXPECTED_DIM,
        "results": results
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    log.info("Incremental embedding summary saved to %s", summary_file)
    return results


if __name__ == "__main__":
    build_incremental_embeddings_all()
