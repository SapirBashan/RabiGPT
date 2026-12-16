#!/usr/bin/env python3
"""Phase 18: Incremental Embedding Generation for New Sources (strictly preserving existing Igrot Kodesh)."""

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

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
    """Generates 1024-dim BGE-M3 embeddings incrementally only for new collection passages."""
    if source_key == "igrot_kodesh":
        log.info("Igrot Kodesh embeddings are strictly preserved. Skipping generation.")
        return {"status": "skipped", "reason": "existing_embeddings_preserved"}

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

    # Check if already embedded and up-to-date
    if index_file.exists():
        try:
            curr_meta = json.loads(index_file.read_text(encoding="utf-8"))
            if curr_meta.get("rows") == total_chunks and curr_meta.get("dimension") == EXPECTED_DIM:
                log.info("Embeddings for %s already up to date (%d rows). Skipping.", source_key, total_chunks)
                return {"status": "already_up_to_date", "rows": total_chunks}
        except Exception:
            pass

    emb_dir.mkdir(parents=True, exist_ok=True)
    import numpy as np

    if encoder is None:
        import torch
        from sentence_transformers import SentenceTransformer
        cache_dir = Path(__file__).resolve().parent.parent.parent / "model_cache"
        os.environ["HF_HOME"] = str(cache_dir)
        log.info("Loading %s on %s...", EXPECTED_MODEL, device)
        encoder = SentenceTransformer(EXPECTED_MODEL, device=device)

    log.info("Generating embeddings for %s (%d passages) with batch_size=%d...", source_key, total_chunks, batch_size)
    t0 = time.perf_counter()

    texts = [c["original"] for c in chunks]
    all_vectors = encoder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    if all_vectors.shape != (total_chunks, EXPECTED_DIM):
        raise ValueError(f"Unexpected embedding shape: {all_vectors.shape}, expected ({total_chunks}, {EXPECTED_DIM})")

    # Save as chunked shards (e.g. 256 per shard)
    shard_size = 256
    for start_idx in range(0, total_chunks, shard_size):
        end_idx = min(start_idx + shard_size, total_chunks)
        shard_path = emb_dir / f"{start_idx:08d}.npy"
        np.save(shard_path, all_vectors[start_idx:end_idx].astype(np.float32))

    elapsed_s = round(time.perf_counter() - t0, 2)

    # Save active_index.json
    idx_meta = {
        "model": EXPECTED_MODEL,
        "rows": total_chunks,
        "dimension": EXPECTED_DIM,
        "collection": source_key,
        "timestamp": datetime.now().isoformat(),
        "elapsed_seconds": elapsed_s
    }
    index_file.write_text(json.dumps(idx_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    log.info("Saved %d embedding rows for %s in %.2f seconds.", total_chunks, source_key, elapsed_s)
    return {
        "source_key": source_key,
        "passages_embedded": total_chunks,
        "dimension": EXPECTED_DIM,
        "elapsed_seconds": elapsed_s,
        "status": "completed"
    }


def build_incremental_embeddings_all():
    log.info("Starting Incremental Embedding Generation for All New Sources...")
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
