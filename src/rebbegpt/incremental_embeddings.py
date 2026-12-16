#!/usr/bin/env python3
"""Phase 6 & V7.2: Robust Incremental Embedding Generation with Passage Hash Indexing, Explicit Shard Manifests, and OOM Recovery."""

import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np

# Add src/rebbegpt to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from source_registry import SOURCES, PRIORITY_NEW_SOURCES

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("incremental_embeddings")

EXPECTED_MODEL = "BAAI/bge-m3"
EXPECTED_DIM = 1024
DEFAULT_BATCH_SIZE = 32
SHARD_SIZE = 256


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024 * 2):
            h.update(chunk)
    return h.hexdigest()


def generate_embeddings_for_collection(
    source_key: str,
    encoder=None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str = "cuda"
) -> Dict[str, Any]:
    """
    Generates 1024-dim BGE-M3 embeddings incrementally using strict passage_id + text_hash mapping.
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
    manifest_file = data_dir / "embedding_manifest.json"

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
    import torch

    # 1. Load existing manifest and passage mapping if present
    passage_mapping = {}
    valid_shards = []
    if manifest_file.exists():
        try:
            m_data = json.loads(manifest_file.read_text(encoding="utf-8"))
            if m_data.get("model") == EXPECTED_MODEL and m_data.get("dimension") == EXPECTED_DIM:
                passage_mapping = m_data.get("passage_mapping", {})
                valid_shards = m_data.get("valid_shards", [])
        except Exception as e:
            log.warning("Could not read manifest %s: %s. Rebuilding mapping.", manifest_file, e)

    # 2. Check each chunk against mapping (ID + content hash)
    # Load vectors for valid cached shards
    cached_vectors_by_id = {}
    if passage_mapping and valid_shards:
        loaded_shards = {}
        for sf_meta in valid_shards:
            sf_path = emb_dir / sf_meta["filename"]
            if sf_path.exists() and file_sha256(sf_path) == sf_meta.get("sha256"):
                try:
                    loaded_shards[sf_meta["filename"]] = np.load(sf_path)
                except Exception as ex:
                    log.warning("Could not load shard %s: %s", sf_path, ex)

        for cid, info in passage_mapping.items():
            sf_name = info.get("shard_file")
            offset = info.get("shard_offset")
            if sf_name in loaded_shards and offset < len(loaded_shards[sf_name]):
                cached_vectors_by_id[cid] = (loaded_shards[sf_name][offset], info.get("source_hash"))

    # Identify chunks that need encoding (new chunks or modified text)
    reused_vectors = []
    chunks_to_encode = []
    chunks_to_encode_indices = []

    for idx, c in enumerate(chunks):
        cid = c["chunk_id"]
        c_hash = c.get("source_hash") or hashlib.sha256(c["original"].encode("utf-8")).hexdigest()
        c["source_hash"] = c_hash

        if cid in cached_vectors_by_id and cached_vectors_by_id[cid][1] == c_hash:
            # Reused vector is strictly valid
            reused_vectors.append((idx, cached_vectors_by_id[cid][0]))
        else:
            chunks_to_encode.append(c)
            chunks_to_encode_indices.append(idx)

    reused_count = len(reused_vectors)
    log.info("[%s] Total passages: %d | Reused verified vectors: %d | New/changed to encode: %d",
             source_key, total_chunks, reused_count, len(chunks_to_encode))

    # If all vectors are valid and match chunks in exact order:
    if reused_count == total_chunks and index_file.exists():
        log.info("Embeddings for %s are 100%% verified and up to date.", source_key)
        return {
            "source_key": source_key,
            "total_vectors": total_chunks,
            "reused_vectors": reused_count,
            "new_passages_encoded": 0,
            "status": "already_up_to_date"
        }

    # 3. Encode new/changed passages on GPU
    newly_encoded_vectors = []
    t0 = time.perf_counter()

    if chunks_to_encode:
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            cache_dir = Path(__file__).resolve().parent.parent.parent / "model_cache"
            os.environ["HF_HOME"] = str(cache_dir)
            log.info("Loading %s on %s...", EXPECTED_MODEL, device)
            encoder = SentenceTransformer(EXPECTED_MODEL, device=device)

        current_batch_size = batch_size
        p_idx = 0
        while p_idx < len(chunks_to_encode):
            batch = [p["original"] for p in chunks_to_encode[p_idx:p_idx + current_batch_size]]
            try:
                batch_vecs = encoder.encode(
                    batch,
                    batch_size=current_batch_size,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                    convert_to_numpy=True
                )
                newly_encoded_vectors.append(batch_vecs)
                p_idx += len(batch)

                elapsed_batch = time.perf_counter() - t0
                speed = p_idx / max(0.1, elapsed_batch)
                eta_s = (len(chunks_to_encode) - p_idx) / max(0.1, speed)
                vram_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

                if p_idx % (current_batch_size * 2) == 0 or p_idx == len(chunks_to_encode):
                    log.info("[%s] Encoded %d/%d passages | Speed: %.1f pass/s | ETA: %.1fs | GPU VRAM: %.2f GB",
                             source_key, p_idx, len(chunks_to_encode), speed, eta_s, vram_gb)

            except (torch.cuda.OutOfMemoryError, RuntimeError) as oom:
                if "out of memory" in str(oom).lower() and current_batch_size > 4:
                    torch.cuda.empty_cache()
                    current_batch_size //= 2
                    log.warning("CUDA OOM detected! Halving batch size to %d and retrying...", current_batch_size)
                else:
                    raise

    # 4. Construct unified 1:1 aligned embedding matrix matching chunks.jsonl row order
    final_matrix = np.zeros((total_chunks, EXPECTED_DIM), dtype=np.float32)

    # Insert reused vectors at their exact original positions
    for row_pos, vec in reused_vectors:
        final_matrix[row_pos] = vec

    # Insert newly encoded vectors at their exact positions
    if newly_encoded_vectors:
        cat_new = np.concatenate(newly_encoded_vectors, axis=0)
        for sub_i, row_pos in enumerate(chunks_to_encode_indices):
            final_matrix[row_pos] = cat_new[sub_i]

    # Validate full matrix properties
    if final_matrix.shape != (total_chunks, EXPECTED_DIM):
        raise ValueError(f"Vector matrix shape mismatch: {final_matrix.shape} vs ({total_chunks}, {EXPECTED_DIM})")

    # 5. Save shards atomically and record explicit shard manifest
    new_shards_manifest = []
    new_passage_mapping = {}

    for shard_start in range(0, total_chunks, SHARD_SIZE):
        shard_end = min(shard_start + SHARD_SIZE, total_chunks)
        shard_fname = f"{shard_start:08d}.npy"
        shard_path = emb_dir / shard_fname
        temp_shard = shard_path.with_suffix(".tmp.npy")

        shard_data = final_matrix[shard_start:shard_end].astype(np.float32)
        np.save(temp_shard, shard_data)
        temp_shard.replace(shard_path)

        shard_hash = file_sha256(shard_path)
        new_shards_manifest.append({
            "filename": shard_fname,
            "rows": len(shard_data),
            "sha256": shard_hash
        })

        for row_i in range(shard_start, shard_end):
            c_item = chunks[row_i]
            new_passage_mapping[c_item["chunk_id"]] = {
                "row_idx": row_i,
                "source_hash": c_item["source_hash"],
                "shard_file": shard_fname,
                "shard_offset": row_i - shard_start
            }

    total_time_s = round(time.perf_counter() - t0, 2)

    # Write embedding_manifest.json
    manifest_data = {
        "model": EXPECTED_MODEL,
        "dimension": EXPECTED_DIM,
        "collection": source_key,
        "updated_at": datetime.now().isoformat(),
        "valid_shards": new_shards_manifest,
        "passage_mapping": new_passage_mapping
    }
    manifest_file.write_text(json.dumps(manifest_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write active_index.json
    idx_meta = {
        "model": EXPECTED_MODEL,
        "rows": total_chunks,
        "dimension": EXPECTED_DIM,
        "collection": source_key,
        "timestamp": datetime.now().isoformat(),
        "elapsed_seconds": total_time_s,
        "input_chunks_hash": file_sha256(chunks_file)[:16]
    }
    index_file.write_text(json.dumps(idx_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    log.info("Incremental embedding complete for %s: %d total vectors saved in %.2fs.",
             source_key, total_chunks, total_time_s)
    return {
        "source_key": source_key,
        "total_vectors": total_chunks,
        "reused_vectors": reused_count,
        "new_passages_encoded": len(chunks_to_encode),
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
