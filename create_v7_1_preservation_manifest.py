#!/usr/bin/env python3
"""Phase 1: Baseline Preservation Manifest for RebbeGPT V7.1.

Strictly protects existing Igrot Kodesh corpus (10,646 docs, 24,834 vectors)
and records SHA-256 hashes, file sizes, document counts, and embedding configuration.
Never overwrites an existing baseline manifest.
"""

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("preservation_manifest")

MANIFEST_PATH = Path("reports/V7_1_preservation_report.json")


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024 * 4):
            h.update(chunk)
    return h.hexdigest()


def generate_preservation_manifest(force: bool = False) -> Path:
    if MANIFEST_PATH.exists() and not force:
        log.info("Preservation manifest already exists at %s. Retaining original baseline.", MANIFEST_PATH)
        return MANIFEST_PATH

    data_full = Path("data/full")
    if not data_full.exists():
        raise FileNotFoundError("data/full does not exist!")

    log.info("Computing SHA-256 hashes and metadata for existing Igrot Kodesh corpus...")
    tracked_files = [
        data_full / "originals.jsonl",
        data_full / "chunks.jsonl",
        data_full / "active_index.json",
        data_full / "catalog.json",
        data_full / "download_summary.json"
    ]

    files_manifest = {}
    for f in tracked_files:
        if f.exists():
            files_manifest[str(f.relative_to(Path(".")))] = {
                "sha256": compute_sha256(f),
                "size_bytes": f.stat().st_size
            }

    # Track all 98 embedding shards
    emb_dir = data_full / "embeddings"
    if emb_dir.exists():
        for shard in sorted(emb_dir.rglob("*.npy")):
            files_manifest[str(shard.relative_to(Path(".")))] = {
                "sha256": compute_sha256(shard),
                "size_bytes": shard.stat().st_size
            }

    # Verify counts
    with open(data_full / "originals.jsonl", "r", encoding="utf-8") as f:
        letter_count = sum(1 for _ in f)
    with open(data_full / "chunks.jsonl", "r", encoding="utf-8") as f:
        passage_count = sum(1 for _ in f)
    with open(data_full / "active_index.json", "r", encoding="utf-8") as f:
        idx_meta = json.load(f)

    # Check existing Sichos pilot counts
    additional_counts = {}
    for col in ["toras_menachem", "sefer_hasichos", "likkutei_sichos", "sichos_kodesh"]:
        c_dir = Path("data") / col
        if (c_dir / "originals.jsonl").exists():
            with open(c_dir / "originals.jsonl", "r", encoding="utf-8") as f:
                d_cnt = sum(1 for _ in f)
            with open(c_dir / "chunks.jsonl", "r", encoding="utf-8") as f:
                p_cnt = sum(1 for _ in f)
            idx_file = c_dir / "active_index.json"
            v_cnt = json.loads(idx_file.read_text()).get("rows", 0) if idx_file.exists() else 0
            additional_counts[col] = {
                "documents": d_cnt,
                "passages": p_cnt,
                "vectors": v_cnt
            }

    report = {
        "manifest_version": "V7.1",
        "timestamp": datetime.now().isoformat(),
        "baseline_summary": {
            "igrot_kodesh_documents": letter_count,
            "igrot_kodesh_passages": passage_count,
            "igrot_kodesh_vectors": idx_meta.get("rows"),
            "vector_dimensions": idx_meta.get("dimension"),
            "embedding_model": idx_meta.get("model"),
            "additional_sources_pilot": additional_counts
        },
        "file_integrity_hashes": files_manifest
    }

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Baseline preservation manifest recorded in %s (%d files tracked).", MANIFEST_PATH, len(files_manifest))
    return MANIFEST_PATH


if __name__ == "__main__":
    generate_preservation_manifest()
