#!/usr/bin/env python3
"""Records SHA-256 hashes of the existing Igrot Kodesh corpus and embeddings to guarantee preservation."""

import hashlib
import json
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("record_corpus_hashes")


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024 * 4):
            h.update(chunk)
    return h.hexdigest()


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = Path("backups") / f"v6_pre_v7_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    # 1. Backup all python and config files
    log.info("Creating backup in %s...", backup_dir)
    for p in Path(".").glob("*.py"):
        shutil.copy2(p, backup_dir)
    for p in Path(".").glob("*.json"):
        shutil.copy2(p, backup_dir)
    for p in Path(".").glob("*.md"):
        shutil.copy2(p, backup_dir)
    if Path("src").exists():
        shutil.copytree("src", backup_dir / "src")
    if Path("tests").exists():
        shutil.copytree("tests", backup_dir / "tests")

    # 2. Record hashes of existing Igrot Kodesh data
    data_full = Path("data/full")
    if not data_full.exists():
        raise FileNotFoundError("data/full does not exist!")

    log.info("Computing SHA-256 hashes for existing Igrot Kodesh corpus...")
    files_to_hash = [
        data_full / "originals.jsonl",
        data_full / "chunks.jsonl",
        data_full / "active_index.json",
        data_full / "catalog.json",
        data_full / "download_summary.json"
    ]

    hashes = {}
    for f in files_to_hash:
        if f.exists():
            log.info("Hashing %s (%s bytes)...", f.name, f.stat().st_size)
            hashes[str(f.relative_to(Path(".")))] = {
                "sha256": compute_sha256(f),
                "size_bytes": f.stat().st_size
            }

    # Hash embedding shards
    emb_dir = data_full / "embeddings"
    if emb_dir.exists():
        for shard in sorted(emb_dir.rglob("*.npy")):
            log.info("Hashing embedding shard %s...", shard.name)
            hashes[str(shard.relative_to(Path(".")))] = {
                "sha256": compute_sha256(shard),
                "size_bytes": shard.stat().st_size
            }

    # Verify document and passage counts
    with open(data_full / "originals.jsonl", "r", encoding="utf-8") as f:
        letter_count = sum(1 for _ in f)
    with open(data_full / "chunks.jsonl", "r", encoding="utf-8") as f:
        passage_count = sum(1 for _ in f)
    with open(data_full / "active_index.json", "r", encoding="utf-8") as f:
        idx_meta = json.load(f)

    preservation_report = {
        "timestamp": datetime.now().isoformat(),
        "backup_directory": str(backup_dir),
        "verified_counts": {
            "original_letters": letter_count,
            "passages": passage_count,
            "embedding_rows": idx_meta.get("rows"),
            "embedding_dimensions": idx_meta.get("dimension"),
            "embedding_model": idx_meta.get("model")
        },
        "file_hashes": hashes
    }

    out_file = Path("reports/corpus_preservation.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(preservation_report, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Corpus preservation report saved to %s", out_file)
    print(f"Recorded {len(hashes)} file hashes. Original letters={letter_count}, passages={passage_count}, embeddings={idx_meta.get('rows')}")


if __name__ == "__main__":
    main()
