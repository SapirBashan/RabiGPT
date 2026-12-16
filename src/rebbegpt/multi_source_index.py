"""Phase 19 & 20: Multi-source index manager and duplicate suppression for RebbeGPT V7."""

import hashlib
import json
import logging
import os
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from source_registry import SOURCES

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("multi_source_index")


def normalize_fingerprint(text: str) -> str:
    """Computes a normalized whitespace- and diacritic-insensitive hash for near-duplicate detection."""
    t = unicodedata.normalize("NFKD", text)
    t = "".join(c for c in t if not unicodedata.combining(c) and not c.isspace() and c.isalnum())
    return hashlib.md5(t.encode("utf-8")).hexdigest()


class MultiSourceIndex:
    """Manages cross-collection documents, chunks, BM25, and vectors."""

    def __init__(self, base_dir: Path = Path(".")):
        self.base_dir = base_dir
        self.collections_loaded: List[str] = []
        self.docs: List[Dict] = []
        self.docmap: Dict[str, Dict] = {}
        self.chunks: List[Dict] = []
        self.chunkmap: Dict[str, Dict] = {}
        self.index_entries: List[Dict] = []
        self.vectors: Optional[np.ndarray] = None
        self.vector_offsets: Dict[str, Tuple[int, int]] = {}
        self.duplicate_hashes: Dict[str, str] = {}  # hash -> first seen doc_id

    def load_collections(self, target_collections: Optional[List[str]] = None) -> None:
        """Loads and consolidates documents, chunks, and embedding vectors from requested sources."""
        if target_collections is None or "all" in target_collections:
            target_collections = list(SOURCES.keys())

        all_docs = []
        all_chunks = []
        all_entries = []
        vector_shards = []
        current_vector_row = 0

        for skey in target_collections:
            if skey not in SOURCES:
                continue
            meta = SOURCES[skey]
            dpath = self.base_dir / meta["data_dir"]
            orig_file = dpath / "originals.jsonl"
            chunk_file = dpath / "chunks.jsonl"
            idx_file = dpath / "active_index.json"
            emb_dir = dpath / "embeddings"

            if not orig_file.exists() or not chunk_file.exists():
                log.info("Collection %s at %s not found or empty. Skipping.", skey, dpath)
                continue

            log.info("Loading collection %s (%s)...", meta["name_he"], skey)

            # Load originals
            col_docs = []
            with open(orig_file, "r", encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    d["collection"] = skey
                    d["collection_name_he"] = meta["name_he"]
                    col_docs.append(d)
            all_docs.extend(col_docs)

            # Load chunks
            col_chunks = []
            with open(chunk_file, "r", encoding="utf-8") as f:
                for line in f:
                    c = json.loads(line)
                    c["collection"] = skey
                    c["collection_name_he"] = meta["name_he"]
                    col_chunks.append(c)
            all_chunks.extend(col_chunks)

            # Build index entries for this collection
            start_row = current_vector_row
            for c in col_chunks:
                all_entries.append(dict(chunk_id=c["chunk_id"], text=c["original"], collection=skey))
                if c.get("hebrew_translation") and c["hebrew_translation"] != c["original"]:
                    all_entries.append(dict(chunk_id=c["chunk_id"], text=c["hebrew_translation"], collection=skey))

            # Load embedding vectors if available
            col_vectors = []
            if emb_dir.exists() and idx_file.exists():
                shard_files = sorted(emb_dir.rglob("*.npy"))
                for sf in shard_files:
                    col_vectors.append(np.load(sf))

            if col_vectors:
                cat_vecs = np.concatenate(col_vectors, axis=0)
                vector_shards.append(cat_vecs)
                num_vec_rows = len(cat_vecs)
                self.vector_offsets[skey] = (start_row, start_row + num_vec_rows)
                current_vector_row += num_vec_rows
                log.info("Loaded %d vectors for %s.", num_vec_rows, skey)

            self.collections_loaded.append(skey)

        self.docs = all_docs
        self.docmap = {d["id"]: d for d in all_docs}
        self.chunks = all_chunks
        self.chunkmap = {c["chunk_id"]: c for c in all_chunks}
        self.index_entries = all_entries

        if vector_shards:
            self.vectors = np.concatenate(vector_shards, axis=0)
            log.info("Total consolidated vector matrix: %s (shape=%s)", self.vectors.dtype, self.vectors.shape)

        # Detect duplicates across loaded docs
        for d in self.docs:
            chash = d.get("content_hash") or normalize_fingerprint(d.get("original_text", ""))
            if chash:
                if chash not in self.duplicate_hashes:
                    self.duplicate_hashes[chash] = d["id"]

        log.info("MultiSourceIndex ready with %d collections, %d documents, %d passages, %d entries.",
                 len(self.collections_loaded), len(self.docs), len(self.chunks), len(self.index_entries))
