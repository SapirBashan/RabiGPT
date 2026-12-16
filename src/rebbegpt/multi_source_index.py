"""Phase 7 & V7.1: Multi-Source Index Manager with Strict Active Manifest Validation."""

import hashlib
import json
import logging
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
    """Manages cross-collection documents, chunks, BM25, and vectors with active-manifest validation."""

    def __init__(self, base_dir: Path = Path(".")):
        self.base_dir = base_dir
        self.searchable_collections: List[str] = []
        self.collections_loaded: List[str] = []
        self.empty_registry_collections: List[str] = []
        self.docs: List[Dict] = []
        self.docmap: Dict[str, Dict] = {}
        self.chunks: List[Dict] = []
        self.chunkmap: Dict[str, Dict] = {}
        self.index_entries: List[Dict] = []
        self.vectors: Optional[np.ndarray] = None
        self.vector_offsets: Dict[str, Tuple[int, int]] = {}
        self.duplicate_hashes: Dict[str, str] = {}

    def load_collections(self, target_collections: Optional[List[str]] = None) -> None:
        """Loads and consolidates documents, chunks, and embedding vectors guided strictly by active_index.json."""
        if target_collections is None or "all" in target_collections:
            target_collections = list(SOURCES.keys())

        all_docs = []
        all_chunks = []
        all_entries = []
        vector_shards = []
        current_vector_row = 0

        self.searchable_collections = []
        self.collections_loaded = self.searchable_collections
        self.empty_registry_collections = []

        for skey in target_collections:
            if skey not in SOURCES:
                continue
            meta = SOURCES[skey]
            dpath = self.base_dir / meta["data_dir"]
            orig_file = dpath / "originals.jsonl"
            chunk_file = dpath / "chunks.jsonl"
            idx_file = dpath / "active_index.json"
            emb_dir = dpath / "embeddings"

            if not orig_file.exists() or not chunk_file.exists() or not idx_file.exists():
                self.empty_registry_collections.append(skey)
                continue

            manifest = json.loads(idx_file.read_text(encoding="utf-8"))
            expected_rows = manifest.get("rows", 0)
            if expected_rows == 0:
                self.empty_registry_collections.append(skey)
                continue

            log.info("Loading collection %s (%s, manifest rows=%d)...", meta["name_he"], skey, expected_rows)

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

            # Build index entries for this collection (matching embedding rows)
            start_row = current_vector_row
            col_entries = []
            for c in col_chunks:
                col_entries.append(dict(chunk_id=c["chunk_id"], text=c["original"], collection=skey))
                if c.get("hebrew_translation") and c["hebrew_translation"] != c["original"]:
                    col_entries.append(dict(chunk_id=c["chunk_id"], text=c["hebrew_translation"], collection=skey))

            all_entries.extend(col_entries)

            # Load embedding vectors strictly using manifest row count
            col_vectors = []
            if emb_dir.exists():
                shard_files = sorted(emb_dir.rglob("*.npy"))
                for sf in shard_files:
                    col_vectors.append(np.load(sf))

            if col_vectors:
                cat_vecs = np.concatenate(col_vectors, axis=0)
                if len(cat_vecs) != expected_rows:
                    log.warning("Vector count mismatch in %s: %d found vs %d in manifest. Slicing to manifest.",
                                skey, len(cat_vecs), expected_rows)
                    cat_vecs = cat_vecs[:expected_rows]

                vector_shards.append(cat_vecs)
                num_vec_rows = len(cat_vecs)
                self.vector_offsets[skey] = (start_row, start_row + num_vec_rows)
                current_vector_row += num_vec_rows
                log.info("Loaded %d vectors for %s.", num_vec_rows, skey)

            self.searchable_collections.append(skey)

        self.docs = all_docs
        self.docmap = {d["id"]: d for d in all_docs}
        self.chunks = all_chunks
        self.chunkmap = {c["chunk_id"]: c for c in all_chunks}
        self.index_entries = all_entries

        if vector_shards:
            self.vectors = np.concatenate(vector_shards, axis=0)
            log.info("Total consolidated vector matrix: %s (shape=%s)", self.vectors.dtype, self.vectors.shape)

        # Detect and index duplicate hashes
        for d in self.docs:
            chash = d.get("content_hash") or normalize_fingerprint(d.get("original_text", ""))
            if chash:
                if chash not in self.duplicate_hashes:
                    self.duplicate_hashes[chash] = d["id"]

        log.info("MultiSourceIndex ready. Searchable collections: %s | Empty: %s | Docs: %d | Passages: %d | Vectors: %d",
                 self.searchable_collections, self.empty_registry_collections, len(self.docs), len(self.chunks),
                 len(self.vectors) if self.vectors is not None else 0)
