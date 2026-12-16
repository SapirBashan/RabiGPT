#!/usr/bin/env python3
"""Phase 15: Resumable multi-source downloader and pilot acquisition manager for RebbeGPT V7."""

import json
import logging
import re
import time
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

from source_registry import SOURCES, PRIORITY_NEW_SOURCES
from source_parsers import parse_unit_to_document, sha256_hash

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("download_sources")

API_BASE = "https://api.chassidushub.org/v1"
CHUNK_CHARS = 900
REQUEST_TIMEOUT = 30
REQUEST_DELAY = 0.5


def fetch_json(url: str) -> Dict[str, Any]:
    time.sleep(REQUEST_DELAY)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "RebbeGPTV7-Acquisition/1.0 (Academic MSc Research)"}
    )
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def chunk_text(text: str, doc_id: str, max_chars: int = CHUNK_CHARS) -> List[Dict[str, Any]]:
    """Splits document text into paragraph-aware chunks preserving exact offsets."""
    chunks = []
    paragraphs = re.split(r"(\n\n+)", text)
    current_start = 0
    current_text = ""
    chunk_start = 0

    for part in paragraphs:
        if len(current_text) + len(part) <= max_chars:
            current_text += part
        else:
            if current_text.strip():
                chunk_end = chunk_start + len(current_text)
                c_hash = sha256_hash(current_text)
                chunks.append({
                    "chunk_id": f"{doc_id}:{chunk_start}-{chunk_end}",
                    "letter_id": doc_id,
                    "document_id": doc_id,
                    "start": chunk_start,
                    "end": chunk_end,
                    "original": current_text,
                    "source_hash": c_hash
                })
            chunk_start = chunk_start + len(current_text)
            current_text = part

    if current_text.strip():
        chunk_end = chunk_start + len(current_text)
        c_hash = sha256_hash(current_text)
        chunks.append({
            "chunk_id": f"{doc_id}:{chunk_start}-{chunk_end}",
            "letter_id": doc_id,
            "document_id": doc_id,
            "start": chunk_start,
            "end": chunk_end,
            "original": current_text,
            "source_hash": c_hash
        })

    return chunks


def download_source_collection(
    source_key: str,
    limit: Optional[int] = 5,
    force_pilot: bool = True
) -> Dict[str, Any]:
    """Downloads documents for a single new source collection and generates chunks."""
    if source_key == "igrot_kodesh":
        log.info("Skipping Igrot Kodesh (already acquired and indexed).")
        return {"status": "skipped", "reason": "existing_corpus"}

    meta = SOURCES[source_key]
    work_id = meta["work_id"]
    name_he = meta["name_he"]
    data_dir = Path(meta["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)

    catalog_file = data_dir / "catalog.json"
    originals_file = data_dir / "originals.jsonl"
    chunks_file = data_dir / "chunks.jsonl"
    summary_file = data_dir / "download_summary.json"

    log.info("Starting acquisition for %s (%s, limit=%s)...", name_he, source_key, limit)

    # 1. Fetch catalog units
    units_url = f"{API_BASE}/entities/{work_id}/linked?field=work&type=unit&limit={max(50, (limit or 50))}"
    catalog_units = []
    try:
        catalog_page = fetch_json(units_url)
        catalog_units = catalog_page.get("items", [])
    except Exception as e:
        log.error("Failed to fetch catalog units for %s: %s", work_id, e)
        return {"status": "failed", "error": str(e)}

    catalog_file.write_text(json.dumps(catalog_units, indent=2, ensure_ascii=False), encoding="utf-8")

    # Filter units to download
    units_to_download = catalog_units[:limit] if limit else catalog_units
    downloaded_docs = []
    all_chunks = []
    errors = []

    for i, it in enumerate(units_to_download, 1):
        uid = it.get("id")
        log.info("[%d/%d] Fetching view for %s unit %s...", i, len(units_to_download), source_key, uid)
        view_url = f"{API_BASE}/view?id={uid}"
        try:
            view_data = fetch_json(view_url)
            doc = parse_unit_to_document(it, view_data, source_key, meta)
            
            if not doc["original_text"]:
                log.warning("No body text found for unit %s", uid)
                continue

            downloaded_docs.append(doc)
            
            # Generate chunks
            doc_chunks = chunk_text(doc["original_text"], uid)
            for c in doc_chunks:
                c["language"] = doc["source_language"]
                c["collection"] = source_key
                all_chunks.append(c)

        except Exception as e:
            log.error("Failed to download unit %s: %s", uid, e)
            errors.append({"id": uid, "error": str(e)})

    # Write originals.jsonl
    with open(originals_file, "w", encoding="utf-8") as f:
        for d in downloaded_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    # Write chunks.jsonl
    with open(chunks_file, "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    summary = {
        "source_key": source_key,
        "name_he": name_he,
        "work_id": work_id,
        "timestamp": datetime.now().isoformat(),
        "total_catalog_available": len(catalog_units),
        "documents_downloaded": len(downloaded_docs),
        "passages_created": len(all_chunks),
        "errors_count": len(errors),
        "errors": errors
    }

    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Acquisition complete for %s: %d docs, %d passages.", name_he, len(downloaded_docs), len(all_chunks))
    return summary


def run_pilot_acquisition(limit_per_source: int = 5) -> Dict[str, Any]:
    log.info("Executing Pilot Multi-Source Acquisition (limit=%d per source)...", limit_per_source)
    summaries = {}
    for skey in PRIORITY_NEW_SOURCES:
        summaries[skey] = download_source_collection(skey, limit=limit_per_source, force_pilot=True)

    report_path = Path("reports/incremental_acquisition.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({
        "timestamp": datetime.now().isoformat(),
        "pilot_limit": limit_per_source,
        "sources": summaries
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    log.info("Pilot acquisition summary saved to %s", report_path)
    return summaries


if __name__ == "__main__":
    run_pilot_acquisition(limit_per_source=5)
