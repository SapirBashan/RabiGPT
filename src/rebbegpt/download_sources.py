#!/usr/bin/env python3
"""Phase 3 & 4 (V7.1): Resumable Multi-Source Downloader with Full Cursor Pagination."""

import json
import logging
import re
import time
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Set

from source_registry import SOURCES, PRIORITY_NEW_SOURCES
from source_parsers import parse_unit_to_document, sha256_hash

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("download_sources")

API_BASE = "https://api.chassidushub.org/v1"
PAGE_SIZE = 100
CHUNK_CHARS = 900
REQUEST_TIMEOUT = 30
REQUEST_DELAY = 0.35


def fetch_json_with_retry(url: str, max_retries: int = 3) -> Dict[str, Any]:
    for attempt in range(1, max_retries + 1):
        try:
            time.sleep(REQUEST_DELAY)
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "RebbeGPTV7_1-Acquisition/1.0 (Academic Research; JCT)"}
            )
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            log.warning("HTTP %d on %s (attempt %d/%d)", exc.code, url, attempt, max_retries)
            if exc.code == 429:
                retry_after = exc.headers.get("Retry-After")
                sleep_s = float(retry_after) if retry_after else 10.0
                log.info("Rate limited; sleeping for %.1f seconds...", sleep_s)
                time.sleep(sleep_s)
            elif exc.code in (500, 502, 503, 504) and attempt < max_retries:
                time.sleep(2 ** attempt)
            else:
                raise
        except (urllib.error.URLError, TimeoutError) as exc:
            log.warning("Network error: %s (attempt %d/%d)", exc, attempt, max_retries)
            if attempt == max_retries:
                raise
            time.sleep(2 ** attempt)

    raise RuntimeError(f"Failed to fetch {url} after {max_retries} attempts.")


def enumerate_full_catalog(work_id: str, data_dir: Path, max_records: Optional[int] = None) -> List[Dict[str, Any]]:
    """Follows cursor pagination until complete catalog is enumerated."""
    catalog_file = data_dir / "catalog.json"
    ckpt_file = data_dir / "catalog_checkpoint.json"

    catalog_units = []
    seen_ids: Set[str] = set()
    next_cursor = None

    # Load from checkpoint if available
    if ckpt_file.exists():
        try:
            ckpt_data = json.loads(ckpt_file.read_text(encoding="utf-8"))
            catalog_units = ckpt_data.get("items", [])
            seen_ids = set(it["id"] for it in catalog_units)
            next_cursor = ckpt_data.get("next_cursor")
            log.info("Resuming catalog enumeration from checkpoint: %d items already loaded.", len(catalog_units))
        except Exception as e:
            log.warning("Could not load checkpoint: %s", e)

    page_num = 1
    while True:
        if max_records and len(catalog_units) >= max_records:
            log.info("Reached requested record limit (%d).", max_records)
            break

        url = f"{API_BASE}/entities/{work_id}/linked?field=work&type=unit&limit={PAGE_SIZE}"
        if next_cursor:
            url += f"&after={next_cursor}"

        log.info("[Page %d] Querying catalog for %s...", page_num, work_id)
        page_data = fetch_json_with_retry(url)

        items = page_data.get("items", [])
        if not items:
            log.info("No more items returned. Catalog enumeration complete.")
            break

        added_in_page = 0
        for it in items:
            uid = it.get("id")
            if uid and uid not in seen_ids:
                seen_ids.add(uid)
                catalog_units.append(it)
                added_in_page += 1

        next_cursor = page_data.get("next")
        log.info("Page %d: %d units added (Total catalog units: %d).", page_num, added_in_page, len(catalog_units))

        # Save checkpoint atomically
        ckpt_file.write_text(json.dumps({
            "work_id": work_id,
            "next_cursor": next_cursor,
            "timestamp": datetime.now().isoformat(),
            "items": catalog_units
        }, ensure_ascii=False), encoding="utf-8")

        if not next_cursor or added_in_page == 0:
            break

        page_num += 1

    catalog_file.write_text(json.dumps(catalog_units, indent=2, ensure_ascii=False), encoding="utf-8")
    return catalog_units


def chunk_text(text: str, doc_id: str, max_chars: int = CHUNK_CHARS) -> List[Dict[str, Any]]:
    """Splits document text into paragraph-aware chunks preserving exact offsets."""
    chunks = []
    paragraphs = re.split(r"(\n\n+)", text)
    chunk_start = 0
    current_text = ""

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
    limit: Optional[int] = None,
    mode: str = "pilot",
    validate_only: bool = False
) -> Dict[str, Any]:
    """
    Downloads documents for a collection with full pagination, resuming, and chunking.
    Preserves existing downloaded documents.
    """
    if source_key == "igrot_kodesh":
        log.info("Igrot Kodesh is the frozen baseline corpus. Skipping download.")
        return {"status": "skipped", "reason": "baseline_corpus_preserved"}

    if source_key not in SOURCES:
        raise ValueError(f"Unknown source key: {source_key}")

    meta = SOURCES[source_key]
    work_id = meta["work_id"]
    name_he = meta["name_he"]
    data_dir = Path(meta["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)

    originals_file = data_dir / "originals.jsonl"
    chunks_file = data_dir / "chunks.jsonl"
    summary_file = data_dir / "download_summary.json"

    # Read existing documents to prevent re-requesting
    existing_docs = {}
    if originals_file.exists():
        with open(originals_file, "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                existing_docs[d["id"]] = d

    existing_chunks = []
    if chunks_file.exists():
        with open(chunks_file, "r", encoding="utf-8") as f:
            existing_chunks = [json.loads(line) for line in f]

    log.info("Collection %s: %d existing documents on disk.", name_he, len(existing_docs))

    if validate_only:
        return {
            "source_key": source_key,
            "name_he": name_he,
            "documents_on_disk": len(existing_docs),
            "passages_on_disk": len(existing_chunks),
            "status": "validated_existing_only"
        }

    # 1. Enumerate catalog
    catalog_units = enumerate_full_catalog(work_id, data_dir, max_records=limit)
    log.info("Enumerated %d catalog units for %s.", len(catalog_units), name_he)

    # 2. Filter units to download (skipping already acquired)
    units_to_download = catalog_units[:limit] if limit else catalog_units
    new_docs = []
    new_chunks = []
    skipped_existing = 0
    errors = []

    for i, it in enumerate(units_to_download, 1):
        uid = it.get("id")
        if uid in existing_docs:
            skipped_existing += 1
            continue

        log.info("[%d/%d] Fetching view for %s unit %s...", i, len(units_to_download), source_key, uid)
        view_url = f"{API_BASE}/view?id={uid}"
        try:
            view_data = fetch_json_with_retry(view_url)
            doc = parse_unit_to_document(it, view_data, source_key, meta)

            if not doc["original_text"] or doc["extraction_status"] == "empty_extraction":
                log.warning("No body text found for unit %s (status=%s)", uid, doc["extraction_status"])
                continue

            new_docs.append(doc)
            existing_docs[uid] = doc

            # Generate chunks
            doc_chunks = chunk_text(doc["original_text"], uid)
            for c in doc_chunks:
                c["language"] = doc["source_language"]
                c["collection"] = source_key
                new_chunks.append(c)
                existing_chunks.append(c)

        except Exception as e:
            log.error("Failed to acquire %s unit %s: %s", source_key, uid, e)
            errors.append({"id": uid, "error": str(e)})

    # Append new docs and chunks atomically
    if new_docs:
        with open(originals_file, "a", encoding="utf-8") as f:
            for d in new_docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    if new_chunks:
        with open(chunks_file, "a", encoding="utf-8") as f:
            for c in new_chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    summary = {
        "source_key": source_key,
        "name_he": name_he,
        "work_id": work_id,
        "mode": mode,
        "timestamp": datetime.now().isoformat(),
        "total_catalog_enumerated": len(catalog_units),
        "documents_requested": len(units_to_download),
        "skipped_already_present": skipped_existing,
        "new_documents_downloaded": len(new_docs),
        "total_documents_on_disk": len(existing_docs),
        "total_passages_on_disk": len(existing_chunks),
        "errors_count": len(errors),
        "errors": errors
    }

    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Acquisition summary for %s: %d total docs, %d total passages (new downloaded: %d).",
             name_he, len(existing_docs), len(existing_chunks), len(new_docs))
    return summary


def run_multi_source_acquisition(
    mode: str = "pilot",
    limit_per_source: Optional[int] = None,
    target_source: str = "all-new",
    validate_only: bool = False
) -> Dict[str, Any]:
    log.info("Starting Multi-Source Acquisition (Mode: %s, limit=%s, target=%s)...",
             mode, limit_per_source, target_source)

    if mode == "pilot" and limit_per_source is None:
        limit_per_source = 5

    sources_to_run = PRIORITY_NEW_SOURCES if target_source in ("all", "all-new") else [target_source]
    summaries = {}

    for skey in sources_to_run:
        summaries[skey] = download_source_collection(
            source_key=skey,
            limit=limit_per_source,
            mode=mode,
            validate_only=validate_only
        )

    out_file = Path("reports/V7_1_acquisition_report.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({
        "timestamp": datetime.now().isoformat(),
        "mode": mode,
        "limit_per_source": limit_per_source,
        "target_source": target_source,
        "sources": summaries
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    log.info("V7.1 acquisition report saved to %s", out_file)
    return summaries


def run_pilot_acquisition(limit_per_source: int = 5) -> Dict[str, Any]:
    return run_multi_source_acquisition(mode="pilot", limit_per_source=limit_per_source, target_source="all-new")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--source", default="all-new")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    run_multi_source_acquisition(
        mode=args.mode,
        limit_per_source=args.limit,
        target_source=args.source,
        validate_only=args.validate_only
    )
