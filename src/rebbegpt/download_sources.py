#!/usr/bin/env python3
"""Phase 1 & 2 (V7.2): Transactional, Resumable Multi-Source Downloader with SQLite and Full Cursor Pagination."""

import json
import logging
import re
import time
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Set, Tuple

from source_registry import SOURCES, PRIORITY_NEW_SOURCES
from source_parsers import parse_unit_to_document, sha256_hash
from acquisition_db import AcquisitionDB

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
                headers={"User-Agent": "RebbeGPTV7_2-Acquisition/1.0 (Academic Research; JCT)"}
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


def enumerate_full_catalog(
    work_id: str,
    data_dir: Path,
    db: AcquisitionDB,
    max_records: Optional[int] = None
) -> Tuple[List[Dict[str, Any]], int]:
    """Follows cursor pagination until complete catalog is enumerated or max_records is reached."""
    catalog_file = data_dir / "catalog.json"
    ckpt_file = data_dir / "catalog_checkpoint.json"

    catalog_units = []
    seen_ids: Set[str] = set()
    next_cursor = None
    catalog_total = 0

    # Load from checkpoint if available
    if ckpt_file.exists():
        try:
            ckpt_data = json.loads(ckpt_file.read_text(encoding="utf-8"))
            catalog_units = ckpt_data.get("items", [])
            seen_ids = set(it["id"] for it in catalog_units)
            next_cursor = ckpt_data.get("next_cursor")
            catalog_total = ckpt_data.get("total_catalog_reported", 0)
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

        if catalog_total == 0:
            catalog_total = page_data.get("total", 0)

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
                db.insert_catalog_unit(it, work_id)
                added_in_page += 1

        next_cursor = page_data.get("next")
        log.info("Page %d: %d units added (Total enumerated: %d of %d reported).",
                 page_num, added_in_page, len(catalog_units), catalog_total)

        # Save checkpoint atomically
        ckpt_file.write_text(json.dumps({
            "work_id": work_id,
            "next_cursor": next_cursor,
            "total_catalog_reported": catalog_total,
            "timestamp": datetime.now().isoformat(),
            "items": catalog_units
        }, ensure_ascii=False), encoding="utf-8")

        if not next_cursor or added_in_page == 0:
            break

        page_num += 1

    catalog_file.write_text(json.dumps(catalog_units, indent=2, ensure_ascii=False), encoding="utf-8")
    return catalog_units, catalog_total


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
    Downloads documents for a collection with transactional SQLite persistence and cursor pagination.
    Preserves and backfills existing documents.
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

    db_path = data_dir / "acquisition.db"
    db = AcquisitionDB(db_path)

    originals_file = data_dir / "originals.jsonl"
    chunks_file = data_dir / "chunks.jsonl"
    summary_file = data_dir / "download_summary.json"

    # Backfill existing JSONL documents into SQLite if SQLite is fresh
    if originals_file.exists() and db.get_statistics()["parsed_valid_documents"] == 0:
        log.info("Backfilling existing %s documents from JSONL into SQLite...", name_he)
        existing_chunks_by_doc = {}
        if chunks_file.exists():
            with open(chunks_file, "r", encoding="utf-8") as cf:
                for line in cf:
                    c = json.loads(line)
                    did = c.get("document_id") or c.get("letter_id")
                    if did not in existing_chunks_by_doc:
                        existing_chunks_by_doc[did] = []
                    existing_chunks_by_doc[did].append(c)

        with open(originals_file, "r", encoding="utf-8") as of:
            for line in of:
                d = json.loads(line)
                d_chunks = existing_chunks_by_doc.get(d["id"], [])
                db.save_parsed_document_and_chunks(d, d_chunks)

    stats = db.get_statistics()
    log.info("Collection %s: %d valid docs in DB, %d failures.",
             name_he, stats["parsed_valid_documents"], stats["unresolved_failures"])

    if validate_only:
        db.sync_to_jsonl(originals_file, chunks_file)
        db.close()
        return {
            "source_key": source_key,
            "name_he": name_he,
            "mode": mode,
            "db_statistics": stats,
            "status": "validated_existing_only"
        }

    # 1. Enumerate catalog
    catalog_units, catalog_total = enumerate_full_catalog(work_id, data_dir, db, max_records=limit)
    log.info("Enumerated %d catalog units for %s (reported total: %d).", len(catalog_units), name_he, catalog_total)

    # 2. In full mode, limit must be None (unlimited)
    if mode == "full" and limit is not None:
        log.info("Full mode specified: removing artificial limit and targeting all %d units.", len(catalog_units))
        units_to_process = catalog_units
    elif limit is not None:
        units_to_process = catalog_units[:limit]
    else:
        units_to_process = catalog_units

    new_downloaded = 0
    reused_count = 0
    new_chunks_count = 0

    for i, it in enumerate(units_to_process, 1):
        uid = it.get("id")
        # Check if already fetched and parsed
        if db.is_raw_downloaded(uid):
            reused_count += 1
            # Check if parsed document exists
            raw_view = db.get_raw_view(uid)
            if raw_view:
                doc = parse_unit_to_document(it, raw_view, source_key, meta)
                if doc["original_text"]:
                    d_chunks = chunk_text(doc["original_text"], uid)
                    for c in d_chunks:
                        c["language"] = doc["source_language"]
                        c["collection"] = source_key
                    db.save_parsed_document_and_chunks(doc, d_chunks)
            continue

        log.info("[%d/%d] Fetching %s unit %s...", i, len(units_to_process), source_key, uid)
        view_url = f"{API_BASE}/view?id={uid}"
        try:
            view_data = fetch_json_with_retry(view_url)
            db.save_raw_document(uid, work_id, view_data, status_code=200)

            doc = parse_unit_to_document(it, view_data, source_key, meta)
            if not doc["original_text"] or doc["extraction_status"] == "empty_extraction":
                log.warning("Unit %s has empty extraction (status=%s)", uid, doc["extraction_status"])
                db.save_parsed_document_and_chunks(doc, [])
                continue

            doc_chunks = chunk_text(doc["original_text"], uid)
            for c in doc_chunks:
                c["language"] = doc["source_language"]
                c["collection"] = source_key

            db.save_parsed_document_and_chunks(doc, doc_chunks)
            new_downloaded += 1
            new_chunks_count += len(doc_chunks)

        except urllib.error.HTTPError as h_err:
            log.error("HTTP %d on unit %s", h_err.code, uid)
            err_type = "unauthorized" if h_err.code in (401, 403) else "http_error"
            db.record_failure(uid, work_id, err_type, str(h_err))
        except Exception as e:
            log.error("Failed unit %s: %s", uid, e)
            db.record_failure(uid, work_id, "fetch_failure", str(e))

    # Synchronize SQLite state atomically to JSONL
    db.sync_to_jsonl(originals_file, chunks_file)
    final_stats = db.get_statistics()
    db.close()

    summary = {
        "source_key": source_key,
        "name_he": name_he,
        "work_id": work_id,
        "mode": mode,
        "timestamp": datetime.now().isoformat(),
        "total_catalog_reported": catalog_total,
        "catalog_enumerated": final_stats["catalog_enumerated"],
        "units_processed": len(units_to_process),
        "reused_existing": reused_count,
        "new_downloaded": new_downloaded,
        "valid_documents_on_disk": final_stats["parsed_valid_documents"],
        "passages_on_disk": final_stats["chunks_created"],
        "empty_extractions": final_stats["empty_extractions"],
        "unresolved_failures": final_stats["unresolved_failures"],
        "is_complete_catalog": (mode == "full" and final_stats["catalog_enumerated"] >= catalog_total)
    }

    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Acquisition summary for %s: %d valid docs, %d passages (new: %d, reused: %d, failures: %d).",
             name_he, final_stats["parsed_valid_documents"], final_stats["chunks_created"],
             new_downloaded, reused_count, final_stats["unresolved_failures"])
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
    elif mode == "full":
        limit_per_source = None  # Full mode has no document limit!

    sources_to_run = PRIORITY_NEW_SOURCES if target_source in ("all", "all-new") else [target_source]
    summaries = {}

    for skey in sources_to_run:
        summaries[skey] = download_source_collection(
            source_key=skey,
            limit=limit_per_source,
            mode=mode,
            validate_only=validate_only
        )

    out_file = Path("reports/V7_2_acquisition.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({
        "timestamp": datetime.now().isoformat(),
        "mode": mode,
        "limit_per_source": limit_per_source,
        "target_source": target_source,
        "sources": summaries
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also maintain V7_1 filename for backwards compatibility
    Path("reports/V7_1_acquisition_report.json").write_text(out_file.read_text(encoding="utf-8"), encoding="utf-8")
    log.info("Acquisition reports saved to %s and reports/V7_1_acquisition_report.json", out_file)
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
