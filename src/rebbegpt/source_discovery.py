#!/usr/bin/env python3
"""Phase 14: Multi-Source Discovery and ChassidusHub API Inspection for RebbeGPT V7."""

import json
import logging
import time
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

from source_registry import SOURCES

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("source_discovery")

API_BASE = "https://api.chassidushub.org/v1"
REQUEST_TIMEOUT = 30
REQUEST_DELAY = 0.4


def fetch_json(url: str) -> Dict[str, Any]:
    time.sleep(REQUEST_DELAY)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "RebbeGPTV7-Research/1.0 (Academic MSc Research)"}
    )
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def inspect_source(source_key: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    work_id = meta["work_id"]
    name_he = meta["name_he"]
    log.info("Inspecting collection: %s (%s, work_id=%s)...", name_he, source_key, work_id)

    # 1. Fetch work metadata
    entity_url = f"{API_BASE}/entities/{work_id}"
    try:
        work_entity = fetch_json(entity_url)
    except Exception as e:
        log.error("Failed to fetch entity %s: %s", work_id, e)
        return {"work_id": work_id, "error": str(e)}

    # 2. Fetch linked counts
    counts_url = f"{API_BASE}/entities/{work_id}/linked/counts"
    counts_data = {}
    try:
        counts_data = fetch_json(counts_url)
    except Exception as e:
        log.warning("Could not fetch linked counts for %s: %s", work_id, e)

    # 3. Fetch first page of units
    units_url = f"{API_BASE}/entities/{work_id}/linked?field=work&type=unit&limit=10"
    sample_units = []
    text_available_count = 0
    missing_count = 0
    observed_formats = set()
    observed_languages = set()
    ocr_origins = set()

    try:
        units_page = fetch_json(units_url)
        items = units_page.get("items", [])
        total_items = units_page.get("total", len(items))

        # Inspect up to 5 sample units via /view endpoint
        for it in items[:5]:
            uid = it.get("id")
            view_url = f"{API_BASE}/view?id={uid}"
            has_text = False
            fmt = "unknown"
            ocr_detected = False
            lang = None

            try:
                view_data = fetch_json(view_url)
                txt_obj = view_data.get("text")
                if txt_obj and isinstance(txt_obj, dict):
                    has_text = True
                    fmt = "structured_json_segments"
                    lang = txt_obj.get("language")
                    if txt_obj.get("machine"):
                        ocr_detected = True

                    # Check OCR in segments
                    for seg in txt_obj.get("segments", []):
                        if "origin" in seg:
                            ocr_origins.add(str(seg["origin"].get("by", "ocr")))
                            ocr_detected = True

                elif it.get("data", {}).get("bodySource", {}).get("copy"):
                    has_text = True
                    fmt = "bodySource.copy_html"
            except Exception as ex:
                log.warning("Could not fetch view for unit %s: %s", uid, ex)

            observed_formats.add(fmt)
            if has_text:
                text_available_count += 1
            else:
                missing_count += 1

            if lang:
                observed_languages.add(lang)

            sample_units.append({
                "id": uid,
                "has_text": has_text,
                "format": fmt,
                "language": lang,
                "ocr_detected": ocr_detected
            })

    except Exception as e:
        log.error("Failed to fetch linked units for %s: %s", work_id, e)
        total_items = counts_data.get("unit", 0)

    return {
        "source_key": source_key,
        "name_he": name_he,
        "work_id": work_id,
        "document_type": meta["document_type"],
        "title": work_entity.get("title") or work_entity.get("name"),
        "license": work_entity.get("license") or "Commercial / All Rights Reserved",
        "credit": work_entity.get("credit") or "Kehot Publication Society / ChassidusHub",
        "total_catalog_units": total_items,
        "linked_counts": counts_data,
        "sample_inspected_count": len(sample_units),
        "sample_text_available": text_available_count,
        "sample_missing_content": missing_count,
        "observed_formats": list(observed_formats),
        "observed_languages": list(observed_languages),
        "ocr_origins": list(ocr_origins),
        "sample_units": sample_units
    }


def run_discovery() -> Dict[str, Any]:
    log.info("Starting Multi-Source API Discovery for RebbeGPT V7...")
    results = {}
    for key, meta in SOURCES.items():
        results[key] = inspect_source(key, meta)

    discovery_report = {
        "timestamp": datetime.now().isoformat(),
        "api_base": API_BASE,
        "sources": results
    }

    out_file = Path("reports/source_discovery.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(discovery_report, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Source discovery report saved to %s", out_file)
    print(f"Source discovery complete. Saved reports/source_discovery.json ({len(results)} sources inspected).")
    return discovery_report


if __name__ == "__main__":
    run_discovery()
