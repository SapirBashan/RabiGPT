"""Phase 5 & V7.1: Robust Multi-Source Parsers for Structured Segments, HTML, and OCR Provenance."""

import hashlib
import json
import logging
import re
from typing import Dict, Any, List, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("source_parsers")


def sha256_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _collect_node_text(node: Any) -> str:
    """Collects text strings recursively from a text array or object."""
    if not node:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        parts = []
        for it in node:
            if isinstance(it, dict):
                txt = it.get("text", "")
                if txt:
                    parts.append(txt)
            elif isinstance(it, str):
                parts.append(it)
        return "".join(parts)
    if isinstance(node, dict):
        return node.get("text", "")
    return ""


def extract_text_from_view_payload(view_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extracts structured body text, editorial notes, and OCR provenance.
    Distinguishes:
      - valid_extracted_text
      - missing_text
      - empty_extraction
      - unsupported_structure
    """
    if not view_data or not isinstance(view_data, dict):
        return {
            "status": "missing_text",
            "body_text": "",
            "editorial_notes": "",
            "is_ocr_machine": False,
            "ocr_engine": ""
        }

    txt_obj = view_data.get("text")
    if not txt_obj:
        # Check if text is directly under bodySource HTML
        it_data = view_data.get("item", {}).get("data", {})
        body_copy = it_data.get("bodySource", {}).get("copy")
        if body_copy:
            return {
                "status": "valid_extracted_text",
                "body_text": str(body_copy),
                "editorial_notes": "",
                "is_ocr_machine": False,
                "ocr_engine": ""
            }
        return {
            "status": "missing_text",
            "body_text": "",
            "editorial_notes": "",
            "is_ocr_machine": False,
            "ocr_engine": ""
        }

    if not isinstance(txt_obj, dict):
        return {
            "status": "unsupported_structure",
            "body_text": "",
            "editorial_notes": "",
            "is_ocr_machine": False,
            "ocr_engine": ""
        }

    is_machine = bool(txt_obj.get("machine", False))
    ocr_engine = ""

    body_paragraphs = []
    editorial_notes = []

    def walk_segment(seg: Dict[str, Any]):
        nonlocal is_machine, ocr_engine
        if not isinstance(seg, dict):
            return

        if "origin" in seg:
            is_machine = True
            by_val = seg["origin"].get("by")
            if by_val:
                ocr_engine = str(by_val)

        # 1. Direct text on segment (handles Toras Menachem & Sichos Kodesh paragraphs)
        if "text" in seg and seg["text"]:
            direct_str = _collect_node_text(seg["text"]).strip()
            if direct_str:
                body_paragraphs.append(direct_str)

        # 2. Children nodes (handles Likkutei Sichos & Sefer HaSichos sections)
        for child in seg.get("children", []):
            if isinstance(child, dict):
                if "origin" in child:
                    is_machine = True
                    by_val = child["origin"].get("by")
                    if by_val:
                        ocr_engine = str(by_val)

                if "text" in child and child["text"]:
                    child_str = _collect_node_text(child["text"]).strip()
                    if child_str:
                        body_paragraphs.append(child_str)

                # Recursive walk for any deeper sub-children
                if "children" in child:
                    walk_segment(child)

    # Walk all segments
    for seg in txt_obj.get("segments", []):
        walk_segment(seg)

    # Parse footnotes / notes
    notes = txt_obj.get("notes") or []
    if isinstance(notes, list):
        for n in notes:
            if isinstance(n, dict):
                note_str = _collect_node_text(n.get("text")).strip()
                if note_str:
                    editorial_notes.append(note_str)
            elif isinstance(n, str) and n.strip():
                editorial_notes.append(n.strip())

    full_body = "\n\n".join(body_paragraphs).strip()
    full_notes = "\n".join(editorial_notes).strip()

    if not full_body:
        return {
            "status": "empty_extraction",
            "body_text": "",
            "editorial_notes": full_notes,
            "is_ocr_machine": is_machine,
            "ocr_engine": ocr_engine
        }

    return {
        "status": "valid_extracted_text",
        "body_text": full_body,
        "editorial_notes": full_notes,
        "is_ocr_machine": is_machine,
        "ocr_engine": ocr_engine
    }


def parse_unit_to_document(
    unit_item: Dict[str, Any],
    view_data: Dict[str, Any],
    source_key: str,
    meta: Dict[str, Any]
) -> Dict[str, Any]:
    """Converts ChassidusHub unit and view data into Generalized Document Schema."""
    uid = unit_item.get("id")
    work_id = meta["work_id"]
    doc_type = meta["document_type"]

    d = unit_item.get("data", {})
    body_src = d.get("bodySource") or {}
    label = d.get("label") or {}
    title_str = label.get("he") if isinstance(label, dict) else str(label or "")

    positions = {p.get("level"): str(p.get("value")) for p in d.get("position", []) if isinstance(p, dict)}
    volume = positions.get("volume")
    page = positions.get("page")
    ref = positions.get("farbrengen") or positions.get("letter") or positions.get("talk") or positions.get("sicha") or uid

    extraction = extract_text_from_view_payload(view_data)
    body_text = extraction["body_text"]
    notes = extraction["editorial_notes"]
    is_machine = extraction["is_ocr_machine"]
    ocr_engine = extraction["ocr_engine"]
    extraction_status = extraction["status"]

    source_url = body_src.get("url") or body_src.get("copy") or f"https://api.chassidushub.org/v1/view?id={uid}"
    credit = body_src.get("credit") or meta.get("credit") or "Kehot Publication Society"
    license_str = body_src.get("licence") or meta.get("license") or "Commercial / All Rights Reserved"
    rights = body_src.get("rights") or "credit"
    lang = view_data.get("text", {}).get("language") or d.get("source_language") or "he"

    return {
        "id": uid,
        "work_id": work_id,
        "collection": source_key,
        "document_type": doc_type,
        "title": title_str,
        "volume": volume,
        "printed_reference": ref,
        "printed_page": page,
        "hebrew_date": d.get("hebrew_date") or positions.get("date"),
        "source_language": lang,
        "original_text": body_text,
        "editorial_notes": notes,
        "source_url": source_url,
        "credit": credit,
        "licence": license_str,
        "rights": rights,
        "machine_generated": is_machine,
        "ocr_engine": ocr_engine,
        "extraction_status": extraction_status,
        "human_checked": False if is_machine else True,
        "content_hash": sha256_hash(body_text) if body_text else ""
    }
