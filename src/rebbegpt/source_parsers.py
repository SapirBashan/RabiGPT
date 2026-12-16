"""Phase 15 & 16: Source parsers for structured texts, HTML, and ChassidusHub view endpoints."""

import hashlib
import json
import re
from typing import Dict, Any, List, Tuple


def sha256_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_text_from_view_payload(view_data: Dict[str, Any]) -> Tuple[str, str, bool, str]:
    """
    Extracts (clean_body_text, editorial_notes, is_ocr_machine, ocr_engine)
    from ChassidusHub GET /view endpoint structured JSON.
    """
    txt_obj = view_data.get("text") or {}
    is_machine = bool(txt_obj.get("machine", False))
    ocr_engine = ""

    body_paragraphs = []
    editorial_notes = []

    # 1. Parse segments
    segments = txt_obj.get("segments", [])
    for seg in segments:
        if "origin" in seg:
            is_machine = True
            ocr_engine = str(seg["origin"].get("by", "ocr"))

        kind = seg.get("kind")
        label = seg.get("label", "")

        # Headings
        if kind == "heading":
            h_texts = [t.get("text", "") for t in seg.get("text", []) if isinstance(t, dict)]
            heading_str = " ".join(h_texts).strip()
            if heading_str:
                body_paragraphs.append(heading_str)

        # Children / Paragraphs
        for child in seg.get("children", []):
            p_kind = child.get("kind")
            p_texts = []
            for item in child.get("text", []):
                if isinstance(item, dict):
                    txt = item.get("text", "")
                    if txt:
                        p_texts.append(txt)
                elif isinstance(item, str):
                    p_texts.append(item)

            para_str = "".join(p_texts).strip()
            if para_str:
                body_paragraphs.append(para_str)

    # 2. Parse footnotes / notes
    notes = txt_obj.get("notes") or []
    if isinstance(notes, list):
        for n in notes:
            if isinstance(n, dict):
                n_texts = [t.get("text", "") for t in n.get("text", []) if isinstance(t, dict)]
                note_str = "".join(n_texts).strip()
                if note_str:
                    editorial_notes.append(note_str)
            elif isinstance(n, str) and n.strip():
                editorial_notes.append(n.strip())

    full_body = "\n\n".join(body_paragraphs).strip()
    full_notes = "\n".join(editorial_notes).strip()

    return full_body, full_notes, is_machine, ocr_engine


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

    body_text, notes, is_machine, ocr_engine = extract_text_from_view_payload(view_data)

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
        "human_checked": False if is_machine else True,
        "content_hash": sha256_hash(body_text) if body_text else ""
    }
