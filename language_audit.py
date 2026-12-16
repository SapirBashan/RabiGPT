#!/usr/bin/env python3
"""Phase 6: Read-only language audit and stratified review sample generation for RebbeGPT V6."""

import csv
import json
import logging
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
import sys

# Add src/rebbegpt to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src" / "rebbegpt"))

from language_v6 import detect_language_v6

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("language_audit")


def run_language_audit(mode: str = "full", sample_size: int = 200, seed: int = 42):
    random.seed(seed)
    root = Path(__file__).resolve().parent / "data" / mode
    chunks_path = root / "chunks.jsonl"
    
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

    log.info("Reading passages from %s...", chunks_path)
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    total_chunks = len(chunks)
    log.info("Auditing language detection across %d passages...", total_chunks)

    previous_counts = Counter()
    proposed_counts = Counter()
    transition_matrix = Counter()
    reason_counts = Counter()
    mixed_count = 0

    audited_chunks = []

    for i, c in enumerate(chunks):
        prev_lang = c.get("language", "und")
        previous_counts[prev_lang] += 1
        
        text = c["original"]
        new_lang, reason, is_mixed = detect_language_v6(text, source_hint=prev_lang)
        
        proposed_counts[new_lang] += 1
        transition_matrix[(prev_lang, new_lang)] += 1
        reason_counts[reason] += 1
        if is_mixed:
            mixed_count += 1

        audited_chunks.append({
            "chunk_id": c["chunk_id"],
            "letter_id": c["letter_id"],
            "original_text": text,
            "previous_language": prev_lang,
            "proposed_language": new_lang,
            "decision_reason": reason,
            "is_mixed": is_mixed
        })

    # Prepare transition summary dictionary
    transitions = {}
    for (p, n), cnt in transition_matrix.most_common():
        key = f"{p} -> {n}"
        transitions[key] = cnt

    log.info("Language Audit Complete:")
    log.info("  Previous distributions: %s", dict(previous_counts))
    log.info("  Proposed distributions: %s", dict(proposed_counts))
    log.info("  Mixed passages identified: %d", mixed_count)

    # Stratified sampling of ~200 passages
    # Strata based on transitions: he->he, yi->he (reclaimed Hebrew), yi->yi, yi->mixed, und->he, etc.
    strata = {}
    for c in audited_chunks:
        k = (c["previous_language"], c["proposed_language"])
        if k not in strata:
            strata[k] = []
        strata[k].append(c)

    sample = []
    # Key strata to ensure representation
    targets = {
        ("yi", "he"): 50,       # Reclaimed Hebrew passages formerly tagged as Yiddish
        ("yi", "yi"): 40,       # Validated genuine Yiddish passages
        ("yi", "mixed"): 30,    # Mixed Hebrew/Yiddish passages
        ("he", "he"): 40,       # Stable Hebrew control
        ("und", "he"): 20,      # Resolved undetermined
        ("und", "und"): 10,     # Residual uncertain
    }

    selected_ids = set()
    for k, num in targets.items():
        pool = strata.get(k, [])
        sample_k = random.sample(pool, min(num, len(pool)))
        for item in sample_k:
            selected_ids.add(item["chunk_id"])
            sample.append(item)

    # Fill up to sample_size if needed from remaining items
    remaining_pool = [c for c in audited_chunks if c["chunk_id"] not in selected_ids]
    if len(sample) < sample_size and remaining_pool:
        diff = sample_size - len(sample)
        sample.extend(random.sample(remaining_pool, min(diff, len(remaining_pool))))

    # Save CSV sample for human review
    csv_path = Path("reports/language_review_sample.csv")
    csv_path.parent.mkdir(exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Chunk ID",
            "Letter ID",
            "Original text",
            "Previous language",
            "New proposed language",
            "Confidence or decision reason",
            "Human-reviewed language",
            "Mixed-language indicator"
        ])
        for s in sample:
            # Clean text for single-line display in CSV
            clean_excerpt = s["original_text"][:250].replace("\n", " ").strip()
            writer.writerow([
                s["chunk_id"],
                s["letter_id"],
                clean_excerpt,
                s["previous_language"],
                s["proposed_language"],
                s["decision_reason"],
                "",  # Human-reviewed language placeholder
                "YES" if s["is_mixed"] else "NO"
            ])
    log.info("Saved stratified review sample of %d passages to %s", len(sample), csv_path)

    # Save JSON report
    report = {
        "timestamp": datetime.now().isoformat(),
        "total_passages_audited": total_chunks,
        "previous_distribution": dict(previous_counts),
        "proposed_distribution": dict(proposed_counts),
        "mixed_passages_count": mixed_count,
        "transitions": transitions,
        "top_decision_reasons": dict(reason_counts.most_common(15)),
        "review_sample_size": len(sample),
        "review_sample_file": str(csv_path)
    }

    json_path = Path("reports/language_audit.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    log.info("Saved language audit report to %s", json_path)


if __name__ == "__main__":
    run_language_audit()
