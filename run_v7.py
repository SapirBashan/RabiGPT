#!/usr/bin/env python3
"""Phase 2 & 23 (V7.1): Resumable RebbeGPT V7.1 Multi-Source Orchestrator with Mode-Aware Checkpoints."""

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# Add src/rebbegpt to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src" / "rebbegpt"))

from checkpoint_manager import CheckpointManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("run_v7_1")


def verify_corpus_preservation() -> bool:
    """Verifies that existing Igrot Kodesh baseline files remain 100% byte-for-byte identical."""
    log.info("Verifying Igrot Kodesh corpus preservation against baseline manifest...")
    manifest_path = Path("reports/V7_1_preservation_report.json")
    if not manifest_path.exists():
        manifest_path = Path("reports/corpus_preservation.json")
    if not manifest_path.exists():
        log.warning("No baseline preservation report found.")
        return True

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    file_hashes = data.get("file_integrity_hashes") or data.get("file_hashes", {})

    all_matched = True
    base_dir = Path(".")
    for rel_path, expected in file_hashes.items():
        p = base_dir / rel_path
        if not p.exists():
            log.error("PRESERVATION ERROR: File missing: %s", rel_path)
            all_matched = False
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while chunk := f.read(1024 * 1024 * 4):
                h.update(chunk)
        actual_sha = h.hexdigest()
        if actual_sha != expected["sha256"]:
            log.error("PRESERVATION CORRUPTION in %s: expected %s, got %s", rel_path, expected["sha256"], actual_sha)
            all_matched = False

    if all_matched:
        log.info("CORPUS PRESERVATION CONFIRMED: All %d baseline files/vectors are 100%% identical.", len(file_hashes))
    return all_matched


def execute_stage(
    ckpt_mgr: CheckpointManager,
    mode: str,
    collection: str,
    stage_id: str,
    desc: str,
    command: list,
    required_artifacts: list = None,
    config: dict = None,
    input_fingerprint: str = None
) -> bool:
    """Runs a stage respecting mode-aware checkpoints and validating required artifacts."""
    if ckpt_mgr.is_completed(
        mode, collection, stage_id,
        required_artifacts=required_artifacts,
        config=config,
        input_fingerprint=input_fingerprint
    ):
        log.info("[CHECKPOINT SKIP] Stage '%s:%s:%s' (%s) already completed and validated.", mode, collection, stage_id, desc)
        return True

    log.info("=" * 70)
    log.info("[START V7.1 STAGE (%s)] %s", mode.upper(), desc)
    log.info("=" * 70)
    t0 = time.time()

    ret = subprocess.call(command)
    if ret != 0:
        log.error("Stage '%s:%s:%s' failed with exit code %d.", mode, collection, stage_id, ret)
        ckpt_mgr.record_checkpoint(mode, collection, stage_id, status="failed", failure_counts=1, config=config)
        return False

    # Validate output artifacts
    if required_artifacts:
        for art in required_artifacts:
            p = Path(art)
            if not p.exists() or p.stat().st_size == 0:
                log.error("Output artifact %s is missing or empty after stage completion!", p)
                ckpt_mgr.record_checkpoint(mode, collection, stage_id, status="incomplete", failure_counts=1, config=config)
                return False

    elapsed = round(time.time() - t0, 1)
    log.info("[COMPLETED V7.1 STAGE (%s)] in %.1f seconds.", mode.upper(), elapsed)
    ckpt_mgr.record_checkpoint(
        mode=mode,
        collection=collection,
        stage_id=stage_id,
        status="completed",
        config=config,
        input_fingerprint=input_fingerprint or "",
        artifacts_verified=[str(a) for a in (required_artifacts or [])]
    )
    return True


def main():
    parser = argparse.ArgumentParser(description="RebbeGPT V7.1 Resumable Multi-Source Orchestrator")
    parser.add_argument("--pilot", action="store_true", help="Execute safe pilot acquisition (5 docs/source)")
    parser.add_argument("--full", action="store_true", help="Execute full multi-source acquisition and indexing")
    parser.add_argument("--source", default="all-new", help="Specific collection to process (default: all-new)")
    parser.add_argument("--limit", type=int, default=5, help="Document limit per source in pilot mode (default: 5)")
    args = parser.parse_args()

    if not args.pilot and not args.full:
        print("Usage: python3 -u run_v7.py --pilot   (or --full)")
        sys.exit(1)

    mode = "pilot" if args.pilot else "full"
    py = sys.executable
    if not py.endswith(".venv-ml-312/bin/python"):
        venv_py = Path(".venv-ml-312/bin/python")
        if venv_py.exists():
            py = str(venv_py)

    log.info("Starting RebbeGPT V7.1 Orchestrator (Mode: %s, Source: %s)...", mode.upper(), args.source)

    ckpt_mgr = CheckpointManager()

    # Step 1: Baseline Preservation Manifest
    if not execute_stage(
        ckpt_mgr, mode, "system", "v7_1_preservation_manifest",
        "Record and verify baseline preservation manifest",
        [py, "create_v7_1_preservation_manifest.py"],
        required_artifacts=[Path("reports/V7_1_preservation_report.json")],
        config={"mode": mode}
    ): sys.exit(1)

    # Step 2: Source Discovery
    if not execute_stage(
        ckpt_mgr, mode, "all", "v7_1_source_discovery",
        "Discover and inspect live ChassidusHub source catalogs",
        [py, "main.py", "--stage", "discover-sources"],
        required_artifacts=[Path("reports/source_discovery.json")],
        config={"mode": mode}
    ): sys.exit(1)

    # Step 3: Resumable Acquisition (Pilot limit vs Full unlimited)
    download_cmd = [py, "main.py", "--stage", "download-sources", "--source", args.source]
    if args.pilot:
        download_cmd.extend(["--acquisition-mode", "pilot", "--limit-per-source", str(args.limit)])
    else:
        # Full mode has no document limit
        download_cmd.extend(["--acquisition-mode", "full"])

    if not execute_stage(
        ckpt_mgr, mode, args.source, "v7_1_download_sources",
        f"Acquire texts for {args.source} (Mode: {mode})",
        download_cmd,
        required_artifacts=[Path("reports/V7_1_acquisition_report.json")],
        config={"mode": mode, "source": args.source, "limit": args.limit if args.pilot else None}
    ): sys.exit(1)

    # Step 4: Incremental Embeddings
    if not execute_stage(
        ckpt_mgr, mode, args.source, "v7_1_incremental_embeddings",
        f"Generate BGE-M3 embeddings incrementally for new passages in {args.source}",
        [py, "main.py", "--stage", "build-incremental", "--source", args.source, "--ml"],
        required_artifacts=[Path("reports/incremental_embedding_summary.json")],
        config={"mode": mode, "source": args.source}
    ): sys.exit(1)

    # Step 5: Build Combined Index
    if not execute_stage(
        ckpt_mgr, mode, "all", "v7_1_build_combined_index",
        "Build and validate unified cross-collection active index",
        [py, "main.py", "--stage", "build-combined-index", "--ml"],
        config={"mode": mode}
    ): sys.exit(1)

    # Step 6: Smoke Query Test
    if not execute_stage(
        ckpt_mgr, mode, "all", "v7_1_smoke_query",
        "Execute cross-collection Hebrew query smoke test",
        [py, "main.py", "--stage", "ask-v7", "--source", "all", "--ml", "--question", "האם כדאי ללמוד לתואר שני?", "--top-k", "3"]
    ): sys.exit(1)

    # Step 7: Verify Original Corpus Unchanged
    log.info("Verifying original Igrot Kodesh corpus remains 100%% untouched...")
    if not verify_corpus_preservation():
        log.error("Corpus preservation verification FAILED! Halted.")
        sys.exit(1)

    # Step 8: Comprehensive Test Suite
    if not execute_stage(
        ckpt_mgr, mode, "system", "v7_1_software_tests",
        "Run full 34-test software suite with pytest",
        [py, "-u", "-m", "pytest", "tests/", "-v"]
    ): sys.exit(1)

    # Step 9: Controlled Comparative Retrieval Evaluation (V6 vs V6.1 vs V7)
    if not execute_stage(
        ckpt_mgr, mode, "all", "v7_1_retrieval_evaluation",
        "Execute controlled comparative retrieval evaluation",
        [py, "main.py", "--stage", "evaluate-v7", "--ml"],
        required_artifacts=[Path("reports/experiment_comparison.json")]
    ): sys.exit(1)

    # Step 10: Compile Final Deliverables
    if not execute_stage(
        ckpt_mgr, mode, "system", "v7_1_final_deliverables",
        "Generate final V7.1 reports, summary, and sanitized diagnostics package",
        [py, "main.py", "--stage", "report-v7"]
    ): sys.exit(1)

    log.info("=" * 70)
    log.info("REBBEGPT V7.1 ORCHESTRATION PIPELINE COMPLETED SUCCESSFULLY!")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
