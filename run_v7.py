#!/usr/bin/env python3
"""Phase 23: Resumable RebbeGPT V7 Multi-Source Orchestrator (--pilot and --full)."""

import argparse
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("run_v7")

CHECKPOINT_FILE = Path("reports/run_v7_checkpoint.json")


def load_checkpoints() -> dict:
    if CHECKPOINT_FILE.exists():
        try:
            return json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_checkpoint(step_name: str, status: str = "completed"):
    ckpt = load_checkpoints()
    ckpt[step_name] = {
        "status": status,
        "completed_at": datetime.now().isoformat()
    }
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_FILE.write_text(json.dumps(ckpt, indent=2, ensure_ascii=False), encoding="utf-8")


def run_stage(step_id: str, desc: str, command: list) -> bool:
    ckpts = load_checkpoints()
    if ckpts.get(step_id, {}).get("status") == "completed":
        log.info("[CHECKPOINT SKIP] Stage '%s' (%s) already completed.", step_id, desc)
        return True

    log.info("=" * 65)
    log.info("[START V7 STAGE %s] %s", step_id, desc)
    log.info("=" * 65)
    t0 = time.time()

    ret = subprocess.call(command)
    if ret != 0:
        log.error("Stage '%s' failed with exit code %d.", step_id, ret)
        return False

    elapsed = round(time.time() - t0, 1)
    log.info("[COMPLETED V7 STAGE %s] in %s seconds.", step_id, elapsed)
    save_checkpoint(step_id, status="completed")
    return True


def verify_corpus_preservation():
    """Step 10: Verifies that existing Igrot Kodesh files remain completely untouched."""
    import hashlib
    log.info("Verifying Igrot Kodesh corpus preservation against baseline hashes...")
    rep_file = Path("reports/corpus_preservation.json")
    if not rep_file.exists():
        log.warning("No corpus preservation report found.")
        return True

    baseline_data = json.loads(rep_file.read_text(encoding="utf-8"))
    file_hashes = baseline_data.get("file_hashes", {})

    all_matched = True
    for rel_path, expected in file_hashes.items():
        p = Path(rel_path)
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
            log.error("PRESERVATION CORRUPTION: %s hash changed! (expected %s, got %s)",
                      rel_path, expected["sha256"], actual_sha)
            all_matched = False

    if all_matched:
        log.info("CORPUS PRESERVATION VERIFIED: All %d Igrot Kodesh files and vector shards remain 100%% identical.", len(file_hashes))
    return all_matched


def main():
    parser = argparse.ArgumentParser(description="RebbeGPT V7 Multi-Source Orchestrator")
    parser.add_argument("--pilot", action="store_true", help="Execute safe pilot acquisition (5 docs/source)")
    parser.add_argument("--full", action="store_true", help="Execute full multi-source acquisition and indexing")
    args = parser.parse_args()

    if not args.pilot and not args.full:
        print("Usage: python3 -u run_v7.py --pilot   (or --full)")
        sys.exit(1)

    py = sys.executable
    if not py.endswith(".venv-ml-312/bin/python"):
        venv_py = Path(".venv-ml-312/bin/python")
        if venv_py.exists():
            py = str(venv_py)

    log.info("Starting RebbeGPT V7 Orchestrator (Mode: %s)...", "PILOT" if args.pilot else "FULL")

    limit_flag = ["--limit-per-source", "5"] if args.pilot else []

    pipeline_stages = [
        ("v7_step1_inspect", "Inspect existing data & environment", [py, "inspect_project.py"]),
        ("v7_step2_record_hashes", "Record existing corpus hashes", [py, "record_corpus_hashes.py"]),
        ("v7_step3_discover_sources", "Discover new ChassidusHub source collections", [py, "main.py", "--stage", "discover-sources"]),
        ("v7_step4_download_sources", "Download new texts (resumable pilot)", [py, "main.py", "--stage", "download-sources", "--source", "all-new"] + limit_flag),
        ("v7_step5_incremental_embeddings", "Generate embeddings only for new passages", [py, "main.py", "--stage", "build-incremental", "--source", "all-new", "--ml"]),
        ("v7_step6_build_combined_index", "Build consolidated cross-collection index", [py, "main.py", "--stage", "build-combined-index", "--ml"]),
        ("v7_step7_smoke_query", "Execute Hebrew cross-collection question", [py, "main.py", "--stage", "ask-v7", "--source", "all", "--ml", "--question", "האם כדאי ללמוד לתואר שני?", "--top-k", "3"]),
        ("v7_step8_verify_preservation", "Verify existing Igrot Kodesh corpus remains untouched", [py, "-c", "import run_v7; assert run_v7.verify_corpus_preservation()"]),
        ("v7_step9_software_tests", "Run comprehensive unit test suite", [py, "-u", "-m", "pytest", "test_v6.py", "-v"]),
        ("v7_step10_compile_reports", "Compile final V7 diagnostic reports and package", [py, "main.py", "--stage", "report-v7"])
    ]

    for step_id, desc, cmd in pipeline_stages:
        success = run_stage(step_id, desc, cmd)
        if not success:
            log.error("V7 Orchestrator halted at %s. Fix the issue and rerun to resume.", step_id)
            sys.exit(1)

    log.info("=" * 65)
    log.info("REBBEGPT V7 ORCHESTRATION PIPELINE COMPLETED SUCCESSFULLY!")
    log.info("=" * 65)


if __name__ == "__main__":
    main()
