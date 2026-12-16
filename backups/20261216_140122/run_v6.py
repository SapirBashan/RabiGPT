#!/usr/bin/env python3
"""Resumable development orchestrator for RebbeGPT V6 executing all phases safely."""

import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("run_v6")

CHECKPOINT_FILE = Path("reports/run_v6_checkpoint.json")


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


def run_stage(step_id: str, desc: str, command: list, cwd: Path = Path(".")) -> bool:
    ckpts = load_checkpoints()
    if ckpts.get(step_id, {}).get("status") == "completed":
        log.info("[CHECKPOINT SKIP] Stage '%s' (%s) already completed.", step_id, desc)
        return True

    log.info("=" * 65)
    log.info("[START STAGE %s] %s", step_id, desc)
    log.info("=" * 65)
    t0 = time.time()
    
    ret = subprocess.call(command, cwd=cwd)
    if ret != 0:
        log.error("Stage '%s' failed with exit code %d.", step_id, ret)
        return False

    elapsed = round(time.time() - t0, 1)
    log.info("[COMPLETED STAGE %s] in %s seconds.", step_id, elapsed)
    save_checkpoint(step_id, status="completed")
    return True


def main():
    log.info("Starting RebbeGPT V6 Resumable Orchestration Pipeline...")
    py = sys.executable
    if not py.endswith(".venv-ml-312/bin/python"):
        venv_py = Path(".venv-ml-312/bin/python")
        if venv_py.exists():
            py = str(venv_py)

    stages = [
        ("phase0_inspect", "Environment Inspection & Source Code Backup", [py, "inspect_project.py"]),
        ("phase1_baseline", "Establish V5 Scientific Baseline", [py, "baseline_v5.py"]),
        ("phase2_unit_tests", "Query Expansion Unit Tests", [py, "-m", "unittest", "tests/test_query_expansion.py"]),
        ("phase3_unit_tests", "Hybrid Retrieval & RRF Unit Tests", [py, "-m", "unittest", "tests/test_retrieval_v6.py"]),
        ("phase6_language_audit", "Corpus Multilingual Detection Audit", [py, "language_audit.py"]),
        ("phase7_translation_pilot", "Translation Pipeline & Pilot Benchmark", [py, "translation_v6.py"]),
        ("phase8_benchmark", "Academic Benchmark & Blind Review Pooling", [py, "benchmark.py"]),
        ("phase9_experiments", "Comparative Experiments (A-G) & Ablations", [py, "experiments.py"]),
        ("phase10_visualizations", "Scientific Visualizations (Matplotlib PNGs)", [py, "visualize_results.py"]),
        ("phase11_smoke_ask", "End-to-End V6 Smoke Test Query", [py, "main.py", "--mode", "full", "--stage", "ask-v6", "--question", "האם כדאי ללמוד לתואר שני?", "--top-k", "3"])
    ]

    for step_id, desc, cmd in stages:
        success = run_stage(step_id, desc, cmd)
        if not success:
            log.error("Pipeline stopped at stage %s. Fix the issue and re-run run_v6.py to resume.", step_id)
            sys.exit(1)

    log.info("=" * 65)
    log.info("ALL V6 STAGES EXECUTED AND VERIFIED SUCCESSFULLY!")
    log.info("=" * 65)


if __name__ == "__main__":
    main()
