"""Phase 6 & V7.2: Comprehensive Checkpoint Manager with Config Comparison, Fingerprinting, and Dependency Invalidation."""

import hashlib
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("checkpoint_manager")

CHECKPOINTS_FILE = Path("reports/v7_1_checkpoints.json")

# Stage dependency ordering: invalidating an upstream stage clears downstream checkpoints
STAGE_DEPENDENCIES = {
    "v7_step3_download_sources": ["v7_step4_incremental_embeddings", "v7_step5_build_combined_index", "v7_step6_smoke_query", "v7_step8_retrieval_evaluation"],
    "v7_step4_incremental_embeddings": ["v7_step5_build_combined_index", "v7_step6_smoke_query", "v7_step8_retrieval_evaluation"],
    "v7_step5_build_combined_index": ["v7_step6_smoke_query", "v7_step8_retrieval_evaluation"]
}


def compute_manifest_fingerprint(paths: List[Path]) -> str:
    """Computes SHA-256 fingerprint of input files to detect changes."""
    h = hashlib.sha256()
    for p in sorted(paths):
        if p.exists() and p.is_file():
            h.update(f"{p.name}:{p.stat().st_size}:{p.stat().st_mtime}".encode("utf-8"))
    return h.hexdigest()[:16]


class CheckpointManager:
    """Manages mode-aware, collection-aware checkpoints with strict configuration and artifact validation."""

    def __init__(self, filepath: Path = CHECKPOINTS_FILE):
        self.filepath = filepath
        self.data: Dict[str, Any] = {}
        self._load()

    def _load(self):
        if self.filepath.exists():
            try:
                self.data = json.loads(self.filepath.read_text(encoding="utf-8"))
            except Exception as e:
                log.warning("Could not read checkpoint file %s: %s. Initializing fresh.", self.filepath, e)
                self.data = {}
        else:
            self.data = {}

    def _save(self):
        """Atomic write using temporary file replacement."""
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        temp_file = self.filepath.with_suffix(".tmp")
        temp_file.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
        temp_file.replace(self.filepath)

    @staticmethod
    def make_key(mode: str, collection: str, stage_id: str) -> str:
        return f"{mode}:{collection}:{stage_id}"

    def is_completed(
        self,
        mode: str,
        collection: str,
        stage_id: str,
        required_artifacts: Optional[List[Path]] = None,
        config: Optional[Dict[str, Any]] = None,
        input_fingerprint: Optional[str] = None
    ) -> bool:
        """
        Validates checkpoint completeness:
        1. Checks status == 'completed'.
        2. Compares config dictionary (invalidates if parameters differ).
        3. Compares input_fingerprint (invalidates if inputs changed).
        4. Validates that output artifacts exist and have non-zero size.
        """
        key = self.make_key(mode, collection, stage_id)
        entry = self.data.get(key)
        if not entry:
            return False

        if entry.get("status") != "completed":
            return False

        # 1. Configuration comparison
        if config is not None:
            saved_config = entry.get("config", {})
            for k, val in config.items():
                if saved_config.get(k) != val:
                    log.info("Checkpoint '%s' invalidated: config '%s' changed (%s -> %s).",
                             key, k, saved_config.get(k), val)
                    return False

        # 2. Input fingerprint comparison
        if input_fingerprint:
            saved_fp = entry.get("input_fingerprint")
            if saved_fp != input_fingerprint:
                log.info("Checkpoint '%s' invalidated: input fingerprint changed (%s -> %s).",
                         key, saved_fp, input_fingerprint)
                return False

        # 3. Output artifact validation
        if required_artifacts:
            for art in required_artifacts:
                p = Path(art)
                if not p.exists() or p.stat().st_size == 0:
                    log.warning("Checkpoint '%s' invalidated: required artifact %s is missing or empty.", key, p)
                    return False

        return True

    def invalidate_dependents(self, mode: str, collection: str, stage_id: str):
        """Invalidates all downstream stages when an upstream stage changes or re-runs."""
        dependents = STAGE_DEPENDENCIES.get(stage_id, [])
        for dep in dependents:
            dep_key = self.make_key(mode, collection, dep)
            if dep_key in self.data:
                log.info("Invalidating downstream checkpoint '%s' due to change in '%s'.", dep_key, stage_id)
                del self.data[dep_key]
            # Also invalidate 'all' collection downstream
            dep_key_all = self.make_key(mode, "all", dep)
            if dep_key_all in self.data:
                log.info("Invalidating downstream checkpoint '%s' due to change in '%s'.", dep_key_all, stage_id)
                del self.data[dep_key_all]
        self._save()

    def record_checkpoint(
        self,
        mode: str,
        collection: str,
        stage_id: str,
        status: str,
        config: Optional[Dict[str, Any]] = None,
        progress: Optional[Dict[str, Any]] = None,
        failure_counts: int = 0,
        artifacts_verified: Optional[List[str]] = None,
        input_fingerprint: str = ""
    ):
        key = self.make_key(mode, collection, stage_id)
        self.data[key] = {
            "mode": mode,
            "collection": collection,
            "stage_id": stage_id,
            "status": status,
            "timestamp": datetime.now().isoformat(),
            "config": config or {},
            "progress": progress or {},
            "failure_counts": failure_counts,
            "input_fingerprint": input_fingerprint,
            "output_validation": {
                "artifacts_verified": artifacts_verified or [],
                "valid": (status == "completed" and failure_counts == 0)
            }
        }
        if status == "completed":
            self.invalidate_dependents(mode, collection, stage_id)
        self._save()
        log.info("Checkpoint recorded for '%s' (status=%s).", key, status)
