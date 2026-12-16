"""Phase 2 & V7.1: Mode-Aware, Collection-Aware, and Configuration-Aware Checkpoint Manager."""

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("checkpoint_manager")

CHECKPOINTS_FILE = Path("reports/v7_1_checkpoints.json")


def compute_manifest_fingerprint(paths: List[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        if p.exists() and p.is_file():
            h.update(f"{p.name}:{p.stat().st_size}:{p.stat().st_mtime}".encode("utf-8"))
    return h.hexdigest()[:16]


class CheckpointManager:
    """Manages mode-aware, collection-aware checkpoints with mandatory artifact validation."""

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
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self.filepath.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def make_key(mode: str, collection: str, stage_id: str) -> str:
        return f"{mode}:{collection}:{stage_id}"

    def is_completed(
        self,
        mode: str,
        collection: str,
        stage_id: str,
        required_artifacts: Optional[List[Path]] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Determines whether a stage is completed.
        Crucially:
        1. A pilot run will NEVER match a full run key.
        2. Validates that required output artifacts physically exist and are non-empty.
        """
        key = self.make_key(mode, collection, stage_id)
        entry = self.data.get(key)
        if not entry:
            return False

        if entry.get("status") != "completed":
            return False

        # Validate artifacts physically on disk
        if required_artifacts:
            for art in required_artifacts:
                p = Path(art)
                if not p.exists() or p.stat().st_size == 0:
                    log.warning("Checkpoint '%s' invalidated: artifact %s is missing or empty.", key, p)
                    return False

        return True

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
        self._save()
        log.info("Checkpoint recorded for '%s' (status=%s).", key, status)
