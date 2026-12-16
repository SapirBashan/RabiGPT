"""Unit tests for Phase 28: Verification of Existing Igrot Kodesh Preservation."""

import hashlib
import json
import unittest
from pathlib import Path


class TestSourcePreservation(unittest.TestCase):
    def test_original_dataset_hashes_unchanged(self):
        rep_file = Path(__file__).resolve().parent.parent / "reports" / "corpus_preservation.json"
        if not rep_file.exists():
            self.skipTest("No corpus preservation report found.")

        with open(rep_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        base_dir = Path(__file__).resolve().parent.parent
        for rel_path, expected in data.get("file_hashes", {}).items():
            fpath = base_dir / rel_path
            self.assertTrue(fpath.exists(), f"Preserved file missing: {rel_path}")
            h = hashlib.sha256()
            with open(fpath, "rb") as f:
                while chunk := f.read(1024 * 1024 * 4):
                    h.update(chunk)
            self.assertEqual(h.hexdigest(), expected["sha256"], f"Corpus corruption in {rel_path}!")


if __name__ == "__main__":
    unittest.main()
