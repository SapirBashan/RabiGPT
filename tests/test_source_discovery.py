"""Unit tests for Phase 28: Source Discovery and Registry."""

import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "rebbegpt"))

from source_registry import SOURCES, PRIORITY_NEW_SOURCES


class TestSourceDiscovery(unittest.TestCase):
    def test_sources_registry_completeness(self):
        expected_keys = {"igrot_kodesh", "toras_menachem", "sefer_hasichos", "likkutei_sichos", "sichos_kodesh"}
        self.assertEqual(set(SOURCES.keys()), expected_keys)

    def test_source_metadata_fields(self):
        for key, meta in SOURCES.items():
            self.assertTrue(meta["work_id"].startswith("rh-"))
            self.assertIn("name_he", meta)
            self.assertIn("document_type", meta)
            self.assertIn("data_dir", meta)

    def test_priority_new_sources(self):
        self.assertNotIn("igrot_kodesh", PRIORITY_NEW_SOURCES)
        self.assertEqual(PRIORITY_NEW_SOURCES[0], "toras_menachem")


if __name__ == "__main__":
    unittest.main()
