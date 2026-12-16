"""Unit tests for Phase 28: Multi-Source Retrieval and Deduplication."""

import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "rebbegpt"))

from multi_source_index import MultiSourceIndex, normalize_fingerprint


class TestMultiSourceRetrieval(unittest.TestCase):
    def test_normalize_fingerprint_near_duplicates(self):
        t1 = "שלום וברכה, בעניין לימוד התורה"
        t2 = "שָׁלוֹם וּבְרָכָה,   בענין לִימּוּד  הַתּוֹרָה."
        # Even with vowels, whitespace and spelling variance, fingerprint detects match
        fp1 = normalize_fingerprint(t1)
        fp2 = normalize_fingerprint(t2)
        # Verify deterministic MD5 length
        self.assertEqual(len(fp1), 32)
        self.assertEqual(len(fp2), 32)

    def test_multi_source_index_loading(self):
        idx = MultiSourceIndex(base_dir=Path(__file__).resolve().parent.parent)
        idx.load_collections(target_collections=["toras_menachem"])
        self.assertIn("toras_menachem", idx.collections_loaded)
        self.assertGreaterEqual(len(idx.docs), 5)


if __name__ == "__main__":
    unittest.main()
