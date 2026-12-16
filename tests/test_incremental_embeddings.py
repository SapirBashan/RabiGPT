"""Unit tests for Phase 28: Incremental Embedding Generation."""

import json
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "rebbegpt"))

from incremental_embeddings import EXPECTED_DIM, EXPECTED_MODEL


class TestIncrementalEmbeddings(unittest.TestCase):
    def test_embedding_dimensions_and_model(self):
        self.assertEqual(EXPECTED_DIM, 1024)
        self.assertEqual(EXPECTED_MODEL, "BAAI/bge-m3")

    def test_new_sources_embedding_metadata(self):
        for skey in ["toras_menachem", "sefer_hasichos", "likkutei_sichos"]:
            idx_file = Path(f"data/{skey}/active_index.json")
            if idx_file.exists():
                meta = json.loads(idx_file.read_text(encoding="utf-8"))
                self.assertEqual(meta["dimension"], 1024)
                self.assertEqual(meta["model"], "BAAI/bge-m3")
                self.assertGreater(meta["rows"], 0)


if __name__ == "__main__":
    unittest.main()
