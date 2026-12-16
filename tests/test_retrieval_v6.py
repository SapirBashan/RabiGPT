#!/usr/bin/env python3
"""Unit tests for Phase 3: retrieval_v6.py with synthetic test fixtures."""

import unittest
import sys
from pathlib import Path

# Add project root and src/rebbegpt to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "rebbegpt"))

from retrieval_v6 import (
    BM25Index,
    reciprocal_rank_fusion,
    HybridRetrieverV6,
    check_exact_phrase,
    RRF_K
)

class TestRetrievalV6(unittest.TestCase):
    def test_rrf_lexical_only_candidate_survives(self):
        lexical = [
            {"letter_id": "letter_lex_1", "chunk_id": "c1", "bm25_score": 10.5, "dense_score": None}
        ]
        dense = []
        fused = reciprocal_rank_fusion(lexical, dense, rrf_k=60)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["letter_id"], "letter_lex_1")
        self.assertAlmostEqual(fused[0]["rrf_score"], 1.0 / (60 + 1), places=6)
        self.assertEqual(fused[0]["bm25_rank"], 1)
        self.assertIsNone(fused[0]["dense_rank"])

    def test_rrf_dense_only_candidate_survives(self):
        lexical = []
        dense = [
            {"letter_id": "letter_dense_1", "chunk_id": "c2", "dense_score": 0.58, "bm25_score": 0.0}
        ]
        fused = reciprocal_rank_fusion(lexical, dense, rrf_k=60)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["letter_id"], "letter_dense_1")
        self.assertAlmostEqual(fused[0]["rrf_score"], 1.0 / (60 + 1), places=6)
        self.assertIsNone(fused[0]["bm25_rank"])
        self.assertEqual(fused[0]["dense_rank"], 1)

    def test_rrf_both_rankings_contribution(self):
        # Candidate appears in both lists
        lexical = [
            {"letter_id": "shared_doc", "chunk_id": "c_lex", "bm25_score": 12.0}
        ]
        dense = [
            {"letter_id": "other_doc", "chunk_id": "c_other", "dense_score": 0.9},
            {"letter_id": "shared_doc", "chunk_id": "c_dense", "dense_score": 0.7}
        ]
        fused = reciprocal_rank_fusion(lexical, dense, rrf_k=60)
        # shared_doc is rank 1 in lexical (1/(60+1)), rank 2 in dense (1/(60+2))
        expected_score = (1.0 / 61) + (1.0 / 62)
        shared_res = next(x for x in fused if x["letter_id"] == "shared_doc")
        self.assertAlmostEqual(shared_res["rrf_score"], round(expected_score, 6), places=5)
        self.assertEqual(shared_res["bm25_rank"], 1)
        self.assertEqual(shared_res["dense_rank"], 2)

    def test_deduplication_by_letter(self):
        # Multiple chunks for the same letter in lexical and dense
        lexical = [
            {"letter_id": "multi_chunk_letter", "chunk_id": "chunk_1", "bm25_score": 15.0},
            {"letter_id": "multi_chunk_letter", "chunk_id": "chunk_2", "bm25_score": 11.0}
        ]
        dense = [
            {"letter_id": "multi_chunk_letter", "chunk_id": "chunk_3", "dense_score": 0.85}
        ]
        fused = reciprocal_rank_fusion(lexical, dense, rrf_k=60)
        # Should only have 1 entry for multi_chunk_letter
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["letter_id"], "multi_chunk_letter")
        # Should record supporting chunks
        self.assertTrue(len(fused[0]["supporting_chunks"]) >= 2)

    def test_empty_query_rejected(self):
        dummy_docs = [{"id": "d1", "volume": "1", "letter": "1", "printed_page": "1"}]
        dummy_chunks = [{"chunk_id": "c1", "letter_id": "d1", "original": "שלום", "language": "he"}]
        dummy_entries = [{"chunk_id": "c1", "text": "שלום"}]
        retriever = HybridRetrieverV6(dummy_docs, dummy_chunks, dummy_entries)
        with self.assertRaises(ValueError):
            retriever.retrieve("")
        with self.assertRaises(ValueError):
            retriever.retrieve("   \n  ")

    def test_corpus_vector_mismatch_detected(self):
        dummy_docs = [{"id": "d1", "volume": "1", "letter": "1", "printed_page": "1"}]
        dummy_chunks = [{"chunk_id": "c1", "letter_id": "d1", "original": "שלום", "language": "he"}]
        dummy_entries = [{"chunk_id": "c1", "text": "שלום"}]
        fake_vectors = [1.0, 2.0] # 2 vectors vs 1 entry
        with self.assertRaises(ValueError):
            HybridRetrieverV6(dummy_docs, dummy_chunks, dummy_entries, vectors=fake_vectors)

    def test_exact_phrase_matcher(self):
        self.assertTrue(check_exact_phrase("חכמת התכונה", "בעניין לימוד חכמת התכונה אצל הרמב\"ם"))
        self.assertFalse(check_exact_phrase("חכמת התכונה", "התכונה וחכמת השמיים"))
        # Single words are not multi-word exact phrases
        self.assertFalse(check_exact_phrase("עבודה", "עבודה יציבה"))

if __name__ == "__main__":
    unittest.main()
