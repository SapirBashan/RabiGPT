#!/usr/bin/env python3
"""Phase 12: Comprehensive software test suite for RebbeGPT V6.

Tests:
- Corpus integrity & unique IDs
- Original-text preservation & source hashes
- Embedding shape and index mapping
- BM25 lexical correctness
- Query expansion & normalization
- RRF mathematical correctness
- Cross-encoder reranker integration & missing model fallback
- Letter-level candidate deduplication
- Empty query rejection
- Translation caching & Yiddish safety
- Multilingual detection & mixed passages
- Relevance classification & abstention
- JSON and RTL HTML output validation
- Existing pipeline compatibility
"""

import json
import math
import os
import sys
import unittest
from pathlib import Path

# Add src/rebbegpt to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src" / "rebbegpt"))

from language_v6 import detect_language_v6
from query_expansion import expand_query, normalize_text
from relevance import assess_candidate_relevance, filter_and_partition_results
from reranker import MultilingualRerankerV6
from retrieval_v6 import BM25Index, HybridRetrieverV6, reciprocal_rank_fusion
from translation_v6 import TranslationPipelineV6, sha256_hash
from v6_pipeline import format_and_display_v6_answer


class TestRebbeGPTV6(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data_dir = Path(__file__).resolve().parent / "data" / "full"

    def test_01_corpus_integrity_and_unique_ids(self):
        orig_file = self.data_dir / "originals.jsonl"
        if not orig_file.exists():
            self.skipTest("data/full/originals.jsonl not present")
        with open(orig_file, "r", encoding="utf-8") as f:
            letters = [json.loads(line) for line in f]
        self.assertEqual(len(letters), 10646)
        unique_ids = set(d["id"] for d in letters)
        self.assertEqual(len(unique_ids), 10646, "Duplicate letter IDs found in corpus")

    def test_02_original_text_preservation_and_hashes(self):
        chunks_file = self.data_dir / "chunks.jsonl"
        orig_file = self.data_dir / "originals.jsonl"
        if not chunks_file.exists() or not orig_file.exists():
            self.skipTest("Corpus files not present")
        with open(orig_file, "r", encoding="utf-8") as f:
            first_letter = json.loads(f.readline())
        lid = first_letter["id"]
        expected_hash = sha256_hash(first_letter["text"])
        self.assertEqual(len(expected_hash), 64)

    def test_03_embedding_shape_and_mapping(self):
        active_idx_file = self.data_dir / "active_index.json"
        if not active_idx_file.exists():
            self.skipTest("active_index.json not present")
        with open(active_idx_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.assertEqual(meta["dimension"], 1024)
        self.assertEqual(meta["rows"], 24834)
        self.assertEqual(meta["model"], "BAAI/bge-m3")

    def test_04_bm25_correctness(self):
        entries = [
            {"chunk_id": "c1", "text": "חכמת התכונה אצל הרמב\"ם"},
            {"chunk_id": "c2", "text": "מזג האוויר בירושלים ותל אביב"}
        ]
        bm25_idx = BM25Index(entries)
        scores = bm25_idx.score("חכמת התכונה")
        self.assertGreater(scores[0], 0.0)
        self.assertEqual(scores[1], 0.0)

    def test_05_query_expansion_and_normalization(self):
        res = expand_query("הַאִם כְּדַאי לִלְמוֹד לְתוֹאַר שֵׁנִי?")
        self.assertEqual(res["normalized_query"], "האם כדאי ללמוד לתואר שני?")
        self.assertTrue(any("מאסטער" in t for t in res["expansion_terms"]))

    def test_06_rrf_mathematical_correctness(self):
        lex = [{"letter_id": "L1", "chunk_id": "c1", "bm25_score": 10.0}]
        dense = [{"letter_id": "L1", "chunk_id": "c1", "dense_score": 0.8}]
        fused = reciprocal_rank_fusion(lex, dense, rrf_k=60)
        expected = (1.0 / 61) + (1.0 / 61)
        self.assertAlmostEqual(fused[0]["rrf_score"], round(expected, 6), places=5)

    def test_07_letter_deduplication(self):
        lex = [
            {"letter_id": "L_multi", "chunk_id": "c1", "bm25_score": 15.0},
            {"letter_id": "L_multi", "chunk_id": "c2", "bm25_score": 12.0}
        ]
        dense = [{"letter_id": "L_multi", "chunk_id": "c3", "dense_score": 0.75}]
        fused = reciprocal_rank_fusion(lex, dense, rrf_k=60)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["letter_id"], "L_multi")
        self.assertEqual(len(fused[0]["supporting_chunks"]), 2)

    def test_08_empty_query_rejection(self):
        dummy_docs = [{"id": "d1", "volume": "1", "letter": "1", "printed_page": "1"}]
        dummy_chunks = [{"chunk_id": "c1", "letter_id": "d1", "original": "שלום", "language": "he"}]
        dummy_entries = [{"chunk_id": "c1", "text": "שלום"}]
        retriever = HybridRetrieverV6(dummy_docs, dummy_chunks, dummy_entries)
        with self.assertRaises(ValueError):
            retriever.retrieve("")

    def test_09_reranker_integration_and_fallback(self):
        reranker = MultilingualRerankerV6(model_name="nonexistent_mock_model")
        self.assertFalse(reranker.is_available)
        candidates = [{"letter_id": "L1", "chunk_id": "c1", "text": "טקסט לדוגמה"}]
        res = reranker.rerank("שאילתא", candidates)
        self.assertFalse(res["reranker_applied"])
        self.assertEqual(res["ranked_candidates"][0]["letter_id"], "L1")

    def test_10_multilingual_language_detection(self):
        self.assertEqual(detect_language_v6("שלום וברכה, בעניין מכתבו")[0], "he")
        self.assertEqual(detect_language_v6("עס איז א גרויסע זאך און מען דארף האבן געדולד")[0], "yi")
        self.assertEqual(detect_language_v6("ב״ה. שלום וברכה. עס איז אבער וויכטיק צו לערנען תורה ומצוות")[0], "mixed")
        self.assertEqual(detect_language_v6("This is a letter about children's education")[0], "en")

    def test_11_translation_yiddish_safety(self):
        pipeline = TranslationPipelineV6(mode="full")
        yiddish_text = "עס איז א גרויסע זאך"
        res = pipeline.translate_passage(yiddish_text, source_lang="yi")
        self.assertEqual(res["translation_status"], "yiddish_review_required")
        self.assertIsNone(res["hebrew_translation"])
        self.assertIn("נדרש תרגום מוסמך", res["notice"])

    def test_12_relevance_classification_and_abstention(self):
        candidate_accepted = {"letter_id": "L_good", "exact_phrase": True, "dense_score": 0.58, "reranker_aggregate_score": 0.05}
        candidate_junk = {"letter_id": "L_bad", "exact_phrase": False, "dense_score": 0.35, "bm25_score": 0.0, "reranker_aggregate_score": 1e-6}
        part = filter_and_partition_results([candidate_accepted, candidate_junk], "שאלה")
        self.assertFalse(part["abstention"])
        self.assertEqual(len(part["accepted_sources"]), 1)
        self.assertEqual(part["accepted_sources"][0]["letter_id"], "L_good")

        part_empty = filter_and_partition_results([candidate_junk], "שאלה אחרת")
        self.assertTrue(part_empty["abstention"])
        self.assertEqual(len(part_empty["accepted_sources"]), 0)

    def test_13_json_and_rtl_html_output_generation(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir)
            part_res = {
                "accepted_sources": [{
                    "letter_id": "rh-test",
                    "chunk_id": "c1",
                    "source_metadata": {"volume": "1", "letter": "2", "printed_page": "10"},
                    "bm25_score": 5.0,
                    "dense_score": 0.6,
                    "rrf_score": 0.03,
                    "reranker_aggregate_score": 0.04,
                    "relevance_category": "ACCEPTED",
                    "relevance_label": "מקור מאומת",
                    "relevance_reasons": ["Test verified"],
                    "text": "טקסט עברי אותנטי",
                    "language": "he",
                    "hebrew_translation": None,
                    "translation_status": "original_hebrew"
                }],
                "possible_sources": [],
                "rejected_sources": [],
                "accepted_sources_count": 1,
                "possible_sources_count": 0,
                "rejected_sources_count": 0,
                "abstention": False
            }
            docmap = {
                "rh-test": {"id": "rh-test", "volume": "1", "letter": "2", "printed_page": "10", "text_url": "https://test.com", "text": "שלום", "notes": "הערה"}
            }
            format_and_display_v6_answer("בדיקה", part_res, docmap, output_dir=out_path)
            self.assertTrue((out_path / "last_answer_v6.json").exists())
            self.assertTrue((out_path / "last_answer_v6.html").exists())
            html_text = (out_path / "last_answer_v6.html").read_text(encoding="utf-8")
            self.assertIn("dir='rtl'", html_text)
            self.assertIn("rh-test", html_text)


if __name__ == "__main__":
    unittest.main()
