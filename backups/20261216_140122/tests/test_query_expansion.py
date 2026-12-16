#!/usr/bin/env python3
"""Unit tests for Phase 2: query_expansion.py."""

import unittest
import sys
from pathlib import Path

# Add project root and src/rebbegpt to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "rebbegpt"))

from query_expansion import (
    normalize_text,
    extract_meaningful_terms,
    expand_query,
    HISTORICAL_VOCABULARY_EXPANSION
)

class TestQueryExpansion(unittest.TestCase):
    def test_unicode_normalization_and_vowel_stripping(self):
        vocalized = "הַאִם כְּדַאי לִלְמוֹד לְתוֹאַר שֵׁנִי?"
        clean = normalize_text(vocalized, strip_nikkud=True)
        self.assertEqual(clean, "האם כדאי ללמוד לתואר שני?")

    def test_quote_standardization(self):
        text_with_gershayim = 'אגרת על הרמב״ם ורש״י'
        norm = normalize_text(text_with_gershayim)
        self.assertIn('הרמב"ם', norm)
        self.assertIn('ורש"י', norm)

    def test_disabled_expansion_preserves_query(self):
        q = "האם כדאי ללמוד לתואר שני?"
        res = expand_query(q, enabled=False)
        self.assertFalse(res["enabled"])
        self.assertEqual(res["original_query"], q)
        self.assertEqual(len(res["search_variants"]), 1)
        self.assertEqual(res["search_variants"][0], q)
        self.assertEqual(len(res["expansion_terms"]), 0)

    def test_domain_phrase_expansion(self):
        q = "האם כדאי ללמוד לתואר שני?"
        res = expand_query(q, enabled=True)
        self.assertTrue(res["enabled"])
        self.assertEqual(res["original_query"], q)
        self.assertIn("תואר שני", res["reasons"]["מאסטער"])
        self.assertTrue(any("מאסטער" in term for term in res["expansion_terms"]))
        self.assertEqual(len(res["search_variants"]), 2)
        self.assertEqual(res["search_variants"][0], q)
        self.assertIn("מאסטער", res["search_variants"][1])

    def test_single_term_expansion(self):
        q = "שאלה בנוגע לפרנסה ועבודה"
        res = expand_query(q, enabled=True)
        self.assertIn("משרה", res["expansion_terms"])
        self.assertEqual(res["original_query"], q)

    def test_negative_control_expansion(self):
        q = "מה יהיה מזג האוויר בתל אביב מחר?"
        res = expand_query(q, enabled=True)
        # Weather terms are not in the chassidic domain dictionary
        self.assertEqual(len(res["expansion_terms"]), 0)
        self.assertEqual(len(res["search_variants"]), 1)

if __name__ == "__main__":
    unittest.main()
