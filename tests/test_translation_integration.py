"""Unit tests for Phase 28: Translation Integration into Retrieval."""

import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "rebbegpt"))

from translation_v6 import TranslationPipelineV6


class TestTranslationIntegration(unittest.TestCase):
    def test_hebrew_passthrough(self):
        pipeline = TranslationPipelineV6(mode="full")
        heb_text = "שלום וברכה, בעניין מכתבו"
        res = pipeline.translate_passage(heb_text, source_lang="he")
        self.assertEqual(res["translation_status"], "original_hebrew")
        self.assertEqual(res["hebrew_translation"], heb_text)
        self.assertFalse(res["is_machine_translated"])

    def test_published_translation_priority(self):
        pipeline = TranslationPipelineV6(mode="full")
        yid_text = "עס איז א גרויסע זאך"
        pub_trans = "זהו דבר גדול"
        res = pipeline.translate_passage(yid_text, source_lang="yi", published_translation=pub_trans)
        self.assertEqual(res["translation_status"], "published_translation")
        self.assertEqual(res["hebrew_translation"], pub_trans)


if __name__ == "__main__":
    unittest.main()
