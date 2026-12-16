"""Unit tests for Phase 28: Source Parsers and Document Schema."""

import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "rebbegpt"))

from source_parsers import extract_text_from_view_payload, parse_unit_to_document, sha256_hash


class TestSourceParsers(unittest.TestCase):
    def test_extract_text_and_notes(self):
        mock_view = {
            "text": {
                "kind": "words",
                "segments": [
                    {"kind": "heading", "text": [{"text": "סעיף א"}]},
                    {
                        "kind": "section",
                        "children": [
                            {"kind": "paragraph", "text": [{"text": "תוכן השיחה הקדושה בעניין לימוד התורה."}]}
                        ]
                    }
                ],
                "notes": [{"text": [{"text": "מראה מקום: שבת דף ל"}]}],
                "machine": False
            }
        }
        ext = extract_text_from_view_payload(mock_view)
        body = ext["body_text"]
        notes = ext["editorial_notes"]
        is_machine = ext["is_ocr_machine"]
        ocr = ext["ocr_engine"]
        self.assertIn("סעיף א", body)
        self.assertIn("תוכן השיחה", body)
        self.assertIn("מראה מקום: שבת דף ל", notes)
        self.assertFalse(is_machine)

    def test_ocr_origin_detection(self):
        mock_view = {
            "text": {
                "segments": [
                    {
                        "origin": {"by": "ocr:ls-r4-vote"},
                        "children": [{"text": [{"text": "שיחה מסריקה"}]}]
                    }
                ],
                "machine": True
            }
        }
        ext = extract_text_from_view_payload(mock_view)
        body = ext["body_text"]
        notes = ext["editorial_notes"]
        is_machine = ext["is_ocr_machine"]
        ocr = ext["ocr_engine"]
        self.assertTrue(is_machine)
        self.assertEqual(ocr, "ocr:ls-r4-vote")


if __name__ == "__main__":
    unittest.main()
