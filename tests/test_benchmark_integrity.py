"""Unit tests for Phase 28: Benchmark Split and Annotation Integrity."""

import json
import unittest
from pathlib import Path


class TestBenchmarkIntegrity(unittest.TestCase):
    def setUp(self):
        self.bench_file = Path(__file__).resolve().parent.parent / "benchmark_questions.json"
        with open(self.bench_file, "r", encoding="utf-8") as f:
            self.data = json.load(f)

    def test_benchmark_splits(self):
        questions = self.data["questions"]
        dev_qs = [q for q in questions if q["split"] == "dev"]
        test_qs = [q for q in questions if q["split"] == "test"]
        self.assertEqual(len(dev_qs), 60)
        self.assertEqual(len(test_qs), 40)
        self.assertEqual(len(questions), 100)

    def test_relevance_grades_range(self):
        for q in self.data["questions"]:
            for g in q.get("gold", []):
                self.assertIn(g["grade"], [0, 1, 2, 3])
                self.assertIn(g["status"], ["verified", "provisional"])


if __name__ == "__main__":
    unittest.main()
