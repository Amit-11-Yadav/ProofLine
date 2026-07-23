import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from subtask2.retrieval import build_evidence_summary, deduplicate_passages


class Subtask2UtilsTests(unittest.TestCase):
    def test_deduplicate_passages(self):
        passages = [
            {"text": "India has banned some imports for safety reasons."},
            {"text": "India has banned some imports for safety reasons"},
            {"text": "The weather was clear throughout the day."},
        ]
        unique = deduplicate_passages(passages, threshold=0.95)
        self.assertEqual(len(unique), 2)

    def test_build_evidence_summary(self):
        claim = "India banned some imports for safety reasons."
        passages = [
            {"text": "The government said the import ban was introduced after safety inspections found serious violations."},
            {"text": "Officials said the measure was temporary and focused on high-risk goods."},
        ]
        summary = build_evidence_summary(claim, passages)
        self.assertTrue(summary)
        self.assertGreaterEqual(len(summary.split()), 20)


if __name__ == "__main__":
    unittest.main()
