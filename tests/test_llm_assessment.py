from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llecond.distill import SampleRecord
from src.llecond.llm_assessment import apply_assessments_to_samples, load_assessment_cache, normalize_assessment


class LLMAssessmentTests(unittest.TestCase):
    def test_normalize_assessment_builds_fused_llm_score(self) -> None:
        assessment = normalize_assessment(
            {
                "sample_id": "demo_1",
                "score_raw": 0.8,
                "confidence": 0.9,
                "pair_reliability": 0.7,
                "training_utility": 0.6,
                "semantic_complexity": 0.5,
                "rarity_score": 0.4,
                "warning_flags": ["minor_color_shift"],
            }
        )

        self.assertEqual(assessment["sample_id"], "demo_1")
        self.assertGreater(assessment["llm_score"], 0.0)
        self.assertIn("risk_score", assessment)

    def test_load_jsonl_cache_and_apply_to_samples(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir) / "cache.jsonl"
            cache_path.write_text(
                "{\"sample_id\": \"demo_1\", \"score_raw\": 0.9, \"confidence\": 0.95, \"pair_reliability\": 0.92, \"training_utility\": 0.88}\n",
                encoding="utf-8",
            )
            assessments = load_assessment_cache(cache_path)
            sample = SampleRecord(
                sample_id="demo_1",
                label="eval15",
                image_path="input.png",
                gt_path="gt.png",
                feature=[0.1, 0.2],
                brightness=0.5,
                sharpness=0.4,
                information_density=0.6,
                metadata={},
            )

            stats = apply_assessments_to_samples([sample], assessments, min_confidence=0.5)

            self.assertEqual(stats["loaded"], 1)
            self.assertEqual(sample.metadata["llm_assessment_status"], "loaded")
            self.assertIn("llm_score", sample.llm_assessment)
            self.assertGreater(sample.llm_score, 0.0)


if __name__ == "__main__":
    unittest.main()

