from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llecond.dataset_scan import DatasetPair
from src.llecond.features import FEATURE_NAMES, build_feature_record, summarize_feature_records


class FeatureExtractionTests(unittest.TestCase):
    def test_build_feature_record_outputs_expected_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            low_path = root / "low.png"
            gt_path = root / "gt.png"

            Image.new("RGB", (8, 8), (10, 20, 30)).save(low_path)
            Image.new("RGB", (8, 8), (80, 90, 100)).save(gt_path)

            pair = DatasetPair(
                sample_id="our485_1",
                label="our485",
                split="our485",
                image_path=str(low_path),
                gt_path=str(gt_path),
                image_name="low.png",
            )

            record = build_feature_record(pair)

            self.assertEqual(len(record.feature), len(FEATURE_NAMES))
            self.assertEqual(record.sample_id, "our485_1")
            self.assertEqual(record.metadata["split"], "our485")
            self.assertIn("pair_metrics", record.detailed_params)
            self.assertEqual(record.llm_assessment, {})
            self.assertIn("llm_assessment", record.manifest_entry())
            for value in record.feature:
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)

    def test_summarize_feature_records_reports_dimension(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            low_path = root / "low.png"
            gt_path = root / "gt.png"

            Image.new("RGB", (8, 8), (30, 30, 30)).save(low_path)
            Image.new("RGB", (8, 8), (120, 120, 120)).save(gt_path)

            pair = DatasetPair(
                sample_id="eval15_1",
                label="eval15",
                split="eval15",
                image_path=str(low_path),
                gt_path=str(gt_path),
                image_name="low.png",
            )
            record = build_feature_record(pair)
            summary = summarize_feature_records([record])

            self.assertEqual(summary["feature_dimension"], len(FEATURE_NAMES))
            self.assertEqual(summary["per_label_count"]["eval15"], 1)


if __name__ == "__main__":
    unittest.main()

