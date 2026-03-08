from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llecond.distill import DistillationConfig, SampleRecord, ScoreWeights, select_distilled_subset
from scripts.run_distill import apply_budget_preset, apply_cli_overrides, export_selected_pairs, resolve_runtime_options


class DistillationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.samples = [
            SampleRecord(
                sample_id="a1",
                label="eval15",
                image_path="input/a1.png",
                gt_path="gt/a1.png",
                feature=[0.10, 0.10, 0.80],
                brightness=0.60,
                sharpness=0.65,
                information_density=0.70,
                llm_score=0.50,
            ),
            SampleRecord(
                sample_id="a2",
                label="eval15",
                image_path="input/a2.png",
                gt_path="gt/a2.png",
                feature=[0.12, 0.11, 0.82],
                brightness=0.72,
                sharpness=0.76,
                information_density=0.75,
                llm_score=0.83,
            ),
            SampleRecord(
                sample_id="a3",
                label="eval15",
                image_path="input/a3.png",
                gt_path="gt/a3.png",
                feature=[0.80, 0.20, 0.10],
                brightness=0.68,
                sharpness=0.71,
                information_density=0.72,
                llm_score=0.79,
            ),
            SampleRecord(
                sample_id="a4",
                label="eval15",
                image_path="input/a4.png",
                gt_path="gt/a4.png",
                feature=[0.82, 0.18, 0.09],
                brightness=0.58,
                sharpness=0.60,
                information_density=0.61,
                llm_score=0.55,
            ),
            SampleRecord(
                sample_id="b1",
                label="our485",
                image_path="input/b1.png",
                gt_path="gt/b1.png",
                feature=[0.15, 0.83, 0.14],
                brightness=0.52,
                sharpness=0.58,
                information_density=0.60,
                llm_score=0.61,
            ),
            SampleRecord(
                sample_id="b2",
                label="our485",
                image_path="input/b2.png",
                gt_path="gt/b2.png",
                feature=[0.17, 0.81, 0.16],
                brightness=0.69,
                sharpness=0.74,
                information_density=0.71,
                llm_score=0.84,
            ),
            SampleRecord(
                sample_id="b3",
                label="our485",
                image_path="input/b3.png",
                gt_path="gt/b3.png",
                feature=[0.74, 0.14, 0.79],
                brightness=0.64,
                sharpness=0.67,
                information_density=0.73,
                llm_score=0.82,
            ),
            SampleRecord(
                sample_id="b4",
                label="our485",
                image_path="input/b4.png",
                gt_path="gt/b4.png",
                feature=[0.75, 0.16, 0.77],
                brightness=0.54,
                sharpness=0.57,
                information_density=0.58,
                llm_score=0.48,
            ),
        ]

    def test_selection_keeps_gt_pairs_and_label_budget(self) -> None:
        config = DistillationConfig(
            clusters_per_label=2,
            topk_per_cluster=1,
            max_per_label=2,
            weights=ScoreWeights(quality=0.45, representativeness=0.35, llm=0.20, diversity=0.15),
        )

        records = select_distilled_subset(self.samples, config)

        self.assertEqual(len(records), 4)
        self.assertEqual(sum(1 for item in records if item.label == "eval15"), 2)
        self.assertEqual(sum(1 for item in records if item.label == "our485"), 2)
        for record in records:
            self.assertTrue(record.gt_path.startswith("gt/"))
            self.assertGreater(record.final_score, 0.0)

    def test_llm_score_can_change_winner_inside_cluster(self) -> None:
        samples = [
            SampleRecord(
                sample_id="c1",
                label="night-street",
                image_path="input/c1.png",
                gt_path="gt/c1.png",
                feature=[0.10, 0.10],
                brightness=0.70,
                sharpness=0.70,
                information_density=0.70,
                llm_score=0.20,
            ),
            SampleRecord(
                sample_id="c2",
                label="night-street",
                image_path="input/c2.png",
                gt_path="gt/c2.png",
                feature=[0.11, 0.09],
                brightness=0.68,
                sharpness=0.68,
                information_density=0.68,
                llm_score=0.95,
            ),
        ]
        config = DistillationConfig(
            clusters_per_label=1,
            topk_per_cluster=1,
            max_per_label=1,
            weights=ScoreWeights(quality=0.2, representativeness=0.2, llm=0.6, diversity=0.0),
        )

        records = select_distilled_subset(samples, config)

        self.assertEqual(records[0].sample_id, "c2")

    def test_cli_overrides_can_reduce_output_budget(self) -> None:
        config = DistillationConfig(clusters_per_label=4, topk_per_cluster=2, max_per_label=8)

        class Args:
            clusters_per_label = 1
            topk_per_cluster = 1
            max_per_label = 1
            kmeans_max_iters = 10

        updated = apply_cli_overrides(config, Args())

        self.assertEqual(updated.clusters_per_label, 1)
        self.assertEqual(updated.topk_per_cluster, 1)
        self.assertEqual(updated.max_per_label, 1)
        self.assertEqual(updated.kmeans_max_iters, 10)

    def test_export_selected_pairs_copies_low_and_gt_images(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            low_path = root / "input.png"
            gt_path = root / "gt.png"
            Image.new("RGB", (4, 4), (10, 20, 30)).save(low_path)
            Image.new("RGB", (4, 4), (50, 60, 70)).save(gt_path)

            sample = SampleRecord(
                sample_id="demo_1",
                label="eval15",
                image_path=str(low_path),
                gt_path=str(gt_path),
                feature=[0.1, 0.2],
                brightness=0.5,
                sharpness=0.5,
                information_density=0.5,
                llm_score=0.0,
            )
            config = DistillationConfig(clusters_per_label=1, topk_per_cluster=1, max_per_label=1)
            records = select_distilled_subset([sample], config)

            export_dir = root / "exported"
            index_path = export_selected_pairs(records, export_dir)

            self.assertIsNone(index_path)
            self.assertFalse((export_dir / "export_index.json").exists())
            self.assertTrue((export_dir / "eval15" / "low" / "input.png").exists())
            self.assertTrue((export_dir / "eval15" / "high" / "gt.png").exists())

    def test_export_selected_pairs_can_optionally_save_index_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            low_path = root / "input.png"
            gt_path = root / "gt.png"
            Image.new("RGB", (4, 4), (10, 20, 30)).save(low_path)
            Image.new("RGB", (4, 4), (50, 60, 70)).save(gt_path)

            sample = SampleRecord(
                sample_id="demo_2",
                label="eval15",
                image_path=str(low_path),
                gt_path=str(gt_path),
                feature=[0.1, 0.2],
                brightness=0.5,
                sharpness=0.5,
                information_density=0.5,
                llm_score=0.0,
            )
            config = DistillationConfig(clusters_per_label=1, topk_per_cluster=1, max_per_label=1)
            records = select_distilled_subset([sample], config)

            export_dir = root / "exported_with_index"
            index_path = export_selected_pairs(records, export_dir, save_index=True)

            self.assertIsNotNone(index_path)
            self.assertTrue(index_path.exists())

    def test_llm_assessment_can_change_winner_inside_cluster(self) -> None:
        samples = [
            SampleRecord(
                sample_id="d1",
                label="eval15",
                image_path="input/d1.png",
                gt_path="gt/d1.png",
                feature=[0.1, 0.1],
                brightness=0.65,
                sharpness=0.65,
                information_density=0.65,
                llm_score=0.1,
                llm_assessment={
                    "llm_score": 0.15,
                    "confidence": 0.95,
                    "pair_reliability": 0.55,
                    "training_utility": 0.40,
                    "semantic_complexity": 0.30,
                    "rarity_score": 0.20,
                    "risk_score": 0.05,
                },
            ),
            SampleRecord(
                sample_id="d2",
                label="eval15",
                image_path="input/d2.png",
                gt_path="gt/d2.png",
                feature=[0.11, 0.09],
                brightness=0.62,
                sharpness=0.62,
                information_density=0.62,
                llm_score=0.1,
                llm_assessment={
                    "llm_score": 0.95,
                    "confidence": 0.98,
                    "pair_reliability": 0.92,
                    "training_utility": 0.94,
                    "semantic_complexity": 0.75,
                    "rarity_score": 0.60,
                    "risk_score": 0.02,
                },
            ),
        ]
        config = DistillationConfig(
            clusters_per_label=1,
            topk_per_cluster=1,
            max_per_label=1,
            llm_min_confidence=0.5,
            weights=ScoreWeights(
                quality=0.15,
                representativeness=0.15,
                llm=0.35,
                pair_reliability=0.15,
                semantic=0.10,
                consistency=0.10,
                risk_penalty=0.10,
                diversity=0.0,
            ),
        )

        records = select_distilled_subset(samples, config)

        self.assertEqual(records[0].sample_id, "d2")
        self.assertGreater(records[0].pair_reliability_score, 0.0)

    def test_cli_overrides_include_llm_controls(self) -> None:
        config = DistillationConfig(clusters_per_label=4, topk_per_cluster=2, max_per_label=8, llm_min_confidence=0.0)

        class Args:
            clusters_per_label = 1
            topk_per_cluster = 1
            max_per_label = 1
            kmeans_max_iters = 10
            llm_min_confidence = 0.7
            disable_llm = True

        updated = apply_cli_overrides(config, Args())

        self.assertEqual(updated.clusters_per_label, 1)
        self.assertEqual(updated.topk_per_cluster, 1)
        self.assertEqual(updated.max_per_label, 1)
        self.assertEqual(updated.kmeans_max_iters, 10)
        self.assertEqual(updated.llm_min_confidence, 0.7)
        self.assertFalse(updated.enable_llm)

    def test_budget_preset_small_updates_config(self) -> None:
        config = DistillationConfig(clusters_per_label=8, topk_per_cluster=2, max_per_label=16)

        updated = apply_budget_preset(config, "small")

        self.assertEqual(updated.clusters_per_label, 2)
        self.assertEqual(updated.topk_per_cluster, 1)
        self.assertEqual(updated.max_per_label, 2)

    def test_demo_llm_preset_resolves_default_paths(self) -> None:
        args = argparse.Namespace(
            preset="demo",
            mode="llm",
            budget="small",
            manifest=None,
            config=None,
            export_dir=None,
            llm_cache=None,
            output_json=None,
            output_json_legacy=None,
            clusters_per_label=None,
            topk_per_cluster=None,
            max_per_label=None,
            kmeans_max_iters=None,
            llm_min_confidence=None,
            disable_llm=False,
            save_export_index=False,
        )

        resolved = resolve_runtime_options(args)

        self.assertTrue(str(resolved["manifest_path"]).endswith("examples\\mock_manifest.json"))
        self.assertTrue(str(resolved["config_path"]).endswith("configs\\default.json"))
        self.assertTrue(str(resolved["export_dir"]).endswith("outputs\\selected_pairs_demo"))
        self.assertTrue(str(resolved["llm_cache"]).endswith("examples\\mock_llm_assessment.jsonl"))


if __name__ == "__main__":
    unittest.main()
