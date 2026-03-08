from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llecond.training import collect_exported_pairs, collect_lol_eval_pairs, train_and_evaluate


def _save_pair(low_path: Path, gt_path: Path, base_value: int) -> None:
    low = np.full((8, 8, 3), base_value, dtype=np.uint8)
    gt = np.clip(low.astype(np.int32) + 20, 0, 255).astype(np.uint8)
    Image.fromarray(low).save(low_path)
    Image.fromarray(gt).save(gt_path)


class TrainingTests(unittest.TestCase):
    def test_train_and_evaluate_saves_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            train_low = root / "selected" / "our485" / "low"
            train_high = root / "selected" / "our485" / "high"
            eval_low = root / "dataset" / "eval15" / "low"
            eval_high = root / "dataset" / "eval15" / "high"
            train_low.mkdir(parents=True)
            train_high.mkdir(parents=True)
            eval_low.mkdir(parents=True)
            eval_high.mkdir(parents=True)

            _save_pair(train_low / "1.png", train_high / "1.png", 40)
            _save_pair(train_low / "2.png", train_high / "2.png", 70)
            _save_pair(eval_low / "3.png", eval_high / "3.png", 50)

            train_pairs = collect_exported_pairs(root / "selected")
            eval_pairs = collect_lol_eval_pairs(root / "dataset")
            summary = train_and_evaluate(train_pairs, eval_pairs, root / "training")

            self.assertEqual(summary.train_pairs, 2)
            self.assertEqual(summary.eval_pairs, 1)
            self.assertGreater(summary.evaluation.psnr_mean, 20.0)
            self.assertLess(summary.evaluation.mae_mean, 0.15)
            self.assertTrue(Path(summary.model_path).exists())
            self.assertTrue(Path(summary.metrics_path).exists())
            self.assertTrue((Path(summary.predictions_dir) / "eval15" / "3.png").exists())

            metrics = json.loads(Path(summary.metrics_path).read_text(encoding="utf-8"))
            self.assertEqual(metrics["pair_count"], 1)


if __name__ == "__main__":
    unittest.main()

