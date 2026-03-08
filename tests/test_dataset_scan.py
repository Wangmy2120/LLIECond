from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llecond.dataset_scan import scan_lol_dataset


class DatasetScanTests(unittest.TestCase):
    def test_scan_lol_dataset_finds_pairs_and_ignores_macosx(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "our485" / "low").mkdir(parents=True)
            (root / "our485" / "high").mkdir(parents=True)
            (root / "__MACOSX").mkdir(parents=True)

            Image.new("RGB", (4, 4), (20, 20, 20)).save(root / "our485" / "low" / "1.png")
            Image.new("RGB", (4, 4), (80, 80, 80)).save(root / "our485" / "high" / "1.png")

            pairs, report = scan_lol_dataset(root)

            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0].label, "our485")
            self.assertTrue(pairs[0].sample_id.startswith("our485_"))
            self.assertIn("__MACOSX", report.ignored_entries)
            self.assertEqual(report.total_pairs, 1)
            self.assertEqual(report.missing_gt, [])


if __name__ == "__main__":
    unittest.main()

