from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llecond.dataset_scan import scan_lol_dataset
from src.llecond.features import extract_features_from_pairs, save_feature_outputs, summarize_feature_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="解压 LOL 数据集并提取真实图像特征")
    parser.add_argument("--archive", default=str(PROJECT_ROOT / "LOLdataset.zip"), help="数据集压缩包路径")
    parser.add_argument("--extract-dir", default=str(PROJECT_ROOT / "data" / "LOLdataset"), help="解压目录")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs" / "features" / "real_dataset"), help="特征输出目录")
    parser.add_argument("--skip-extract", action="store_true", help="跳过解压，直接扫描已解压数据")
    return parser.parse_args()


def extract_zip(archive_path: str | Path, extract_dir: str | Path) -> None:
    archive = Path(archive_path)
    if not archive.exists():
        raise FileNotFoundError(f"压缩包不存在: {archive}")
    target = Path(extract_dir)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "r") as handle:
        handle.extractall(target)


def prepare_dataset(
    archive_path: str | Path,
    extract_dir: str | Path,
    output_dir: str | Path,
    *,
    skip_extract: bool = False,
) -> dict:
    if not skip_extract:
        extract_zip(archive_path, extract_dir)

    pairs, scan_report = scan_lol_dataset(extract_dir)
    if not pairs:
        raise ValueError("未在数据集中找到有效的 low/high 配对样本")

    records = extract_features_from_pairs(pairs)
    output_paths = save_feature_outputs(records, output_dir, scan_report.to_dict())
    summary = summarize_feature_records(records)

    print(f"扫描完成: {scan_report.total_pairs} 对样本")
    print(f"数据划分: {', '.join(scan_report.splits)}")
    print(f"特征维度: {summary['feature_dimension']}")
    print(f"输出 manifest: {output_paths['manifest']}")
    print(f"输出 feature vectors: {output_paths['vectors']}")
    print(f"输出详细参数: {output_paths['params']}")
    print(f"输出扫描报告: {output_paths['scan_report']}")
    return output_paths


def main() -> int:
    args = parse_args()
    prepare_dataset(
        archive_path=args.archive,
        extract_dir=args.extract_dir,
        output_dir=args.output_dir,
        skip_extract=args.skip_extract,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
