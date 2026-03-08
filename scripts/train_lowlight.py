from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llecond.training import collect_exported_pairs, collect_lol_eval_pairs, train_and_evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用蒸馏后的 low/GT 图片对训练一个轻量低光恢复模型")
    parser.add_argument("--train-dir", required=True, help="蒸馏图片目录，格式为 label/low|high")
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data" / "LOLdataset"), help="LOLdataset 根目录，用于评估集")
    parser.add_argument("--eval-split", default="eval15", help="评估 split，默认 eval15")
    parser.add_argument("--output-dir", required=True, help="训练结果输出目录")
    parser.add_argument("--ridge-lambda", type=float, default=1e-4, help="岭回归正则系数")
    parser.add_argument("--max-pixels-per-image", type=int, default=4096, help="每张图参与训练的最大像素采样数")
    parser.add_argument("--save-prediction-count", type=int, default=4, help="最多保存多少张预测图")
    return parser.parse_args()


def train_pipeline(
    train_dir: str | Path,
    output_dir: str | Path,
    *,
    data_root: str | Path,
    eval_split: str = "eval15",
    ridge_lambda: float = 1e-4,
    max_pixels_per_image: int = 4096,
    save_prediction_count: int = 4,
) -> dict:
    train_pairs = collect_exported_pairs(train_dir)
    eval_pairs = collect_lol_eval_pairs(data_root, eval_split)
    summary = train_and_evaluate(
        train_pairs,
        eval_pairs,
        output_dir,
        ridge_lambda=ridge_lambda,
        max_pixels_per_image=max_pixels_per_image,
        save_prediction_count=save_prediction_count,
    )

    print(f"训练样本对数: {summary.train_pairs}")
    print(f"训练标签: {', '.join(summary.train_labels)}")
    print(f"评估样本对数: {summary.eval_pairs}")
    print(f"评估 PSNR: {summary.evaluation.psnr_mean:.4f}")
    print(f"评估 MAE: {summary.evaluation.mae_mean:.6f}")
    print(f"模型文件: {summary.model_path}")
    print(f"指标文件: {summary.metrics_path}")
    print(f"预测输出目录: {summary.predictions_dir}")
    return summary.to_dict()


def main() -> int:
    args = parse_args()
    train_pipeline(
        train_dir=args.train_dir,
        output_dir=args.output_dir,
        data_root=args.data_root,
        eval_split=args.eval_split,
        ridge_lambda=args.ridge_lambda,
        max_pixels_per_image=args.max_pixels_per_image,
        save_prediction_count=args.save_prediction_count,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

