from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_real_dataset import prepare_dataset
from scripts.run_distill import run_distillation
from scripts.train_lowlight import train_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLECond 简化入口")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare", help="解压并提取真实 LOLdataset 特征")
    prepare_parser.add_argument("--archive", default=str(PROJECT_ROOT / "LOLdataset.zip"), help="数据集压缩包路径")
    prepare_parser.add_argument("--extract-dir", default=str(PROJECT_ROOT / "data" / "LOLdataset"), help="解压目录")
    prepare_parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs" / "features" / "real_dataset"), help="特征输出目录")
    prepare_parser.add_argument("--skip-extract", action="store_true", help="跳过解压")

    distill_parser = subparsers.add_parser("distill", help="运行纯规则蒸馏")
    distill_parser.add_argument("--budget", choices=["default", "tiny", "small", "large"], default="default")
    distill_parser.add_argument("--preset", choices=["real", "demo"], default="real")
    distill_parser.add_argument("--out", default=None, help="图片输出目录")
    distill_parser.add_argument("--json", default=None, help="可选 JSON 输出路径")

    llm_parser = subparsers.add_parser("llm", help="运行 LLM 增强蒸馏")
    llm_parser.add_argument("--budget", choices=["default", "tiny", "small", "large"], default="default")
    llm_parser.add_argument("--preset", choices=["real", "demo"], default="real")
    llm_parser.add_argument("--llm-cache", help="LLM 评审缓存路径；demo 可省略")
    llm_parser.add_argument("--out", default=None, help="图片输出目录")
    llm_parser.add_argument("--json", default=None, help="可选 JSON 输出路径")
    llm_parser.add_argument("--llm-min-confidence", type=float, default=None, help="最小置信度阈值")

    demo_parser = subparsers.add_parser("demo", help="直接运行 demo 蒸馏")
    demo_parser.add_argument("--llm", action="store_true", help="在 demo 上启用 LLM 缓存")
    demo_parser.add_argument("--budget", choices=["default", "tiny", "small", "large"], default="small")

    train_parser = subparsers.add_parser("train", help="蒸馏并训练一个轻量低光恢复模型")
    train_parser.add_argument("--mode", choices=["rule", "llm"], default="rule")
    train_parser.add_argument("--budget", choices=["default", "tiny", "small", "large"], default="small")
    train_parser.add_argument("--preset", choices=["real", "demo"], default="real")
    train_parser.add_argument("--llm-cache", help="LLM 评审缓存路径；demo 模式可省略")
    train_parser.add_argument("--pairs-out", default=None, help="蒸馏图片输出目录")
    train_parser.add_argument("--train-out", default=None, help="训练结果输出目录")
    train_parser.add_argument("--json", default=None, help="可选：同时保存蒸馏结果 JSON")
    train_parser.add_argument("--llm-min-confidence", type=float, default=None, help="最小置信度阈值")
    train_parser.add_argument("--eval-split", default="eval15", help="评估 split，默认 eval15")
    return parser


def run_prepare(args: argparse.Namespace) -> int:
    prepare_dataset(
        archive_path=args.archive,
        extract_dir=args.extract_dir,
        output_dir=args.output_dir,
        skip_extract=args.skip_extract,
    )
    return 0


def _distill_namespace(*, preset: str, mode: str, budget: str, out: str | None, json_path: str | None, llm_cache: str | None = None, llm_min_confidence: float | None = None) -> argparse.Namespace:
    return argparse.Namespace(
        preset=preset,
        mode=mode,
        budget=budget,
        manifest=None,
        config=None,
        export_dir=out,
        llm_cache=llm_cache,
        output_json=json_path,
        output_json_legacy=None,
        clusters_per_label=None,
        topk_per_cluster=None,
        max_per_label=None,
        kmeans_max_iters=None,
        llm_min_confidence=llm_min_confidence,
        disable_llm=(mode == "rule"),
        save_export_index=False,
    )


def run_distill_short(args: argparse.Namespace) -> int:
    namespace = _distill_namespace(
        preset=args.preset,
        mode="rule",
        budget=args.budget,
        out=args.out,
        json_path=args.json,
    )
    return run_distillation(namespace)


def run_llm_short(args: argparse.Namespace) -> int:
    namespace = _distill_namespace(
        preset=args.preset,
        mode="llm",
        budget=args.budget,
        out=args.out,
        json_path=args.json,
        llm_cache=args.llm_cache,
        llm_min_confidence=args.llm_min_confidence,
    )
    return run_distillation(namespace)


def run_demo(args: argparse.Namespace) -> int:
    namespace = _distill_namespace(
        preset="demo",
        mode="llm" if args.llm else "rule",
        budget=args.budget,
        out=None,
        json_path=None,
        llm_cache=None,
    )
    return run_distillation(namespace)


def run_train(args: argparse.Namespace) -> int:
    pairs_out = args.pairs_out
    if pairs_out is None:
        suffix = "llm" if args.mode == "llm" else "rule"
        pairs_out = str(PROJECT_ROOT / "outputs" / f"train_pairs_{suffix}")

    train_out = args.train_out
    if train_out is None:
        suffix = "llm" if args.mode == "llm" else "rule"
        train_out = str(PROJECT_ROOT / "outputs" / "training" / suffix)

    namespace = _distill_namespace(
        preset=args.preset,
        mode=args.mode,
        budget=args.budget,
        out=pairs_out,
        json_path=args.json,
        llm_cache=args.llm_cache,
        llm_min_confidence=args.llm_min_confidence,
    )
    run_distillation(namespace)
    train_pipeline(
        train_dir=pairs_out,
        output_dir=train_out,
        data_root=str(PROJECT_ROOT / "data" / "LOLdataset"),
        eval_split=args.eval_split,
    )
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "prepare":
        return run_prepare(args)
    if args.command == "distill":
        return run_distill_short(args)
    if args.command == "llm":
        return run_llm_short(args)
    if args.command == "demo":
        return run_demo(args)
    if args.command == "train":
        return run_train(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
