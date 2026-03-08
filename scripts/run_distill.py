from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llecond.distill import load_config, load_manifest, save_selection, select_distilled_subset
from src.llecond.llm_assessment import apply_assessments_to_samples, load_assessment_cache

PRESET_PATHS: Dict[str, Dict[str, Path | None]] = {
    "real": {
        "manifest": PROJECT_ROOT / "outputs" / "features" / "real_dataset" / "manifest_real.json",
        "config": PROJECT_ROOT / "configs" / "real_dataset.json",
        "export_dir": PROJECT_ROOT / "outputs" / "selected_pairs",
        "llm_cache": None,
    },
    "demo": {
        "manifest": PROJECT_ROOT / "examples" / "mock_manifest.json",
        "config": PROJECT_ROOT / "configs" / "default.json",
        "export_dir": PROJECT_ROOT / "outputs" / "selected_pairs_demo",
        "llm_cache": PROJECT_ROOT / "examples" / "mock_llm_assessment.jsonl",
    },
}

BUDGET_PRESETS: Dict[str, Dict[str, int | None]] = {
    "default": {},
    "tiny": {"clusters_per_label": 1, "topk_per_cluster": 1, "max_per_label": 1},
    "small": {"clusters_per_label": 2, "topk_per_cluster": 1, "max_per_label": 2},
    "large": {"clusters_per_label": 4, "topk_per_cluster": 2, "max_per_label": 8},
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="低光数据集蒸馏：按类别聚类并导出代表图片对")
    parser.add_argument("--preset", choices=sorted(PRESET_PATHS), default="real", help="使用内置路径预设：real 或 demo")
    parser.add_argument("--mode", choices=["rule", "llm"], default="rule", help="rule 为纯规则蒸馏，llm 为融合离线评审缓存")
    parser.add_argument("--budget", choices=sorted(BUDGET_PRESETS), default="default", help="常用样本预算预设")
    parser.add_argument("--manifest", help="样本清单 JSON 路径；不填则按 preset 自动选择")
    parser.add_argument("--config", help="配置 JSON 路径；不填则按 preset 自动选择")
    parser.add_argument("--out", "--export-dir", dest="export_dir", help="图片导出目录；不填则按 preset 自动选择")
    parser.add_argument("--llm-cache", help="离线 JSON/JSONL 评审缓存路径；mode=llm 时可自动使用 demo 缓存")
    parser.add_argument("--output-json", dest="output_json", help="可选：保存蒸馏结果 JSON 路径")
    parser.add_argument("--output", dest="output_json_legacy", help="兼容旧命令：等同于 --output-json")
    parser.add_argument("--clusters-per-label", type=int, help="覆盖每个类别的聚类数")
    parser.add_argument("--topk-per-cluster", type=int, help="覆盖每个簇保留的样本数")
    parser.add_argument("--max-per-label", type=int, help="覆盖每个类别最终最多保留的样本数")
    parser.add_argument("--kmeans-max-iters", type=int, help="覆盖 KMeans 最大迭代次数")
    parser.add_argument("--llm-min-confidence", type=float, help="覆盖大模型评审的最小置信度阈值")
    parser.add_argument("--disable-llm", action="store_true", help="兼容旧命令：强制禁用 LLM 融合")
    parser.add_argument("--save-export-index", action="store_true", help="可选：额外保存 export_index.json")
    return parser


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


def apply_budget_preset(config, budget: str):
    for key, value in BUDGET_PRESETS.get(budget, {}).items():
        setattr(config, key, value)
    return config


def apply_cli_overrides(config, args: argparse.Namespace):
    if getattr(args, "clusters_per_label", None) is not None:
        config.clusters_per_label = args.clusters_per_label
    if getattr(args, "topk_per_cluster", None) is not None:
        config.topk_per_cluster = args.topk_per_cluster
    if getattr(args, "max_per_label", None) is not None:
        config.max_per_label = args.max_per_label
    if getattr(args, "kmeans_max_iters", None) is not None:
        config.kmeans_max_iters = args.kmeans_max_iters
    if getattr(args, "llm_min_confidence", None) is not None:
        config.llm_min_confidence = args.llm_min_confidence
    if getattr(args, "disable_llm", False) or getattr(args, "mode", "rule") == "rule":
        config.enable_llm = False
    return config


def _resolve_source_path(path_value: str | Path) -> Path:
    candidate = Path(path_value)
    if candidate.is_absolute():
        return candidate
    return (PROJECT_ROOT / candidate).resolve()


def export_selected_pairs(records, export_dir: str | Path, save_index: bool = False) -> Path | None:
    target_dir = Path(export_dir)
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    export_index = []

    for record in records:
        label_dir = target_dir / record.label
        low_dir = label_dir / "low"
        high_dir = label_dir / "high"
        low_dir.mkdir(parents=True, exist_ok=True)
        high_dir.mkdir(parents=True, exist_ok=True)

        image_source = _resolve_source_path(record.image_path)
        gt_source = _resolve_source_path(record.gt_path)
        low_target = low_dir / image_source.name
        gt_target = high_dir / gt_source.name

        shutil.copy2(image_source, low_target)
        shutil.copy2(gt_source, gt_target)
        export_index.append(
            {
                "sample_id": record.sample_id,
                "label": record.label,
                "cluster_id": record.cluster_id,
                "final_score": record.final_score,
                "image_path": str(low_target),
                "gt_path": str(gt_target),
            }
        )

    if not save_index:
        return None

    index_path = target_dir / "export_index.json"
    index_path.write_text(json.dumps({"selected_samples": export_index}, ensure_ascii=False, indent=2), encoding="utf-8")
    return index_path


def resolve_runtime_options(args: argparse.Namespace) -> Dict[str, Any]:
    preset = PRESET_PATHS[args.preset]
    manifest_path = Path(args.manifest) if args.manifest else Path(preset["manifest"])
    config_path = Path(args.config) if args.config else Path(preset["config"])
    export_dir = Path(args.export_dir) if args.export_dir else Path(preset["export_dir"])
    output_json_path = args.output_json or args.output_json_legacy

    llm_cache = args.llm_cache
    if args.mode == "llm" and not llm_cache and preset["llm_cache"] is not None:
        llm_cache = str(preset["llm_cache"])

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"未找到 manifest: {manifest_path}。若要运行真实数据蒸馏，请先执行 `python .\\main.py prepare`。"
        )
    if not config_path.exists():
        raise FileNotFoundError(f"未找到配置文件: {config_path}")
    if args.mode == "llm" and not llm_cache:
        raise ValueError("LLM 模式需要提供 --llm-cache，或使用 --preset demo 自动加载示例缓存。")

    return {
        "manifest_path": manifest_path,
        "config_path": config_path,
        "export_dir": export_dir,
        "output_json_path": output_json_path,
        "llm_cache": llm_cache,
    }


def run_distillation(args: argparse.Namespace) -> int:
    resolved = resolve_runtime_options(args)
    samples = load_manifest(resolved["manifest_path"])
    config = load_config(resolved["config_path"])
    config = apply_budget_preset(config, getattr(args, "budget", "default"))
    config = apply_cli_overrides(config, args)

    if resolved["llm_cache"] and config.enable_llm:
        assessments = load_assessment_cache(resolved["llm_cache"])
        stats = apply_assessments_to_samples(samples, assessments, min_confidence=config.llm_min_confidence)
        print(
            "已加载 LLM 评审缓存: "
            f"loaded={stats['loaded']}, missing={stats['missing']}, below_confidence={stats['below_confidence']}"
        )

    records = select_distilled_subset(samples, config)
    export_index_path = export_selected_pairs(records, resolved["export_dir"], save_index=args.save_export_index)

    print(f"已选择 {len(records)} 个蒸馏样本")
    print(f"图片结果已导出到: {resolved['export_dir']}")
    if export_index_path is not None:
        print(f"导出索引文件: {export_index_path}")

    if resolved["output_json_path"]:
        output_path = Path(resolved["output_json_path"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_selection(records, output_path)
        print(f"可选 JSON 结果已保存到: {output_path}")

    for record in records:
        print(
            f"- [{record.label}] {record.sample_id} -> cluster={record.cluster_id}, "
            f"score={record.final_score:.4f}, gt={record.gt_path}"
        )
    return 0


def main() -> int:
    return run_distillation(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
