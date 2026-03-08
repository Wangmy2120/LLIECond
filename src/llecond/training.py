from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class PairSample:
    label: str
    low_path: str
    gt_path: str
    sample_name: str


@dataclass
class AffineRGBModel:
    weights: List[List[float]]
    ridge_lambda: float
    max_pixels_per_image: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EvaluationMetrics:
    pair_count: int
    mae_mean: float
    psnr_mean: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrainingSummary:
    train_pairs: int
    eval_pairs: int
    train_labels: List[str]
    evaluation: EvaluationMetrics
    model_path: str
    metrics_path: str
    predictions_dir: str

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["evaluation"] = self.evaluation.to_dict()
        return payload


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and not path.name.startswith("._")


def _load_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return np.asarray(rgb, dtype=np.float32) / 255.0


def _save_rgb(image: np.ndarray, path: str | Path) -> None:
    clipped = np.clip(image, 0.0, 1.0)
    uint8_image = (clipped * 255.0).round().astype(np.uint8)
    Image.fromarray(uint8_image).save(path)


def collect_exported_pairs(export_dir: str | Path, train_labels: Sequence[str] = ("our485",)) -> List[PairSample]:
    root = Path(export_dir)
    if not root.exists():
        raise FileNotFoundError(f"蒸馏图片目录不存在: {root}")

    selected_labels = [label for label in train_labels if (root / label / "low").is_dir() and (root / label / "high").is_dir()]
    if not selected_labels:
        selected_labels = [path.name for path in sorted(root.iterdir()) if path.is_dir() and (path / "low").is_dir() and (path / "high").is_dir()]

    pairs: List[PairSample] = []
    for label in selected_labels:
        low_dir = root / label / "low"
        high_dir = root / label / "high"
        for low_path in sorted(low_dir.iterdir()):
            if not _is_image_file(low_path):
                continue
            gt_path = high_dir / low_path.name
            if not gt_path.exists():
                continue
            pairs.append(
                PairSample(
                    label=label,
                    low_path=str(low_path),
                    gt_path=str(gt_path),
                    sample_name=low_path.name,
                )
            )
    if not pairs:
        raise ValueError(f"未在蒸馏目录中找到可训练的 low/high 图片对: {root}")
    return pairs


def collect_lol_eval_pairs(dataset_root: str | Path, split: str = "eval15") -> List[PairSample]:
    root = Path(dataset_root) / split
    low_dir = root / "low"
    high_dir = root / "high"
    if not low_dir.is_dir() or not high_dir.is_dir():
        raise FileNotFoundError(f"未找到评估目录: {root}")

    pairs: List[PairSample] = []
    for low_path in sorted(low_dir.iterdir()):
        if not _is_image_file(low_path):
            continue
        gt_path = high_dir / low_path.name
        if not gt_path.exists():
            continue
        pairs.append(
            PairSample(
                label=split,
                low_path=str(low_path),
                gt_path=str(gt_path),
                sample_name=low_path.name,
            )
        )
    if not pairs:
        raise ValueError(f"未找到评估图片对: {root}")
    return pairs


def _sample_pixels(low_rgb: np.ndarray, gt_rgb: np.ndarray, max_pixels: int) -> tuple[np.ndarray, np.ndarray]:
    low_flat = low_rgb.reshape(-1, 3)
    gt_flat = gt_rgb.reshape(-1, 3)
    count = low_flat.shape[0]
    if count <= max_pixels:
        return low_flat, gt_flat
    indices = np.linspace(0, count - 1, num=max_pixels, dtype=np.int32)
    return low_flat[indices], gt_flat[indices]


def fit_affine_rgb_model(
    pairs: Sequence[PairSample],
    *,
    ridge_lambda: float = 1e-4,
    max_pixels_per_image: int = 4096,
) -> AffineRGBModel:
    design_rows: List[np.ndarray] = []
    target_rows: List[np.ndarray] = []

    for pair in pairs:
        low_rgb = _load_rgb(pair.low_path)
        gt_rgb = _load_rgb(pair.gt_path)
        low_sample, gt_sample = _sample_pixels(low_rgb, gt_rgb, max_pixels_per_image)
        ones = np.ones((low_sample.shape[0], 1), dtype=np.float32)
        design_rows.append(np.concatenate([low_sample, ones], axis=1))
        target_rows.append(gt_sample)

    x_matrix = np.concatenate(design_rows, axis=0)
    y_matrix = np.concatenate(target_rows, axis=0)

    xtx = x_matrix.T @ x_matrix
    ridge = ridge_lambda * np.eye(xtx.shape[0], dtype=np.float32)
    weights = np.linalg.solve(xtx + ridge, x_matrix.T @ y_matrix)
    return AffineRGBModel(
        weights=weights.astype(np.float32).tolist(),
        ridge_lambda=float(ridge_lambda),
        max_pixels_per_image=int(max_pixels_per_image),
    )


def apply_affine_rgb_model(low_rgb: np.ndarray, model: AffineRGBModel) -> np.ndarray:
    weights = np.asarray(model.weights, dtype=np.float32)
    flat = low_rgb.reshape(-1, 3)
    design = np.concatenate([flat, np.ones((flat.shape[0], 1), dtype=np.float32)], axis=1)
    predicted = design @ weights
    return predicted.reshape(low_rgb.shape)


def _mae(reference: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(reference - target)))


def _psnr(reference: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((reference - target) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(20.0 * math.log10(1.0 / math.sqrt(mse)))


def evaluate_model(
    model: AffineRGBModel,
    pairs: Sequence[PairSample],
    predictions_dir: str | Path,
    *,
    save_prediction_count: int = 4,
) -> EvaluationMetrics:
    target_dir = Path(predictions_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    maes: List[float] = []
    psnrs: List[float] = []
    for index, pair in enumerate(pairs):
        low_rgb = _load_rgb(pair.low_path)
        gt_rgb = _load_rgb(pair.gt_path)
        predicted = np.clip(apply_affine_rgb_model(low_rgb, model), 0.0, 1.0)
        maes.append(_mae(gt_rgb, predicted))
        psnrs.append(_psnr(gt_rgb, predicted))
        if index < save_prediction_count:
            label_dir = target_dir / pair.label
            label_dir.mkdir(parents=True, exist_ok=True)
            _save_rgb(predicted, label_dir / pair.sample_name)

    return EvaluationMetrics(
        pair_count=len(pairs),
        mae_mean=float(np.mean(maes)) if maes else 0.0,
        psnr_mean=float(np.mean(psnrs)) if psnrs else 0.0,
    )


def train_and_evaluate(
    train_pairs: Sequence[PairSample],
    eval_pairs: Sequence[PairSample],
    output_dir: str | Path,
    *,
    ridge_lambda: float = 1e-4,
    max_pixels_per_image: int = 4096,
    save_prediction_count: int = 4,
) -> TrainingSummary:
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    model = fit_affine_rgb_model(
        train_pairs,
        ridge_lambda=ridge_lambda,
        max_pixels_per_image=max_pixels_per_image,
    )
    predictions_dir = target_dir / "predictions"
    metrics = evaluate_model(model, eval_pairs, predictions_dir, save_prediction_count=save_prediction_count)

    model_path = target_dir / "model.json"
    metrics_path = target_dir / "metrics.json"
    summary_path = target_dir / "summary.json"

    model_path.write_text(json.dumps(model.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    summary = TrainingSummary(
        train_pairs=len(train_pairs),
        eval_pairs=len(eval_pairs),
        train_labels=sorted({pair.label for pair in train_pairs}),
        evaluation=metrics,
        model_path=str(model_path),
        metrics_path=str(metrics_path),
        predictions_dir=str(predictions_dir),
    )
    summary_path.write_text(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return summary

