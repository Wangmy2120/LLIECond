from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
from PIL import Image

from .dataset_scan import DatasetPair


@dataclass
class FeatureRecord:
    sample_id: str
    label: str
    split: str
    image_path: str
    gt_path: str
    feature: List[float]
    brightness: float
    sharpness: float
    information_density: float
    llm_score: float
    metadata: Dict[str, object]
    detailed_params: Dict[str, object]
    llm_assessment: Dict[str, object] = field(default_factory=dict)

    def manifest_entry(self) -> Dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "label": self.label,
            "image_path": self.image_path,
            "gt_path": self.gt_path,
            "feature": self.feature,
            "brightness": self.brightness,
            "sharpness": self.sharpness,
            "information_density": self.information_density,
            "llm_score": self.llm_score,
            "metadata": self.metadata,
            "llm_assessment": self.llm_assessment,
        }

    def vector_entry(self) -> Dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "label": self.label,
            "split": self.split,
            "feature": self.feature,
        }

    def params_entry(self) -> Dict[str, object]:
        payload = asdict(self)
        payload.pop("feature", None)
        return payload


FEATURE_NAMES = [
    "brightness_mean",
    "brightness_std",
    "dark_pixel_ratio",
    "dynamic_range",
    "sharpness_norm",
    "entropy_norm",
    "edge_density",
    "colorfulness_norm",
    "saturation_mean",
    "r_mean",
    "g_mean",
    "b_mean",
]


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _load_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return np.asarray(rgb, dtype=np.float32) / 255.0


def _rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _saturation_map(rgb: np.ndarray) -> np.ndarray:
    max_rgb = rgb.max(axis=2)
    min_rgb = rgb.min(axis=2)
    delta = max_rgb - min_rgb
    saturation = np.zeros_like(max_rgb)
    valid = max_rgb > 1e-6
    saturation[valid] = delta[valid] / max_rgb[valid]
    return saturation


def _entropy(gray: np.ndarray) -> float:
    hist, _ = np.histogram(gray, bins=256, range=(0.0, 1.0), density=False)
    total = float(hist.sum())
    if total == 0:
        return 0.0
    probs = hist.astype(np.float64) / total
    probs = probs[probs > 0]
    entropy = -(probs * np.log2(probs)).sum()
    return float(entropy)


def _laplacian(gray: np.ndarray) -> np.ndarray:
    center = gray[1:-1, 1:-1]
    return (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * center
    )


def _gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    gy = np.diff(gray, axis=0, prepend=gray[:1, :])
    gx = np.diff(gray, axis=1, prepend=gray[:, :1])
    return np.sqrt(gx * gx + gy * gy)


def _colorfulness_uint8(rgb_uint8: np.ndarray) -> float:
    red = rgb_uint8[..., 0].astype(np.float32)
    green = rgb_uint8[..., 1].astype(np.float32)
    blue = rgb_uint8[..., 2].astype(np.float32)
    rg = red - green
    yb = 0.5 * (red + green) - blue
    std_root = math.sqrt(float(np.var(rg)) + float(np.var(yb)))
    mean_root = math.sqrt(float(np.mean(rg) ** 2) + float(np.mean(yb) ** 2))
    return float(std_root + 0.3 * mean_root)


def _psnr(reference: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((reference - target) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(20.0 * math.log10(1.0 / math.sqrt(mse)))


def extract_image_features(image_path: str | Path, gt_path: str | Path) -> FeatureRecord:
    image_rgb = _load_rgb(image_path)
    gt_rgb = _load_rgb(gt_path)

    image_gray = _rgb_to_gray(image_rgb)
    gt_gray = _rgb_to_gray(gt_rgb)
    saturation = _saturation_map(image_rgb)
    entropy = _entropy(image_gray)
    entropy_norm = _clip01(entropy / 8.0)

    lap = _laplacian(image_gray)
    lap_var = float(np.var(lap)) if lap.size else 0.0
    sharpness = lap_var / (lap_var + 0.001) if lap_var > 0 else 0.0

    gradient = _gradient_magnitude(image_gray)
    edge_density = float(np.mean(gradient > 0.08)) if gradient.size else 0.0

    brightness_mean = float(np.mean(image_gray))
    brightness_std = float(np.std(image_gray))
    dark_pixel_ratio = float(np.mean(image_gray < 0.2))
    dynamic_range = float(np.percentile(image_gray, 95) - np.percentile(image_gray, 5))

    colorfulness_raw = _colorfulness_uint8((image_rgb * 255.0).clip(0, 255).astype(np.uint8))
    colorfulness_norm = colorfulness_raw / (colorfulness_raw + 50.0) if colorfulness_raw > 0 else 0.0

    saturation_mean = float(np.mean(saturation))
    r_mean = float(np.mean(image_rgb[..., 0]))
    g_mean = float(np.mean(image_rgb[..., 1]))
    b_mean = float(np.mean(image_rgb[..., 2]))

    brightness = _clip01(brightness_mean)
    information_density = _clip01(0.55 * entropy_norm + 0.45 * edge_density)

    mae_rgb = float(np.mean(np.abs(image_rgb - gt_rgb)))
    mae_gray = float(np.mean(np.abs(image_gray - gt_gray)))
    psnr_value = _psnr(gt_rgb, image_rgb)

    feature_vector = [
        _clip01(brightness_mean),
        _clip01(brightness_std * 4.0),
        _clip01(dark_pixel_ratio),
        _clip01(dynamic_range),
        _clip01(sharpness),
        _clip01(entropy_norm),
        _clip01(edge_density),
        _clip01(colorfulness_norm),
        _clip01(saturation_mean),
        _clip01(r_mean),
        _clip01(g_mean),
        _clip01(b_mean),
    ]

    metadata = {
        "split": "",
        "image_name": Path(image_path).name,
        "feature_names": FEATURE_NAMES,
        "pair_metrics": {
            "mae_rgb": mae_rgb,
            "mae_gray": mae_gray,
            "psnr_low_vs_gt": psnr_value,
        },
    }

    detailed_params = {
        "brightness_mean": brightness_mean,
        "brightness_std": brightness_std,
        "dark_pixel_ratio": dark_pixel_ratio,
        "dynamic_range_p95_p5": dynamic_range,
        "entropy": entropy,
        "entropy_norm": entropy_norm,
        "laplacian_variance": lap_var,
        "sharpness_norm": sharpness,
        "edge_density": edge_density,
        "colorfulness_raw": colorfulness_raw,
        "colorfulness_norm": colorfulness_norm,
        "saturation_mean": saturation_mean,
        "channel_mean": {
            "r": r_mean,
            "g": g_mean,
            "b": b_mean,
        },
        "resolution": {
            "height": int(image_rgb.shape[0]),
            "width": int(image_rgb.shape[1]),
        },
        "pair_metrics": {
            "mae_rgb": mae_rgb,
            "mae_gray": mae_gray,
            "psnr_low_vs_gt": psnr_value,
        },
    }

    return FeatureRecord(
        sample_id="",
        label="",
        split="",
        image_path=str(image_path),
        gt_path=str(gt_path),
        feature=feature_vector,
        brightness=brightness,
        sharpness=_clip01(sharpness),
        information_density=information_density,
        llm_score=0.0,
        metadata=metadata,
        detailed_params=detailed_params,
        llm_assessment={},
    )


def build_feature_record(pair: DatasetPair) -> FeatureRecord:
    record = extract_image_features(pair.image_path, pair.gt_path)
    record.sample_id = pair.sample_id
    record.label = pair.label
    record.split = pair.split
    record.metadata["split"] = pair.split
    record.metadata["image_name"] = pair.image_name
    return record


def summarize_feature_records(records: Sequence[FeatureRecord]) -> Dict[str, object]:
    if not records:
        return {
            "count": 0,
            "labels": [],
            "feature_names": FEATURE_NAMES,
            "assessed_count": 0,
        }

    matrix = np.asarray([record.feature for record in records], dtype=np.float32)
    brightness = np.asarray([record.brightness for record in records], dtype=np.float32)
    sharpness = np.asarray([record.sharpness for record in records], dtype=np.float32)
    information_density = np.asarray([record.information_density for record in records], dtype=np.float32)
    per_label: Dict[str, int] = {}
    for record in records:
        per_label[record.label] = per_label.get(record.label, 0) + 1

    assessed_count = sum(1 for record in records if record.llm_assessment)
    return {
        "count": len(records),
        "labels": sorted(per_label),
        "per_label_count": per_label,
        "feature_names": FEATURE_NAMES,
        "feature_dimension": int(matrix.shape[1]),
        "assessed_count": assessed_count,
        "feature_mean": [float(value) for value in matrix.mean(axis=0)],
        "feature_std": [float(value) for value in matrix.std(axis=0)],
        "brightness": {
            "mean": float(brightness.mean()),
            "std": float(brightness.std()),
            "min": float(brightness.min()),
            "max": float(brightness.max()),
        },
        "sharpness": {
            "mean": float(sharpness.mean()),
            "std": float(sharpness.std()),
            "min": float(sharpness.min()),
            "max": float(sharpness.max()),
        },
        "information_density": {
            "mean": float(information_density.mean()),
            "std": float(information_density.std()),
            "min": float(information_density.min()),
            "max": float(information_density.max()),
        },
    }


def save_feature_outputs(records: Sequence[FeatureRecord], output_dir: str | Path, scan_report: Dict[str, object]) -> Dict[str, str]:
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = target_dir / "manifest_real.json"
    vectors_path = target_dir / "feature_vectors.jsonl"
    params_path = target_dir / "feature_params.json"
    scan_report_path = target_dir / "scan_report.json"

    manifest_payload = {
        "samples": [record.manifest_entry() for record in records],
        "summary": summarize_feature_records(records),
    }
    manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with vectors_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.vector_entry(), ensure_ascii=False) + "\n")

    params_payload = {
        "summary": summarize_feature_records(records),
        "samples": [record.params_entry() for record in records],
    }
    params_path.write_text(json.dumps(params_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    scan_report_path.write_text(json.dumps(scan_report, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "manifest": str(manifest_path),
        "vectors": str(vectors_path),
        "params": str(params_path),
        "scan_report": str(scan_report_path),
    }


def extract_features_from_pairs(pairs: Iterable[DatasetPair]) -> List[FeatureRecord]:
    return [build_feature_record(pair) for pair in pairs]
