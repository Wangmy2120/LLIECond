from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


@dataclass
class ScoreWeights:
    quality: float = 0.45
    representativeness: float = 0.35
    llm: float = 0.20
    pair_reliability: float = 0.0
    semantic: float = 0.0
    consistency: float = 0.0
    risk_penalty: float = 0.0
    diversity: float = 0.15


@dataclass
class DistillationConfig:
    clusters_per_label: int = 3
    topk_per_cluster: int = 1
    max_per_label: int | None = None
    kmeans_max_iters: int = 25
    llm_min_confidence: float = 0.0
    enable_llm: bool = True
    weights: ScoreWeights = field(default_factory=ScoreWeights)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "DistillationConfig":
        weights = ScoreWeights(**payload.get("weights", {}))
        return cls(
            clusters_per_label=payload.get("clusters_per_label", 3),
            topk_per_cluster=payload.get("topk_per_cluster", 1),
            max_per_label=payload.get("max_per_label"),
            kmeans_max_iters=payload.get("kmeans_max_iters", 25),
            llm_min_confidence=float(payload.get("llm_min_confidence", 0.0)),
            enable_llm=bool(payload.get("enable_llm", True)),
            weights=weights,
        )


@dataclass
class SampleRecord:
    sample_id: str
    label: str
    image_path: str
    gt_path: str
    feature: List[float]
    brightness: float
    sharpness: float
    information_density: float
    llm_score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    llm_assessment: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "SampleRecord":
        return cls(
            sample_id=payload["sample_id"],
            label=payload["label"],
            image_path=payload["image_path"],
            gt_path=payload["gt_path"],
            feature=[float(value) for value in payload["feature"]],
            brightness=float(payload.get("brightness", 0.0)),
            sharpness=float(payload.get("sharpness", 0.0)),
            information_density=float(payload.get("information_density", 0.0)),
            llm_score=float(payload.get("llm_score", 0.0)),
            metadata=dict(payload.get("metadata", {})),
            llm_assessment=dict(payload.get("llm_assessment", {})),
        )


@dataclass
class SelectionRecord:
    sample_id: str
    label: str
    image_path: str
    gt_path: str
    cluster_id: int
    quality_score: float
    representativeness_score: float
    llm_score: float
    pair_reliability_score: float
    semantic_score: float
    consistency_score: float
    risk_penalty_score: float
    final_score: float
    feature: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload.pop("feature", None)
        return payload


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((left - right) ** 2 for left, right in zip(a, b)))


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(left * right for left, right in zip(a, b))
    norm_a = math.sqrt(sum(value * value for value in a))
    norm_b = math.sqrt(sum(value * value for value in b))
    if norm_a == 0 or norm_b == 0:
        return 1.0
    similarity = dot / (norm_a * norm_b)
    similarity = max(-1.0, min(1.0, similarity))
    return 1.0 - similarity


def _mean_vector(vectors: Sequence[Sequence[float]]) -> List[float]:
    dimension = len(vectors[0])
    return [sum(vector[index] for vector in vectors) / len(vectors) for index in range(dimension)]


def _validate_samples(samples: Sequence[SampleRecord]) -> None:
    if not samples:
        raise ValueError("samples 不能为空")
    feature_dim = len(samples[0].feature)
    if feature_dim == 0:
        raise ValueError("feature 不能为空")
    for sample in samples:
        if len(sample.feature) != feature_dim:
            raise ValueError("所有样本的 feature 维度必须一致")
        if not sample.gt_path:
            raise ValueError(f"样本 {sample.sample_id} 缺少 gt_path")


def _init_centroids(samples: Sequence[SampleRecord], k: int) -> List[List[float]]:
    ordered = sorted(samples, key=lambda item: (item.feature[0], item.sample_id))
    if k >= len(ordered):
        return [sample.feature[:] for sample in ordered]
    indices = [round(index * (len(ordered) - 1) / (k - 1)) if k > 1 else 0 for index in range(k)]
    return [ordered[index].feature[:] for index in indices]


def kmeans_cluster(
    samples: Sequence[SampleRecord],
    k: int,
    max_iters: int = 25,
) -> Tuple[List[int], List[List[float]]]:
    _validate_samples(samples)
    k = max(1, min(k, len(samples)))
    centroids = _init_centroids(samples, k)
    assignments = [0 for _ in samples]

    for _ in range(max_iters):
        updated_assignments = [
            min(range(k), key=lambda centroid_id: _euclidean_distance(sample.feature, centroids[centroid_id]))
            for sample in samples
        ]
        if updated_assignments == assignments and any(centroids):
            break
        assignments = updated_assignments

        for centroid_id in range(k):
            cluster_vectors = [
                sample.feature
                for sample, assignment in zip(samples, assignments)
                if assignment == centroid_id
            ]
            if cluster_vectors:
                centroids[centroid_id] = _mean_vector(cluster_vectors)

    return assignments, centroids


def quality_score(sample: SampleRecord) -> float:
    score = (
        0.4 * _clip01(sample.brightness)
        + 0.3 * _clip01(sample.sharpness)
        + 0.3 * _clip01(sample.information_density)
    )
    return _clip01(score)


def _assessment_value(assessment: Dict[str, Any], key: str) -> float:
    try:
        return _clip01(float(assessment.get(key, 0.0)))
    except (TypeError, ValueError):
        return 0.0


def _llm_component_scores(
    sample: SampleRecord,
    rule_prior: float,
    config: DistillationConfig,
) -> Tuple[float, float, float, float, float]:
    if not config.enable_llm:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    if not sample.llm_assessment:
        return _clip01(sample.llm_score), 0.0, 0.0, 0.0, 0.0

    assessment = sample.llm_assessment
    confidence = _assessment_value(assessment, "confidence")
    llm_value = _assessment_value(assessment, "llm_score") or _clip01(sample.llm_score)
    pair_reliability = _assessment_value(assessment, "pair_reliability")
    semantic_score = _clip01(
        (
            _assessment_value(assessment, "semantic_complexity")
            + _assessment_value(assessment, "rarity_score")
            + _assessment_value(assessment, "training_utility")
        )
        / 3.0
    )
    consistency = _clip01(1.0 - abs(llm_value - rule_prior))
    risk_penalty = _assessment_value(assessment, "risk_score")

    if config.llm_min_confidence > 0 and confidence < config.llm_min_confidence:
        attenuation = confidence / config.llm_min_confidence
        llm_value *= attenuation
        pair_reliability *= attenuation
        semantic_score *= attenuation
        consistency *= attenuation
        risk_penalty = max(risk_penalty, 1.0 - attenuation)

    return llm_value, pair_reliability, semantic_score, consistency, risk_penalty


def base_sample_score(
    sample: SampleRecord,
    centroid: Sequence[float],
    weights: ScoreWeights,
    config: DistillationConfig,
) -> Tuple[float, float, float, float, float, float, float]:
    quality = quality_score(sample)
    representativeness = 1.0 / (1.0 + _euclidean_distance(sample.feature, centroid))
    rule_prior = _clip01(0.5 * quality + 0.5 * representativeness)
    llm_value, pair_reliability, semantic_score, consistency_score, risk_penalty = _llm_component_scores(
        sample,
        rule_prior,
        config,
    )
    final = (
        weights.quality * quality
        + weights.representativeness * representativeness
        + weights.llm * llm_value
        + weights.pair_reliability * pair_reliability
        + weights.semantic * semantic_score
        + weights.consistency * consistency_score
        - weights.risk_penalty * risk_penalty
    )
    return (
        quality,
        representativeness,
        llm_value,
        pair_reliability,
        semantic_score,
        consistency_score,
        _clip01(final - min(final, 0.0)) if final < 0 else final,
    )


def _group_by_label(samples: Iterable[SampleRecord]) -> Dict[str, List[SampleRecord]]:
    grouped: Dict[str, List[SampleRecord]] = {}
    for sample in samples:
        grouped.setdefault(sample.label, []).append(sample)
    return grouped


def _greedy_diverse_rerank(
    records: Sequence[SelectionRecord],
    max_per_label: int,
    diversity_weight: float,
) -> List[SelectionRecord]:
    if len(records) <= max_per_label:
        return list(records)

    remaining = list(sorted(records, key=lambda item: (-item.final_score, item.sample_id)))
    selected = [remaining.pop(0)]

    while remaining and len(selected) < max_per_label:
        best_index = 0
        best_value = -1.0
        for index, candidate in enumerate(remaining):
            min_distance = min(_cosine_distance(candidate.feature, chosen.feature) for chosen in selected)
            combined = candidate.final_score + diversity_weight * min_distance
            if combined > best_value:
                best_value = combined
                best_index = index
        selected.append(remaining.pop(best_index))

    return selected


def select_distilled_subset(
    samples: Sequence[SampleRecord],
    config: DistillationConfig,
) -> List[SelectionRecord]:
    _validate_samples(samples)
    grouped = _group_by_label(samples)
    selected_records: List[SelectionRecord] = []

    for label, label_samples in sorted(grouped.items(), key=lambda item: item[0]):
        cluster_count = min(config.clusters_per_label, len(label_samples))
        assignments, centroids = kmeans_cluster(label_samples, cluster_count, config.kmeans_max_iters)

        label_records: List[SelectionRecord] = []
        for cluster_id in range(cluster_count):
            cluster_samples = [
                sample
                for sample, assignment in zip(label_samples, assignments)
                if assignment == cluster_id
            ]
            if not cluster_samples:
                continue
            scored_records: List[SelectionRecord] = []
            for sample in cluster_samples:
                (
                    quality,
                    representativeness,
                    llm_value,
                    pair_reliability,
                    semantic_score,
                    consistency_score,
                    final,
                ) = base_sample_score(
                    sample,
                    centroids[cluster_id],
                    config.weights,
                    config,
                )
                metadata = dict(sample.metadata)
                metadata["selection_scores"] = {
                    "quality": quality,
                    "representativeness": representativeness,
                    "llm": llm_value,
                    "pair_reliability": pair_reliability,
                    "semantic": semantic_score,
                    "consistency": consistency_score,
                    "risk_penalty": _assessment_value(sample.llm_assessment, "risk_score"),
                }
                if sample.llm_assessment:
                    metadata["llm_assessment"] = sample.llm_assessment
                scored_records.append(
                    SelectionRecord(
                        sample_id=sample.sample_id,
                        label=label,
                        image_path=sample.image_path,
                        gt_path=sample.gt_path,
                        cluster_id=cluster_id,
                        quality_score=quality,
                        representativeness_score=representativeness,
                        llm_score=llm_value,
                        pair_reliability_score=pair_reliability,
                        semantic_score=semantic_score,
                        consistency_score=consistency_score,
                        risk_penalty_score=_assessment_value(sample.llm_assessment, "risk_score"),
                        final_score=final,
                        feature=sample.feature[:],
                        metadata=metadata,
                    )
                )
            scored_records.sort(key=lambda item: (-item.final_score, item.sample_id))
            label_records.extend(scored_records[: config.topk_per_cluster])

        if config.max_per_label is not None:
            label_records = _greedy_diverse_rerank(
                label_records,
                max_per_label=config.max_per_label,
                diversity_weight=config.weights.diversity,
            )

        selected_records.extend(sorted(label_records, key=lambda item: (-item.final_score, item.sample_id)))

    return selected_records


def load_manifest(manifest_path: str | Path) -> List[SampleRecord]:
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    samples = [SampleRecord.from_dict(item) for item in payload.get("samples", [])]
    _validate_samples(samples)
    return samples


def load_config(config_path: str | Path) -> DistillationConfig:
    payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
    return DistillationConfig.from_dict(payload)


def save_selection(records: Sequence[SelectionRecord], output_path: str | Path) -> None:
    payload = {
        "selected_samples": [record.to_dict() for record in records],
        "summary": {
            "count": len(records),
            "labels": sorted({record.label for record in records}),
        },
    }
    Path(output_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
