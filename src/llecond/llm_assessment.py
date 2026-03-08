from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Sequence


AssessmentMap = Dict[str, Dict[str, Any]]


def _clip01(value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        numeric = 0.0
    return max(0.0, min(1.0, numeric))


def _ensure_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)]


def normalize_assessment(payload: Mapping[str, Any]) -> Dict[str, Any]:
    sample_id = str(payload.get("sample_id") or payload.get("id") or "").strip()
    if not sample_id:
        raise ValueError("llm assessment 缺少 sample_id")

    score_raw = _clip01(payload.get("score_raw", payload.get("llm_score", 0.0)))
    confidence = _clip01(payload.get("confidence", 0.0))
    pair_reliability = _clip01(payload.get("pair_reliability", payload.get("consistency_with_gt", 0.0)))
    training_utility = _clip01(payload.get("training_utility", payload.get("utility", score_raw)))
    semantic_complexity = _clip01(payload.get("semantic_complexity", 0.0))
    rarity_score = _clip01(payload.get("rarity_score", 0.0))
    warning_flags = _ensure_str_list(payload.get("warning_flags"))
    failure_modes = _ensure_str_list(payload.get("failure_modes"))
    degradation_tags = _ensure_str_list(payload.get("degradation_tags"))
    semantic_scene = str(payload.get("semantic_scene") or payload.get("scene_type") or "").strip()

    semantic_strength = _clip01((semantic_complexity + rarity_score + training_utility) / 3.0)
    warning_penalty = min(len(warning_flags) * 0.15, 0.6)
    risk_score = _clip01(payload.get("risk_score", warning_penalty + 0.4 * (1.0 - confidence)))
    llm_score = _clip01(
        0.45 * score_raw
        + 0.25 * training_utility
        + 0.20 * pair_reliability
        + 0.10 * semantic_strength
    )

    return {
        "sample_id": sample_id,
        "score_raw": score_raw,
        "confidence": confidence,
        "pair_reliability": pair_reliability,
        "training_utility": training_utility,
        "semantic_complexity": semantic_complexity,
        "rarity_score": rarity_score,
        "semantic_strength": semantic_strength,
        "risk_score": risk_score,
        "llm_score": llm_score,
        "semantic_scene": semantic_scene,
        "degradation_tags": degradation_tags,
        "failure_modes": failure_modes,
        "warning_flags": warning_flags,
        "reason_short": str(payload.get("reason_short") or "").strip(),
        "model_name": str(payload.get("model_name") or "").strip(),
        "prompt_version": str(payload.get("prompt_version") or "").strip(),
    }


def _iter_cache_entries(payload: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(payload, Mapping):
        if isinstance(payload.get("assessments"), list):
            return payload["assessments"]
        return [payload]
    if isinstance(payload, list):
        return payload
    raise ValueError("llm assessment 缓存格式无效")


def load_assessment_cache(cache_path: str | Path) -> AssessmentMap:
    path = Path(cache_path)
    if not path.exists():
        raise FileNotFoundError(f"llm assessment 缓存不存在: {path}")

    normalized: AssessmentMap = {}
    if path.suffix.lower() == ".jsonl":
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            record = normalize_assessment(json.loads(line))
            normalized[record["sample_id"]] = record
        return normalized

    payload = json.loads(path.read_text(encoding="utf-8"))
    for entry in _iter_cache_entries(payload):
        record = normalize_assessment(entry)
        normalized[record["sample_id"]] = record
    return normalized


def apply_assessments_to_samples(
    samples: Sequence[Any],
    assessments: Mapping[str, Mapping[str, Any]],
    *,
    min_confidence: float = 0.0,
) -> Dict[str, int]:
    stats = {
        "total": len(samples),
        "loaded": 0,
        "missing": 0,
        "below_confidence": 0,
    }
    threshold = _clip01(min_confidence)

    for sample in samples:
        assessment = assessments.get(getattr(sample, "sample_id", ""))
        metadata: MutableMapping[str, Any] = getattr(sample, "metadata", {})
        if assessment is None:
            setattr(sample, "llm_assessment", {})
            metadata["llm_assessment_status"] = "missing"
            stats["missing"] += 1
            continue

        normalized = normalize_assessment(assessment)
        confidence = normalized["confidence"]
        if threshold > 0 and confidence < threshold:
            metadata["llm_assessment_status"] = "below_confidence"
            stats["below_confidence"] += 1
        else:
            metadata["llm_assessment_status"] = "loaded"
            stats["loaded"] += 1

        metadata["llm_model_name"] = normalized.get("model_name", "")
        metadata["llm_prompt_version"] = normalized.get("prompt_version", "")
        setattr(sample, "llm_assessment", normalized)
        setattr(sample, "llm_score", normalized.get("llm_score", getattr(sample, "llm_score", 0.0)))

    return stats

