from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
LOW_DIR_NAMES = ("low", "input", "lowlight", "dark")
GT_DIR_NAMES = ("high", "gt", "target", "normal", "reference")
IGNORED_PARTS = {"__MACOSX"}


@dataclass
class DatasetPair:
    sample_id: str
    label: str
    split: str
    image_path: str
    gt_path: str
    image_name: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ScanReport:
    dataset_root: str
    total_pairs: int
    splits: List[str]
    ignored_entries: List[str]
    missing_gt: List[str]

    def to_dict(self) -> dict:
        return asdict(self)


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and not path.name.startswith("._")


def _iter_image_files(folder: Path) -> Iterable[Path]:
    for path in sorted(folder.rglob("*")):
        if any(part in IGNORED_PARTS for part in path.parts):
            continue
        if _is_image_file(path):
            yield path


def _find_child_dir(parent: Path, candidates: Sequence[str]) -> Path | None:
    if not parent.exists():
        return None
    for candidate in candidates:
        matched = parent / candidate
        if matched.is_dir():
            return matched
    return None


def _normalize_sample_id(split: str, relative_path: Path) -> str:
    stem = relative_path.with_suffix("").as_posix().replace("/", "_")
    return f"{split}_{stem}"


def scan_lol_dataset(dataset_root: str | Path) -> tuple[List[DatasetPair], ScanReport]:
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"数据集目录不存在: {root}")

    pairs: List[DatasetPair] = []
    missing_gt: List[str] = []
    ignored_entries: List[str] = []
    split_names: List[str] = []

    for split_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        if split_dir.name in IGNORED_PARTS or split_dir.name.startswith("."):
            ignored_entries.append(split_dir.name)
            continue

        low_dir = _find_child_dir(split_dir, LOW_DIR_NAMES)
        gt_dir = _find_child_dir(split_dir, GT_DIR_NAMES)
        if low_dir is None or gt_dir is None:
            ignored_entries.append(split_dir.name)
            continue

        split_names.append(split_dir.name)
        for low_path in _iter_image_files(low_dir):
            relative_path = low_path.relative_to(low_dir)
            gt_path = gt_dir / relative_path
            if not gt_path.exists():
                missing_gt.append(relative_path.as_posix())
                continue
            pairs.append(
                DatasetPair(
                    sample_id=_normalize_sample_id(split_dir.name, relative_path),
                    label=split_dir.name,
                    split=split_dir.name,
                    image_path=str(low_path),
                    gt_path=str(gt_path),
                    image_name=relative_path.name,
                )
            )

    report = ScanReport(
        dataset_root=str(root),
        total_pairs=len(pairs),
        splits=split_names,
        ignored_entries=sorted(set(ignored_entries)),
        missing_gt=sorted(missing_gt),
    )
    return pairs, report

