"""Unified dataset registry, split integrity checks, and k-fold CV generation."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from floodvqa.config import ExperimentConfig, get_dataset_presets
from floodvqa.data.aifloodsense import load_aifloodsense
from floodvqa.data.floodnet import load_floodnet_ljx620, load_floodnet_local
from floodvqa.data.rescuenet import DEFAULT_RESCUENET_DROPBOX_URL, load_rescuenet
from floodvqa.schema import VQASample, filter_shared_subset


@dataclass
class DatasetBundle:
    name: str
    splits: Dict[str, List[VQASample]]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def train(self) -> List[VQASample]:
        return self.splits.get("train", [])

    @property
    def val(self) -> List[VQASample]:
        return self.splits.get("val", [])

    @property
    def test(self) -> List[VQASample]:
        return self.splits.get("test", [])


def _carve_val_from_train(
    train_samples: List[VQASample],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[List[VQASample], List[VQASample]]:
    """Image-level split from train so NO image ever leaks between train & val."""
    if val_ratio <= 0 or not train_samples:
        return train_samples, []
    img_ids = sorted({s.image_id for s in train_samples})
    if len(img_ids) < 5:
        return train_samples, []
    rng = random.Random(seed)
    rng.shuffle(img_ids)
    n_val = max(1, int(round(len(img_ids) * val_ratio)))
    val_imgs = set(img_ids[:n_val])
    new_train, new_val = [], []
    for s in train_samples:
        if s.image_id in val_imgs:
            new_val.append(s)
        else:
            new_train.append(s)
    return new_train, new_val


def _cap_samples(samples: List[VQASample], max_n: Optional[int], seed: int = 42) -> List[VQASample]:
    """Deterministic subsampling grouped loosely across categories for fast smoke tests."""
    if max_n is None or max_n <= 0 or len(samples) <= max_n:
        return samples
    rng = random.Random(seed)
    idx = list(range(len(samples)))
    rng.shuffle(idx)
    kept = sorted(idx[:max_n])
    return [samples[i] for i in kept]


def load_dataset_bundle(
    dataset_name: str,
    cfg: ExperimentConfig,
    local_dir_override: Optional[str] = None,
    shared_only: bool = False,
) -> DatasetBundle:
    presets = get_dataset_presets()
    if dataset_name not in presets:
        raise ValueError(f"Unknown DATASET_NAME='{dataset_name}'. Available: {sorted(presets.keys())}")
    preset = presets[dataset_name]
    adapter = preset["adapter"]
    local_dir = local_dir_override or cfg.local_dataset_dir

    if adapter == "floodnet":
        if local_dir:
            splits = load_floodnet_local(local_dir=local_dir, dataset_name=dataset_name)
        else:
            splits = load_floodnet_ljx620(
                cache_dir=cfg.data_root,
                hf_repo=preset["hf_repo"],
                dataset_name=dataset_name,
            )
    elif adapter == "aifloodsense":
        splits = load_aifloodsense(
            cache_dir=cfg.data_root,
            local_dir=local_dir,
            gdrive_file_id=preset["gdrive_file_id"],
            kaggle_slug=preset["kaggle_slug"],
            column_overrides=cfg.aifloodsense_column_overrides,
            dataset_name=dataset_name,
        )
    elif adapter == "rescuenet":
        splits = load_rescuenet(
            cache_dir=cfg.data_root,
            local_dir=local_dir,
            dropbox_url=preset.get("dropbox_url", DEFAULT_RESCUENET_DROPBOX_URL),
            prepack_size=int(preset.get("prepack_size", 448)),
            dataset_name=dataset_name,
        )
    else:
        raise ValueError(f"Unsupported adapter: {adapter}")

    if shared_only:
        splits = {sp: filter_shared_subset(items) for sp, items in splits.items()}

    # If validation split is missing and we're training (not CV), carve a fixed image-disjoint val slice
    # from train (fixed seed=42 so multi-seed runs vary optimization seed on the exact same split!).
    val_ratio = 0.15 if cfg.val_ratio_if_missing is None else float(cfg.val_ratio_if_missing)
    if not splits.get("val") and splits.get("train") and not cfg.use_cv and val_ratio > 0:
        tr, va = _carve_val_from_train(splits["train"], val_ratio=val_ratio, seed=42)
        splits["train"] = tr
        splits["val"] = va

    # Optional subsampling for rapid debugging / smoke tests
    if cfg.max_train_samples:
        splits["train"] = _cap_samples(splits.get("train", []), cfg.max_train_samples, seed=cfg.seed)
    if cfg.max_eval_samples:
        splits["val"] = _cap_samples(splits.get("val", []), cfg.max_eval_samples, seed=cfg.seed + 1)
        splits["test"] = _cap_samples(splits.get("test", []), cfg.max_eval_samples, seed=cfg.seed + 2)

    meta = {
        "display_name": preset.get("display_name", dataset_name),
        "resolution_note": preset.get("resolution_note", ""),
        "counting_max_range": preset.get("counting_max_range", 80),
        "citation_key": preset.get("citation_key", ""),
        "shared_only": shared_only,
    }
    return DatasetBundle(name=dataset_name, splits=splits, metadata=meta)


def make_kfold_bundles(bundle: DatasetBundle, n_folds: int = 5, seed: int = 42) -> List[DatasetBundle]:
    """Generate image-disjoint stratified-by-flood k-fold CV bundles (ideal for small datasets like AIFloodSense)."""
    all_samples = bundle.train + bundle.val + bundle.test
    if not all_samples:
        return []
    by_img: Dict[str, List[VQASample]] = defaultdict(list)
    for s in all_samples:
        by_img[s.image_id].append(s)

    img_ids = sorted(by_img.keys())
    # Stratify by whether image is flooded (fallback: uniform)
    labels: List[int] = []
    for iid in img_ids:
        lbl = 0
        for s in by_img[iid]:
            if s.shared_task == "is_flooded":
                lbl = 1 if s.answer == "yes" else 0
                break
        labels.append(lbl)

    from sklearn.model_selection import KFold, StratifiedKFold

    min_class = min(Counter(labels).values()) if labels else 0
    splitter = (
        StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        if min_class >= n_folds
        else KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    )
    folds: List[DatasetBundle] = []
    for fold_idx, (tr_idx, te_idx) in enumerate(splitter.split(img_ids, labels)):
        test_imgs = {img_ids[i] for i in te_idx}
        train_all = [s for iid in img_ids if iid not in test_imgs for s in by_img[iid]]
        test_all = [s for iid in test_imgs for s in by_img[iid]]
        tr_sub, va_sub = _carve_val_from_train(train_all, val_ratio=0.15, seed=seed + fold_idx)
        folds.append(
            DatasetBundle(
                name=f"{bundle.name}_fold{fold_idx}",
                splits={"train": tr_sub, "val": va_sub, "test": test_all},
                metadata={**bundle.metadata, "fold": fold_idx, "n_folds": n_folds},
            )
        )
    return folds


def build_integrity_report(bundle: DatasetBundle) -> Dict[str, Any]:
    """Compute data integrity, leakage audit, category balance, and counting stats."""
    split_stats: Dict[str, Any] = {}
    img_sets: Dict[str, set] = {}

    for sp in ("train", "val", "test"):
        items = bundle.splits.get(sp, [])
        imgs = {s.image_id for s in items}
        img_sets[sp] = imgs
        cats = Counter(s.category for s in items)
        shared = Counter(s.shared_task for s in items if s.shared_task)
        nums = [s.answer_num for s in items if s.is_counting and s.answer_num is not None]
        split_stats[sp] = {
            "num_qa": len(items),
            "num_unique_images": len(imgs),
            "num_unique_answers": len({s.answer for s in items}),
            "categories": dict(sorted(cats.items())),
            "shared_tasks": dict(sorted(shared.items())),
            "counting_stats": (
                {
                    "n": len(nums),
                    "min": float(np.min(nums)),
                    "median": float(np.median(nums)),
                    "mean": round(float(np.mean(nums)), 3),
                    "p95": float(np.percentile(nums, 95)),
                    "max": float(np.max(nums)),
                }
                if nums
                else None
            ),
        }

    # Check cross-split image leakage!
    leakage = {
        "train_val_overlap": len(img_sets["train"] & img_sets["val"]),
        "train_test_overlap": len(img_sets["train"] & img_sets["test"]),
        "val_test_overlap": len(img_sets["val"] & img_sets["test"]),
    }
    return {
        "dataset": bundle.name,
        "metadata": bundle.metadata,
        "splits": split_stats,
        "image_leakage": leakage,
    }
