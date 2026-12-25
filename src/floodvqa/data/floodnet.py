"""FloodNet-VQA adapters:
1. `ljx620/FloodNet-VQA` (PUBLIC HF WebDataset, 334 MB, 9,537 QA pairs, full train/val/test GT, 224x224)
2. `FrancescoCiccone/FloodNet_VQA` (HF Parquet, gated:auto, 7,355 QA pairs, requires HF_TOKEN)
3. Local FloodNet-VQA V2.0 (official BinaLab Dropbox) or Track-2/DatasetNinja JSON (`ann/*.JPG.json`)
"""

from __future__ import annotations

import ast
import io
import json
import os
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from tqdm import tqdm

from floodvqa.schema import (
    VQASample,
    infer_shared_task,
    map_canonical_category,
    normalize_answer,
    strip_vlm_prompt_wrapper,
)
from floodvqa.utils import ensure_dir, load_json, save_json


def _make_sample(
    dataset: str,
    split: str,
    sample_id: str,
    image_id: str,
    question: str,
    raw_answer: str,
    raw_question_type: str,
    image_path: Optional[str] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> VQASample:
    q_clean = strip_vlm_prompt_wrapper(question)
    category = map_canonical_category(raw_question_type, q_clean, raw_answer)
    ans_norm, is_cnt, ans_num = normalize_answer(raw_answer, category=category, question=q_clean)
    shared = infer_shared_task(q_clean, category)
    return VQASample(
        sample_id=sample_id,
        dataset=dataset,
        split=split,
        image_id=str(image_id),
        question=q_clean,
        answer=ans_norm,
        raw_answer=str(raw_answer),
        category=category,
        raw_question_type=str(raw_question_type or ""),
        shared_task=shared,
        is_counting=is_cnt,
        answer_num=ans_num,
        image_path=image_path,
        meta=meta or {},
    )


def load_floodnet_ljx620(
    cache_dir: str | Path,
    hf_repo: str = "ljx620/FloodNet-VQA",
    dataset_name: str = "floodnet",
) -> Dict[str, List[VQASample]]:
    """Download & unpack `ljx620/FloodNet-VQA` WebDataset shards into a clean local cache.

    Verified schema (public, no login required):
      - train: 5,898 QA pairs across 6 tar shards
      - valid: 1,806 QA pairs across 2 tar shards
      - test : 1,833 QA pairs across 2 tar shards
      Each tar item contains `<key>.0.img` (224x224 JPEG) and `<key>.json`:
        {"conversations": [{"from":"user","value":"..."}, {"from":"gpt","value":"..."}],
         "meta": {"image_id", "question_id", "question_type", "source", "split", "wh"}}
    """
    from huggingface_hub import snapshot_download

    root = ensure_dir(Path(cache_dir) / "floodnet")
    index_file = root / "parsed_index.json"
    img_root = ensure_dir(root / "images")

    if not index_file.exists():
        raw_dir = ensure_dir(root / "raw")
        print(f"[FloodNet-HF] Downloading {hf_repo} (~334 MB) -> {raw_dir}")
        snapshot_download(
            repo_id=hf_repo,
            repo_type="dataset",
            local_dir=str(raw_dir),
            allow_patterns=["manifest.json", "train/*.tar", "valid/*.tar", "test/*.tar"],
        )
        manifest = load_json(raw_dir / "manifest.json")
        split_map = {"train": "train", "valid": "val", "test": "test"}
        records: List[Dict[str, Any]] = []

        for raw_split, info in manifest.get("splits", {}).items():
            norm_split = split_map.get(raw_split, raw_split)
            shard_files = info.get("shard_files", [])
            for shard_rel in tqdm(shard_files, desc=f"Unpacking {hf_repo} [{norm_split}]"):
                shard_path = raw_dir / shard_rel
                if not shard_path.exists():
                    raise FileNotFoundError(f"Missing shard: {shard_path}")
                with tarfile.open(shard_path, "r") as tf:
                    members_by_key: Dict[str, Dict[str, Any]] = {}
                    for m in tf.getmembers():
                        if not m.isfile():
                            continue
                        name = Path(m.name).name
                        if name.endswith(".0.img"):
                            key = name[: -len(".0.img")]
                            members_by_key.setdefault(key, {})["img"] = m
                        elif name.endswith(".json"):
                            key = name[: -len(".json")]
                            members_by_key.setdefault(key, {})["json"] = m

                    for key, pair in members_by_key.items():
                        if "img" not in pair or "json" not in pair:
                            continue
                        meta_obj = json.loads(tf.extractfile(pair["json"]).read().decode("utf-8"))
                        meta = meta_obj.get("meta", {})
                        convs = meta_obj.get("conversations", [])
                        user_q = next((c["value"] for c in convs if c.get("from") in ("user", "human")), "")
                        gpt_a = next((c["value"] for c in convs if c.get("from") in ("gpt", "assistant")), "")

                        image_id = str(meta.get("image_id") or f"{key}.jpg")
                        safe_name = Path(image_id).name
                        out_img = img_root / norm_split / safe_name
                        if not out_img.exists():
                            ensure_dir(out_img.parent)
                            img_bytes = tf.extractfile(pair["img"]).read()
                            out_img.write_bytes(img_bytes)

                        records.append(
                            {
                                "sample_id": f"{norm_split}_{key}",
                                "split": norm_split,
                                "image_id": safe_name,
                                "image_path": str(out_img),
                                "question": user_q,
                                "raw_answer": gpt_a,
                                "raw_question_type": str(meta.get("question_type", "")),
                                "meta": {
                                    "question_id": meta.get("question_id"),
                                    "source": meta.get("source"),
                                    "wh": meta.get("wh"),
                                    "resolution_warning": "224x224_resized",
                                },
                            }
                        )
        save_json(records, index_file, indent=0)
        print(f"[FloodNet-HF] Cached {len(records)} QA pairs -> {index_file}")
    else:
        records = load_json(index_file)

    splits: Dict[str, List[VQASample]] = {"train": [], "val": [], "test": []}
    for rec in records:
        sp = rec["split"]
        splits.setdefault(sp, []).append(
            _make_sample(
                dataset=dataset_name,
                split=sp,
                sample_id=rec["sample_id"],
                image_id=rec["image_id"],
                question=rec["question"],
                raw_answer=rec["raw_answer"],
                raw_question_type=rec["raw_question_type"],
                image_path=rec["image_path"],
                meta=rec.get("meta", {}),
            )
        )
    return splits


def load_floodnet_ciccone(
    cache_dir: str | Path,
    hf_repo: str = "FrancescoCiccone/FloodNet_VQA",
    dataset_name: str = "floodnet_ciccone_hf",
) -> Dict[str, List[VQASample]]:
    """Load gated:auto Parquet dataset `FrancescoCiccone/FloodNet_VQA` (requires HF_TOKEN)."""
    from datasets import load_dataset

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    root = ensure_dir(Path(cache_dir) / "floodnet_ciccone_hf" / "images")
    ds = load_dataset(hf_repo, token=token)
    split_map = {"train": "train", "validation": "val", "val": "val", "test": "test"}
    splits: Dict[str, List[VQASample]] = {"train": [], "val": [], "test": []}

    for raw_sp, hf_sp in ds.items():
        norm_sp = split_map.get(raw_sp, raw_sp)
        for idx, row in enumerate(tqdm(hf_sp, desc=f"Loading {hf_repo} [{norm_sp}]")):
            image_id = str(row.get("image_id") or f"{norm_sp}_{idx}.jpg")
            safe_name = Path(image_id).name
            if not Path(safe_name).suffix:
                safe_name += ".jpg"
            out_img = root / norm_sp / safe_name
            if not out_img.exists():
                ensure_dir(out_img.parent)
                im = row["image"]
                if isinstance(im, Image.Image):
                    im.convert("RGB").save(out_img, format="JPEG", quality=95)
            splits.setdefault(norm_sp, []).append(
                _make_sample(
                    dataset=dataset_name,
                    split=norm_sp,
                    sample_id=f"{norm_sp}_{idx}",
                    image_id=safe_name,
                    question=str(row.get("question", "")),
                    raw_answer=str(row.get("answer", "")),
                    raw_question_type=str(row.get("question_type", "")),
                    image_path=str(out_img),
                )
            )
    return splits


def _index_images(root: Path) -> Dict[str, Path]:
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".tif", ".tiff"}
    mapping: Dict[str, Path] = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in exts:
            mapping[p.name.lower()] = p
            mapping[p.stem.lower()] = p
    return mapping


def _parse_generic_floodnet_json(path: Path) -> List[Dict[str, Any]]:
    data = load_json(path)
    items: List[Dict[str, Any]] = []
    if isinstance(data, dict):
        # DatasetNinja / Supervisely per-image annotation JSON (`tags`)
        if "tags" in data and isinstance(data["tags"], list):
            img_name = path.name.replace(".json", "")
            for tag in data["tags"]:
                raw_val = tag.get("value", "")
                try:
                    parsed = ast.literal_eval(raw_val) if isinstance(raw_val, str) else raw_val
                except Exception:
                    continue
                if isinstance(parsed, dict):
                    items.append(
                        {
                            "image_id": img_name,
                            "question": parsed.get("Question") or parsed.get("question") or "",
                            "raw_answer": parsed.get("Ground_Truth") or parsed.get("ground_truth") or parsed.get("answer"),
                            "raw_question_type": parsed.get("Question_Type") or parsed.get("question_type") or "",
                            "question_id": parsed.get("Question_ID") or parsed.get("question_id"),
                        }
                    )
            return items
        # Official BinaLab dict format: {"0": {"Image_ID": ..., "Question": ..., "Ground_Truth": ...}}
        for k, v in data.items():
            if isinstance(v, dict):
                v = {**v, "_key": k}
                items.append(
                    {
                        "image_id": str(v.get("Image_ID") or v.get("image_id") or v.get("image") or ""),
                        "question": str(v.get("Question") or v.get("question") or ""),
                        "raw_answer": v.get("Ground_Truth") if "Ground_Truth" in v else v.get("ground_truth", v.get("answer")),
                        "raw_question_type": str(v.get("Question_Type") or v.get("question_type") or v.get("Question Type") or ""),
                        "question_id": v.get("Question_ID") or v.get("question_id") or k,
                    }
                )
        return items

    if isinstance(data, list):
        for idx, v in enumerate(data):
            if isinstance(v, dict):
                items.append(
                    {
                        "image_id": str(v.get("Image_ID") or v.get("image_id") or v.get("image") or ""),
                        "question": str(v.get("Question") or v.get("question") or ""),
                        "raw_answer": v.get("Ground_Truth") if "Ground_Truth" in v else v.get("ground_truth", v.get("answer")),
                        "raw_question_type": str(v.get("Question_Type") or v.get("question_type") or v.get("Question Type") or ""),
                        "question_id": v.get("Question_ID") or v.get("question_id") or idx,
                    }
                )
    return items


def _detect_split_from_path(p: Path, root: Optional[Path] = None) -> str:
    rel_parts = p.relative_to(root).parts if (root is not None and p.is_relative_to(root)) else p.parts
    low_parts = [part.lower() for part in rel_parts]
    for part in low_parts:
        if part in {"val", "valid", "validation", "val_image", "valid_image"} or part.startswith(("val_", "valid_", "validation_")):
            return "val"
        if part in {"test", "testing", "test_image"} or part.startswith(("test_", "testing_")):
            return "test"
        if part in {"train", "training", "train_image"} or part.startswith(("train_", "training_")):
            return "train"
    return "train"


def load_floodnet_local(
    local_dir: str | Path,
    dataset_name: str = "floodnet",
) -> Dict[str, List[VQASample]]:
    """Load official BinaLab FloodNet-VQA (V1/V2/Track-2) or DatasetNinja folders."""
    root = Path(local_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"Local FloodNet directory not found: {root}\n"
            "Download FloodNet-VQA V2.0 from https://github.com/BinaLab/FloodNet-VQA "
            "or use DATASET_NAME='floodnet_hf' for instant auto-download."
        )

    img_index = _index_images(root)
    json_files = [p for p in root.rglob("*.json") if p.name not in {"meta.json", "dataset_info.json", "parsed_index.json"}]
    if not json_files:
        raise FileNotFoundError(f"No annotation JSON files found under {root}")

    splits: Dict[str, List[VQASample]] = {"train": [], "val": [], "test": []}
    missing_gt_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    total_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for jf in tqdm(json_files, desc=f"Parsing {dataset_name}"):
        sp = _detect_split_from_path(jf, root=root)
        rows = _parse_generic_floodnet_json(jf)
        for idx, r in enumerate(rows):
            img_id = r["image_id"]
            img_path = img_index.get(Path(img_id).name.lower()) or img_index.get(Path(img_id).stem.lower())
            if img_path is None:
                continue
            raw_ans = r.get("raw_answer")
            total_counts[sp] = total_counts.get(sp, 0) + 1
            if raw_ans is None or str(raw_ans).strip() == "":
                missing_gt_counts[sp] = missing_gt_counts.get(sp, 0) + 1
                continue
            splits.setdefault(sp, []).append(
                _make_sample(
                    dataset=dataset_name,
                    split=sp,
                    sample_id=f"{sp}_{jf.stem}_{r.get('question_id', idx)}",
                    image_id=Path(img_id).name,
                    question=r["question"],
                    raw_answer=str(raw_ans),
                    raw_question_type=r["raw_question_type"],
                    image_path=str(img_path),
                )
            )

    for sp, n_miss in missing_gt_counts.items():
        if n_miss > 0:
            print(
                f"[WARNING] {dataset_name} split='{sp}': {n_miss}/{total_counts.get(sp, 0)} "
                "annotations are missing Ground_Truth answers and were skipped! "
                "(Common on EarthVision 2021 Track-2 / takara-ai public valid/test splits.)"
            )
    return splits
