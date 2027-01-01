"""AIFloodSense-VQA loader with auto-download (Google Drive / Kaggle) and schema auto-discovery.

Official dataset (Simantiris et al., Remote Sensing 2026, arXiv:2512.17432):
  - Google Drive file ID: 1dYl8aeSi_HbRFDbELEM8FWyg6zOdqLRp
  - Kaggle slug: cpanag/aifloodsense
  - IEEE Dataport: 10.21227/qxs5-2e20
  - VQA subset: 294 filtered images (251 train / 43 test), 5 canonical questions per image:
      1. How many buildings are present in the image?        (simple_counting, shared: total_buildings)
      2. How many buildings are flooded?                     (complex_counting, shared: flooded_buildings)
      3. Whether the image depicts a rural or urban/peri-urban region?  (environment_type)
      4. Whether the image contains visible sky?             (sky_presence)
      5. Whether the image is flooded?                       (yes_no, shared: is_flooded)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from floodvqa.schema import (
    CanonicalCategory,
    VQASample,
    infer_shared_task,
    map_canonical_category,
    normalize_answer,
    normalize_text,
)
from floodvqa.utils import ensure_dir, load_json


AIFLOODSENSE_QUESTIONS = {
    "total_buildings": (
        "How many buildings are present in the image?",
        CanonicalCategory.SIMPLE_COUNTING.value,
        "total_buildings",
    ),
    "flooded_buildings": (
        "How many buildings are flooded?",
        CanonicalCategory.COMPLEX_COUNTING.value,
        "flooded_buildings",
    ),
    "environment_type": (
        "Does the image depict a rural or urban/peri-urban region?",
        CanonicalCategory.ENVIRONMENT_TYPE.value,
        None,
    ),
    "sky_presence": (
        "Does the image contain visible sky?",
        CanonicalCategory.SKY_PRESENCE.value,
        None,
    ),
    "is_flooded": (
        "Is the image flooded?",
        CanonicalCategory.YES_NO.value,
        "is_flooded",
    ),
}


def download_aifloodsense(
    cache_dir: str | Path,
    gdrive_file_id: str = "1dYl8aeSi_HbRFDbELEM8FWyg6zOdqLRp",
    kaggle_slug: str = "cpanag/aifloodsense",
) -> Path:
    """Download and extract AIFloodSense via Google Drive (`gdown`) or Kaggle API fallback."""
    dest = ensure_dir(Path(cache_dir) / "aifloodsense")
    extracted = ensure_dir(dest / "extracted")

    # Already extracted?
    existing_imgs = list(_iter_images(extracted))
    if len(existing_imgs) >= 50:
        return extracted

    archive_path = dest / "aifloodsense.zip"
    if not archive_path.exists():
        # Try Google Drive first (no credentials required)
        try:
            import gdown

            url = f"https://drive.google.com/uc?id={gdrive_file_id}"
            print(f"[AIFloodSense] Downloading from Google Drive: {url}")
            out = gdown.download(url, str(archive_path), quiet=False, fuzzy=True)
            if out is None or not archive_path.exists() or archive_path.stat().st_size < 10_000:
                raise RuntimeError("gdown returned empty or invalid file (Drive quota limit?).")
        except Exception as g_err:
            print(f"[AIFloodSense] Google Drive download failed: {g_err}")
            if archive_path.exists():
                archive_path.unlink()
            # Try Kaggle CLI fallback
            print(f"[AIFloodSense] Trying Kaggle fallback: {kaggle_slug}")
            if shutil.which("kaggle") is None:
                raise RuntimeError(
                    "Could not auto-download AIFloodSense via Google Drive and `kaggle` CLI is missing.\n"
                    "Option 1: Download manually from https://www.kaggle.com/datasets/cpanag/aifloodsense "
                    "or https://sites.google.com/site/costaspanagiotakis/research/aifloodsense and pass LOCAL_DATASET_DIR.\n"
                    "Option 2: Configure KAGGLE_USERNAME & KAGGLE_KEY and install kaggle CLI."
                ) from g_err
            subprocess.check_call(
                ["kaggle", "datasets", "download", "-d", kaggle_slug, "-p", str(dest), "--unzip"]
            )
            if any(_iter_images(dest)):
                return dest

    print(f"[AIFloodSense] Extracting {archive_path} -> {extracted}")
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(extracted)
    return extracted


def _iter_images(root: Path):
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".tif", ".tiff", ".webp"}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in exts:
            # Skip obvious segmentation mask files
            low_parts = [part.lower() for part in p.parts]
            if any(m in low_parts for m in ("mask", "masks", "segmentation", "seg", "label", "labels")):
                continue
            if "_mask" in p.stem.lower() or "mask_" in p.stem.lower():
                continue
            yield p


def _find_image(img_ref: str, img_by_name: Dict[str, Path], img_by_stem: Dict[str, Path]) -> Optional[Path]:
    name = Path(str(img_ref).strip()).name.lower()
    stem = Path(str(img_ref).strip()).stem.lower()
    return img_by_name.get(name) or img_by_stem.get(stem)


def _match_column(cols: List[str], candidates: List[str], override: Optional[str] = None) -> Optional[str]:
    if override and override in cols:
        return override
    norm_map = {normalize_text(c).replace(" ", "_"): c for c in cols}
    for cand in candidates:
        nc = normalize_text(cand).replace(" ", "_")
        if nc in norm_map:
            return norm_map[nc]
    # Substring fallback
    for cand in candidates:
        nc = normalize_text(cand).replace(" ", "_")
        for norm_c, orig_c in norm_map.items():
            if nc in norm_c:
                return orig_c
    return None


def _read_table(path: Path) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf == ".csv":
        return pd.read_csv(path)
    if suf == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suf in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suf == ".json":
        obj = load_json(path)
        if isinstance(obj, list):
            return pd.DataFrame(obj)
        if isinstance(obj, dict):
            if all(isinstance(v, dict) for v in obj.values()):
                rows = [{"_key": k, **v} for k, v in obj.items()]
                return pd.DataFrame(rows)
            for k in ("data", "items", "annotations", "records", "vqa"):
                if k in obj and isinstance(obj[k], list):
                    return pd.DataFrame(obj[k])
    return pd.DataFrame()


def _detect_split(val: Any, img_path: Path, root: Optional[Path] = None) -> str:
    s = normalize_text(val)
    if s in {"test", "testing", "eval"}:
        return "test"
    if s in {"val", "valid", "validation", "dev"}:
        return "val"
    if s in {"train", "training"}:
        return "train"
    rel_parts = img_path.relative_to(root).parts if (root is not None and img_path.is_relative_to(root)) else img_path.parts
    for part in (p.lower() for p in rel_parts):
        if part in {"test", "testing"} or part.startswith("test_"):
            return "test"
        if part in {"val", "valid", "validation"} or part.startswith(("val_", "valid_")):
            return "val"
    return "train"


def _score_annotation_file(df: pd.DataFrame) -> int:
    if df.empty or len(df.columns) < 2:
        return 0
    low_cols = " ".join(c.lower() for c in df.columns)
    score = 0
    for kw in ("image", "file", "img", "question", "answer", "building", "flood", "sky", "rural", "urban", "env", "split", "vqa"):
        if kw in low_cols:
            score += 1
    if len(df) >= 20:
        score += 1
    return score


def inspect_directory_summary(root: Path, max_files: int = 20) -> str:
    lines = [f"Root: {root}"]
    top = sorted(p.relative_to(root) for p in root.rglob("*") if len(p.relative_to(root).parts) <= 3)
    for rel in top[:max_files]:
        lines.append(f"  - {rel}")
    if len(top) > max_files:
        lines.append(f"  ... (+{len(top) - max_files} more entries)")
    return "\n".join(lines)


def load_aifloodsense(
    cache_dir: str | Path,
    local_dir: Optional[str | Path] = None,
    gdrive_file_id: str = "1dYl8aeSi_HbRFDbELEM8FWyg6zOdqLRp",
    kaggle_slug: str = "cpanag/aifloodsense",
    column_overrides: Optional[Dict[str, str]] = None,
    dataset_name: str = "aifloodsense",
) -> Dict[str, List[VQASample]]:
    """Download/discover AIFloodSense and convert to canonical 5-question VQA samples."""
    root = Path(local_dir) if local_dir else download_aifloodsense(
        cache_dir=cache_dir,
        gdrive_file_id=gdrive_file_id,
        kaggle_slug=kaggle_slug,
    )
    if not root.exists():
        raise FileNotFoundError(f"AIFloodSense directory not found: {root}")

    img_paths = list(_iter_images(root))
    img_by_name = {p.name.lower(): p for p in img_paths}
    img_by_stem = {p.stem.lower(): p for p in img_paths}

    # Discover annotation table(s):
    # Official AIFloodSense.zip stores split CSVs separately (e.g. AIFloodSense-VQA-train.csv & AIFloodSense-VQA-test.csv).
    candidates = [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".csv", ".tsv", ".xlsx", ".xls", ".json"}
        and p.name not in {"dataset_info.json", "parsed_index.json"}
    ]
    tables: List[tuple[int, Path, pd.DataFrame]] = []
    for p in candidates:
        try:
            df = _read_table(p)
            sc = _score_annotation_file(df)
            if sc > 0:
                tables.append((sc, p, df))
        except Exception:
            continue
    tables.sort(key=lambda x: (-x[0], -len(x[2])))

    if not tables:
        raise RuntimeError(
            "Could not discover an annotation CSV/XLSX/JSON table inside AIFloodSense.\n"
            + inspect_directory_summary(root)
        )

    # Combine official split-specific VQA CSVs (train/val/test) when present
    vqa_split_tables: List[tuple[str, Path, pd.DataFrame]] = []
    for sc, p, tdf in tables:
        stem_low = p.stem.lower()
        if "vqa" in stem_low and any(tok in stem_low for tok in ("train", "test", "val", "valid")):
            if "test" in stem_low:
                sp_tag = "test"
            elif "val" in stem_low or "valid" in stem_low:
                sp_tag = "val"
            else:
                sp_tag = "train"
            tdf = tdf.copy()
            tdf.columns = [str(c) for c in tdf.columns]
            vqa_split_tables.append((sp_tag, p, tdf))

    if vqa_split_tables:
        dfs_merged: List[pd.DataFrame] = []
        used_names = []
        for sp_tag, p, tdf in sorted(vqa_split_tables, key=lambda x: x[0]):
            tdf = tdf.copy()
            tdf["__aifs_split__"] = sp_tag
            dfs_merged.append(tdf)
            used_names.append(f"{p.relative_to(root)}({sp_tag}={len(tdf)})")
        df = pd.concat(dfs_merged, ignore_index=True)
        best_path = vqa_split_tables[0][1]
        best_score = tables[0][0]
        print(f"[AIFloodSense] Discovered {len(img_paths)} images, merged official VQA splits: {', '.join(used_names)}")
    else:
        best_score, best_path, df = tables[0]
        df = df.copy()
        df.columns = [str(c) for c in df.columns]
        print(f"[AIFloodSense] Discovered {len(img_paths)} images, best annotation table: {best_path.relative_to(root)} (rows={len(df)}, score={best_score})")

    cols = [str(c) for c in df.columns]
    df.columns = cols
    print(f"[AIFloodSense] Columns: {cols}")

    ov = column_overrides or {}
    img_col = _match_column(cols, ["img_name", "image", "image_id", "image_name", "filename", "file_name", "file", "img", "id", "_key"], ov.get("image"))
    split_col = "__aifs_split__" if "__aifs_split__" in cols else _match_column(cols, ["split", "set", "subset", "fold", "vqa_split", "partition"], ov.get("split"))
    q_col = _match_column(cols, ["question", "query", "prompt"], ov.get("question"))
    a_col = _match_column(cols, ["answer", "ground_truth", "label", "response", "gt"], ov.get("answer"))
    qt_col = _match_column(cols, ["question_type", "type", "category", "task"], ov.get("question_type"))

    if img_col is None:
        raise RuntimeError(
            f"Could not detect image column in {best_path.name}. Columns: {cols}\n"
            "Pass `aifloodsense_column_overrides={'image': '<col>'}` in Cell 1."
        )

    splits: Dict[str, List[VQASample]] = {"train": [], "val": [], "test": []}

    # Case 1: Long-format QA table (image, question, answer)
    if q_col is not None and a_col is not None:
        print(f"[AIFloodSense] Parsing as LONG-FORMAT QA (image={img_col}, question={q_col}, answer={a_col})")
        extreme_count_imgs: set[str] = set()
        for idx, row in df.iterrows():
            img_p = _find_image(row[img_col], img_by_name, img_by_stem)
            if img_p is None:
                continue
            raw_a = row[a_col]
            if pd.isna(raw_a) or str(raw_a).strip() == "":
                continue
            sp = _detect_split(row[split_col] if split_col else "", img_p, root=root)
            q_str = str(row[q_col]).strip()
            rt = str(row[qt_col]) if qt_col and not pd.isna(row[qt_col]) else ""
            cat = map_canonical_category(rt, q_str, str(raw_a))
            ans_norm, is_cnt, ans_num = normalize_answer(raw_a, category=cat, question=q_str)
            if is_cnt and ans_num is not None and ans_num > 80:
                extreme_count_imgs.add(img_p.name)
            shared = infer_shared_task(q_str, cat)
            splits.setdefault(sp, []).append(
                VQASample(
                    sample_id=f"aifs_{sp}_{idx}",
                    dataset=dataset_name,
                    split=sp,
                    image_id=img_p.name,
                    question=q_str,
                    answer=ans_norm,
                    raw_answer=str(raw_a),
                    category=cat,
                    raw_question_type=rt,
                    shared_task=shared,
                    is_counting=is_cnt,
                    answer_num=ans_num,
                    image_path=str(img_p),
                )
            )
        if extreme_count_imgs:
            print(
                f"[WARNING] AIFloodSense: detected {len(extreme_count_imgs)} image(s) with building count > 80 "
                f"(not auto-dropped). Official VQA paper subset filters counts <= 80 (251 train / 43 test = 294 images)."
            )
        return splits

    # Case 2: Wide-format per-image metadata table -> generate 5 canonical VQA questions
    # Match exact official AIFloodSense-VQA-*.csv question headers first, then prevent cross-column collisions.
    total_bldg_col = _match_column(
        cols,
        [
            "How many buildings are in the image?",
            "How many buildings are present in the image?",
            "total_buildings", "num_buildings", "building_count", "buildings_count", "buildings", "n_buildings",
        ],
        ov.get("total_buildings"),
    )
    flooded_bldg_col = _match_column(
        [c for c in cols if c != total_bldg_col],
        [
            "How many buildings are flooded?",
            "How many flooded buildings are in the image?",
            "flooded_buildings", "num_flooded_buildings", "flooded_building_count", "n_flooded_buildings", "buildings_flooded", "buildings_are_flooded",
        ],
        ov.get("flooded_buildings"),
    )
    env_col = _match_column(
        [c for c in cols if c not in {total_bldg_col, flooded_bldg_col}],
        [
            "What environment is flooded?",
            "Whether the image depicts a rural or urban/peri-urban region?",
            "environment_type", "environment", "env_type", "region_type", "area_type", "rural_urban", "urban_rural", "scene",
        ],
        ov.get("environment_type"),
    )
    sky_col = _match_column(
        [c for c in cols if c not in {total_bldg_col, flooded_bldg_col, env_col}],
        [
            "Is there sky present?",
            "Whether the image contains visible sky?",
            "sky_presence", "visible_sky", "has_sky", "sky", "camera_angle",
        ],
        ov.get("sky_presence"),
    )
    # Exclude columns already claimed by other tasks so "What environment is flooded?" NEVER collides with `is_flooded`!
    used_cols = {c for c in (total_bldg_col, flooded_bldg_col, env_col, sky_col, img_col, split_col) if c is not None}
    remaining_for_flooded = [c for c in cols if c not in used_cols]
    is_flooded_col = _match_column(
        remaining_for_flooded,
        [
            "Is the image flooded?",
            "Whether the image is flooded?",
            "is_flooded", "image_flooded", "flood_presence", "flood_status", "flooded",
        ],
        ov.get("is_flooded"),
    )
    col_map = {
        "total_buildings": total_bldg_col,
        "flooded_buildings": flooded_bldg_col,
        "environment_type": env_col,
        "sky_presence": sky_col,
        "is_flooded": is_flooded_col,
    }
    print(f"[AIFloodSense] Parsing as WIDE-FORMAT metadata -> 5 canonical VQA questions. Mapping: {col_map}")

    if all(v is None for v in col_map.values()):
        raise RuntimeError(
            f"Could not match any VQA attribute columns in {best_path.name}. Columns: {cols}\n"
            "Available candidate tables:\n"
            + "\n".join(f"  - {p.relative_to(root)}: {list(tdf.columns)}" for _, p, tdf in tables[:5])
            + "\nSpecify `aifloodsense_column_overrides` in Cell 1."
        )

    extreme_count_imgs: set[str] = set()
    for idx, row in df.iterrows():
        img_p = _find_image(row[img_col], img_by_name, img_by_stem)
        if img_p is None:
            continue
        sp = _detect_split(row[split_col] if split_col else "", img_p, root=root)
        for key, col_name in col_map.items():
            if col_name is None:
                continue
            raw_val = row[col_name]
            if pd.isna(raw_val) or str(raw_val).strip() == "":
                continue
            # Special normalization for camera_angle -> sky_presence if mapped
            if key == "sky_presence" and "camera" in col_name.lower():
                low = normalize_text(raw_val)
                if "absence" in low or "no sky" in low or "nadir" in low:
                    raw_val = "no"
                elif "presence" in low or "sky" in low or "oblique" in low:
                    raw_val = "yes"
            default_q, cat, shared = AIFLOODSENSE_QUESTIONS[key]
            # Preserve exact official AIFloodSense-VQA-*.csv question headers verbatim when column is a question
            q_text = col_name.strip() if col_name.strip().endswith("?") else default_q
            ans_norm, is_cnt, ans_num = normalize_answer(raw_val, category=cat, question=q_text)
            # Track extreme building counts (>80) so paper users know if filtering matches AIFloodSense Table 8
            if is_cnt and ans_num is not None and ans_num > 80:
                extreme_count_imgs.add(img_p.name)
            splits.setdefault(sp, []).append(
                VQASample(
                    sample_id=f"aifs_{sp}_{idx}_{key}",
                    dataset=dataset_name,
                    split=sp,
                    image_id=img_p.name,
                    question=q_text,
                    answer=ans_norm,
                    raw_answer=str(raw_val),
                    category=cat,
                    raw_question_type=key,
                    shared_task=shared,
                    is_counting=is_cnt,
                    answer_num=ans_num,
                    image_path=str(img_p),
                    meta={"source_table": best_path.name},
                )
            )
    if extreme_count_imgs:
        print(
            f"[WARNING] AIFloodSense: detected {len(extreme_count_imgs)} image(s) with building count > 80 "
            f"(not auto-dropped). Official VQA paper subset filters counts <= 80 (251 train / 43 test = 294 images)."
        )
    return splits
