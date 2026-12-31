"""RescueNet-VQA loader with official Dropbox download, stream-resize & Drive cache.

Official dataset (Sarkar & Rahnemoonfar, IEEE IGARSS 2023, doi:10.1109/IGARSS52108.2023.10281747):
  - Official repo   : https://github.com/BinaLab/RescueNet-VQA
  - Official Dropbox: ~23.68 GB streaming zip (raw 4000x3000 DJI Mavic Pro UAV images + `data/` JSONs)
  - Verified schema (`data/test_annotations.json` & `data/label_to_class.json`):
      * 25 canonical classes including BINNED counts:
        `"0", "1", "2", "3", "4", "5-10", "10+"`,
        `"Covered in Debris", "Flooded", "Undamaged"`,
        `"No Damage", "Superficial Damage", "Minor Damage", "Medium Damage", "Major Damage", "Total Destruction"`,
        `"high", "low", "yes", "no"`, and 5 `"no <damage> buildings/houses"` positional classes.
      * Each JSON record: `{"Image_ID": 10779, "Question": "...", "Ground_Truth": "3", "Question_Type": "Simple_Counting", "Token": [...]}`.
      * Because counts are binned ranges (`"5-10"`, `"10+"`), ALL RescueNet-VQA samples are evaluated as
        exact 25-way classification (`is_counting=False, answer_num=None`) to match the official IGARSS 2023
        protocol and avoid corrupting `"5-10"` -> `5` or `"10+"` -> `10`.

T4 Colab storage optimization:
  - Streams each referenced image out of the raw zip in RAM, resizes max-side to `prepack_size=448` JPEG (q=92)
    without ever dumping 23 GB of uncompressed 4000x3000 images to disk (~300-450 MB final footprint!).
  - Auto-checks & auto-saves `rescuenet_448.zip` in Google Drive
    (`/content/drive/MyDrive/efficient_vqa_flood/data_cache/rescuenet_448.zip`) so subsequent runtimes unpack in ~3s.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import struct
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from tqdm import tqdm

from floodvqa.schema import (
    VQASample,
    map_canonical_category,
    strip_vlm_prompt_wrapper,
)
from floodvqa.utils import ensure_dir, load_json, save_json

DEFAULT_RESCUENET_DROPBOX_URL = (
    "https://www.dropbox.com/scl/fo/osx9fyprmvtkfxtfoa12z/AOuJNVRaJcpTK9qTYTqhyiI"
    "?rlkey=7x7flv440wyzq74pmz923w4j7&st=q0ef8zby&dl=1"
)
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".tif", ".tiff", ".webp"}
_SKIP_JSON_NAMES = {
    "token_to_word.json",
    "word_to_token.json",
    "label_to_class.json",
    "class_to_label.json",
    "parsed_index.json",
    "dataset_info.json",
    "manifest.json",
}
_DRIVE_CACHE_CANDIDATES = (
    "/content/drive/MyDrive/efficient_vqa_flood/data_cache/rescuenet_448.zip",
    "/content/drive/MyDrive/efficient_vqa_flood/rescuenet_448.zip",
)


def _normalize_rescuenet_answer(raw_answer: Any) -> str:
    """Normalize RescueNet-VQA answer WITHOUT corrupting binned counts (`5-10`, `10+`)."""
    s = str(raw_answer if raw_answer is not None else "").strip().lower()
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    s = re.sub(r"\s+", " ", s).strip(" .")
    # Preserve exact range bins like "5-10" and "10+"
    s = re.sub(r"^(\d+)\s*-\s*(\d+)$", r"\1-\2", s)
    s = re.sub(r"^(\d+)\s*\+$", r"\1+", s)
    if s in {"y", "yes"}:
        return "yes"
    if s in {"n", "no"}:
        return "no"
    return s


def _detect_split_from_name(name: str) -> Optional[str]:
    low = Path(name).name.lower()
    if low in _SKIP_JSON_NAMES or low.startswith("._"):
        return None
    if "train" in low:
        return "train"
    if "valid" in low or re.search(r"(^|[_\-/])val([_\-\.]|$)", low):
        return "val"
    if "test" in low:
        return "test"
    return None


def _extract_records_from_obj(obj: Any) -> List[Dict[str, Any]]:
    if isinstance(obj, list):
        return [r for r in obj if isinstance(r, dict)]
    if isinstance(obj, dict):
        for key in ("annotations", "data", "items", "records", "questions", "vqa"):
            if key in obj and isinstance(obj[key], list):
                return [r for r in obj[key] if isinstance(r, dict)]
        # Dict keyed by sample id
        if obj and all(isinstance(v, dict) for v in obj.values()):
            return list(obj.values())
    return []


def _parse_annotation_rows(rows: List[Dict[str, Any]], split: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        img_ref = (
            row.get("Image_ID")
            if row.get("Image_ID") is not None
            else row.get("image_id")
            if row.get("image_id") is not None
            else row.get("img_id", row.get("image"))
        )
        question = row.get("Question") if row.get("Question") is not None else row.get("question", "")
        raw_ans = (
            row.get("Ground_Truth")
            if row.get("Ground_Truth") is not None
            else row.get("ground_truth")
            if row.get("ground_truth") is not None
            else row.get("Answer", row.get("answer"))
        )
        raw_qtype = (
            row.get("Question_Type")
            if row.get("Question_Type") is not None
            else row.get("question_type")
            if row.get("question_type") is not None
            else row.get("Category", row.get("category", ""))
        )
        if img_ref is None or not str(question).strip() or raw_ans is None or str(raw_ans).strip() == "":
            continue
        img_stem = Path(str(img_ref).strip()).stem
        out.append(
            {
                "sample_id": f"rn_{split}_{idx}_{img_stem}",
                "split": split,
                "image_ref": str(img_ref).strip(),
                "image_stem": img_stem,
                "question": strip_vlm_prompt_wrapper(str(question)),
                "raw_answer": str(raw_ans).strip(),
                "raw_question_type": str(raw_qtype or "").strip(),
                "question_id": row.get("Question_ID", row.get("question_id", idx)),
            }
        )
    return out


def _collect_json_splits_from_zip(zf: zipfile.ZipFile) -> Dict[str, List[Dict[str, Any]]]:
    """Read train/val/test annotation JSONs from a zip archive (including nested `data.zip`!)."""
    found: Dict[str, List[Dict[str, Any]]] = {}

    def _scan(z: zipfile.ZipFile, prefix: str = "") -> None:
        names = z.namelist()
        # Priority: loose annotation JSONs
        for name in names:
            if "__MACOSX" in name or name.endswith("/"):
                continue
            low = name.lower()
            if not low.endswith(".json"):
                continue
            sp = _detect_split_from_name(name)
            if sp is None:
                continue
            if sp in found and len(found[sp]) > 0:
                continue
            try:
                obj = json.loads(z.read(name).decode("utf-8"))
                rows = _extract_records_from_obj(obj)
                parsed = _parse_annotation_rows(rows, sp)
                if parsed:
                    print(f"[RescueNet-VQA] Found {sp} annotations: {prefix}{name} ({len(parsed)} QA)")
                    found[sp] = parsed
            except Exception as e:
                print(f"[RescueNet-VQA] Skipping unreadable JSON {prefix}{name}: {e}")

        # Fallback: inspect nested `data.zip` if any split is still missing
        if not all(sp in found for sp in ("train", "val", "test")):
            for name in names:
                if "__MACOSX" in name:
                    continue
                if Path(name).name.lower() == "data.zip":
                    try:
                        nested_bytes = z.read(name)
                        if len(nested_bytes) > 64:
                            with zipfile.ZipFile(io.BytesIO(nested_bytes), "r") as nz:
                                _scan(nz, prefix=f"{prefix}{name}::")
                    except Exception as e:
                        print(f"[RescueNet-VQA] Could not inspect nested {name}: {e}")

    _scan(zf)
    return found


def _download_file(url: str, dest: Path, chunk_size: int = 8 * 1024 * 1024) -> Path:
    ensure_dir(dest.parent)
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total_hdr = resp.headers.get("Content-Length")
        total = int(total_hdr) if total_hdr and total_hdr.isdigit() else None
        if total:
            print(f"[RescueNet-VQA] Downloading ~{total / (1024**3):.2f} GB -> {dest}")
        else:
            print(f"[RescueNet-VQA] Downloading archive -> {dest}")
        with part.open("wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, unit_divisor=1024, desc="RescueNet-VQA raw zip"
        ) as pbar:
            while True:
                buf = resp.read(chunk_size)
                if not buf:
                    break
                f.write(buf)
                pbar.update(len(buf))
    os.replace(part, dest)
    return dest


def _save_resized_rgb(img_bytes_or_path: Any, out_path: Path, max_side: int = 448) -> bool:
    if out_path.exists():
        return True
    ensure_dir(out_path.parent)
    try:
        src = io.BytesIO(img_bytes_or_path) if isinstance(img_bytes_or_path, (bytes, bytearray)) else img_bytes_or_path
        with Image.open(src) as im:
            rgb = im.convert("RGB")
            if max_side > 0 and max(rgb.size) > max_side:
                rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            rgb.save(out_path, format="JPEG", quality=92, optimize=True)
        return True
    except Exception as e:
        print(f"[RescueNet-VQA] WARN: failed to decode/save {out_path.name}: {e}")
        return False


def _pack_drive_cache(root: Path, cache_zip: Path) -> None:
    """Atomically zip `parsed_index.json` + `images/` to Drive cache for 3s future startups."""
    ensure_dir(cache_zip.parent)
    tmp_zip = cache_zip.with_suffix(".zip.tmp")
    print(f"[RescueNet-VQA] Packing compact cache -> {cache_zip}")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(root / "parsed_index.json", arcname="parsed_index.json")
        for p in sorted((root / "images").rglob("*.jpg")):
            zf.write(p, arcname=p.relative_to(root).as_posix())
    os.replace(tmp_zip, cache_zip)
    print(f"[RescueNet-VQA] Cached compact archive ({cache_zip.stat().st_size / (1024**2):.1f} MB)")


def _extract_prepacked_zip(zip_path: Path, root: Path) -> bool:
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            if "parsed_index.json" not in zf.namelist():
                return False
            print(f"[RescueNet-VQA] Fast-extracting prepacked cache: {zip_path} -> {root}")
            zf.extractall(root)
        # Rebase stored relative image paths if needed
        idx_file = root / "parsed_index.json"
        recs = load_json(idx_file)
        for r in recs:
            rel = r.get("rel_image_path")
            if rel:
                r["image_path"] = str(root / rel)
        save_json(recs, idx_file, indent=0)
        return True
    except Exception as e:
        print(f"[RescueNet-VQA] Prepacked cache extract failed ({zip_path}): {e}")
        return False


class _ZipSubFile:
    """Zero-copy seekable view over a ZIP_STORED nested archive inside a raw zip file."""

    def __init__(self, fp, offset: int, size: int):
        self._fp = fp
        self._offset = offset
        self._size = size
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self._size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self._pos = max(0, min(self._size, new_pos))
        return self._pos

    def read(self, n: int = -1) -> bytes:
        rem = self._size - self._pos
        if rem <= 0:
            return b""
        to_read = rem if (n is None or n < 0) else min(n, rem)
        self._fp.seek(self._offset + self._pos)
        data = self._fp.read(to_read)
        self._pos += len(data)
        return data


def _is_ignored_image_path(path_str: str) -> bool:
    if "__MACOSX" in path_str or path_str.endswith("/"):
        return True
    p = Path(path_str)
    low_parts = [part.lower() for part in p.parts]
    if any(k in low_parts for k in ("mask", "masks", "label", "labels", "segmentation", "seg", "color_mask", "lab")):
        return True
    low_stem = p.stem.lower()
    if any(tok in low_stem for tok in ("_mask", "mask_", "_lab", "color_mask", "_seg")):
        return True
    return False


def _index_zip_images(z: zipfile.ZipFile) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Map lowercase basename, exact stem, and leading numeric ID -> member name."""
    by_name: Dict[str, str] = {}
    by_stem: Dict[str, str] = {}
    for m in z.namelist():
        if _is_ignored_image_path(m):
            continue
        p = Path(m)
        if p.suffix not in _IMG_EXTS:
            continue
        by_name.setdefault(p.name.lower(), m)
        stem_l = p.stem.lower()
        by_stem.setdefault(stem_l, m)
        num_m = re.match(r"^(\d+)(?:[_\-].*)?$", stem_l)
        if num_m:
            by_stem.setdefault(num_m.group(1), m)
        # Official RescueNet-VQA filenames use a prefix: `Images/michael_10779.JPG` while JSON Image_ID is `10779`
        tail_m = re.search(r"(?:^|[_\-])(\d+)$", stem_l)
        if tail_m:
            by_stem.setdefault(tail_m.group(1), m)
        # Fallback if both prefix and suffix exist (e.g. `michael_10779_orig.JPG`)
        nums = re.findall(r"\d+", stem_l)
        if len(nums) == 1:
            by_stem.setdefault(nums[0], m)
    return by_name, by_stem


def _lookup_image_member(ref: str, stem: str, by_name: Dict[str, str], by_stem: Dict[str, str]) -> Optional[str]:
    return by_name.get(Path(ref).name.lower()) or by_stem.get(stem.lower())


def _build_from_raw_zip(raw_zip: Path, root: Path, prepack_size: int = 448) -> List[Dict[str, Any]]:
    img_root = ensure_dir(root / "images")
    with zipfile.ZipFile(raw_zip, "r") as zf:
        split_rows = _collect_json_splits_from_zip(zf)
        if not split_rows.get("train") or not split_rows.get("test"):
            raise RuntimeError(
                f"RescueNet-VQA zip {raw_zip} missing train/test annotation JSONs. Found splits: {sorted(split_rows.keys())}"
            )

        # Build needed (split, stem) -> ref list
        needed_by_split: Dict[str, Dict[str, str]] = {}
        total_needed = 0
        for sp in ("train", "val", "test"):
            rows = split_rows.get(sp, [])
            if not rows:
                continue
            uniq: Dict[str, str] = {}
            for r in rows:
                uniq.setdefault(r["image_stem"], r["image_ref"])
            needed_by_split[sp] = uniq
            total_needed += len(uniq)

        saved_paths: Dict[Tuple[str, str], str] = {}

        # Pass 1: Direct images inside outer zip
        by_name, by_stem = _index_zip_images(zf)
        if by_stem:
            for sp, uniq in needed_by_split.items():
                for stem, ref in tqdm(uniq.items(), desc=f"Resize RescueNet [{sp}] -> {prepack_size}px"):
                    member = _lookup_image_member(ref, stem, by_name, by_stem)
                    if member is None:
                        continue
                    out_path = img_root / sp / f"{stem}.jpg"
                    if _save_resized_rgb(zf.read(member), out_path, max_side=prepack_size):
                        saved_paths[(sp, stem)] = str(out_path)

        # Pass 2: Nested image zip archives (e.g. Images/train.zip, Images.zip, RescueNet.zip)
        if len(saved_paths) < total_needed:
            nested_zips = [
                zi for zi in zf.infolist()
                if not zi.is_dir()
                and "__MACOSX" not in zi.filename
                and zi.filename.lower().endswith(".zip")
                and Path(zi.filename).name.lower() != "data.zip"
                and not any(k in zi.filename.lower() for k in ("mask", "label", "seg"))
                and zi.file_size > 1024
            ]
            if nested_zips:
                print(
                    f"[RescueNet-VQA] Scanning {len(nested_zips)} nested archive(s): "
                    f"{[(zi.filename, round(zi.file_size / (1024**2), 1)) for zi in nested_zips[:10]]}"
                )
            with raw_zip.open("rb") as raw_fp:
                for zi in nested_zips:
                    if len(saved_paths) >= total_needed:
                        break
                    tmp_nested: Optional[Path] = None
                    try:
                        if zi.compress_type == zipfile.ZIP_STORED and zi.file_size == zi.compress_size:
                            raw_fp.seek(zi.header_offset + 26)
                            fnlen, exlen = struct.unpack("<HH", raw_fp.read(4))
                            data_offset = zi.header_offset + 30 + fnlen + exlen
                            sub_src = _ZipSubFile(raw_fp, data_offset, zi.file_size)
                            nz_ctx = zipfile.ZipFile(sub_src, "r")
                        else:
                            tmp_nested = root / "_tmp_nested_imgs.zip"
                            with zf.open(zi, "r") as src_f, tmp_nested.open("wb") as dst_f:
                                shutil.copyfileobj(src_f, dst_f, length=16 * 1024 * 1024)
                            nz_ctx = zipfile.ZipFile(tmp_nested, "r")

                        with nz_ctx as nz:
                            n_by_name, n_by_stem = _index_zip_images(nz)
                            print(f"[RescueNet-VQA] Nested {zi.filename}: indexed {len(n_by_name)} image(s)")
                            for sp, uniq in needed_by_split.items():
                                rem_items = [(st, rf) for st, rf in uniq.items() if (sp, st) not in saved_paths]
                                if not rem_items:
                                    continue
                                hits = [
                                    (st, _lookup_image_member(rf, st, n_by_name, n_by_stem))
                                    for st, rf in rem_items
                                ]
                                hits = [(st, mb) for st, mb in hits if mb is not None]
                                if not hits:
                                    continue
                                for st, mb in tqdm(hits, desc=f"Resize {Path(zi.filename).name} [{sp}] -> {prepack_size}px"):
                                    out_path = img_root / sp / f"{st}.jpg"
                                    if _save_resized_rgb(nz.read(mb), out_path, max_side=prepack_size):
                                        saved_paths[(sp, st)] = str(out_path)
                    except Exception as e:
                        print(f"[RescueNet-VQA] WARN: failed reading nested archive {zi.filename}: {e}")
                    finally:
                        if tmp_nested is not None and tmp_nested.exists():
                            try:
                                tmp_nested.unlink()
                            except Exception:
                                pass

        if not saved_paths:
            sample_entries = [(zi.filename, round(zi.file_size / (1024**2), 2)) for zi in zf.infolist()[:30]]
            raise RuntimeError(
                f"RescueNet-VQA matched 0/{total_needed} images in {raw_zip}!\n"
                f"First 30 zip entries (name, MB): {sample_entries}"
            )

        records: List[Dict[str, Any]] = []
        missing_imgs = set()
        for sp in ("train", "val", "test"):
            for r in split_rows.get(sp, []):
                key = (sp, r["image_stem"])
                img_p = saved_paths.get(key)
                if img_p is None:
                    missing_imgs.add((sp, r["image_ref"]))
                    continue
                rel = Path(img_p).relative_to(root).as_posix()
                records.append(
                    {
                        "sample_id": r["sample_id"],
                        "split": sp,
                        "image_id": f"{r['image_stem']}.jpg",
                        "image_path": img_p,
                        "rel_image_path": rel,
                        "question": r["question"],
                        "raw_answer": r["raw_answer"],
                        "raw_question_type": r["raw_question_type"],
                        "meta": {"question_id": r["question_id"], "prepack_max_side": prepack_size},
                    }
                )
        if missing_imgs:
            print(f"[RescueNet-VQA] WARN: {len(missing_imgs)} referenced image(s) missing from zip (sample: {sorted(missing_imgs)[:5]})")
    if not records:
        raise RuntimeError(f"RescueNet-VQA parsed 0 QA records from {raw_zip}!")
    save_json(records, root / "parsed_index.json", indent=0)
    return records


def _build_from_local_dir(src_dir: Path, root: Path, prepack_size: int = 448) -> List[Dict[str, Any]]:
    # Case 1: Already parsed
    idx_file = src_dir / "parsed_index.json"
    if idx_file.exists():
        recs = load_json(idx_file)
        for r in recs:
            if not Path(r.get("image_path", "")).exists() and r.get("rel_image_path"):
                r["image_path"] = str(src_dir / r["rel_image_path"])
        return recs

    # Case 2: Single zip file passed directly
    if src_dir.is_file() and src_dir.suffix.lower() == ".zip":
        if _extract_prepacked_zip(src_dir, root):
            return load_json(root / "parsed_index.json")
        return _build_from_raw_zip(src_dir, root, prepack_size=prepack_size)

    # Case 3: Loose extracted directory (`data/*.json` + `Images/`)
    split_rows: Dict[str, List[Dict[str, Any]]] = {}
    for jp in sorted(src_dir.rglob("*.json")):
        if jp.name.lower() in _SKIP_JSON_NAMES:
            continue
        sp = _detect_split_from_name(str(jp))
        if sp is None or sp in split_rows:
            continue
        try:
            parsed = _parse_annotation_rows(_extract_records_from_obj(load_json(jp)), sp)
            if parsed:
                split_rows[sp] = parsed
        except Exception:
            continue
    if not all(sp in split_rows for sp in ("train", "val", "test")):
        for dz in src_dir.rglob("data.zip"):
            with zipfile.ZipFile(dz, "r") as nz:
                extra = _collect_json_splits_from_zip(nz)
                for sp, rows in extra.items():
                    split_rows.setdefault(sp, rows)

    if not split_rows.get("train") and not split_rows.get("test"):
        raise FileNotFoundError(f"Could not find RescueNet-VQA annotation JSONs under {src_dir}")

    by_name: Dict[str, Path] = {}
    by_stem: Dict[str, Path] = {}
    for p in src_dir.rglob("*"):
        if not p.is_file() or p.suffix not in _IMG_EXTS:
            continue
        low_parts = [part.lower() for part in p.parts]
        if any(k in low_parts for k in ("mask", "masks", "label", "labels", "segmentation", "seg")):
            continue
        by_name.setdefault(p.name.lower(), p)
        by_stem.setdefault(p.stem.lower(), p)

    img_root = ensure_dir(root / "images")
    records: List[Dict[str, Any]] = []
    for sp in ("train", "val", "test"):
        for r in split_rows.get(sp, []):
            src_img = by_name.get(Path(r["image_ref"]).name.lower()) or by_stem.get(r["image_stem"].lower())
            if src_img is None:
                continue
            out_path = img_root / sp / f"{r['image_stem']}.jpg"
            if not _save_resized_rgb(src_img, out_path, max_side=prepack_size):
                continue
            records.append(
                {
                    "sample_id": r["sample_id"],
                    "split": sp,
                    "image_id": f"{r['image_stem']}.jpg",
                    "image_path": str(out_path),
                    "rel_image_path": out_path.relative_to(root).as_posix(),
                    "question": r["question"],
                    "raw_answer": r["raw_answer"],
                    "raw_question_type": r["raw_question_type"],
                    "meta": {"question_id": r["question_id"], "prepack_max_side": prepack_size},
                }
            )
    save_json(records, root / "parsed_index.json", indent=0)
    return records


def _records_to_splits(records: List[Dict[str, Any]], dataset_name: str) -> Dict[str, List[VQASample]]:
    splits: Dict[str, List[VQASample]] = {"train": [], "val": [], "test": []}
    for rec in records:
        sp = rec["split"]
        q_clean = strip_vlm_prompt_wrapper(rec["question"])
        raw_qt = str(rec.get("raw_question_type", ""))
        raw_ans = str(rec.get("raw_answer", ""))
        cat = map_canonical_category(raw_qt, q_clean, raw_ans)
        ans_norm = _normalize_rescuenet_answer(raw_ans)
        # RescueNet-VQA counts are binned strings ("0", "1", "2", "3", "4", "5-10", "10+"):
        # evaluate strictly as 25-way classification (never corrupt "5-10" -> 5 or "10+" -> 10!).
        splits.setdefault(sp, []).append(
            VQASample(
                sample_id=str(rec["sample_id"]),
                dataset=dataset_name,
                split=sp,
                image_id=str(rec["image_id"]),
                question=q_clean,
                answer=ans_norm,
                raw_answer=raw_ans,
                category=cat,
                raw_question_type=raw_qt,
                shared_task=None,
                is_counting=False,
                answer_num=None,
                image_path=str(rec["image_path"]),
                meta=dict(rec.get("meta") or {}),
            )
        )
    return splits


def load_rescuenet(
    cache_dir: str | Path,
    local_dir: Optional[str | Path] = None,
    dropbox_url: str = DEFAULT_RESCUENET_DROPBOX_URL,
    prepack_size: int = 448,
    dataset_name: str = "rescuenet",
    keep_raw: bool = False,
) -> Dict[str, List[VQASample]]:
    """Load RescueNet-VQA using local dir, fast Drive prepacked zip, or one-time Dropbox stream-resize."""
    root = ensure_dir(Path(cache_dir) / "rescuenet")
    idx_file = root / "parsed_index.json"

    if local_dir:
        src = Path(local_dir)
        if not src.exists():
            raise FileNotFoundError(f"RescueNet-VQA local_dir not found: {src}")
        records = _build_from_local_dir(src, root, prepack_size=prepack_size)
        return _records_to_splits(records, dataset_name)

    if idx_file.exists():
        records = load_json(idx_file)
        print(f"[RescueNet-VQA] Loaded {len(records)} cached QA pairs from {idx_file}")
        return _records_to_splits(records, dataset_name)

    # Check prepacked compact zip (env override -> Google Drive cache -> local cache)
    env_zip = os.environ.get("RESCUENET_CACHE_ZIP")
    candidates = ([env_zip] if env_zip else []) + list(_DRIVE_CACHE_CANDIDATES) + [str(root / "rescuenet_448.zip")]
    for cand in candidates:
        p = Path(cand)
        if p.is_file() and p.stat().st_size > 1_000_000:
            if _extract_prepacked_zip(p, root):
                records = load_json(idx_file)
                print(f"[RescueNet-VQA] Unpacked {len(records)} QA pairs from {p}")
                return _records_to_splits(records, dataset_name)

    # One-time official Dropbox download -> stream-resize -> Drive cache -> remove 23.7 GB raw zip
    raw_zip = root / "rescuenet_raw.zip"
    if not raw_zip.exists() or raw_zip.stat().st_size < 10_000_000:
        print(
            "[RescueNet-VQA] First-time official Dropbox download (~23.7 GB raw 4000x3000 UAV images).\n"
            f"  Images will be resized in RAM to max {prepack_size}px JPEG (~300-450 MB total) and cached!"
        )
        _download_file(dropbox_url, raw_zip)

    records = _build_from_raw_zip(raw_zip, root, prepack_size=prepack_size)
    print(f"[RescueNet-VQA] Parsed & resized {len(records)} QA pairs -> {idx_file}")

    # Save compact cache to Google Drive only if explicitly opted in via RESCUENET_SAVE_DRIVE_CACHE=1
    if os.environ.get("RESCUENET_SAVE_DRIVE_CACHE") == "1":
        drive_base = Path("/content/drive/MyDrive/efficient_vqa_flood")
        if drive_base.exists():
            try:
                _pack_drive_cache(root, drive_base / "data_cache" / "rescuenet_448.zip")
            except Exception as e:
                print(f"[RescueNet-VQA] WARN: could not save compact cache to Drive: {e}")

    if not keep_raw and raw_zip.exists():
        try:
            raw_zip.unlink()
            print(f"[RescueNet-VQA] Deleted raw archive {raw_zip} to reclaim disk space.")
        except Exception:
            pass

    return _records_to_splits(records, dataset_name)
