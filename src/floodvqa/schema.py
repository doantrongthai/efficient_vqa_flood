"""Canonical data schema, answer normalization, and cross-dataset alignment.

All datasets (FloodNet variants & AIFloodSense) are mapped into `VQASample` records
so every model, metric, statistical test, LaTeX table, and plot works identically.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image


class CanonicalCategory(str, Enum):
    SIMPLE_COUNTING = "simple_counting"
    COMPLEX_COUNTING = "complex_counting"
    YES_NO = "yes_no"
    IMAGE_CONDITION = "image_condition"
    ROAD_CONDITION = "road_condition"
    BUILDING_CONDITION = "building_condition"
    DENSITY_ESTIMATION = "density_estimation"
    RISK_ASSESSMENT = "risk_assessment"
    ENVIRONMENT_TYPE = "environment_type"
    SKY_PRESENCE = "sky_presence"
    LEVEL_OF_DAMAGE = "level_of_damage"
    POSITIONAL = "positional"
    CHANGE_DETECTION = "change_detection"
    OTHER = "other"


COUNTING_CATEGORIES = {
    CanonicalCategory.SIMPLE_COUNTING.value,
    CanonicalCategory.COMPLEX_COUNTING.value,
}

# Shared semantic tasks that align directly across FloodNet-VQA and AIFloodSense-VQA
SHARED_TASKS = ("total_buildings", "flooded_buildings", "is_flooded")


_WORD_NUMBERS = {
    "zero": 0,
    "no": 0,
    "none": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}


@dataclass
class VQASample:
    """Canonical single QA item across any flood VQA dataset."""

    sample_id: str
    dataset: str
    split: str  # "train" | "val" | "test"
    image_id: str
    question: str
    answer: str  # normalized canonical answer
    raw_answer: str
    category: str  # CanonicalCategory value
    raw_question_type: str = ""
    shared_task: Optional[str] = None  # "total_buildings" | "flooded_buildings" | "is_flooded" | None
    is_counting: bool = False
    answer_num: Optional[float] = None
    image_path: Optional[str] = None
    image_bytes: Optional[bytes] = None
    pil_image: Optional[Image.Image] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def load_image(self) -> Image.Image:
        """Lazily load RGB PIL image from memory or disk."""
        if self.pil_image is not None:
            return self.pil_image.convert("RGB")
        if self.image_bytes is not None:
            import io

            return Image.open(io.BytesIO(self.image_bytes)).convert("RGB")
        if self.image_path is not None:
            with Image.open(self.image_path) as im:
                return im.convert("RGB")
        raise ValueError(f"Sample {self.sample_id} has no image source.")


def normalize_text(text: Any) -> str:
    """Lowercase, collapse whitespace, strip punctuation, normalize hyphenation."""
    if text is None:
        return ""
    s = str(text).strip().lower()
    s = s.replace("\u2019", "'").replace("-", " ").replace("_", " ")
    s = re.sub(r"[^a-z0-9,./\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" .")
    return s


def parse_number(text: Any) -> Optional[float]:
    """Robustly extract a non-negative integer/float count from model text output."""
    if text is None:
        return None
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        if text != text:  # NaN
            return None
        return float(text)
    s = normalize_text(text)
    if not s:
        return None
    # Exact numeric string
    m = re.fullmatch(r"(\d+(?:\.\d+)?)", s)
    if m:
        return float(m.group(1))
    # First numeric token in short generated response (e.g., "there are 4 buildings")
    m = re.search(r"\b(\d+(?:\.\d+)?)\b", s)
    if m:
        return float(m.group(1))
    # Word numbers (e.g., "three")
    tokens = s.split()
    for tok in tokens:
        if tok in _WORD_NUMBERS:
            return float(_WORD_NUMBERS[tok])
    return None


def normalize_answer(raw_answer: Any, category: str = "", question: str = "") -> Tuple[str, bool, Optional[float]]:
    """Normalize an answer string and infer counting metadata.

    Returns:
        (normalized_answer, is_counting, numeric_value_or_none)
    """
    is_cnt = category in COUNTING_CATEGORIES or is_counting_question(question)
    s = normalize_text(raw_answer)

    if is_cnt:
        num = parse_number(raw_answer)
        if num is not None:
            rounded = int(round(num))
            return str(rounded), True, float(num)
        return s, True, None

    # Standardize common FloodNet / AIFloodSense phrasings
    if s in {"y", "yes", "true", "present", "visible"}:
        return "yes", False, None
    if s in {"n", "no", "false", "absent", "not visible"}:
        return "no", False, None

    if s in {"non flooded", "not flooded", "unflooded", "dry"}:
        return "non flooded", False, None
    if s in {"flooded", "partially flooded", "inundated"}:
        return s.replace("inundated", "flooded"), False, None
    if "flooded" in s and "non flooded" in s:
        return "flooded, non flooded", False, None

    if s in {"urban/peri urban", "urban / peri urban", "urban peri urban", "urban", "peri urban", "periurban"}:
        return "urban/peri-urban", False, None
    if s == "rural":
        return "rural", False, None

    if s in {"high density", "high"}:
        return "high", False, None
    if s in {"medium density", "medium", "moderate density", "moderate"}:
        return "moderate", False, None
    if s in {"low density", "low"}:
        return "low", False, None

    return s, False, None


def is_counting_question(question: str) -> bool:
    q = normalize_text(question)
    return (
        q.startswith("how many")
        or "total number of" in q
        or "number of " in q
        or "count of " in q
    )


def map_canonical_category(raw_type: str, question: str, raw_answer: str = "") -> str:
    """Map dataset-specific raw question_type strings into `CanonicalCategory`."""
    rt = normalize_text(raw_type).replace(" ", "_")
    q = normalize_text(question)
    a = normalize_text(raw_answer)

    if "simple_counting" in rt:
        return CanonicalCategory.SIMPLE_COUNTING.value
    if "complex_counting" in rt:
        return CanonicalCategory.COMPLEX_COUNTING.value
    if "density" in rt:
        return CanonicalCategory.DENSITY_ESTIMATION.value
    if "risk" in rt:
        return CanonicalCategory.RISK_ASSESSMENT.value
    if "road_condition" in rt or ("road" in q and "condition" in q):
        return CanonicalCategory.ROAD_CONDITION.value
    if "building_condition" in rt or ("building" in q and "condition" in q):
        return CanonicalCategory.BUILDING_CONDITION.value
    if "entire_image" in rt or "image_condition" in rt or "overall condition" in q or "state of the area" in q:
        return CanonicalCategory.IMAGE_CONDITION.value
    if "environment" in rt or ("rural" in q and "urban" in q):
        return CanonicalCategory.ENVIRONMENT_TYPE.value
    if "sky" in rt or ("visible sky" in q or "contain sky" in q or "contains sky" in q):
        return CanonicalCategory.SKY_PRESENCE.value
    if "level_of_damage" in rt or "damage_level" in rt:
        return CanonicalCategory.LEVEL_OF_DAMAGE.value
    if "positional" in rt or rt == "pos":
        return CanonicalCategory.POSITIONAL.value
    if "change_detection" in rt or rt == "cd":
        return CanonicalCategory.CHANGE_DETECTION.value
    if "yes_no" in rt or rt == "yesno":
        return CanonicalCategory.YES_NO.value

    # Fallback inference from question text
    if is_counting_question(q):
        if any(k in q for k in ("flooded", "non flooded", "damaged", "blocked", "affected")):
            return CanonicalCategory.COMPLEX_COUNTING.value
        return CanonicalCategory.SIMPLE_COUNTING.value
    if "level of density" in q or "density" in q:
        return CanonicalCategory.DENSITY_ESTIMATION.value
    if "immediate help" in q or "risk" in q or "rescue" in q:
        return CanonicalCategory.RISK_ASSESSMENT.value
    if q.startswith(("is ", "are ", "does ", "do ", "can ", "whether ")) or a in {"yes", "no"}:
        return CanonicalCategory.YES_NO.value
    if "condition" in q:
        if "road" in q:
            return CanonicalCategory.ROAD_CONDITION.value
        if "building" in q:
            return CanonicalCategory.BUILDING_CONDITION.value
        return CanonicalCategory.IMAGE_CONDITION.value
    return CanonicalCategory.OTHER.value


def infer_shared_task(question: str, category: str) -> Optional[str]:
    """Identify whether a question belongs to the 3 tasks shared by FloodNet & AIFloodSense.

    Shared tasks:
      - `total_buildings`: counting all buildings regardless of flood state
      - `flooded_buildings`: counting flooded buildings specifically
      - `is_flooded`: image-level flooded vs non-flooded presence
    """
    q = normalize_text(question)

    # Counting questions
    if category in COUNTING_CATEGORIES or is_counting_question(q):
        if "building" in q or "structure" in q or "house" in q:
            if "non flooded" in q or "not flooded" in q or "unflooded" in q:
                return None  # non-flooded count is not directly asked in AIFloodSense
            if "flooded" in q:
                return "flooded_buildings"
            return "total_buildings"
        return None

    # Image-level flood presence
    if category == CanonicalCategory.IMAGE_CONDITION.value or "entire image" in q or "overall condition" in q or "is the image flooded" in q or "is this image flooded" in q:
        if any(
            p in q
            for p in (
                "is the image flooded",
                "is this image flooded",
                "whether the image is flooded",
                "overall condition",
                "condition of the given image",
                "condition of the image",
                "current state of the area",
                "mostly flooded",
                "mostly non flooded",
                "area flooded",
            )
        ):
            return "is_flooded"
    return None


def map_answer_for_shared_task(sample: VQASample) -> VQASample:
    """Convert FloodNet phrasing (e.g., 'flooded'/'non flooded') into binary 'yes'/'no' for `is_flooded`."""
    if sample.shared_task != "is_flooded":
        return sample
    q = normalize_text(sample.question)
    a = sample.answer
    if a in {"yes", "no"}:
        if "mostly non flooded" in q or "non flooded" in q and "mostly" in q:
            mapped = "no" if a == "yes" else "yes"
        else:
            mapped = a
    elif a in {"flooded", "partially flooded", "flooded, non flooded"}:
        mapped = "yes"
    elif a == "non flooded":
        mapped = "no"
    else:
        mapped = a
    return VQASample(
        sample_id=sample.sample_id,
        dataset=sample.dataset,
        split=sample.split,
        image_id=sample.image_id,
        question="Is the image flooded?",
        answer=mapped,
        raw_answer=sample.raw_answer,
        category=CanonicalCategory.YES_NO.value,
        raw_question_type=sample.raw_question_type,
        shared_task="is_flooded",
        is_counting=False,
        answer_num=None,
        image_path=sample.image_path,
        image_bytes=sample.image_bytes,
        pil_image=sample.pil_image,
        meta={**sample.meta, "original_question": sample.question, "original_answer": sample.answer},
    )


def filter_shared_subset(samples: List[VQASample]) -> List[VQASample]:
    """Keep and harmonize only the 3 cross-dataset aligned tasks."""
    out: List[VQASample] = []
    for s in samples:
        if s.shared_task in SHARED_TASKS:
            out.append(map_answer_for_shared_task(s) if s.shared_task == "is_flooded" else s)
    return out


def strip_vlm_prompt_wrapper(text: str) -> str:
    """Remove `<image>` tags and generic single-word suffixes found in WebDataset QA exports."""
    s = str(text).strip()
    s = re.sub(r"<image>\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\n?Answer the question using a single word or phrase\.?\s*$", "", s, flags=re.IGNORECASE)
    return s.strip()
