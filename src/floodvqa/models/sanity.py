"""Zero-GPU sanity baselines (Majority-class / Mean-count per category & global)."""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from typing import Any, Dict, List

import numpy as np

from floodvqa.models.base import BaseVQAModel, Prediction, make_prediction, register_model
from floodvqa.schema import VQASample, normalize_text


@register_model("majority")
class MajorityBaseline(BaseVQAModel):
    """Per-question / per-category majority-class (or median/mean count) sanity baseline.

    Essential to verify models genuinely use visual evidence instead of language priors.
    """

    def __init__(self, model_name: str, preset: Dict[str, Any], cfg, device: str):
        super().__init__(model_name, preset, cfg, device)
        self.by_q: Dict[str, tuple[str, float]] = {}
        self.by_cat: Dict[str, tuple[str, float]] = {}
        self.by_cat_num: Dict[str, float] = {}
        self.global_ans: tuple[str, float] = ("no", 0.5)
        self.global_num: float = 0.0

    def fit(self, train_samples: List[VQASample], val_samples: List[VQASample]) -> Dict[str, Any]:
        q_counts: Dict[str, Counter] = defaultdict(Counter)
        cat_counts: Dict[str, Counter] = defaultdict(Counter)
        cat_nums: Dict[str, List[float]] = defaultdict(list)
        all_counts: Counter = Counter()
        all_nums: List[float] = []

        for s in train_samples:
            qn = normalize_text(s.question)
            q_counts[qn][s.answer] += 1
            cat_counts[s.category][s.answer] += 1
            all_counts[s.answer] += 1
            if s.is_counting and s.answer_num is not None:
                cat_nums[s.category].append(s.answer_num)
                all_nums.append(s.answer_num)

        for qn, cnt in q_counts.items():
            ans, freq = cnt.most_common(1)[0]
            self.by_q[qn] = (ans, freq / max(1, sum(cnt.values())))
        for cat, cnt in cat_counts.items():
            ans, freq = cnt.most_common(1)[0]
            self.by_cat[cat] = (ans, freq / max(1, sum(cnt.values())))
        for cat, vals in cat_nums.items():
            self.by_cat_num[cat] = float(np.median(vals))
        if all_counts:
            ans, freq = all_counts.most_common(1)[0]
            self.global_ans = (ans, freq / max(1, sum(all_counts.values())))
        if all_nums:
            self.global_num = float(np.median(all_nums))
        return {"trained": True, "epochs": 1, "history": []}

    def predict(self, samples: List[VQASample]) -> List[Prediction]:
        preds: List[Prediction] = []
        for s in samples:
            t0 = time.perf_counter()
            qn = normalize_text(s.question)
            if s.is_counting:
                num = self.by_cat_num.get(s.category, self.global_num)
                ans_str = str(int(round(num)))
                _, conf = self.by_q.get(qn, self.by_cat.get(s.category, (ans_str, 0.2)))
                pred_num = num
            else:
                ans_str, conf = self.by_q.get(qn, self.by_cat.get(s.category, self.global_ans))
                pred_num = None
            lat_ms = (time.perf_counter() - t0) * 1000.0
            preds.append(
                make_prediction(
                    s,
                    raw_prediction=ans_str,
                    confidence=conf,
                    pred_num_override=pred_num,
                    latency_ms=lat_ms,
                    head_or_decode_ms=lat_ms,
                )
            )
        return preds
