"""Complete A*/Q1 evaluation metrics for Flood VQA (FloodNet & AIFloodSense)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from floodvqa.models.base import Prediction
from floodvqa.schema import SHARED_TASKS


def compute_classification_metrics(preds: List[Prediction]) -> Dict[str, Any]:
    if not preds:
        return {"n": 0, "accuracy": None}
    y_true = [p.gt_answer for p in preds]
    y_pred = [p.pred_answer for p in preds]
    acc = float(np.mean([p.correct for p in preds]))
    labels = sorted(set(y_true))
    return {
        "n": len(preds),
        "accuracy": round(acc, 6),
        "precision_macro": round(float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 6),
        "recall_macro": round(float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 6),
        "f1_macro": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 6),
        "f1_weighted": round(float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 6),
    }


def compute_counting_metrics(preds: List[Prediction]) -> Dict[str, Any]:
    if not preds:
        return {"n": 0, "exact_acc": None}
    valid_gt = []
    valid_pr = []
    parse_fail = 0
    exact_hits = []
    within1_hits = []

    for p in preds:
        if p.gt_num is None:
            continue
        if p.pred_num is None:
            parse_fail += 1
            exact_hits.append(0.0)
            within1_hits.append(0.0)
            continue
        valid_gt.append(float(p.gt_num))
        valid_pr.append(float(p.pred_num))
        diff = abs(round(p.pred_num) - round(p.gt_num))
        exact_hits.append(1.0 if diff == 0 else 0.0)
        within1_hits.append(1.0 if diff <= 1 else 0.0)

    n_total = len(exact_hits)
    out: Dict[str, Any] = {
        "n": n_total,
        "exact_acc": round(float(np.mean(exact_hits)), 6) if n_total else None,
        "within_1_acc": round(float(np.mean(within1_hits)), 6) if n_total else None,
        "parse_fail_rate": round(parse_fail / max(1, n_total), 6),
    }
    if valid_gt:
        gt = np.asarray(valid_gt, dtype=np.float64)
        pr = np.asarray(valid_pr, dtype=np.float64)
        err = pr - gt
        denom = np.abs(gt) + np.abs(pr)
        smape = np.divide(2.0 * np.abs(err), denom, out=np.zeros_like(err, dtype=np.float64), where=denom > 0)
        out.update(
            {
                "n_numeric_parsed": len(valid_gt),
                "rmse": round(float(np.sqrt(np.mean(err**2))), 6),
                "mae": round(float(np.mean(np.abs(err))), 6),
                "median_ae": round(float(np.median(np.abs(err))), 6),
                "smape": round(float(np.mean(smape)), 6),
                "count_bias": round(float(np.mean(err)), 6),
            }
        )
    else:
        out.update({"n_numeric_parsed": 0, "rmse": None, "mae": None, "median_ae": None, "smape": None, "count_bias": None})
    return out


def compute_consistency_metrics(preds: List[Prediction]) -> Dict[str, Any]:
    """Audit cross-question physical/logical consistency on each image.

    Strict physical rules checked when both answers exist on the same `image_id`:
      1. `flooded_buildings <= total_buildings`
      2. `is_flooded == "no"  ==>  flooded_buildings == 0`
    """
    by_img: Dict[str, List[Prediction]] = defaultdict(list)
    for p in preds:
        by_img[p.image_id].append(p)

    r1_checked = r1_ok = 0
    r2_checked = r2_ok = 0

    for _, items in by_img.items():
        tot = [p.pred_num for p in items if p.shared_task == "total_buildings" and p.pred_num is not None]
        fld = [p.pred_num for p in items if p.shared_task == "flooded_buildings" and p.pred_num is not None]
        is_fl = [p for p in items if p.shared_task == "is_flooded"]

        if tot and fld:
            # Check all (total, flooded) pairs if multiple exist on the same image
            for tv in tot:
                for fv in fld:
                    r1_checked += 1
                    if round(fv) <= round(tv):
                        r1_ok += 1
        if is_fl and fld:
            # Strict implication applies ONLY to presence/overall non-flooded questions
            # (NOT "is the area mostly flooded?" where e.g. 1 flooded house out of 10 is valid!)
            for fl_pred in is_fl:
                q_orig = (fl_pred.original_question or fl_pred.question).lower()
                is_strict_non_flood = "mostly" not in q_orig
                if is_strict_non_flood and fl_pred.pred_answer == "no":
                    for fv in fld:
                        r2_checked += 1
                        if round(fv) == 0:
                            r2_ok += 1

    total_checked = r1_checked + r2_checked
    total_ok = r1_ok + r2_ok
    return {
        "rule_flooded_le_total_checked": r1_checked,
        "rule_flooded_le_total_rate": round(r1_ok / r1_checked, 6) if r1_checked else None,
        "rule_no_flood_zero_bldg_checked": r2_checked,
        "rule_no_flood_zero_bldg_rate": round(r2_ok / r2_checked, 6) if r2_checked else None,
        "overall_consistency_checked": total_checked,
        "overall_consistency_rate": round(total_ok / total_checked, 6) if total_checked else None,
    }


def compute_calibration_metrics(preds: List[Prediction], n_bins: int = 15) -> Dict[str, Any]:
    """Compute Expected Calibration Error (ECE), Brier score, and AURC (selective risk-coverage)."""
    if not preds:
        return {"ece": None, "brier": None, "aurc": None, "bins": []}
    conf = np.asarray([p.confidence for p in preds], dtype=np.float64)
    corr = np.asarray([1.0 if p.correct else 0.0 for p in preds], dtype=np.float64)

    brier = float(np.mean((conf - corr) ** 2))

    # ECE across equal-width bins
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info: List[Dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if mask.any():
            b_acc = float(np.mean(corr[mask]))
            b_conf = float(np.mean(conf[mask]))
            b_n = int(mask.sum())
            ece += (b_n / len(preds)) * abs(b_acc - b_conf)
            bins_info.append({"lo": round(float(lo), 3), "hi": round(float(hi), 3), "n": b_n, "acc": round(b_acc, 4), "conf": round(b_conf, 4)})

    # AURC (lower is better: risk = error rate at confidence-sorted coverages)
    order = np.argsort(-conf)
    sorted_err = 1.0 - corr[order]
    cum_risk = np.cumsum(sorted_err) / np.arange(1, len(sorted_err) + 1)
    aurc = float(np.mean(cum_risk))

    return {
        "ece": round(ece, 6),
        "brier": round(brier, 6),
        "aurc": round(aurc, 6),
        "mean_confidence": round(float(np.mean(conf)), 6),
        "bins": bins_info,
    }


def compute_all_metrics(preds: List[Prediction], n_bins: int = 15) -> Dict[str, Any]:
    """Master metric computation returning overall, non-counting, counting, per-category, shared, consistency & calibration."""
    if not preds:
        raise ValueError("Cannot compute metrics on empty predictions list.")

    non_cnt = [p for p in preds if not p.is_counting]
    cnt = [p for p in preds if p.is_counting]

    by_cat: Dict[str, List[Prediction]] = defaultdict(list)
    for p in preds:
        by_cat[p.category].append(p)

    per_category: Dict[str, Dict[str, Any]] = {}
    for cat in sorted(by_cat.keys()):
        items = by_cat[cat]
        is_c = all(p.is_counting for p in items)
        if is_c:
            entry: Dict[str, Any] = {
                "category": cat,
                "is_counting": True,
                "n": len(items),
                "accuracy": round(float(np.mean([p.correct for p in items])), 6),
                "precision_macro": None,
                "recall_macro": None,
                "f1_macro": None,
                "f1_weighted": None,
                **compute_counting_metrics(items),
            }
        else:
            entry = {
                "category": cat,
                "is_counting": False,
                **compute_classification_metrics(items),
            }
            if any(p.is_counting for p in items):
                entry.update(compute_counting_metrics([p for p in items if p.is_counting]))
        per_category[cat] = entry

    shared_metrics: Dict[str, Dict[str, Any]] = {}
    for st in SHARED_TASKS:
        items = [p for p in preds if p.shared_task == st]
        if not items:
            continue
        if items[0].is_counting:
            shared_metrics[st] = {"task": st, "is_counting": True, **compute_counting_metrics(items)}
        else:
            shared_metrics[st] = {"task": st, "is_counting": False, **compute_classification_metrics(items)}

    overall_acc = float(np.mean([p.correct for p in preds]))
    return {
        "n_total": len(preds),
        "n_unique_images": len({p.image_id for p in preds}),
        "overall_accuracy": round(overall_acc, 6),
        "non_counting": compute_classification_metrics(non_cnt),
        "counting": compute_counting_metrics(cnt),
        "per_category": per_category,
        "shared_tasks": shared_metrics,
        "consistency": compute_consistency_metrics(preds),
        "calibration": compute_calibration_metrics(preds, n_bins=n_bins),
    }
