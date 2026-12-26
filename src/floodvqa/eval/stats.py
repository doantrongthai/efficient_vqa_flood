"""Statistical rigor utilities: bootstrap 95% CIs, paired bootstrap, McNemar test, multi-seed/k-fold aggregation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest

from floodvqa.models.base import Prediction


def bootstrap_ci(
    preds: Sequence[Prediction],
    metric_fn: Optional[Callable[[List[Prediction]], float]] = None,
    n_iters: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    cluster_by_image: bool = True,
) -> Dict[str, Any]:
    """Compute bootstrap confidence interval (image-clustered by default to respect correlated QA pairs!)."""
    if not preds:
        return {"point": None, "ci_low": None, "ci_high": None, "n_iters": 0}
    if metric_fn is None:
        metric_fn = lambda ps: float(np.mean([p.correct for p in ps]))

    point = float(metric_fn(list(preds)))
    rng = np.random.default_rng(seed)

    if cluster_by_image:
        by_img: Dict[str, List[Prediction]] = defaultdict(list)
        for p in preds:
            by_img[p.image_id].append(p)
        groups = list(by_img.values())
        k = len(groups)
        stats = np.empty(n_iters, dtype=np.float64)
        for i in range(n_iters):
            idxs = rng.integers(0, k, size=k)
            sample = [item for idx in idxs for item in groups[idx]]
            stats[i] = metric_fn(sample)
    else:
        n = len(preds)
        stats = np.empty(n_iters, dtype=np.float64)
        for i in range(n_iters):
            idxs = rng.integers(0, n, size=n)
            sample = [preds[int(j)] for j in idxs]
            stats[i] = metric_fn(sample)

    lo = float(np.quantile(stats, alpha / 2.0))
    hi = float(np.quantile(stats, 1.0 - alpha / 2.0))
    return {
        "point": round(point, 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "std": round(float(np.std(stats, ddof=1)), 6) if n_iters > 1 else 0.0,
        "n_iters": n_iters,
        "cluster_by_image": cluster_by_image,
    }


def _align_predictions(preds_a: List[Dict[str, Any]], preds_b: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    map_a = {r["sample_id"]: r for r in preds_a}
    map_b = {r["sample_id"]: r for r in preds_b}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not common:
        raise ValueError("No overlapping sample_ids found for paired statistical test.")
    return [map_a[k] for k in common], [map_b[k] for k in common]


def mcnemar_test(preds_a: List[Dict[str, Any]], preds_b: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Exact McNemar test comparing binary correctness of model A vs reference model B."""
    al_a, al_b = _align_predictions(preds_a, preds_b)
    b01 = 0  # A wrong, B correct
    b10 = 0  # A correct, B wrong
    for ra, rb in zip(al_a, al_b):
        ca, cb = bool(ra["correct"]), bool(rb["correct"])
        if ca and not cb:
            b10 += 1
        elif (not ca) and cb:
            b01 += 1
    discordant = b01 + b10
    p_val = float(binomtest(b10, discordant, 0.5).pvalue) if discordant > 0 else 1.0
    return {
        "n_common": len(al_a),
        "a_only_correct": b10,
        "b_only_correct": b01,
        "p_value": round(p_val, 8),
        "significant_0_05": bool(p_val < 0.05),
    }


def paired_bootstrap_test(
    preds_a: List[Dict[str, Any]],
    preds_b: List[Dict[str, Any]],
    n_iters: int = 2000,
    seed: int = 42,
    cluster_by_image: bool = True,
) -> Dict[str, Any]:
    """Two-sided paired bootstrap test on accuracy difference (A - B).

    Defaults to `cluster_by_image=True` to account for correlated QA pairs on the same image
    (matching `bootstrap_ci`).
    """
    al_a, al_b = _align_predictions(preds_a, preds_b)
    ca = np.asarray([1.0 if r["correct"] else 0.0 for r in al_a], dtype=np.float64)
    cb = np.asarray([1.0 if r["correct"] else 0.0 for r in al_b], dtype=np.float64)
    diff = ca - cb
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    n = len(diff)
    boots = np.empty(n_iters, dtype=np.float64)

    if cluster_by_image and all("image_id" in r for r in al_a):
        groups: Dict[str, List[int]] = defaultdict(list)
        for idx, r in enumerate(al_a):
            groups[str(r["image_id"])].append(idx)
        grp_sums = np.asarray([float(np.sum(diff[idxs])) for idxs in groups.values()], dtype=np.float64)
        grp_cnts = np.asarray([len(idxs) for idxs in groups.values()], dtype=np.float64)
        k = len(grp_sums)
        for i in range(n_iters):
            sel = rng.integers(0, k, size=k)
            boots[i] = float(np.sum(grp_sums[sel]) / max(1.0, float(np.sum(grp_cnts[sel]))))
        used_cluster = True
    else:
        for i in range(n_iters):
            idxs = rng.integers(0, n, size=n)
            boots[i] = float(np.mean(diff[idxs]))
        used_cluster = False

    # Two-sided p-value centered under null H0: mean=0
    centered = boots - obs
    p_val = float(np.mean(np.abs(centered) >= abs(obs)))
    return {
        "n_common": n,
        "acc_a": round(float(np.mean(ca)), 6),
        "acc_b": round(float(np.mean(cb)), 6),
        "diff_a_minus_b": round(obs, 6),
        "ci_low": round(float(np.quantile(boots, 0.025)), 6),
        "ci_high": round(float(np.quantile(boots, 0.975)), 6),
        "p_value": round(p_val, 8),
        "significant_0_05": bool(p_val < 0.05),
        "cluster_by_image": used_cluster,
    }


def aggregate_seed_summaries(summaries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate multiple seeds or k-fold summaries into mean ± std."""
    def _mean_std(vals: List[float]) -> Dict[str, Optional[float]]:
        clean = [float(v) for v in vals if v is not None and not np.isnan(float(v))]
        if not clean:
            return {"mean": None, "std": None, "n": 0}
        return {
            "mean": round(float(np.mean(clean)), 6),
            "std": round(float(np.std(clean, ddof=1)), 6) if len(clean) > 1 else 0.0,
            "n": len(clean),
        }

    return {
        "n_runs": len(summaries),
        "overall_accuracy": _mean_std([s["metrics"]["overall_accuracy"] for s in summaries]),
        "non_counting_f1_macro": _mean_std([s["metrics"]["non_counting"].get("f1_macro") for s in summaries]),
        "counting_exact_acc": _mean_std([s["metrics"]["counting"].get("exact_acc") for s in summaries]),
        "counting_within_1_acc": _mean_std([s["metrics"]["counting"].get("within_1_acc") for s in summaries]),
        "counting_rmse": _mean_std([s["metrics"]["counting"].get("rmse") for s in summaries]),
        "counting_mae": _mean_std([s["metrics"]["counting"].get("mae") for s in summaries]),
        "consistency_rate": _mean_std([s["metrics"]["consistency"].get("overall_consistency_rate") for s in summaries]),
        "ece": _mean_std([s["metrics"]["calibration"].get("ece") for s in summaries]),
        "aurc": _mean_std([s["metrics"]["calibration"].get("aurc") for s in summaries]),
        "latency_mean_ms": _mean_std([s.get("efficiency", {}).get("latency_mean_ms") for s in summaries]),
    }
