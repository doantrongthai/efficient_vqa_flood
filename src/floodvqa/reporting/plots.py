"""Publication-grade 300 DPI matplotlib figures (PNG + PDF) for Overleaf/LaTeX."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from floodvqa.models.base import Prediction
from floodvqa.utils import ensure_dir


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    }
)


def _save_both(fig, stem: Path) -> List[Path]:
    out = []
    for ext in (".png", ".pdf"):
        p = stem.with_suffix(ext)
        fig.savefig(p, dpi=300, bbox_inches="tight")
        out.append(p)
    plt.close(fig)
    return out


def plot_category_accuracy(summary: Dict[str, Any], out_dir: Path) -> List[Path]:
    cats = list(summary["metrics"]["per_category"].keys())
    if not cats:
        return []
    accs = [summary["metrics"]["per_category"][c]["accuracy"] * 100.0 for c in cats]
    ns = [summary["metrics"]["per_category"][c]["n"] for c in cats]
    ci_map = summary.get("bootstrap_ci", {}).get("per_category", {})
    err_lo = [max(0.0, accs[i] - ci_map[c]["ci_low"] * 100.0) if c in ci_map and ci_map[c].get("ci_low") is not None else 0.0 for i, c in enumerate(cats)]
    err_hi = [max(0.0, ci_map[c]["ci_high"] * 100.0 - accs[i]) if c in ci_map and ci_map[c].get("ci_high") is not None else 0.0 for i, c in enumerate(cats)]

    colors = ["#D95F02" if summary["metrics"]["per_category"][c]["is_counting"] else "#1F78B4" for c in cats]
    fig, ax = plt.subplots(figsize=(max(6.5, len(cats) * 1.15), 4.2))
    x = np.arange(len(cats))
    ax.bar(x, accs, color=colors, alpha=0.88, yerr=[err_lo, err_hi], capsize=4, edgecolor="black", linewidth=0.5)
    for i, (val, n) in enumerate(zip(accs, ns)):
        ax.text(i, min(104.0, val + err_hi[i] + 2.0), f"{val:.1f}%\n(n={n})", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in cats], rotation=15, ha="right")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_title(f"{summary.get('model_name')} on {summary.get('eval_dataset_name') or summary.get('dataset_name')} (95% Bootstrap CI)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    return _save_both(fig, out_dir / "fig_category_accuracy")


def plot_counting_diagnostics(preds: List[Prediction], summary: Dict[str, Any], out_dir: Path) -> List[Path]:
    cnt = [p for p in preds if p.is_counting and p.gt_num is not None and p.pred_num is not None]
    if len(cnt) < 3:
        return []
    gt = np.asarray([p.gt_num for p in cnt], dtype=np.float64)
    pr = np.asarray([p.pred_num for p in cnt], dtype=np.float64)
    err = pr - gt
    cm = summary["metrics"]["counting"]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    lim = max(5.0, float(max(gt.max(), pr.max())) * 1.05)
    axes[0].scatter(gt, pr, alpha=0.55, s=22, color="#2B8CBE", edgecolors="none")
    axes[0].plot([0, lim], [0, lim], "r--", linewidth=1.2, label="Ideal (y = x)")
    axes[0].set_xlim(0, lim)
    axes[0].set_ylim(0, lim)
    axes[0].set_xlabel("Ground-Truth Count")
    axes[0].set_ylabel("Predicted Count")
    axes[0].set_title(f"Counting Scatter (RMSE={cm.get('rmse'):.2f}, MAE={cm.get('mae'):.2f})")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, linestyle="--", alpha=0.3)

    axes[1].hist(err, bins=min(25, max(8, len(err) // 5)), color="#756BB1", alpha=0.85, edgecolor="white")
    axes[1].axvline(0, color="red", linestyle="--", linewidth=1.2)
    axes[1].axvline(np.mean(err), color="black", linestyle=":", linewidth=1.2, label=f"Bias={np.mean(err):.2f}")
    axes[1].set_xlabel("Error (Predicted − Ground Truth)")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"Error Distribution (±1 Acc={cm.get('within_1_acc', 0)*100:.1f}%)")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)
    return _save_both(fig, out_dir / "fig_counting_scatter")


def plot_confusion_matrix(preds: List[Prediction], out_dir: Path) -> List[Path]:
    non_cnt = [p for p in preds if not p.is_counting]
    if len(non_cnt) < 5:
        return []
    # Focus on top 8 ground-truth labels to keep figure readable
    from collections import Counter

    top_labels = [k for k, _ in Counter(p.gt_answer for p in non_cnt).most_common(8)]
    sub = [p for p in non_cnt if p.gt_answer in top_labels]
    if not sub:
        return []
    y_true = [p.gt_answer for p in sub]
    y_pred = [p.pred_answer if p.pred_answer in top_labels else "other" for p in sub]
    labels = top_labels + (["other"] if "other" in y_pred else [])
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")

    fig, ax = plt.subplots(figsize=(max(5.5, len(labels) * 0.72), max(4.8, len(labels) * 0.62)))
    im = ax.imshow(cm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if val > 0.5 else "black", fontsize=7.5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title("Normalized Confusion Matrix (Non-Counting)")
    return _save_both(fig, out_dir / "fig_confusion_matrix")


def plot_calibration_and_risk(preds: List[Prediction], summary: Dict[str, Any], out_dir: Path) -> List[Path]:
    cal = summary["metrics"]["calibration"]
    bins = cal.get("bins", [])
    if not bins:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))

    # Reliability diagram
    confs = [b["conf"] for b in bins]
    accs = [b["acc"] for b in bins]
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect calibration")
    axes[0].bar(confs, accs, width=0.055, alpha=0.8, color="#31A354", edgecolor="black", linewidth=0.5, label="Model bins")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("Mean Confidence")
    axes[0].set_ylabel("Empirical Accuracy")
    axes[0].set_title(f"Reliability Diagram (ECE={cal.get('ece', 0):.3f}, Brier={cal.get('brier', 0):.3f})")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, linestyle="--", alpha=0.3)

    # Selective risk-coverage curve
    conf_arr = np.asarray([p.confidence for p in preds], dtype=np.float64)
    err_arr = np.asarray([0.0 if p.correct else 1.0 for p in preds], dtype=np.float64)
    order = np.argsort(-conf_arr)
    cum_risk = np.cumsum(err_arr[order]) / np.arange(1, len(err_arr) + 1)
    coverage = np.arange(1, len(err_arr) + 1) / len(err_arr)
    axes[1].plot(coverage * 100.0, cum_risk * 100.0, color="#E6550D", linewidth=1.8)
    axes[1].set_xlabel("Coverage (% of queries answered)")
    axes[1].set_ylabel("Selective Error Rate / Risk (%)")
    axes[1].set_title(f"Risk–Coverage Curve (AURC={cal.get('aurc', 0):.3f})")
    axes[1].grid(True, linestyle="--", alpha=0.3)
    return _save_both(fig, out_dir / "fig_calibration_risk")


def plot_pareto_comparison(summaries: List[Dict[str, Any]], out_dir: str | Path) -> List[Path]:
    """Multi-model Edge Pareto front: Accuracy (%) & Counting RMSE vs Latency (ms)."""
    out = ensure_dir(out_dir)
    pts = [s for s in summaries if s.get("efficiency", {}).get("latency_mean_ms") is not None]
    if not pts:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    for s in pts:
        lat = max(0.01, float(s["efficiency"]["latency_mean_ms"]))
        params = float(s["efficiency"].get("params_total_m") or 1.0)
        acc = float(s["metrics"]["overall_accuracy"]) * 100.0
        rmse = s["metrics"]["counting"].get("rmse")
        sz = max(40.0, min(400.0, params * 4.0 + 40.0))
        lbl = f"{s.get('model_name')} ({s.get('run_mode')})"
        axes[0].scatter(lat, acc, s=sz, alpha=0.8)
        axes[0].annotate(lbl, (lat, acc), fontsize=7.2, xytext=(4, 4), textcoords="offset points")
        if rmse is not None:
            axes[1].scatter(lat, float(rmse), s=sz, alpha=0.8)
            axes[1].annotate(lbl, (lat, float(rmse)), fontsize=7.2, xytext=(4, 4), textcoords="offset points")

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Batch-1 Latency (ms, log scale) ↓")
        ax.grid(True, which="both", linestyle="--", alpha=0.3)
    axes[0].set_ylabel("Overall Accuracy (%) ↑")
    axes[0].set_title("Edge Pareto: Accuracy vs Latency")
    axes[1].set_ylabel("Counting RMSE ↓")
    axes[1].set_title("Edge Pareto: Counting RMSE vs Latency")
    return _save_both(fig, out / "fig_pareto_edge")


def plot_training_curve(summary: Dict[str, Any], out_dir: Path) -> List[Path]:
    hist = summary.get("train_info", {}).get("history", [])
    if not hist or len(hist) < 2:
        return []
    epochs = [h.get("epoch", i + 1) for i, h in enumerate(hist)]
    losses = [h.get("train_loss") for h in hist]
    val_accs = [h.get("val_acc") if h.get("val_acc") is not None else h.get("val_acc_subset") for h in hist]

    fig, ax1 = plt.subplots(figsize=(6.2, 3.8))
    if any(v is not None for v in losses):
        ax1.plot(epochs, losses, "o-", color="#1F78B4", label="Train Loss")
        ax1.set_ylabel("Train Loss", color="#1F78B4")
    ax1.set_xlabel("Epoch")
    ax1.set_title(f"Training Curve: {summary.get('model_name')}")
    ax1.grid(True, linestyle="--", alpha=0.3)

    if any(v is not None for v in val_accs):
        ax2 = ax1.twinx()
        ax2.plot(epochs, [v * 100.0 if v is not None else np.nan for v in val_accs], "s--", color="#D95F02", label="Val Acc (%)")
        ax2.set_ylabel("Val Accuracy (%)", color="#D95F02")
    return _save_both(fig, out_dir / "fig_training_curve")


def generate_all_plots(preds: List[Prediction], summary: Dict[str, Any], out_dir: str | Path) -> List[Path]:
    out = ensure_dir(out_dir)
    saved: List[Path] = []
    saved.extend(plot_category_accuracy(summary, out))
    saved.extend(plot_counting_diagnostics(preds, summary, out))
    saved.extend(plot_confusion_matrix(preds, out))
    saved.extend(plot_calibration_and_risk(preds, summary, out))
    saved.extend(plot_training_curve(summary, out))
    return saved
