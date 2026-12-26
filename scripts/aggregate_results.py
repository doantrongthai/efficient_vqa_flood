"""Aggregate all completed experiment runs into master CSV, LaTeX booktabs table, significance tests & Pareto plots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from floodvqa.eval import mcnemar_test, paired_bootstrap_test
from floodvqa.reporting import export_master_comparison, plot_pareto_comparison
from floodvqa.utils import ensure_dir, load_json, load_jsonl, save_json


def main():
    ap = argparse.ArgumentParser(description="Aggregate Flood VQA benchmark outputs for paper tables & Pareto plots.")
    ap.add_argument("--outputs-dir", default="./outputs", help="Root directory containing experiment sub-folders")
    ap.add_argument("--dataset-filter", default=None, help="Only include runs matching this eval dataset name")
    ap.add_argument("--ref-model", default=None, help="Optional reference model name for paired McNemar & bootstrap tests")
    ap.add_argument("--ref-exp-name", default=None, help="Optional exact reference exp_name (preferred if multiple runs share model_name)")
    ap.add_argument("--out-dir", default="./outputs/_paper_summary", help="Where to write master tables and plots")
    args = ap.parse_args()

    root = Path(args.outputs_dir)
    out = ensure_dir(args.out_dir)

    summaries = []
    for p in sorted(root.rglob("summary.json")):
        # Avoid mixing individual CV fold or multi-seed sub-runs into top-level single-split table
        if any(part.startswith(("fold_", "seed_")) for part in p.parts):
            continue
        if any(part.endswith("__multiseed") for part in p.parts):
            continue
        s = load_json(p)
        s["_run_dir"] = str(p.parent)
        eval_ds = s.get("eval_dataset_name") or s.get("dataset_name")
        if args.dataset_filter and eval_ds != args.dataset_filter:
            continue
        summaries.append(s)

    # Aggregate any multi-seed summaries separately (mean ± std)
    ms_rows = []
    for p in sorted(root.rglob("multiseed_summary.json")):
        ms = load_json(p)
        agg = ms.get("aggregate", {})
        ms_rows.append(
            {
                "exp_name": ms.get("exp_name"),
                "seeds": str(ms.get("seeds")),
                "n_runs": agg.get("n_runs"),
                "acc_mean": agg.get("overall_accuracy", {}).get("mean"),
                "acc_std": agg.get("overall_accuracy", {}).get("std"),
                "f1_macro_mean": agg.get("non_counting_f1_macro", {}).get("mean"),
                "f1_macro_std": agg.get("non_counting_f1_macro", {}).get("std"),
                "cnt_exact_mean": agg.get("counting_exact_acc", {}).get("mean"),
                "cnt_within1_mean": agg.get("counting_within_1_acc", {}).get("mean"),
                "rmse_mean": agg.get("counting_rmse", {}).get("mean"),
                "rmse_std": agg.get("counting_rmse", {}).get("std"),
                "mae_mean": agg.get("counting_mae", {}).get("mean"),
                "consistency_mean": agg.get("consistency_rate", {}).get("mean"),
                "ece_mean": agg.get("ece", {}).get("mean"),
                "latency_ms_mean": agg.get("latency_mean_ms", {}).get("mean"),
            }
        )
    if ms_rows:
        pd.DataFrame(ms_rows).to_csv(out / "multiseed_master.csv", index=False)
        print(f"Aggregated {len(ms_rows)} multi-seed runs -> {out / 'multiseed_master.csv'}")

    # Aggregate any k-fold CV summaries separately
    cv_rows = []
    for p in sorted(root.rglob("cv_summary.json")):
        cs = load_json(p)
        if args.dataset_filter and cs.get("dataset_name") != args.dataset_filter:
            continue
        agg = cs.get("aggregate", {})
        cv_rows.append(
            {
                "exp_name": cs.get("exp_name"),
                "dataset": cs.get("dataset_name"),
                "model": cs.get("model_name"),
                "run_mode": cs.get("run_mode"),
                "n_folds": agg.get("n_runs"),
                "acc_mean": agg.get("overall_accuracy", {}).get("mean"),
                "acc_std": agg.get("overall_accuracy", {}).get("std"),
                "f1_macro_mean": agg.get("non_counting_f1_macro", {}).get("mean"),
                "f1_macro_std": agg.get("non_counting_f1_macro", {}).get("std"),
                "cnt_exact_mean": agg.get("counting_exact_acc", {}).get("mean"),
                "cnt_within1_mean": agg.get("counting_within_1_acc", {}).get("mean"),
                "rmse_mean": agg.get("counting_rmse", {}).get("mean"),
                "rmse_std": agg.get("counting_rmse", {}).get("std"),
                "mae_mean": agg.get("counting_mae", {}).get("mean"),
                "consistency_mean": agg.get("consistency_rate", {}).get("mean"),
                "ece_mean": agg.get("ece", {}).get("mean"),
                "latency_ms_mean": agg.get("latency_mean_ms", {}).get("mean"),
            }
        )
    if cv_rows:
        pd.DataFrame(cv_rows).to_csv(out / "cv_master.csv", index=False)
        print(f"Aggregated {len(cv_rows)} CV runs -> {out / 'cv_master.csv'}")

    if not summaries:
        print(f"No single-split summary.json files found under {root} (filter={args.dataset_filter}).")
        return

    tbls = export_master_comparison(
        summaries,
        out,
        table_caption=f"Flood VQA benchmark comparison ({args.dataset_filter or 'all datasets'}).",
    )
    figs = plot_pareto_comparison(summaries, out)

    # Paired statistical significance vs chosen reference run/model
    if args.ref_exp_name or args.ref_model:
        if args.ref_exp_name:
            matches = [s for s in summaries if s.get("exp_name") == args.ref_exp_name]
        else:
            matches = [s for s in summaries if s.get("model_name") == args.ref_model]
            if len(matches) > 1:
                print(
                    f"[WARNING] Found {len(matches)} runs with model_name='{args.ref_model}'; "
                    f"using '{matches[-1].get('exp_name')}'. Pass --ref-exp-name for exact selection."
                )
        ref = matches[-1] if matches else None
        if ref and (Path(ref["_run_dir"]) / "predictions.jsonl").exists():
            ref_preds = load_jsonl(Path(ref["_run_dir"]) / "predictions.jsonl")
            sig_results = {}
            for s in summaries:
                if s is ref:
                    continue
                pf = Path(s["_run_dir"]) / "predictions.jsonl"
                if not pf.exists():
                    continue
                cur_preds = load_jsonl(pf)
                try:
                    sig_results[s["exp_name"]] = {
                        "mcnemar": mcnemar_test(cur_preds, ref_preds),
                        "paired_bootstrap": paired_bootstrap_test(cur_preds, ref_preds),
                    }
                except ValueError as e:
                    sig_results[s["exp_name"]] = {"error": str(e)}
            save_json({"reference": ref["exp_name"], "comparisons": sig_results}, out / "significance_vs_ref.json")
            print(f"Saved paired significance tests -> {out / 'significance_vs_ref.json'}")
        else:
            print(f"[WARNING] Reference model '{args.ref_model}' not found with predictions.jsonl.")

    print(f"Aggregated {len(summaries)} runs -> {out}")
    print("Tables:", tbls)
    print("Plots :", figs)


if __name__ == "__main__":
    main()
