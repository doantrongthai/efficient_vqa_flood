"""End-to-end experiment runner (shared by Colab T4 Notebook & CLI)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from floodvqa.config import ExperimentConfig, get_model_presets, resolve_config_recipe
from floodvqa.data import build_integrity_report, load_dataset_bundle, make_kfold_bundles
from floodvqa.eval import (
    aggregate_seed_summaries,
    bootstrap_ci,
    compute_all_metrics,
    mcnemar_test,
    paired_bootstrap_test,
    profile_model_efficiency,
)
from floodvqa.models import Prediction, build_model
from floodvqa.reporting import export_run_tables, generate_all_plots
from floodvqa.utils import ensure_dir, get_device, get_hardware_info, load_json, load_jsonl, save_json, save_jsonl, set_seed


def _compute_run_cis(preds: List[Prediction], n_iters: int = 1000, seed: int = 42) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "overall_accuracy": bootstrap_ci(preds, n_iters=n_iters, seed=seed, cluster_by_image=True),
        "per_category": {},
    }
    by_cat: Dict[str, List[Prediction]] = {}
    for p in preds:
        by_cat.setdefault(p.category, []).append(p)
    for cat, items in by_cat.items():
        if len(items) >= 5:
            out["per_category"][cat] = bootstrap_ci(items, n_iters=n_iters, seed=seed, cluster_by_image=True)
    return out


def _save_repro_snapshot(cfg: ExperimentConfig, out_dir: Path) -> None:
    """Save exact YAML config snapshot & installed package freeze for A*/Q1 reproduction."""
    import subprocess
    import yaml

    (out_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    if cfg.save_env_freeze:
        try:
            freeze = subprocess.check_output(["pip", "freeze"], stderr=subprocess.DEVNULL, text=True)
            (out_dir / "env_freeze.txt").write_text(freeze, encoding="utf-8")
        except Exception:
            pass


def _discover_teacher_train_outputs(
    cfg: ExperimentConfig,
    fold_idx: Optional[int] = None,
) -> Optional[str]:
    """Auto-locate matching TRAIN-split soft targets for presets specifying `teacher_model`.

    Strictly checks `teacher_train_outputs.jsonl` (never test `predictions.jsonl`).
    """
    if cfg.run_mode != "train_and_eval":
        return None
    preset = get_model_presets().get(cfg.model_name, {})
    if cfg.model_overrides.get("teacher_preds_path") or preset.get("teacher_preds_path"):
        return None
    teacher_model = cfg.model_overrides.get("teacher_model") or preset.get("teacher_model")
    if not teacher_model:
        return None

    ds_tag = cfg.dataset_name
    if cfg.shared_subset_only:
        ds_tag = f"{ds_tag}_shared"
    if cfg.use_cv:
        ds_tag = f"{ds_tag}_{cfg.n_folds}fold"

    out_root = Path(cfg.output_root)
    rel = (Path(f"fold_{fold_idx}") / "teacher_train_outputs.jsonl") if fold_idx is not None else Path("teacher_train_outputs.jsonl")

    exact = out_root / f"{ds_tag}__{teacher_model}__train_and_eval__s{cfg.seed}" / rel
    if exact.exists():
        return str(exact)
    matches = sorted(out_root.glob(f"{ds_tag}__{teacher_model}__train_and_eval__s*/{rel.as_posix()}"))
    return str(matches[0]) if matches else None


def _run_single_split(
    cfg: ExperimentConfig,
    train_samples,
    val_samples,
    test_samples,
    dataset_meta: Dict[str, Any],
    out_dir: Path,
    device: str,
    fold_idx: Optional[int] = None,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    # Assign isolated per-run/per-fold/per-seed resume dir unless explicitly provided
    run_cfg = ExperimentConfig(**cfg.to_dict())
    run_cfg.model_overrides = dict(cfg.model_overrides)
    if run_cfg.resume_training and not run_cfg.resume_dir:
        run_cfg.resume_dir = str(out_dir / "_resume")

    # Auto-discover matching zero-leakage teacher train soft targets (if teacher was run earlier)
    auto_teacher = _discover_teacher_train_outputs(run_cfg, fold_idx=fold_idx)
    if auto_teacher:
        run_cfg.model_overrides["teacher_preds_path"] = auto_teacher
        print(f"[KD Auto-Discover] Using zero-leakage train teacher targets: {auto_teacher}", flush=True)
    elif run_cfg.run_mode == "train_and_eval" and get_model_presets().get(run_cfg.model_name, {}).get("teacher_model") and not run_cfg.model_overrides.get("teacher_preds_path"):
        t_name = get_model_presets()[run_cfg.model_name]["teacher_model"]
        print(f"[KD Auto-Discover] No teacher_train_outputs.jsonl found for `{t_name}`; using EMA self-KD fallback.", flush=True)

    _save_repro_snapshot(run_cfg, out_dir)
    model = build_model(run_cfg, device=device)

    if cfg.checkpoint_path:
        print(f"[Checkpoint] Loading weights from {cfg.checkpoint_path}")
        model.load_checkpoint(cfg.checkpoint_path)

    train_info: Dict[str, Any] = {"trained": False, "epochs": 0, "history": []}
    if cfg.run_mode == "train_and_eval":
        train_info = model.fit(train_samples, val_samples)
        if cfg.save_checkpoint:
            ckpt_dir = out_dir / "checkpoint"
            model.save_checkpoint(str(ckpt_dir))
            train_info["checkpoint_dir"] = str(ckpt_dir)
        if hasattr(model, "export_train_soft_targets"):
            forbidden_imgs = {s.image_id for s in (val_samples + test_samples)}
            t_out = model.export_train_soft_targets(
                train_samples,
                out_dir / "teacher_train_outputs.jsonl",
                forbidden_image_ids=forbidden_imgs,
            )
            if t_out is not None:
                train_info["teacher_train_outputs"] = str(t_out)
    elif cfg.run_mode == "zero_shot" and model.preset.get("backend") == "majority":
        train_info = model.fit(train_samples, val_samples)

    if test_samples:
        eval_split = test_samples
        eval_split_name = "test"
    elif val_samples:
        eval_split = val_samples
        eval_split_name = "val"
        print(f"[WARNING] `test` split is empty; falling back to `val` split ({len(val_samples)} QA).", flush=True)
    else:
        raise RuntimeError(
            "Evaluation split is empty! Check dataset annotations. "
            "Use DATASET_NAME='floodnet' (auto-download) or official FloodNet-VQA V2.0 via LOCAL_DATASET_DIR."
        )

    preds = model.predict(eval_split)
    metrics = compute_all_metrics(preds)
    cis = _compute_run_cis(preds, n_iters=cfg.bootstrap_iters, seed=cfg.seed)
    efficiency = profile_model_efficiency(
        model,
        eval_split[: max(cfg.profile_warmup + cfg.profile_iters, 5)],
        warmup=cfg.profile_warmup,
        iters=cfg.profile_iters,
    )

    pred_dicts = [p.to_dict() for p in preds]
    if cfg.save_predictions:
        save_jsonl(pred_dicts, out_dir / "predictions.jsonl")

    paired_stats = None
    if cfg.reference_run_dir:
        ref_pred_file = Path(cfg.reference_run_dir) / "predictions.jsonl"
        if ref_pred_file.exists():
            ref_preds = load_jsonl(ref_pred_file)
            paired_stats = {
                "reference_dir": str(cfg.reference_run_dir),
                "mcnemar": mcnemar_test(pred_dicts, ref_preds),
                "paired_bootstrap": paired_bootstrap_test(pred_dicts, ref_preds, seed=cfg.seed),
            }

    summary: Dict[str, Any] = {
        "exp_name": out_dir.name,
        "dataset_name": cfg.dataset_name,
        "eval_dataset_name": cfg.eval_dataset_name or cfg.dataset_name,
        "eval_split": eval_split_name,
        "model_name": cfg.model_name,
        "run_mode": cfg.run_mode,
        "recipe_source": cfg.recipe_source,
        "seed": cfg.seed,
        "config": run_cfg.to_dict(),
        "dataset_meta": dataset_meta,
        "hardware": get_hardware_info(),
        "train_info": train_info,
        "metrics": metrics,
        "bootstrap_ci": cis,
        "efficiency": efficiency,
        "paired_stats": paired_stats,
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
    }

    export_run_tables(summary, out_dir)
    if cfg.save_plots:
        generate_all_plots(preds, summary, out_dir)
    return summary


def run_experiment(cfg: ExperimentConfig) -> Dict[str, Any]:
    """Execute full end-to-end benchmark: download -> validate -> train/eval -> profile -> stats -> tables -> plots."""
    cfg = resolve_config_recipe(cfg)
    if cfg.run_mode == "zero_shot":
        print(
            f"[Recipe] {cfg.model_name} on {cfg.dataset_name} (use_cv={cfg.use_cv}, n_folds={cfg.n_folds}) -> "
            f"zero_shot (no training), eval_batch_size={cfg.eval_batch_size}",
            flush=True,
        )
    else:
        print(
            f"[Recipe] {cfg.model_name} on {cfg.dataset_name} (use_cv={cfg.use_cv}, n_folds={cfg.n_folds}) -> "
            f"epochs={cfg.epochs}, batch_size={cfg.batch_size}, eval_batch_size={cfg.eval_batch_size}, "
            f"grad_accum={cfg.grad_accum_steps}, lr={cfg.lr} | {cfg.recipe_source}",
            flush=True,
        )
    # Optional multi-seed loop (mean ± std across seeds!)
    if cfg.seeds and len(cfg.seeds) > 1:
        seed_summaries: List[Dict[str, Any]] = []
        base_name = cfg.resolved_exp_name()
        multi_dir = ensure_dir(Path(cfg.output_root) / f"{base_name}__multiseed")
        for sd in cfg.seeds:
            sub_cfg = ExperimentConfig(**{**cfg.to_dict(), "seed": int(sd), "seeds": None, "exp_name": f"{base_name}__multiseed/seed_{sd}"})
            seed_summaries.append(run_experiment(sub_cfg))
        agg = aggregate_seed_summaries(seed_summaries)
        ms_summary = {"exp_name": multi_dir.name, "mode": "multi_seed", "seeds": cfg.seeds, "aggregate": agg}
        save_json(ms_summary, multi_dir / "multiseed_summary.json")
        print(f"\n=== Multi-seed Complete ({cfg.seeds}): {agg['overall_accuracy']} ===")
        return ms_summary

    set_seed(cfg.seed, deterministic=cfg.deterministic)
    device = get_device() if cfg.device == "auto" else cfg.device
    cross_ds = bool(cfg.eval_dataset_name and cfg.eval_dataset_name != cfg.dataset_name)
    shared_only = cfg.shared_subset_only or cross_ds

    out_dir = ensure_dir(Path(cfg.output_root) / cfg.resolved_exp_name())
    print(f"=== Running `{cfg.resolved_exp_name()}` on device={device} ===")

    train_bundle = load_dataset_bundle(cfg.dataset_name, cfg, shared_only=shared_only)
    train_report = build_integrity_report(train_bundle)
    save_json(train_report, out_dir / "dataset_report.json")
    print(f"[Data] {cfg.dataset_name}: splits={ {k: v['num_qa'] for k, v in train_report['splits'].items()} } | leakage={train_report['image_leakage']}")

    # K-fold cross-validation mode (default ON for AIFloodSense!)
    if cfg.use_cv and not cross_ds:
        folds = make_kfold_bundles(train_bundle, n_folds=cfg.n_folds, seed=cfg.seed)
        fold_summaries: List[Dict[str, Any]] = []
        for fi, fb in enumerate(folds):
            print(f"\n--- Fold {fi + 1}/{cfg.n_folds} ---", flush=True)
            set_seed(cfg.seed + fi)
            fdir = ensure_dir(out_dir / f"fold_{fi}")
            existing_sum = fdir / "summary.json"
            if cfg.resume_training and existing_sum.exists():
                fs = load_json(existing_sum)
                print(f"[Resume] Fold {fi + 1}/{cfg.n_folds} already completed (acc={fs['metrics']['overall_accuracy']*100:.2f}%), skipping.", flush=True)
            else:
                fs = _run_single_split(cfg, fb.train, fb.val, fb.test, fb.metadata, fdir, device, fold_idx=fi)
            fold_summaries.append(fs)
        agg = aggregate_seed_summaries(fold_summaries)
        cv_summary = {
            "exp_name": out_dir.name,
            "mode": f"{cfg.n_folds}-fold_cv",
            "dataset_name": cfg.dataset_name,
            "model_name": cfg.model_name,
            "run_mode": cfg.run_mode,
            "recipe_source": cfg.recipe_source,
            "aggregate": agg,
            "folds": [fs["metrics"]["overall_accuracy"] for fs in fold_summaries],
        }
        save_json(cv_summary, out_dir / "cv_summary.json")
        print(f"\n=== CV Complete ({cfg.n_folds} folds): {agg['overall_accuracy']} ===", flush=True)
        return cv_summary

    # Standard single-split or cross-dataset run
    if cross_ds:
        assert cfg.eval_dataset_name is not None
        eval_bundle = load_dataset_bundle(
            cfg.eval_dataset_name,
            cfg,
            local_dir_override=cfg.eval_local_dataset_dir,
            shared_only=True,
        )
        eval_report = build_integrity_report(eval_bundle)
        save_json(eval_report, out_dir / "eval_dataset_report.json")
        print(f"[Cross-Eval] {cfg.eval_dataset_name} (shared): splits={ {k: v['num_qa'] for k, v in eval_report['splits'].items()} }")
        eval_test = eval_bundle.test if eval_bundle.test else eval_bundle.val
        eval_meta = eval_bundle.metadata
    else:
        eval_test = train_bundle.test
        eval_meta = train_bundle.metadata

    summary = _run_single_split(
        cfg=cfg,
        train_samples=train_bundle.train,
        val_samples=train_bundle.val,
        test_samples=eval_test,
        dataset_meta=eval_meta,
        out_dir=out_dir,
        device=device,
    )
    print(f"\n=== Done! Outputs saved to: {out_dir} ===")
    print(f"Overall Acc: {summary['metrics']['overall_accuracy']*100:.2f}% | "
          f"Counting RMSE: {summary['metrics']['counting'].get('rmse')} | "
          f"Latency: {summary['efficiency'].get('latency_mean_ms')} ms")
    return summary
