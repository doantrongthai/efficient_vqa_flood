"""CLI entry point mirroring Colab Notebook Cell 1."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from floodvqa.config import ExperimentConfig
from floodvqa.runner import run_experiment


def main():
    ap = argparse.ArgumentParser(description="Run Efficient Flood VQA Benchmark")
    ap.add_argument("--dataset", default="floodnet", help="Dataset name: floodnet | aifloodsense | rescuenet")
    ap.add_argument("--eval-dataset", default=None, help="Optional target dataset for cross-dataset eval")
    ap.add_argument("--model", default="floodgraph_hr_femto_320", help="Model preset key (see configs/models.yaml)")
    ap.add_argument("--mode", default="train_and_eval", choices=["zero_shot", "train_and_eval", "eval_only"])
    ap.add_argument("--exp-name", default=None)
    ap.add_argument("--shared-only", action="store_true")
    ap.add_argument("--use-cv", action="store_true", default=None, help="Force enable k-fold CV (default: auto from datasets.yaml)")
    ap.add_argument("--no-cv", action="store_true", help="Force disable k-fold CV (e.g. run AIFloodSense official split)")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=None, help="Override recommended epochs from configs/models.yaml")
    ap.add_argument("--batch-size", type=int, default=None, help="Override recommended batch_size")
    ap.add_argument("--eval-batch-size", type=int, default=None, help="Override recommended eval_batch_size")
    ap.add_argument("--grad-accum", type=int, default=None, help="Override recommended grad_accum_steps")
    ap.add_argument("--lr", type=float, default=None, help="Override recommended learning rate")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="Optional multi-seed list, e.g. --seeds 42 43 44")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--save-ckpt", action="store_true")
    ap.add_argument("--ckpt-path", default=None, help="Checkpoint dir to load for eval_only / cross-dataset eval")
    ap.add_argument("--no-resume", action="store_true", help="Disable atomic per-epoch resume checkpointing")
    ap.add_argument("--resume-dir", default=None, help="Custom directory containing epoch_state.pt to continue training")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-eval", type=int, default=None)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--output-root", default="./outputs")
    ap.add_argument("--local-dir", default=None)
    ap.add_argument("--eval-local-dir", default=None)
    ap.add_argument("--ref-run", default=None, help="Reference baseline output dir for McNemar / paired bootstrap")
    ap.add_argument("--no-lora", action="store_true")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    cfg = ExperimentConfig(
        dataset_name=args.dataset,
        eval_dataset_name=args.eval_dataset,
        model_name=args.model,
        run_mode=args.mode,
        exp_name=args.exp_name,
        shared_subset_only=args.shared_only,
        use_cv=False if args.no_cv else args.use_cv,
        n_folds=args.n_folds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        seed=args.seed,
        seeds=args.seeds,
        deterministic=args.deterministic,
        save_checkpoint=args.save_ckpt,
        checkpoint_path=args.ckpt_path,
        resume_training=not args.no_resume,
        resume_dir=args.resume_dir,
        max_train_samples=args.max_train,
        max_eval_samples=args.max_eval,
        data_root=args.data_root,
        output_root=args.output_root,
        local_dataset_dir=args.local_dir,
        eval_local_dataset_dir=args.eval_local_dir,
        reference_run_dir=args.ref_run,
        use_lora=not args.no_lora,
        save_plots=not args.no_plots,
    )
    run_experiment(cfg)


if __name__ == "__main__":
    main()
