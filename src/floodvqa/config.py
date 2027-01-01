"""Experiment configuration dataclasses and YAML preset loader."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_dataset_presets() -> Dict[str, Dict[str, Any]]:
    return load_yaml(CONFIG_DIR / "datasets.yaml").get("datasets", {})


def get_model_presets() -> Dict[str, Dict[str, Any]]:
    return load_yaml(CONFIG_DIR / "models.yaml").get("models", {})


def get_recommended_recipe(model_name: str, dataset_name: str) -> Dict[str, Any]:
    """Return recommended training recipe for (model_name, dataset_name) from configs/models.yaml."""
    presets = get_model_presets()
    preset = presets.get(model_name, {})
    base = dict(preset.get("recommended_recipe") or {})
    by_ds = base.pop("by_dataset", None) or {}
    if dataset_name in by_ds and isinstance(by_ds[dataset_name], dict):
        base.update(by_ds[dataset_name])
    return {
        "epochs": int(base.get("epochs", 5)),
        "batch_size": int(base.get("batch_size", 16)),
        "eval_batch_size": int(base.get("eval_batch_size", 8)),
        "grad_accum_steps": int(base.get("grad_accum_steps", 1)),
        "lr": float(base.get("lr", 2e-4)),
        "val_ratio_if_missing": float(base.get("val_ratio_if_missing", 0.15)),
        "source": str(base.get("source", "default fallback")),
    }


@dataclass
class ExperimentConfig:
    """Single switchboard configuration matching Colab Cell 1."""

    # Core switches
    dataset_name: str = "floodnet"
    model_name: str = "floodgraph_hr_femto_320"
    run_mode: str = "train_and_eval"  # "zero_shot" | "train_and_eval" | "eval_only"
    exp_name: Optional[str] = None

    # Cross-dataset evaluation (optional)
    eval_dataset_name: Optional[str] = None  # e.g., train on floodnet, test on aifloodsense
    shared_subset_only: bool = False  # automatically forced True when dataset_name != eval_dataset_name

    # Reproducibility & splits
    seed: int = 42
    seeds: Optional[List[int]] = None  # optional multi-seed loop in runner (mean ± std!)
    deterministic: bool = False
    use_cv: Optional[bool] = None  # None -> auto from datasets.yaml (aifloodsense=True, floodnet/rescuenet=False)
    n_folds: int = 5
    val_ratio_if_missing: Optional[float] = None  # None -> auto from recipe (0.0 for fixed-ep official AIFloodSense VLM repros, 0.15 default)
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None

    # Training hyperparameters: None -> auto-resolved from model's `recommended_recipe` in configs/models.yaml!
    epochs: Optional[int] = None
    batch_size: Optional[int] = None
    eval_batch_size: Optional[int] = None
    grad_accum_steps: Optional[int] = None
    lr: Optional[float] = None
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    num_workers: int = 2
    use_amp: bool = True
    recipe_source: Optional[str] = None

    # VLM / LoRA / Quantization switches (None -> use preset defaults in configs/models.yaml)
    use_lora: bool = True
    lora_r: Optional[int] = None
    lora_alpha: Optional[int] = None
    lora_dropout: Optional[float] = None
    load_in_4bit: Optional[bool] = None  # None -> use preset default

    # Paths
    data_root: str = "./data"
    output_root: str = "./outputs"
    local_dataset_dir: Optional[str] = None
    eval_local_dataset_dir: Optional[str] = None
    aifloodsense_column_overrides: Dict[str, str] = field(default_factory=dict)

    # Evaluation / profiling / stats
    reference_run_dir: Optional[str] = None  # optional baseline run dir for paired significance tests
    bootstrap_iters: int = 1000
    profile_warmup: int = 5
    profile_iters: int = 30
    save_predictions: bool = True
    save_plots: bool = True
    save_checkpoint: bool = False
    checkpoint_path: Optional[str] = None  # optional path to load weights for eval_only / cross-dataset transfer
    resume_training: bool = True  # atomic per-epoch checkpointing & auto-resume ("continue training")
    resume_dir: Optional[str] = None  # None -> auto-set to <out_dir>/_resume per run/fold/seed
    save_env_freeze: bool = True
    device: str = "auto"

    # Extra overrides passed directly to model constructor
    model_overrides: Dict[str, Any] = field(default_factory=dict)

    def resolved_exp_name(self) -> str:
        if self.exp_name:
            return self.exp_name
        ds_tag = self.dataset_name
        if self.eval_dataset_name and self.eval_dataset_name != self.dataset_name:
            ds_tag = f"{self.dataset_name}_to_{self.eval_dataset_name}"
        elif self.shared_subset_only:
            ds_tag = f"{ds_tag}_shared"
        if self.use_cv:
            ds_tag = f"{ds_tag}_{self.n_folds}fold"
        return f"{ds_tag}__{self.model_name}__{self.run_mode}__s{self.seed}"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def resolve_config_recipe(cfg: ExperimentConfig) -> ExperimentConfig:
    """Resolve dataset CV default & model recommended_recipe for any None fields."""
    if cfg.use_cv is None:
        cross_ds = bool(cfg.eval_dataset_name and cfg.eval_dataset_name != cfg.dataset_name)
        if cross_ds:
            cfg.use_cv = False
        else:
            ds_preset = get_dataset_presets().get(cfg.dataset_name, {})
            cfg.use_cv = bool(ds_preset.get("default_use_cv", False))
            if cfg.use_cv and "default_n_folds" in ds_preset:
                cfg.n_folds = int(ds_preset["default_n_folds"])

    rec = get_recommended_recipe(cfg.model_name, cfg.dataset_name)
    if cfg.val_ratio_if_missing is None:
        cfg.val_ratio_if_missing = float(rec["val_ratio_if_missing"])
    overridden = []
    for key in ("epochs", "batch_size", "eval_batch_size", "grad_accum_steps", "lr"):
        if getattr(cfg, key) is None:
            setattr(cfg, key, rec[key])
        else:
            overridden.append(f"{key}={getattr(cfg, key)}")
    if overridden:
        cfg.recipe_source = f"{rec['source']} | manual overrides: {', '.join(overridden)}"
    else:
        cfg.recipe_source = rec["source"]
    return cfg
