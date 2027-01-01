"""Base model contract, Prediction schema, and plugin registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Type

import torch
import torch.nn as nn

from floodvqa.config import ExperimentConfig, get_model_presets
from floodvqa.schema import VQASample, normalize_answer, parse_number


@dataclass
class Prediction:
    """Standardized per-sample prediction consumed by metrics, stats, tables & plots."""

    sample_id: str
    image_id: str
    dataset: str
    split: str
    category: str
    raw_question_type: str
    shared_task: Optional[str]
    is_counting: bool
    question: str
    gt_answer: str
    gt_num: Optional[float]
    raw_prediction: str
    pred_answer: str
    pred_num: Optional[float]
    confidence: float  # [0, 1]
    correct: bool
    latency_ms: float = 0.0
    preprocess_ms: float = 0.0
    encode_ms: float = 0.0
    head_or_decode_ms: float = 0.0
    original_question: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def make_prediction(
    sample: VQASample,
    raw_prediction: str,
    confidence: float = 0.5,
    pred_num_override: Optional[float] = None,
    latency_ms: float = 0.0,
    preprocess_ms: float = 0.0,
    encode_ms: float = 0.0,
    head_or_decode_ms: float = 0.0,
) -> Prediction:
    """Build a canonical Prediction record with consistent normalization & exact-match scoring."""
    pred_norm, _, parsed_num = normalize_answer(
        raw_prediction,
        category=sample.category,
        question=sample.question,
    )
    if sample.is_counting:
        pred_num = float(pred_num_override) if pred_num_override is not None else parsed_num
        if pred_num is not None:
            pred_num = max(0.0, pred_num)
            pred_norm = str(int(round(pred_num)))
        gt_num = sample.answer_num if sample.answer_num is not None else parse_number(sample.answer)
        correct = (pred_num is not None and gt_num is not None and int(round(pred_num)) == int(round(gt_num))) or (
            pred_norm == sample.answer
        )
    else:
        pred_num = None
        gt_num = None
        correct = pred_norm == sample.answer

    conf = float(min(1.0, max(0.0, confidence)))
    return Prediction(
        sample_id=sample.sample_id,
        image_id=sample.image_id,
        dataset=sample.dataset,
        split=sample.split,
        category=sample.category,
        raw_question_type=sample.raw_question_type,
        shared_task=sample.shared_task,
        is_counting=sample.is_counting,
        question=sample.question,
        gt_answer=sample.answer,
        gt_num=gt_num,
        raw_prediction=str(raw_prediction),
        pred_answer=pred_norm,
        pred_num=pred_num,
        confidence=conf,
        correct=bool(correct),
        latency_ms=float(latency_ms),
        preprocess_ms=float(preprocess_ms),
        encode_ms=float(encode_ms),
        head_or_decode_ms=float(head_or_decode_ms),
        original_question=str(sample.meta.get("original_question", sample.question)),
    )


class BaseVQAModel(ABC):
    """Plugin interface every baseline and proposed method implements."""

    def __init__(self, model_name: str, preset: Dict[str, Any], cfg: ExperimentConfig, device: str):
        self.model_name = model_name
        self.preset = preset
        self.cfg = cfg
        self.device = device
        self.train_history: List[Dict[str, Any]] = []

    def fit(self, train_samples: List[VQASample], val_samples: List[VQASample]) -> Dict[str, Any]:
        """Fine-tune model. Zero-shot or sanity models may override lightly."""
        return {"trained": False, "epochs": 0, "history": []}

    @abstractmethod
    def predict(self, samples: List[VQASample]) -> List[Prediction]:
        """Run inference and return one Prediction per sample."""

    def profile_single(self, sample: VQASample) -> Dict[str, float]:
        """Profile a single batch=1 inference breakdown in milliseconds.

        Subclasses can override to report preprocess_ms, encode_ms, head_or_decode_ms.
        """
        import time

        t0 = time.perf_counter()
        _ = self.predict([sample])
        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "preprocess_ms": 0.0,
            "encode_ms": 0.0,
            "head_or_decode_ms": total_ms,
            "total_ms": total_ms,
        }

    def parameter_summary(self) -> Dict[str, Any]:
        """Return total/trainable param counts and estimated weight memory in MB."""
        return {
            "params_total": 0,
            "params_trainable": 0,
            "params_total_m": 0.0,
            "params_trainable_m": 0.0,
            "est_size_mb": 0.0,
        }

    def get_torch_module(self):
        """Return underlying nn.Module if available (used for FLOPs profiling)."""
        return None

    def save_checkpoint(self, ckpt_dir: str) -> None:
        """Persist trained weights / vocabulary / adapter for exact reproduction & eval_only."""
        return None

    def load_checkpoint(self, ckpt_dir: str) -> None:
        """Reload weights saved by `save_checkpoint`."""
        raise NotImplementedError(f"{self.__class__.__name__} does not implement load_checkpoint().")


def _logical_param_count(p: torch.nn.Parameter) -> int:
    """Return true logical parameter count, accounting for bitsandbytes 4-bit packed tensors."""
    qs = getattr(p, "quant_state", None)
    if qs is not None:
        shape = getattr(qs, "shape", None)
        if shape is None and isinstance(qs, dict):
            shape = qs.get("shape")
        if shape is not None:
            return int(math.prod(int(d) for d in shape))
        # Fallback if a 4-bit tensor lacks shape metadata: 2 packed 4-bit weights per uint8 byte
        if p.dtype == torch.uint8:
            return int(p.numel() * 2)
    return int(p.numel())


def _count_torch_params(module: nn.Module) -> Dict[str, Any]:
    total = 0
    trainable = 0
    size_bytes = 0
    has_quantized = False
    for p in module.parameters():
        n = _logical_param_count(p)
        if n != p.numel():
            has_quantized = True
        total += n
        size_bytes += p.numel() * p.element_size()
        if p.requires_grad:
            trainable += n
    size_mb = size_bytes / (1024**2)
    return {
        "params_total": int(total),
        "params_trainable": int(trainable),
        "params_total_m": round(total / 1e6, 3),
        "params_trainable_m": round(trainable / 1e6, 3),
        "est_size_mb": round(size_mb, 2),
        "quantized_4bit_detected": has_quantized,
    }


_MODEL_REGISTRY: Dict[str, Type[BaseVQAModel]] = {}


def register_model(backend_name: str) -> Callable[[Type[BaseVQAModel]], Type[BaseVQAModel]]:
    """Decorator registering a model backend key referenced in `configs/models.yaml`."""

    def decorator(cls: Type[BaseVQAModel]) -> Type[BaseVQAModel]:
        _MODEL_REGISTRY[backend_name] = cls
        return cls

    return decorator


def list_registered_backends() -> List[str]:
    return sorted(_MODEL_REGISTRY.keys())


def build_model(cfg: ExperimentConfig, device: str) -> BaseVQAModel:
    presets = get_model_presets()
    if cfg.model_name not in presets:
        raise ValueError(
            f"Unknown MODEL_NAME='{cfg.model_name}'. Available presets: {sorted(presets.keys())}"
        )
    preset = dict(presets[cfg.model_name])
    by_ds = preset.pop("by_dataset", None) or {}
    if cfg.dataset_name in by_ds and isinstance(by_ds[cfg.dataset_name], dict):
        preset.update(by_ds[cfg.dataset_name])
    preset.update(cfg.model_overrides)
    backend = preset["backend"]
    if backend not in _MODEL_REGISTRY:
        raise ValueError(
            f"Backend '{backend}' is not registered. Registered: {list_registered_backends()}"
        )
    cls = _MODEL_REGISTRY[backend]
    return cls(model_name=cfg.model_name, preset=preset, cfg=cfg, device=device)
