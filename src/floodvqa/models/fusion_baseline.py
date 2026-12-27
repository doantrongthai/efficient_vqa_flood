"""Lightweight non-LLM multimodal fusion baselines (Kane & Khose 2022 style).

Supports any `timm` vision backbone + any HuggingFace text encoder + fusion (`mul`|`concat`|`add`)
with optional DUAL HEAD (classification head + range-free Huber/SmoothL1 counting regression head!).
Designed for fast training & low-latency Edge deployment on T4 / Jetson.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from floodvqa.data.transforms import (
    build_eval_transform,
    build_image_tensor_cache,
    build_train_transform,
    gpu_batch_transform,
    pil_to_uint8_tensor,
)
from floodvqa.models.base import BaseVQAModel, Prediction, make_prediction, register_model
from floodvqa.schema import VQASample
from floodvqa.utils import atomic_torch_save, get_amp_dtype, load_resume_checkpoint, save_json, save_jsonl


class _VQATorchDataset(Dataset):
    def __init__(
        self,
        samples: List[VQASample],
        transform,
        tokenizer,
        ans2idx: Dict[str, int],
        max_len: int = 32,
        image_cache: Optional[Dict[str, Any]] = None,
        img_size: int = 224,
    ):
        self.samples = samples
        self.transform = transform
        self.tokenizer = tokenizer
        self.ans2idx = ans2idx
        self.max_len = max_len
        self.image_cache = image_cache
        self.img_size = img_size
        # Pre-tokenize text (questions are short & repetitive -> huge Edge speedup!)
        self.encodings = tokenizer(
            [s.question for s in samples],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        if self.image_cache is not None:
            key = s.image_path or s.image_id
            img = self.image_cache.get(key)
            if img is None:
                img = pil_to_uint8_tensor(s.load_image(), img_size=self.img_size)
                self.image_cache[key] = img
        else:
            img = self.transform(s.load_image())
        cls_target = self.ans2idx.get(s.answer, -100) if not s.is_counting else -100
        num_target = float(s.answer_num) if (s.is_counting and s.answer_num is not None) else -1.0
        return {
            "pixel_values": img,
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "cls_target": torch.tensor(cls_target, dtype=torch.long),
            "num_target": torch.tensor(num_target, dtype=torch.float32),
            "is_counting": torch.tensor(1 if s.is_counting else 0, dtype=torch.long),
        }


class DualHeadFusionNet(nn.Module):
    """Shared lightweight vision+text encoder with mul/concat/add fusion and dual head."""

    def __init__(
        self,
        vision_backbone: str,
        text_backbone: str,
        num_classes: int,
        hidden_dim: int = 512,
        fusion_op: str = "mul",
        dropout: float = 0.2,
        dual_head: bool = True,
        freeze_vision: bool = False,
        freeze_text: bool = False,
    ):
        super().__init__()
        import timm
        from transformers import AutoModel

        self.fusion_op = fusion_op
        self.dual_head = dual_head

        self.vision = timm.create_model(vision_backbone, pretrained=True, num_classes=0)
        vis_dim = self.vision.num_features
        self.text = AutoModel.from_pretrained(text_backbone)
        txt_dim = self.text.config.hidden_size

        if freeze_vision:
            for p in self.vision.parameters():
                p.requires_grad = False
        if freeze_text:
            for p in self.text.parameters():
                p.requires_grad = False

        self.vis_proj = nn.Sequential(nn.Linear(vis_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.txt_proj = nn.Sequential(nn.Linear(txt_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        fused_dim = hidden_dim * 2 if fusion_op == "concat" else hidden_dim
        self.trunk = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_head = nn.Linear(hidden_dim, max(1, num_classes))
        if dual_head:
            self.count_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
            )
        else:
            self.count_head = None

    def encode_vision(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.vis_proj(self.vision(pixel_values))

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.text(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return self.txt_proj(pooled)

    def fuse_and_predict(self, vis_feat: torch.Tensor, txt_feat: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.fusion_op == "concat":
            fused = torch.cat([vis_feat, txt_feat], dim=-1)
        elif self.fusion_op == "add":
            fused = vis_feat + txt_feat
        else:  # "mul" (default, best in Kane & Khose 2022)
            fused = vis_feat * txt_feat
        h = self.trunk(fused)
        logits = self.cls_head(h)
        count_pred = F.softplus(self.count_head(h).squeeze(-1)) if self.count_head is not None else None
        return logits, count_pred

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        v = self.encode_vision(pixel_values)
        t = self.encode_text(input_ids, attention_mask)
        return self.fuse_and_predict(v, t)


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


@register_model("fusion")
class FusionBaselineModel(BaseVQAModel):
    """Trainable lightweight Vision+Text Fusion Baseline."""

    def __init__(self, model_name: str, preset: Dict[str, Any], cfg, device: str):
        super().__init__(model_name, preset, cfg, device)
        self.img_size = int(preset.get("img_size", 224))
        self.dual_head = bool(preset.get("dual_head", True))
        self.cache_images_in_ram = bool(preset.get("cache_images_in_ram", True))
        self._image_cache: Optional[Dict[str, Any]] = {} if self.cache_images_in_ram else None
        self.tokenizer = None
        self.net: Optional[DualHeadFusionNet] = None
        self.ans2idx: Dict[str, int] = {}
        self.idx2ans: Dict[int, str] = {}
        self.eval_tf = None
        self.amp_dtype_str = get_amp_dtype(device) if cfg.use_amp else "fp32"

    def _build_vocab(self, samples: List[VQASample]) -> None:
        vocab = sorted({s.answer for s in samples if (not s.is_counting if self.dual_head else True)})
        if not vocab:
            vocab = ["yes", "no"]
        self.ans2idx = {a: i for i, a in enumerate(vocab)}
        self.idx2ans = {i: a for a, i in self.ans2idx.items()}

    def _init_net(self) -> None:
        from transformers import AutoTokenizer

        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.preset["text_backbone"])
        if self.eval_tf is None:
            self.eval_tf = build_eval_transform(self.img_size)
        if self.net is None:
            self.net = DualHeadFusionNet(
                vision_backbone=self.preset["vision_backbone"],
                text_backbone=self.preset["text_backbone"],
                num_classes=len(self.ans2idx),
                hidden_dim=int(self.preset.get("hidden_dim", 512)),
                fusion_op=self.preset.get("fusion_op", "mul"),
                dropout=float(self.preset.get("dropout", 0.2)),
                dual_head=self.dual_head,
                freeze_vision=bool(self.preset.get("freeze_vision", False)),
                freeze_text=bool(self.preset.get("freeze_text", False)),
            ).to(self.device)

    def _amp_ctx(self):
        if self.device == "cuda" and self.amp_dtype_str in {"fp16", "bf16"}:
            dtype = torch.float16 if self.amp_dtype_str == "fp16" else torch.bfloat16
            return torch.amp.autocast("cuda", dtype=dtype)
        return torch.amp.autocast("cpu", enabled=False)

    def fit(self, train_samples: List[VQASample], val_samples: List[VQASample]) -> Dict[str, Any]:
        from pathlib import Path

        resume_ckpt = load_resume_checkpoint(self.cfg.resume_dir) if self.cfg.resume_training else None
        if resume_ckpt is not None and "extra" in resume_ckpt:
            self.ans2idx = {str(k): int(v) for k, v in resume_ckpt["extra"]["ans2idx"].items()}
            self.idx2ans = {v: k for k, v in self.ans2idx.items()}
        else:
            self._build_vocab(train_samples)
        self._init_net()
        assert self.net is not None

        tr_unique = len({(s.image_path or s.image_id) for s in train_samples})
        use_cache = self.cache_images_in_ram and tr_unique <= 4000
        img_cache: Optional[Dict[str, Any]] = None
        if use_cache:
            img_cache = build_image_tensor_cache(
                train_samples,
                img_size=self.img_size,
                cache=self._image_cache,
                desc=f"[{self.model_name}] Cache train imgs",
            )
            self._image_cache = img_cache

        tr_ds = _VQATorchDataset(
            train_samples,
            None if use_cache else build_train_transform(self.img_size),
            self.tokenizer,
            self.ans2idx,
            image_cache=img_cache,
            img_size=self.img_size,
        )
        gen = torch.Generator().manual_seed(self.cfg.seed)
        tr_loader = DataLoader(
            tr_ds,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            generator=gen,
            num_workers=0 if use_cache else self.cfg.num_workers,
            pin_memory=(self.device == "cuda"),
        )

        trainable_params = [p for p in self.net.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        total_steps = max(1, len(tr_loader) * self.cfg.epochs)
        warmup_steps = int(total_steps * self.cfg.warmup_ratio)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=(self.device == "cuda" and self.amp_dtype_str == "fp16"))

        best_score = -1.0
        best_state = None
        history: List[Dict[str, Any]] = []
        start_epoch = 1
        resumed_from = 0

        if resume_ckpt is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in resume_ckpt["model_state"].items()})
            optimizer.load_state_dict(resume_ckpt["optimizer_state"])
            scheduler.load_state_dict(resume_ckpt["scheduler_state"])
            if scaler.is_enabled() and resume_ckpt.get("scaler_state"):
                scaler.load_state_dict(resume_ckpt["scaler_state"])
            best_score = float(resume_ckpt.get("best_score", -1.0))
            best_state = resume_ckpt.get("best_state")
            history = list(resume_ckpt.get("history", []))
            resumed_from = int(resume_ckpt.get("epoch", 0))
            start_epoch = resumed_from + 1
            print(f"[{self.model_name}] Resumed from epoch {resumed_from}/{self.cfg.epochs} (best_val={best_score:.5f})", flush=True)

        for ep in range(start_epoch, self.cfg.epochs + 1):
            t_ep = time.perf_counter()
            self.net.train()
            running_loss = 0.0
            n_batches = 0

            pbar = tqdm(tr_loader, desc=f"[{self.model_name}] Ep {ep}/{self.cfg.epochs}", leave=False)
            for batch in pbar:
                pv = batch["pixel_values"].to(self.device, non_blocking=True)
                if pv.dtype == torch.uint8:
                    pv = gpu_batch_transform(pv, train=True)
                ids = batch["input_ids"].to(self.device, non_blocking=True)
                mask = batch["attention_mask"].to(self.device, non_blocking=True)
                cls_t = batch["cls_target"].to(self.device, non_blocking=True)
                num_t = batch["num_target"].to(self.device, non_blocking=True)
                is_cnt = batch["is_counting"].to(self.device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with self._amp_ctx():
                    logits, cnt_pred = self.net(pv, ids, mask)
                    loss = torch.tensor(0.0, device=self.device)
                    has_cls = (cls_t != -100).any()
                    if has_cls:
                        loss = loss + F.cross_entropy(logits, cls_t, ignore_index=-100)
                    if self.dual_head and cnt_pred is not None:
                        cnt_mask = (is_cnt == 1) & (num_t >= 0)
                        if cnt_mask.any():
                            loss = loss + 0.5 * F.smooth_l1_loss(cnt_pred[cnt_mask], num_t[cnt_mask], beta=1.0)

                if loss.requires_grad:
                    prev_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, self.cfg.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    if (not scaler.is_enabled()) or (scaler.get_scale() >= prev_scale):
                        scheduler.step()
                running_loss += float(loss.detach().cpu())
                n_batches += 1
                pbar.set_postfix(loss=f"{running_loss / n_batches:.4f}")

            avg_loss = running_loss / max(1, n_batches)
            ep_info: Dict[str, Any] = {
                "epoch": ep,
                "train_loss": round(avg_loss, 5),
                "epoch_sec": round(time.perf_counter() - t_ep, 2),
            }

            if val_samples:
                val_preds = self.predict(val_samples)
                val_acc = sum(1 for p in val_preds if p.correct) / max(1, len(val_preds))
                ep_info["val_acc"] = round(val_acc, 5)
                if val_acc >= best_score:
                    best_score = val_acc
                    best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            history.append(ep_info)
            if self.cfg.resume_training and self.cfg.resume_dir:
                atomic_torch_save(
                    {
                        "epoch": ep,
                        "model_state": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(),
                        "scaler_state": scaler.state_dict() if scaler.is_enabled() else None,
                        "best_score": best_score,
                        "best_state": best_state,
                        "history": history,
                        "extra": {"ans2idx": self.ans2idx},
                    },
                    Path(self.cfg.resume_dir) / "epoch_state.pt",
                )
            print(f"[{self.model_name}] Epoch {ep}/{self.cfg.epochs} | {ep_info}", flush=True)

        if best_state is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.train_history = history
        return {"trained": True, "epochs": self.cfg.epochs, "resumed_from_epoch": resumed_from, "best_val_acc": best_score, "history": history}

    @torch.no_grad()
    def predict(self, samples: List[VQASample]) -> List[Prediction]:
        if not samples:
            return []
        if self.net is None:
            self._build_vocab(samples)
            self._init_net()
        assert self.net is not None
        self.net.eval()

        ev_unique = len({(s.image_path or s.image_id) for s in samples})
        use_cache = self.cache_images_in_ram and ev_unique <= 4000
        img_cache: Optional[Dict[str, Any]] = None
        if use_cache:
            img_cache = build_image_tensor_cache(
                samples,
                img_size=self.img_size,
                cache=self._image_cache,
                desc=f"[{self.model_name}] Cache eval imgs",
            )
            self._image_cache = img_cache

        ds = _VQATorchDataset(
            samples,
            None if use_cache else self.eval_tf,
            self.tokenizer,
            self.ans2idx,
            image_cache=img_cache,
            img_size=self.img_size,
        )
        loader = DataLoader(ds, batch_size=self.cfg.eval_batch_size, shuffle=False, num_workers=0)

        preds: List[Prediction] = []
        offset = 0
        it = tqdm(loader, desc=f"[{self.model_name}] Eval", leave=False) if len(samples) >= 32 else loader
        for batch in it:
            t0 = time.perf_counter()
            pv = batch["pixel_values"].to(self.device)
            if pv.dtype == torch.uint8:
                pv = gpu_batch_transform(pv, train=False)
            ids = batch["input_ids"].to(self.device)
            mask = batch["attention_mask"].to(self.device)
            with self._amp_ctx():
                logits, cnt_pred = self.net(pv, ids, mask)
                probs = F.softmax(logits.float(), dim=-1)
                conf_cls, idx_cls = probs.max(dim=-1)
            batch_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(pv))

            for i in range(len(pv)):
                s = samples[offset + i]
                if s.is_counting and self.dual_head and cnt_pred is not None:
                    num = float(max(0.0, cnt_pred[i].item()))
                    raw = str(int(round(num)))
                    # Distance-from-integer heuristic confidence for regression heads
                    frac_err = abs(num - round(num))
                    conf = float(max(0.1, min(0.99, 1.0 - 1.5 * frac_err)))
                    preds.append(make_prediction(s, raw, confidence=conf, pred_num_override=num, latency_ms=batch_ms))
                else:
                    ans = self.idx2ans.get(int(idx_cls[i].item()), "")
                    conf = float(conf_cls[i].item())
                    preds.append(make_prediction(s, ans, confidence=conf, latency_ms=batch_ms))
            offset += len(pv)
        return preds

    @torch.no_grad()
    def profile_single(self, sample: VQASample) -> Dict[str, float]:
        if self.net is None:
            self._build_vocab([sample])
            self._init_net()
        assert self.net is not None
        self.net.eval()

        def _sync():
            if self.device == "cuda":
                torch.cuda.synchronize()

        t_io0 = time.perf_counter()
        pil_img = sample.load_image()
        t0 = time.perf_counter()
        pv = self.eval_tf(pil_img).unsqueeze(0).to(self.device)
        enc = self.tokenizer([sample.question], return_tensors="pt", truncation=True, max_length=32)
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        _sync()
        t1 = time.perf_counter()

        with self._amp_ctx():
            v = self.net.encode_vision(pv)
            t = self.net.encode_text(ids, mask)
        _sync()
        t2 = time.perf_counter()

        with self._amp_ctx():
            _ = self.net.fuse_and_predict(v, t)
        _sync()
        t3 = time.perf_counter()

        return {
            "io_ms": (t0 - t_io0) * 1000.0,
            "preprocess_ms": (t1 - t0) * 1000.0,
            "encode_ms": (t2 - t1) * 1000.0,
            "head_or_decode_ms": (t3 - t2) * 1000.0,
            "total_ms": (t3 - t0) * 1000.0,
        }

    def parameter_summary(self) -> Dict[str, Any]:
        return _count_torch_params(self.net) if self.net is not None else super().parameter_summary()

    def get_torch_module(self):
        return self.net

    def save_checkpoint(self, ckpt_dir: str) -> None:
        if self.net is None:
            return
        from pathlib import Path
        from floodvqa.utils import ensure_dir, save_json

        out = ensure_dir(Path(ckpt_dir))
        torch.save(self.net.state_dict(), out / "model.pt")
        save_json({"ans2idx": self.ans2idx, "preset": self.preset}, out / "meta.json")

    def load_checkpoint(self, ckpt_dir: str) -> None:
        from pathlib import Path
        from floodvqa.utils import load_json

        p = Path(ckpt_dir)
        meta = load_json(p / "meta.json")
        self.ans2idx = {str(k): int(v) for k, v in meta["ans2idx"].items()}
        self.idx2ans = {v: k for k, v in self.ans2idx.items()}
        self._init_net()
        assert self.net is not None
        state = torch.load(p / "model.pt", map_location=self.device, weights_only=True)
        self.net.load_state_dict(state)

    @torch.no_grad()
    def export_train_soft_targets(
        self,
        train_samples: List[VQASample],
        out_path: str | Path,
        forbidden_image_ids: Optional[set] = None,
    ) -> Optional[Path]:
        """Export zero-leakage TRAIN-split soft logits & continuous count predictions for KD."""
        from pathlib import Path as _Path

        if self.net is None or not train_samples:
            return None
        train_imgs = {s.image_id for s in train_samples}
        if forbidden_image_ids and (train_imgs & forbidden_image_ids):
            raise ValueError("Refusing to export teacher soft targets overlapping val/test images!")

        self.net.eval()
        tr_unique = len({(s.image_path or s.image_id) for s in train_samples})
        use_cache = self.cache_images_in_ram and tr_unique <= 4000
        img_cache = (
            build_image_tensor_cache(train_samples, img_size=self.img_size, cache=self._image_cache)
            if use_cache
            else None
        )
        ds = _VQATorchDataset(
            train_samples,
            None if use_cache else self.eval_tf,
            self.tokenizer,
            self.ans2idx,
            image_cache=img_cache,
            img_size=self.img_size,
        )
        loader = DataLoader(ds, batch_size=self.cfg.eval_batch_size, shuffle=False, num_workers=0)

        ans_vocab = [self.idx2ans[i] for i in range(len(self.idx2ans))]
        rows: List[Dict[str, Any]] = []
        offset = 0
        for batch in loader:
            pv = batch["pixel_values"].to(self.device)
            if pv.dtype == torch.uint8:
                pv = gpu_batch_transform(pv, train=False)
            ids = batch["input_ids"].to(self.device)
            mask = batch["attention_mask"].to(self.device)
            with self._amp_ctx():
                logits, cnt_pred = self.net(pv, ids, mask)
                logits_f = logits.float().cpu()
                probs_f = F.softmax(logits_f, dim=-1)
                confs_f, idxs_f = probs_f.max(dim=-1)
                cnt_f = cnt_pred.float().cpu() if cnt_pred is not None else None

            for i in range(len(pv)):
                s = train_samples[offset + i]
                if s.is_counting and self.dual_head and cnt_f is not None:
                    num = float(max(0.0, cnt_f[i].item()))
                    frac_err = abs(num - round(num))
                    conf = float(max(0.1, min(0.99, 1.0 - 1.5 * frac_err)))
                    rows.append(
                        {
                            "sample_id": str(s.sample_id),
                            "image_id": str(s.image_id),
                            "is_counting": True,
                            "pred_answer": str(int(round(num))),
                            "pred_num": round(num, 4),
                            "confidence": round(conf, 4),
                        }
                    )
                else:
                    idx_c = int(idxs_f[i].item())
                    rows.append(
                        {
                            "sample_id": str(s.sample_id),
                            "image_id": str(s.image_id),
                            "is_counting": False,
                            "pred_answer": self.idx2ans.get(idx_c, ""),
                            "pred_num": None,
                            "confidence": round(float(confs_f[i].item()), 4),
                            "logits": [round(float(v), 4) for v in logits_f[i].tolist()],
                        }
                    )
            offset += len(pv)

        p = _Path(out_path)
        save_jsonl(rows, p)
        save_json(
            {
                "model_name": self.model_name,
                "split": "train",
                "n_samples": len(rows),
                "n_images": len(train_imgs),
                "train_image_ids": sorted(train_imgs),
                "ans_vocab": ans_vocab,
                "has_logits": True,
            },
            p.parent / "teacher_train_meta.json",
        )
        print(f"[{self.model_name}] Saved zero-leakage train soft targets ({len(rows)} rows, {len(train_imgs)} imgs) -> {p}", flush=True)
        return p
