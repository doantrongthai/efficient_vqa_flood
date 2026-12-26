"""Plug-and-play template for YOUR proposed Edge VQA method!

Implements a working, end-to-end trainable skeleton of **Evidence-Guided Dual-Path Edge VQA**:
  1. Shared lightweight spatial vision backbone (`timm` feature maps `B x C x H x W`)
  2. Micro Evidence Head (~<1M params): predicts soft `flood`, `building`, `sky` maps
     + differentiable `building_flood_contact` map = dilate(building) * flood * (1 - sky)
  3. Evidence-Conditioned Cross-Gating (FiLM + element-wise fusion with fast text encoder)
  4. Dual Readout:
       - Non-counting Answer Classifier Head
       - Range-Free Weakly-Supervised Counting Head (Huber / SmoothL1, works for 0-50 & 0-80!)
  5. Image-Level Logic Consistency Loss (penalizes flooded_count > total_count when both predicted)
  6. Learned Confidence Calibration Head (BCE against exact correctness for Edge abstention!)

To customize your paper's method: copy or edit this file, change `MODEL_NAME = "proposed_edge_vqa"`
in Colab Cell 1 (or register a new backend key via `@register_model("my_method")`).
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from floodvqa.data.transforms import build_eval_transform, build_train_transform
from floodvqa.models.base import BaseVQAModel, Prediction, make_prediction, register_model
from floodvqa.models.fusion_baseline import _VQATorchDataset, _count_torch_params
from floodvqa.schema import VQASample
from floodvqa.utils import atomic_torch_save, get_amp_dtype, load_resume_checkpoint


class MicroEvidenceModule(nn.Module):
    """Predicts 3 canonical soft evidence maps (flood, building, sky) + contact interaction map."""

    def __init__(self, in_channels: int, mid_channels: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.GELU(),
            nn.Conv2d(mid_channels, 3, kernel_size=1),  # [flood, building, sky]
        )

    def forward(self, feat_map: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(self.net(feat_map))
        flood = probs[:, 0:1]
        building = probs[:, 1:2]
        sky = probs[:, 2:3]
        # Suppress sky-reflection false positives on flood channel
        flood_clean = flood * (1.0 - sky.detach())
        # Differentiable morphological dilation around buildings to detect adjacent floodwater
        bldg_dilated = F.max_pool2d(building, kernel_size=3, stride=1, padding=1)
        contact = bldg_dilated * flood_clean
        return torch.cat([flood_clean, building, sky, contact], dim=1)  # B x 4 x H x W


class ProposedEdgeVQANet(nn.Module):
    """Evidence-Guided Dual-Path Edge VQA network (edit freely for your paper!)."""

    def __init__(
        self,
        vision_backbone: str,
        text_backbone: str,
        num_classes: int,
        hidden_dim: int = 384,
        dropout: float = 0.2,
    ):
        super().__init__()
        import timm
        from transformers import AutoModel

        self.vision = timm.create_model(vision_backbone, pretrained=True, features_only=True, out_indices=(-1,))
        vis_dim = self.vision.feature_info.channels()[-1]
        self.text = AutoModel.from_pretrained(text_backbone)
        txt_dim = self.text.config.hidden_size

        self.evidence = MicroEvidenceModule(vis_dim, mid_channels=64)
        self.ev_proj = nn.Sequential(nn.Linear(4 * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.vis_proj = nn.Sequential(nn.Linear(vis_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.txt_proj = nn.Sequential(nn.Linear(txt_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        # FiLM modulation conditioned on question embedding
        self.film_gamma = nn.Linear(hidden_dim, hidden_dim)
        self.film_beta = nn.Linear(hidden_dim, hidden_dim)

        self.trunk = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_head = nn.Linear(hidden_dim, max(1, num_classes))
        # Separate total, flooded & non-flooded counting readout (range-free, enables consistency penalty!)
        self.total_count_head = nn.Sequential(nn.Linear(hidden_dim + 8, 128), nn.GELU(), nn.Linear(128, 1))
        self.flooded_count_head = nn.Sequential(nn.Linear(hidden_dim + 8, 128), nn.GELU(), nn.Linear(128, 1))
        self.non_flooded_count_head = nn.Sequential(nn.Linear(hidden_dim + 8, 128), nn.GELU(), nn.Linear(128, 1))
        # Edge safety: learned correctness confidence estimator
        self.conf_head = nn.Sequential(nn.Linear(hidden_dim + 8, 64), nn.GELU(), nn.Linear(64, 1))

    def _pool_evidence(self, ev_map: torch.Tensor) -> torch.Tensor:
        # Concatenate spatial mean & spatial max -> captures both coverage and peak evidence
        ev_mean = ev_map.mean(dim=(-2, -1))
        ev_max = ev_map.amax(dim=(-2, -1))
        return torch.cat([ev_mean, ev_max], dim=-1)  # B x 8

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        feat_map = self.vision(pixel_values)[-1]  # B x C x H x W
        ev_map = self.evidence(feat_map)          # B x 4 x H x W
        ev_stats = self._pool_evidence(ev_map)    # B x 8

        # Evidence-weighted visual pooling
        attn_w = (ev_map[:, 0:1] + ev_map[:, 1:2] + 0.1).detach()
        vis_global = (feat_map * attn_w).sum(dim=(-2, -1)) / attn_w.sum(dim=(-2, -1)).clamp(min=1e-6)
        v = self.vis_proj(vis_global) + 0.25 * self.ev_proj(ev_stats)

        t_out = self.text(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        t_mask = attention_mask.unsqueeze(-1).float()
        t_pool = (t_out * t_mask).sum(dim=1) / t_mask.sum(dim=1).clamp(min=1e-6)
        t = self.txt_proj(t_pool)

        # FiLM + element-wise interaction
        h_mod = v * (1.0 + 0.5 * torch.tanh(self.film_gamma(t))) + 0.5 * self.film_beta(t)
        h = self.trunk(h_mod * t)

        h_cnt = torch.cat([h, ev_stats], dim=-1)
        logits = self.cls_head(h)
        pred_total = F.softplus(self.total_count_head(h_cnt).squeeze(-1))
        pred_flooded = F.softplus(self.flooded_count_head(h_cnt).squeeze(-1))
        pred_non_flooded = F.softplus(self.non_flooded_count_head(h_cnt).squeeze(-1))
        conf_logit = self.conf_head(h_cnt).squeeze(-1)

        return {
            "logits": logits,
            "pred_total": pred_total,
            "pred_flooded": pred_flooded,
            "pred_non_flooded": pred_non_flooded,
            "conf_logit": conf_logit,
            "ev_stats": ev_stats,
        }


@register_model("proposed_template")
class ProposedEdgeVQAModel(BaseVQAModel):
    """Runnable template for Evidence-Guided Dual-Path Edge VQA."""

    def __init__(self, model_name: str, preset: Dict[str, Any], cfg, device: str):
        super().__init__(model_name, preset, cfg, device)
        self.img_size = int(preset.get("img_size", 224))
        self.consistency_weight = float(preset.get("consistency_weight", 0.2))
        self.use_count_clamp = bool(preset.get("use_count_clamp", True))
        self.tokenizer = None
        self.net: Optional[ProposedEdgeVQANet] = None
        self.eval_tf = None
        self.ans2idx: Dict[str, int] = {}
        self.idx2ans: Dict[int, str] = {}
        self.amp_dtype_str = get_amp_dtype(device) if cfg.use_amp else "fp32"

    def _build_vocab(self, samples: List[VQASample]) -> None:
        vocab = sorted({s.answer for s in samples if not s.is_counting})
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
            self.net = ProposedEdgeVQANet(
                vision_backbone=self.preset["vision_backbone"],
                text_backbone=self.preset["text_backbone"],
                num_classes=len(self.ans2idx),
                hidden_dim=int(self.preset.get("hidden_dim", 384)),
                dropout=float(self.preset.get("dropout", 0.2)),
            ).to(self.device)

    def _amp_ctx(self):
        if self.device == "cuda" and self.amp_dtype_str in {"fp16", "bf16"}:
            dtype = torch.float16 if self.amp_dtype_str == "fp16" else torch.bfloat16
            return torch.amp.autocast("cuda", dtype=dtype)
        return torch.amp.autocast("cpu", enabled=False)

    @staticmethod
    def _count_slot(sample: VQASample) -> int:
        """0=total, 1=flooded, 2=non_flooded."""
        q = sample.question.lower()
        if "non flooded" in q or "non-flooded" in q or "not flooded" in q:
            return 2
        if sample.shared_task == "flooded_buildings" or (sample.is_counting and "flooded" in q):
            return 1
        return 0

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

        base_ds = _VQATorchDataset(train_samples, build_train_transform(self.img_size), self.tokenizer, self.ans2idx)
        slots = [self._count_slot(s) for s in train_samples]

        class _SlotDataset(torch.utils.data.Dataset):
            def __len__(self_inner):
                return len(base_ds)

            def __getitem__(self_inner, i):
                item = base_ds[i]
                item["count_slot"] = torch.tensor(slots[i], dtype=torch.long)
                return item

        gen = torch.Generator().manual_seed(self.cfg.seed)
        tr_loader = DataLoader(
            _SlotDataset(),
            batch_size=self.cfg.batch_size,
            shuffle=True,
            generator=gen,
            num_workers=self.cfg.num_workers,
            pin_memory=(self.device == "cuda"),
        )

        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        total_steps = max(1, len(tr_loader) * self.cfg.epochs)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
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
            scheduler.T_max = total_steps
            if scaler.is_enabled() and resume_ckpt.get("scaler_state"):
                scaler.load_state_dict(resume_ckpt["scaler_state"])
            best_score = float(resume_ckpt.get("best_score", -1.0))
            best_state = resume_ckpt.get("best_state")
            history = list(resume_ckpt.get("history", []))
            resumed_from = int(resume_ckpt.get("epoch", 0))
            start_epoch = resumed_from + 1
            print(f"[{self.model_name}] Resumed from epoch {resumed_from}/{self.cfg.epochs} (best_val={best_score:.5f})", flush=True)

        for ep in range(start_epoch, self.cfg.epochs + 1):
            t0 = time.perf_counter()
            self.net.train()
            running_loss = 0.0
            n_batches = 0

            pbar = tqdm(tr_loader, desc=f"[{self.model_name}] Ep {ep}/{self.cfg.epochs}", leave=False)
            for batch in pbar:
                pv = batch["pixel_values"].to(self.device)
                ids = batch["input_ids"].to(self.device)
                mask = batch["attention_mask"].to(self.device)
                cls_t = batch["cls_target"].to(self.device)
                num_t = batch["num_target"].to(self.device)
                is_cnt = batch["is_counting"].to(self.device)
                c_slot = batch["count_slot"].to(self.device)

                optimizer.zero_grad(set_to_none=True)
                with self._amp_ctx():
                    out = self.net(pv, ids, mask)
                    loss = torch.tensor(0.0, device=self.device)

                    if (cls_t != -100).any():
                        loss = loss + F.cross_entropy(out["logits"], cls_t, ignore_index=-100)

                    cnt_valid = (is_cnt == 1) & (num_t >= 0)
                    for slot_id, head_key in ((0, "pred_total"), (1, "pred_flooded"), (2, "pred_non_flooded")):
                        sm = cnt_valid & (c_slot == slot_id)
                        if sm.any():
                            loss = loss + 0.5 * F.smooth_l1_loss(out[head_key][sm], num_t[sm], beta=1.0)

                    # Physical logic consistency: flooded <= total and non_flooded <= total
                    consistency_penalty = (
                        F.relu(out["pred_flooded"] - out["pred_total"]).mean()
                        + F.relu(out["pred_non_flooded"] - out["pred_total"]).mean()
                    )
                    loss = loss + self.consistency_weight * consistency_penalty

                    # Calibrated confidence head supervision on both non-counting & counting items
                    cls_valid = cls_t != -100
                    if cls_valid.any():
                        pred_idx = out["logits"].detach().argmax(dim=-1)
                        is_corr = (pred_idx[cls_valid] == cls_t[cls_valid]).float()
                        loss = loss + 0.2 * F.binary_cross_entropy_with_logits(out["conf_logit"][cls_valid], is_corr)
                    for slot_id, head_key in ((0, "pred_total"), (1, "pred_flooded"), (2, "pred_non_flooded")):
                        sm = cnt_valid & (c_slot == slot_id)
                        if sm.any():
                            is_corr_cnt = (out[head_key][sm].detach().round() == num_t[sm].round()).float()
                            loss = loss + 0.1 * F.binary_cross_entropy_with_logits(out["conf_logit"][sm], is_corr_cnt)

                if loss.requires_grad:
                    prev_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    if (not scaler.is_enabled()) or (scaler.get_scale() >= prev_scale):
                        scheduler.step()
                running_loss += float(loss.detach().cpu())
                n_batches += 1
                pbar.set_postfix(loss=f"{running_loss / n_batches:.4f}")

            ep_info: Dict[str, Any] = {
                "epoch": ep,
                "train_loss": round(running_loss / max(1, n_batches), 5),
                "epoch_sec": round(time.perf_counter() - t0, 2),
            }
            if val_samples:
                vp = self.predict(val_samples)
                vacc = sum(1 for p in vp if p.correct) / max(1, len(vp))
                ep_info["val_acc"] = round(vacc, 5)
                if vacc >= best_score:
                    best_score = vacc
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

        ds = _VQATorchDataset(samples, self.eval_tf, self.tokenizer, self.ans2idx)
        loader = DataLoader(ds, batch_size=self.cfg.eval_batch_size, shuffle=False, num_workers=0)
        preds: List[Prediction] = []
        offset = 0

        it = tqdm(loader, desc=f"[{self.model_name}] Eval", leave=False) if len(samples) >= 32 else loader
        for batch in it:
            t0 = time.perf_counter()
            pv = batch["pixel_values"].to(self.device)
            ids = batch["input_ids"].to(self.device)
            mask = batch["attention_mask"].to(self.device)
            with self._amp_ctx():
                out = self.net(pv, ids, mask)
                probs = F.softmax(out["logits"].float(), dim=-1)
                conf_cls, idx_cls = probs.max(dim=-1)
                conf_learned = torch.sigmoid(out["conf_logit"].float())
                pred_tot = out["pred_total"].float()
                if self.use_count_clamp:
                    pred_fld = torch.minimum(out["pred_flooded"].float(), pred_tot)
                    pred_nf = torch.minimum(out["pred_non_flooded"].float(), pred_tot)
                else:
                    pred_fld = out["pred_flooded"].float()
                    pred_nf = out["pred_non_flooded"].float()
            batch_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(pv))

            for i in range(len(pv)):
                s = samples[offset + i]
                if s.is_counting:
                    slot = self._count_slot(s)
                    tensor_pick = pred_tot if slot == 0 else (pred_fld if slot == 1 else pred_nf)
                    num = float(tensor_pick[i].item())
                    raw = str(int(round(max(0.0, num))))
                    conf = float(0.5 * conf_learned[i].item() + 0.5 * max(0.1, 1.0 - abs(num - round(num))))
                    preds.append(make_prediction(s, raw, confidence=conf, pred_num_override=num, latency_ms=batch_ms))
                else:
                    ans = self.idx2ans.get(int(idx_cls[i].item()), "")
                    # Blend softmax probability with learned confidence head
                    conf = float(0.5 * conf_cls[i].item() + 0.5 * conf_learned[i].item())
                    preds.append(make_prediction(s, ans, confidence=conf, latency_ms=batch_ms))
            offset += len(pv)
        return preds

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
