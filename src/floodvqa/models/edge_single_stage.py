"""Single-Stage Lightweight Edge VQA Suite (NO distillation, train once, ONNX-friendly).

Implements 5 orthogonal, composable directions targeting real measured failures on FloodNet & AIFloodSense:
  - Direction A (`use_algebraic_density`) : Multi-scale FPN (14x14 + 7x7) predicting non-negative `flooded` &
                                            `non_flooded` density maps; `total = flooded + non_flooded` algebraically.
  - Direction B (`use_hurdle_gate` / `use_dfl_head`) : Zero-inflated hurdle presence gates (fixes GT=0 -> Pred=31/44)
                                            and Distribution Focal Loss (DFL) bin expectation readout.
  - Direction C (`use_cross_attn`)        : Question-guided 1-layer multi-head cross-attention over 14x14 patch tokens
                                            with learned 2D positional embeddings (no Mamba CUDA kernels).
  - Direction D (`vision_backbone` + `use_kendall_loss`) : Compact pretrained backbones (MobileNetV3-S / MobileNetV4-S /
                                            ConvNeXt-Atto / RepViT-M0.9) + Kendall homoscedastic uncertainty loss weighting
                                            (zero per-dataset manual loss tuning!).
  - Direction E (`use_multi_q_batching`)  : Image-level multi-question batching — 1 vision forward pass per image for
                                            all its questions (3-4x faster!) + simultaneous cross-task entailment losses.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from pathlib import Path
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
from floodvqa.models.fusion_baseline import _count_torch_params
from floodvqa.models.proposed_template import MicroEvidenceModule
from floodvqa.models.ultra_light import (
    BiLSTMTextEncoder,
    SimpleWordTokenizer,
    _DWSepBlock,
    _build_image_flood_map,
    _count_slot,
)
from floodvqa.schema import VQASample
from floodvqa.utils import atomic_torch_save, ensure_dir, get_amp_dtype, load_json, load_resume_checkpoint, save_json


class _TinyCNNMultiScale(nn.Module):
    """Offline depthwise-separable backbone returning (14x14, 7x7) maps at 224x224."""

    def __init__(self, c14: int = 128, c7: int = 256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),  # 112x112
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.stage_14 = nn.Sequential(
            _DWSepBlock(32, 48, stride=2),   # 56x56
            _DWSepBlock(48, 80, stride=2),   # 28x28
            _DWSepBlock(80, c14, stride=2),  # 14x14
            _DWSepBlock(c14, c14, stride=1),
        )
        self.stage_7 = nn.Sequential(
            _DWSepBlock(c14, c7, stride=2),  # 7x7
            _DWSepBlock(c7, c7, stride=1),
        )
        self.c14 = c14
        self.c7 = c7

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f14 = self.stage_14(self.stem(x))
        f7 = self.stage_7(f14)
        return f14, f7


class _TimmMultiScaleBackbone(nn.Module):
    """Pretrained timm feature extractor returning `(14x14, 7x7)` spatial maps at 224x224."""

    def __init__(self, model_name: str, pretrained: bool = True):
        super().__init__()
        import timm

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(-2, -1),
        )
        chs = list(self.backbone.feature_info.channels())
        self.c14 = int(chs[-2])
        self.c7 = int(chs[-1])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.backbone(x)
        return feats[-2], feats[-1]


class KendallUncertaintyLoss(nn.Module):
    """Homoscedastic uncertainty weighting (Kendall et al., CVPR 2018) with clamped log-variances."""

    def __init__(self, names: Tuple[str, ...] = ("cls", "cnt", "aux")):
        super().__init__()
        self.log_vars = nn.ParameterDict({n: nn.Parameter(torch.zeros(())) for n in names})

    def combine(self, name: str, loss: torch.Tensor, is_regression: bool = False) -> torch.Tensor:
        s = self.log_vars[name].clamp(-4.0, 6.0)
        factor = 0.5 if is_regression else 1.0
        return factor * torch.exp(-s) * loss + 0.5 * s

    def current_weights(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for k, p in self.log_vars.items():
            s = float(p.detach().clamp(-4.0, 6.0).item())
            fac = 0.5 if k != "cls" else 1.0
            out[k] = round(fac * math.exp(-s), 3)
        return out


class EdgeSingleStageNet(nn.Module):
    """Unified single-stage Edge VQA network supporting Directions A, B, C, D, and E."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        vision_backbone: str = "mobilenetv3_small_100",
        pretrained: bool = True,
        hidden_dim: int = 256,
        fpn_dim: int = 160,
        embed_dim: int = 96,
        lstm_hidden: int = 128,
        lstm_layers: int = 1,
        dropout: float = 0.2,
        num_heads: int = 4,
        max_count_bin: int = 64,
        has_slot2_train: bool = True,
        use_evidence: bool = True,
        use_algebraic_density: bool = False,
        use_hurdle_gate: bool = False,
        use_dfl_head: bool = False,
        use_cross_attn: bool = False,
        use_kendall_loss: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.fpn_dim = fpn_dim
        self.max_count_bin = int(max(8, max_count_bin))
        self.has_slot2_train = bool(has_slot2_train)
        self.use_evidence = bool(use_evidence)
        self.use_algebraic_density = bool(use_algebraic_density)
        self.use_hurdle_gate = bool(use_hurdle_gate)
        self.use_dfl_head = bool(use_dfl_head)
        self.use_cross_attn = bool(use_cross_attn)
        self.use_kendall_loss = bool(use_kendall_loss)

        if vision_backbone == "tiny_cnn":
            self.vision = _TinyCNNMultiScale(c14=128, c7=256)
        else:
            self.vision = _TimmMultiScaleBackbone(model_name=vision_backbone, pretrained=pretrained)

        c14, c7 = self.vision.c14, self.vision.c7
        self.lat_7 = nn.Sequential(nn.Conv2d(c7, fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim), nn.SiLU(inplace=True))
        self.lat_14 = nn.Sequential(nn.Conv2d(c14, fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim), nn.SiLU(inplace=True))
        self.fpn_smooth = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, groups=fpn_dim, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(fpn_dim, fpn_dim, 1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
        )

        self.text = BiLSTMTextEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            out_dim=hidden_dim,
            dropout=dropout,
        )
        self.vis_global_proj = nn.Sequential(nn.Linear(fpn_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        if self.use_evidence:
            self.evidence = MicroEvidenceModule(fpn_dim, mid_channels=48)
            self.ev_proj = nn.Sequential(nn.Linear(8, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            ev_dim = 8
            ev_ch = 4
        else:
            self.evidence = None
            ev_dim = 0
            ev_ch = 0

        # Direction C: Question-guided 1-layer cross-attention over 14x14 spatial patch tokens
        if self.use_cross_attn:
            self.token_proj = nn.Linear(fpn_dim + ev_ch, hidden_dim)
            self.pos_emb_14 = nn.Parameter(torch.zeros(1, 14 * 14, hidden_dim))
            nn.init.trunc_normal_(self.pos_emb_14, std=0.02)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.ca_norm = nn.LayerNorm(hidden_dim)
            self.ca_ffn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.ca_norm2 = nn.LayerNorm(hidden_dim)
        else:
            self.cross_attn = None

        # FiLM conditioning from question onto visual representation
        self.film_gamma = nn.Linear(hidden_dim, hidden_dim)
        self.film_beta = nn.Linear(hidden_dim, hidden_dim)

        self.trunk = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_head = nn.Linear(hidden_dim, max(1, num_classes))
        self.conf_head = nn.Sequential(nn.Linear(hidden_dim + ev_dim, 64), nn.GELU(), nn.Linear(64, 1))

        # Standard MLP counting heads (always present as scalar fallback or blend companion)
        self.total_count_head = nn.Sequential(nn.Linear(hidden_dim + ev_dim, 128), nn.GELU(), nn.Linear(128, 1))
        self.flooded_count_head = nn.Sequential(nn.Linear(hidden_dim + ev_dim, 128), nn.GELU(), nn.Linear(128, 1))
        self.non_flooded_count_head = nn.Sequential(nn.Linear(hidden_dim + ev_dim, 128), nn.GELU(), nn.Linear(128, 1))

        # Direction A: 14x14 Algebraic Decomposition Density Map [flooded, non_flooded] -> total = fld + nf
        if self.use_algebraic_density:
            self.alg_density_head = nn.Sequential(
                nn.Conv2d(fpn_dim + ev_ch, 64, 1, bias=False),
                nn.BatchNorm2d(64),
                nn.SiLU(inplace=True),
                nn.Conv2d(64, 2, 1),  # [flooded_density, non_flooded_density]
            )
            # softplus(-5.5) * 196 ≈ 0.8 buildings/channel initially (no 196x explosion!)
            nn.init.constant_(self.alg_density_head[-1].bias, -5.5)
        else:
            self.alg_density_head = None

        # Direction B1: Zero-Inflated Hurdle Presence Gates [has_total, has_flooded, has_non_flooded]
        if self.use_hurdle_gate:
            self.hurdle_head = nn.Sequential(
                nn.Linear(fpn_dim * 2 + ev_dim, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, 3),
            )
            # Start gate around sigmoid(1.0) ≈ 0.73 so positive counts get clean gradient from ep 1
            nn.init.constant_(self.hurdle_head[-1].bias, 1.0)
        else:
            self.hurdle_head = None

        # Direction B2: Distribution Focal Loss (DFL) integer bin heads [0..max_count_bin]
        if self.use_dfl_head:
            n_bins = self.max_count_bin + 1
            self.register_buffer("bin_values", torch.arange(n_bins, dtype=torch.float32))
            self.dfl_total_head = nn.Sequential(nn.Linear(hidden_dim + ev_dim, 128), nn.GELU(), nn.Linear(128, n_bins))
            self.dfl_flooded_head = nn.Sequential(nn.Linear(hidden_dim + ev_dim, 128), nn.GELU(), nn.Linear(128, n_bins))
            self.dfl_non_flooded_head = nn.Sequential(nn.Linear(hidden_dim + ev_dim, 128), nn.GELU(), nn.Linear(128, n_bins))
            if self.use_algebraic_density:
                # Learned blend between algebraic density and DFL expectation
                self.alg_dfl_gate = nn.Parameter(torch.zeros(2))
            else:
                self.alg_dfl_gate = None
        else:
            self.dfl_total_head = None
            self.alg_dfl_gate = None

        # Direction D: Kendall uncertainty weighting
        self.kendall = KendallUncertaintyLoss(("cls", "cnt", "aux")) if self.use_kendall_loss else None

    def encode_image_cache(self, pixel_values: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        """Run vision backbone + FPN + spatial heads ONCE per image."""
        f14, f7 = self.vision(pixel_values)
        p7 = self.lat_7(f7)
        p7_up = F.interpolate(p7, size=f14.shape[-2:], mode="nearest")
        p14 = self.fpn_smooth(self.lat_14(f14) + p7_up)  # (B, fpn_dim, 14, 14)

        ev_map = self.evidence(p14) if self.evidence is not None else None
        if ev_map is not None:
            ev_stats = torch.cat([ev_map.mean(dim=(-2, -1)), ev_map.amax(dim=(-2, -1))], dim=-1)  # (B, 8)
            attn_w = (ev_map[:, 0:1] + ev_map[:, 1:2] + 0.1).detach()
            p14_pool = (p14 * attn_w).sum(dim=(-2, -1)) / attn_w.sum(dim=(-2, -1)).clamp(min=1e-6)
        else:
            ev_stats = None
            p14_pool = p14.mean(dim=(-2, -1))

        p7_pool = p7.mean(dim=(-2, -1))
        g_raw = torch.cat([p14_pool, p7_pool], dim=-1)  # (B, 2*fpn_dim)
        v_global = self.vis_global_proj(g_raw)
        if ev_stats is not None:
            v_global = v_global + 0.25 * self.ev_proj(ev_stats)

        p14_full = torch.cat([p14, ev_map], dim=1) if ev_map is not None else p14

        if self.cross_attn is not None:
            b, c, h, w = p14_full.shape
            toks = p14_full.flatten(2).transpose(1, 2)  # (B, H*W, C)
            toks = self.token_proj(toks)
            if toks.shape[1] == self.pos_emb_14.shape[1]:
                toks = toks + self.pos_emb_14
            else:
                pos = F.interpolate(
                    self.pos_emb_14.transpose(1, 2).reshape(1, self.hidden_dim, 14, 14),
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                ).flatten(2).transpose(1, 2)
                toks = toks + pos
        else:
            toks = None

        alg_counts = F.softplus(self.alg_density_head(p14_full)).sum(dim=(-2, -1)) if self.alg_density_head is not None else None
        if self.hurdle_head is not None:
            h_in = torch.cat([g_raw, ev_stats], dim=-1) if ev_stats is not None else g_raw
            hurdle_logits = self.hurdle_head(h_in)  # (B, 3) [has_tot, has_fld, has_nf]
        else:
            hurdle_logits = None

        return {
            "v_global": v_global,
            "ev_stats": ev_stats,
            "patch_tokens": toks,
            "alg_counts": alg_counts,
            "hurdle_logits": hurdle_logits,
        }

    def predict_from_image_cache(
        self,
        img_feat: Dict[str, Optional[torch.Tensor]],
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        img_indices: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Run BiLSTM + Cross-Attn + fusion + all readout heads.

        If `img_indices` is provided (shape `(N_q,)`), `img_feat` has batch size `B_img` and we
        run Cross-Attn across packed `(B_img, M_q, D)` OR gather per-question features cleanly.
        """
        t = self.text(input_ids, attention_mask)  # (N_q, D)
        v_g_all = img_feat["v_global"]
        assert v_g_all is not None
        ev_all = img_feat["ev_stats"]
        toks_all = img_feat["patch_tokens"]
        alg_all = img_feat["alg_counts"]
        hurdle_all = img_feat["hurdle_logits"]

        if img_indices is None:
            v_g = v_g_all
            ev_stats = ev_all
            alg_c = alg_all
            hurdle_l = hurdle_all
            if self.cross_attn is not None and toks_all is not None:
                q_in = t.unsqueeze(1)
                ao, _ = self.cross_attn(q_in, toks_all, toks_all, need_weights=False)
                q_vis = self.ca_norm(q_in + ao)
                q_vis = self.ca_norm2(q_vis + self.ca_ffn(q_vis)).squeeze(1)
                v = v_g + 0.5 * q_vis
            else:
                v = v_g
        else:
            v_g = v_g_all[img_indices]
            ev_stats = ev_all[img_indices] if ev_all is not None else None
            alg_c = alg_all[img_indices] if alg_all is not None else None
            hurdle_l = hurdle_all[img_indices] if hurdle_all is not None else None
            if self.cross_attn is not None and toks_all is not None:
                # Grouped per-image parallel cross-attention (1 KV pass per image!)
                b_img = v_g_all.shape[0]
                counts = torch.bincount(img_indices, minlength=b_img)
                max_q = int(counts.max().item()) if counts.numel() > 0 else 1
                q_packed = t.new_zeros(b_img, max_q, self.hidden_dim)
                # Vectorized pack positions within each image group
                sort_idx = torch.argsort(img_indices, stable=True)
                sorted_img = img_indices[sort_idx]
                starts = torch.cumsum(counts, dim=0) - counts
                pos_in_img = torch.arange(sorted_img.numel(), device=t.device) - starts[sorted_img]
                q_packed[sorted_img, pos_in_img] = t[sort_idx]
                ao, _ = self.cross_attn(q_packed, toks_all, toks_all, need_weights=False)
                q_vis_p = self.ca_norm(q_packed + ao)
                q_vis_p = self.ca_norm2(q_vis_p + self.ca_ffn(q_vis_p))
                q_vis = torch.zeros(t.shape, device=t.device, dtype=q_vis_p.dtype)
                q_vis[sort_idx] = q_vis_p[sorted_img, pos_in_img]
                v = v_g + 0.5 * q_vis
            else:
                v = v_g

        h_mod = v * (1.0 + 0.5 * torch.tanh(self.film_gamma(t))) + 0.5 * self.film_beta(t)
        h = self.trunk(h_mod * t)
        h_cnt = torch.cat([h, ev_stats], dim=-1) if ev_stats is not None else h

        mlp_tot = F.softplus(self.total_count_head(h_cnt).squeeze(-1))
        mlp_fld = F.softplus(self.flooded_count_head(h_cnt).squeeze(-1))
        mlp_nf = F.softplus(self.non_flooded_count_head(h_cnt).squeeze(-1))

        dfl_logits = None
        dfl_exp = None
        if self.dfl_total_head is not None:
            lt = self.dfl_total_head(h_cnt)
            lf = self.dfl_flooded_head(h_cnt)
            ln = self.dfl_non_flooded_head(h_cnt)
            dfl_logits = (lt, lf, ln)
            bv = self.bin_values.to(dtype=lt.dtype)
            dfl_exp = (
                (F.softmax(lt.float(), dim=-1) * bv.float()).sum(dim=-1),
                (F.softmax(lf.float(), dim=-1) * bv.float()).sum(dim=-1),
                (F.softmax(ln.float(), dim=-1) * bv.float()).sum(dim=-1),
            )

        # Compose final count predictions according to active directions (A / B)
        if alg_c is not None:
            alg_f = alg_c[:, 0].float()
            alg_n = alg_c[:, 1].float()
            if dfl_exp is not None and self.alg_dfl_gate is not None:
                gf = torch.sigmoid(self.alg_dfl_gate[0])
                gn = torch.sigmoid(self.alg_dfl_gate[1])
                raw_f = gf * alg_f + (1.0 - gf) * dfl_exp[1]
                # Avoid letting untrained DFL slot-2 bias AIFloodSense algebraic residual
                raw_n = (gn * alg_n + (1.0 - gn) * dfl_exp[2]) if self.has_slot2_train else alg_n
            else:
                raw_f, raw_n = alg_f, alg_n
            if hurdle_l is not None:
                pt = torch.sigmoid(hurdle_l[:, 0].float())
                pf = torch.sigmoid(hurdle_l[:, 1].float())
                pn = torch.sigmoid(hurdle_l[:, 2].float())
                pred_fld = pt * pf * raw_f
                pred_nf = pt * pn * raw_n
            else:
                pred_fld, pred_nf = raw_f, raw_n
            # EXACT algebraic conservation: 0 <= fld <= tot, 0 <= nf <= tot, fld + nf == tot!
            pred_tot = pred_fld + pred_nf
        elif dfl_exp is not None:
            raw_t, raw_f, raw_n = dfl_exp
            if hurdle_l is not None:
                pt = torch.sigmoid(hurdle_l[:, 0].float())
                pf = torch.sigmoid(hurdle_l[:, 1].float())
                pn = torch.sigmoid(hurdle_l[:, 2].float())
                pred_tot = pt * raw_t
                pred_fld = pt * pf * raw_f
                pred_nf = pt * pn * raw_n
            else:
                pred_tot, pred_fld, pred_nf = raw_t, raw_f, raw_n
        else:
            raw_t, raw_f, raw_n = mlp_tot.float(), mlp_fld.float(), mlp_nf.float()
            if hurdle_l is not None:
                pt = torch.sigmoid(hurdle_l[:, 0].float())
                pf = torch.sigmoid(hurdle_l[:, 1].float())
                pn = torch.sigmoid(hurdle_l[:, 2].float())
                pred_tot = pt * raw_t
                pred_fld = pt * pf * raw_f
                pred_nf = pt * pn * raw_n
            else:
                pred_tot, pred_fld, pred_nf = raw_t, raw_f, raw_n

        return {
            "logits": self.cls_head(h),
            "pred_total": pred_tot,
            "pred_flooded": pred_fld,
            "pred_non_flooded": pred_nf,
            "alg_counts": alg_c,
            "hurdle_logits": hurdle_l,
            "dfl_logits": dfl_logits,
            "conf_logit": self.conf_head(h_cnt).squeeze(-1),
        }

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, Any]:
        cache = self.encode_image_cache(pixel_values)
        return self.predict_from_image_cache(cache, input_ids, attention_mask, img_indices=None)


def _dfl_loss(logits: torch.Tensor, targets: torch.Tensor, max_bin: int) -> torch.Tensor:
    """Distribution Focal Loss: interpolated CE between floor(y) and ceil(y)."""
    y = targets.float().clamp(0.0, float(max_bin))
    lo = y.floor().long()
    hi = (lo + 1).clamp(max=max_bin)
    w_hi = y - lo.float()
    w_lo = 1.0 - w_hi
    log_p = F.log_softmax(logits.float(), dim=-1)
    nll_lo = -log_p.gather(1, lo.unsqueeze(1)).squeeze(1)
    nll_hi = -log_p.gather(1, hi.unsqueeze(1)).squeeze(1)
    return (w_lo * nll_lo + w_hi * nll_hi).mean()


class _SingleQADataset(Dataset):
    def __init__(
        self,
        samples: List[VQASample],
        transform,
        tokenizer: SimpleWordTokenizer,
        ans2idx: Dict[str, int],
        img_flood_map: Dict[str, int],
        img_bldg_fld_map: Dict[str, int],
        image_cache: Optional[Dict[str, Any]] = None,
        img_size: int = 224,
    ):
        self.samples = samples
        self.transform = transform
        self.ans2idx = ans2idx
        self.ids, self.masks = tokenizer.batch_encode([s.question for s in samples])
        self.slots = [_count_slot(s) for s in samples]
        self.img_flood_map = img_flood_map
        self.img_bldg_fld_map = img_bldg_fld_map
        self.image_cache = image_cache
        self.img_size = img_size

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
            "input_ids": self.ids[idx],
            "attention_mask": self.masks[idx],
            "cls_target": torch.tensor(cls_target, dtype=torch.long),
            "num_target": torch.tensor(num_target, dtype=torch.float32),
            "is_counting": torch.tensor(1 if s.is_counting else 0, dtype=torch.long),
            "count_slot": torch.tensor(self.slots[idx], dtype=torch.long),
            "img_is_flooded": torch.tensor(self.img_flood_map.get(s.image_id, -1), dtype=torch.long),
            "img_has_fld_bldg": torch.tensor(self.img_bldg_fld_map.get(s.image_id, -1), dtype=torch.long),
        }


class _MultiQImageDataset(Dataset):
    """Direction E: packs each unique image together with ALL its QA pairs."""

    def __init__(
        self,
        samples: List[VQASample],
        transform,
        tokenizer: SimpleWordTokenizer,
        ans2idx: Dict[str, int],
        img_flood_map: Dict[str, int],
        img_bldg_fld_map: Dict[str, int],
        image_cache: Optional[Dict[str, Any]] = None,
        img_size: int = 224,
    ):
        self.transform = transform
        self.ans2idx = ans2idx
        self.img_flood_map = img_flood_map
        self.img_bldg_fld_map = img_bldg_fld_map
        self.image_cache = image_cache
        self.img_size = img_size

        ids_all, masks_all = tokenizer.batch_encode([s.question for s in samples])
        by_img: Dict[str, List[int]] = defaultdict(list)
        for idx, s in enumerate(samples):
            by_img[s.image_id].append(idx)

        self.groups: List[Dict[str, Any]] = []
        for iid in sorted(by_img.keys()):
            idxs = by_img[iid]
            rep = samples[idxs[0]]
            self.groups.append(
                {
                    "image_id": iid,
                    "rep": rep,
                    "sample_idxs": idxs,
                    "ids": ids_all[idxs],
                    "masks": masks_all[idxs],
                    "cls_targets": torch.tensor(
                        [ans2idx.get(samples[i].answer, -100) if not samples[i].is_counting else -100 for i in idxs],
                        dtype=torch.long,
                    ),
                    "num_targets": torch.tensor(
                        [float(samples[i].answer_num) if (samples[i].is_counting and samples[i].answer_num is not None) else -1.0 for i in idxs],
                        dtype=torch.float32,
                    ),
                    "is_counting": torch.tensor([1 if samples[i].is_counting else 0 for i in idxs], dtype=torch.long),
                    "count_slot": torch.tensor([_count_slot(samples[i]) for i in idxs], dtype=torch.long),
                    "img_is_flooded": int(img_flood_map.get(iid, -1)),
                    "img_has_fld_bldg": int(img_bldg_fld_map.get(iid, -1)),
                }
            )

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        g = self.groups[idx]
        rep = g["rep"]
        if self.image_cache is not None:
            key = rep.image_path or rep.image_id
            img = self.image_cache.get(key)
            if img is None:
                img = pil_to_uint8_tensor(rep.load_image(), img_size=self.img_size)
                self.image_cache[key] = img
        else:
            img = self.transform(rep.load_image())
        return {
            "pixel_values": img,
            "ids": g["ids"],
            "masks": g["masks"],
            "cls_targets": g["cls_targets"],
            "num_targets": g["num_targets"],
            "is_counting": g["is_counting"],
            "count_slot": g["count_slot"],
            "img_is_flooded": g["img_is_flooded"],
            "img_has_fld_bldg": g["img_has_fld_bldg"],
            "sample_idxs": g["sample_idxs"],
        }


def _collate_multi_q(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    pv = torch.stack([it["pixel_values"] for it in items], dim=0)
    ids = torch.cat([it["ids"] for it in items], dim=0)
    masks = torch.cat([it["masks"] for it in items], dim=0)
    cls_t = torch.cat([it["cls_targets"] for it in items], dim=0)
    num_t = torch.cat([it["num_targets"] for it in items], dim=0)
    is_cnt = torch.cat([it["is_counting"] for it in items], dim=0)
    c_slot = torch.cat([it["count_slot"] for it in items], dim=0)
    img_indices = torch.cat([torch.full((it["ids"].shape[0],), bi, dtype=torch.long) for bi, it in enumerate(items)], dim=0)
    img_is_fld = torch.tensor([it["img_is_flooded"] for it in items], dtype=torch.long)
    img_has_fb = torch.tensor([it["img_has_fld_bldg"] for it in items], dtype=torch.long)
    sample_idxs = [si for it in items for si in it["sample_idxs"]]
    return {
        "pixel_values": pv,
        "input_ids": ids,
        "attention_mask": masks,
        "cls_target": cls_t,
        "num_target": num_t,
        "is_counting": is_cnt,
        "count_slot": c_slot,
        "img_indices": img_indices,
        "img_is_flooded_per_img": img_is_fld,
        "img_has_fld_bldg_per_img": img_has_fb,
        "img_is_flooded": img_is_fld[img_indices],
        "img_has_fld_bldg": img_has_fb[img_indices],
        "sample_idxs": sample_idxs,
    }


def _build_bldg_flooded_map(samples: List[VQASample]) -> Dict[str, int]:
    """Infer binary `any flooded building` from training `building_condition` questions only."""
    out: Dict[str, int] = {}
    for s in samples:
        if s.category != "building_condition":
            continue
        q = s.question.lower()
        if "any" in q and "flooded" in q and "non" not in q:
            if s.answer == "yes":
                out[s.image_id] = 1
            elif s.answer == "no" and s.image_id not in out:
                out[s.image_id] = 0
    return out


@register_model("edge_ss")
class EdgeSingleStageModel(BaseVQAModel):
    """Single-stage (NO distillation) Edge VQA plugin implementing Directions A-E."""

    def __init__(self, model_name: str, preset: Dict[str, Any], cfg, device: str):
        super().__init__(model_name, preset, cfg, device)
        self.img_size = int(preset.get("img_size", 224))
        self.cache_images_in_ram = bool(preset.get("cache_images_in_ram", True))
        self._image_cache: Optional[Dict[str, Any]] = {} if self.cache_images_in_ram else None

        self.use_evidence = bool(preset.get("use_evidence", True))
        self.use_algebraic_density = bool(preset.get("use_algebraic_density", False))
        self.use_hurdle_gate = bool(preset.get("use_hurdle_gate", False))
        self.use_dfl_head = bool(preset.get("use_dfl_head", False))
        self.use_cross_attn = bool(preset.get("use_cross_attn", False))
        self.use_kendall_loss = bool(preset.get("use_kendall_loss", False))
        self.use_multi_q_batching = bool(preset.get("use_multi_q_batching", False))
        self.use_count_clamp = bool(preset.get("use_count_clamp", False))

        self.tokenizer: Optional[SimpleWordTokenizer] = None
        self.net: Optional[EdgeSingleStageNet] = None
        self.eval_tf = None
        self.ans2idx: Dict[str, int] = {}
        self.idx2ans: Dict[int, str] = {}
        self.max_count_bin: int = int(preset.get("max_count_bin", 64))
        self.has_slot2_train: bool = True
        self.amp_dtype_str = get_amp_dtype(device) if cfg.use_amp else "fp32"

    def _build_vocab(self, samples: List[VQASample]) -> None:
        self.tokenizer = SimpleWordTokenizer.fit(
            [s.question for s in samples],
            max_len=int(self.preset.get("max_len", 20)),
        )
        vocab = sorted({s.answer for s in samples if not s.is_counting})
        self.ans2idx = {a: i for i, a in enumerate(vocab or ["yes", "no"])}
        self.idx2ans = {i: a for a, i in self.ans2idx.items()}
        cnt_vals = [float(s.answer_num) for s in samples if s.is_counting and s.answer_num is not None]
        if cnt_vals:
            self.max_count_bin = int(max(16, min(128, math.ceil(max(cnt_vals)) + 4)))
        self.has_slot2_train = any(s.is_counting and _count_slot(s) == 2 for s in samples)

    def _init_net(self) -> None:
        assert self.tokenizer is not None
        if self.eval_tf is None:
            self.eval_tf = build_eval_transform(self.img_size)
        if self.net is None:
            self.net = EdgeSingleStageNet(
                vocab_size=len(self.tokenizer),
                num_classes=len(self.ans2idx),
                vision_backbone=self.preset.get("vision_backbone", "mobilenetv3_small_100"),
                pretrained=bool(self.preset.get("pretrained", True)),
                hidden_dim=int(self.preset.get("hidden_dim", 256)),
                fpn_dim=int(self.preset.get("fpn_dim", 160)),
                embed_dim=int(self.preset.get("embed_dim", 96)),
                lstm_hidden=int(self.preset.get("lstm_hidden", 128)),
                lstm_layers=int(self.preset.get("lstm_layers", 1)),
                dropout=float(self.preset.get("dropout", 0.2)),
                num_heads=int(self.preset.get("num_heads", 4)),
                max_count_bin=self.max_count_bin,
                has_slot2_train=self.has_slot2_train,
                use_evidence=self.use_evidence,
                use_algebraic_density=self.use_algebraic_density,
                use_hurdle_gate=self.use_hurdle_gate,
                use_dfl_head=self.use_dfl_head,
                use_cross_attn=self.use_cross_attn,
                use_kendall_loss=self.use_kendall_loss,
            ).to(self.device)

    def _amp_ctx(self):
        if self.device == "cuda" and self.amp_dtype_str in {"fp16", "bf16"}:
            dtype = torch.float16 if self.amp_dtype_str == "fp16" else torch.bfloat16
            return torch.amp.autocast("cuda", dtype=dtype)
        return torch.amp.autocast("cpu", enabled=False)

    def fit(self, train_samples: List[VQASample], val_samples: List[VQASample]) -> Dict[str, Any]:
        resume_ckpt = load_resume_checkpoint(self.cfg.resume_dir) if self.cfg.resume_training else None
        if resume_ckpt is not None and "extra" in resume_ckpt:
            ex = resume_ckpt["extra"]
            self.ans2idx = {str(k): int(v) for k, v in ex["ans2idx"].items()}
            self.idx2ans = {v: k for k, v in self.ans2idx.items()}
            self.tokenizer = SimpleWordTokenizer(vocab=ex["vocab"], max_len=int(ex["max_len"]))
            self.max_count_bin = int(ex.get("max_count_bin", self.max_count_bin))
            self.has_slot2_train = bool(ex.get("has_slot2_train", True))
        else:
            self._build_vocab(train_samples)
        self._init_net()
        assert self.net is not None and self.tokenizer is not None

        pinfo = self.parameter_summary()
        print(
            f"[{self.model_name}] Params: {pinfo['params_total_m']}M ({pinfo['est_size_mb']} MB fp32) | "
            f"backbone={self.preset.get('vision_backbone')} | vocab={len(self.tokenizer)} | bins=0..{self.max_count_bin}",
            flush=True,
        )
        print(
            f"[{self.model_name}] A_alg_dens={self.use_algebraic_density} | B_hurdle={self.use_hurdle_gate} "
            f"| B_dfl={self.use_dfl_head} | C_cross_attn={self.use_cross_attn} "
            f"| D_kendall={self.use_kendall_loss} | E_multi_q={self.use_multi_q_batching}",
            flush=True,
        )

        train_cnt_vals = [float(s.answer_num) for s in train_samples if s.is_counting and s.answer_num is not None]
        tail_ref_p75 = max(1.0, float(np.percentile(train_cnt_vals, 75))) if train_cnt_vals else 5.0
        cnt_scale = max(1.0, tail_ref_p75 / 4.0)
        img_flood_map = _build_image_flood_map(train_samples)
        img_bldg_fld_map = _build_bldg_flooded_map(train_samples)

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

        gen = torch.Generator().manual_seed(self.cfg.seed)
        if self.use_multi_q_batching:
            tr_ds: Dataset = _MultiQImageDataset(
                train_samples,
                None if use_cache else build_train_transform(self.img_size),
                self.tokenizer,
                self.ans2idx,
                img_flood_map,
                img_bldg_fld_map,
                image_cache=img_cache,
                img_size=self.img_size,
            )
            avg_q = len(train_samples) / max(1, len(tr_ds))
            eff_img_bs = max(1, int(round(self.cfg.batch_size / max(1.0, avg_q))))
            print(f"[{self.model_name}] [Multi-Q] {len(tr_ds)} unique imgs, avg {avg_q:.2f} QA/img -> img_bs={eff_img_bs} (~{int(round(eff_img_bs*avg_q))} QA/step)", flush=True)
            tr_loader = DataLoader(
                tr_ds,
                batch_size=eff_img_bs,
                shuffle=True,
                generator=gen,
                num_workers=0 if use_cache else self.cfg.num_workers,
                pin_memory=(self.device == "cuda"),
                collate_fn=_collate_multi_q,
            )
        else:
            tr_ds = _SingleQADataset(
                train_samples,
                None if use_cache else build_train_transform(self.img_size),
                self.tokenizer,
                self.ans2idx,
                img_flood_map,
                img_bldg_fld_map,
                image_cache=img_cache,
                img_size=self.img_size,
            )
            tr_loader = DataLoader(
                tr_ds,
                batch_size=self.cfg.batch_size,
                shuffle=True,
                generator=gen,
                num_workers=0 if use_cache else self.cfg.num_workers,
                pin_memory=(self.device == "cuda"),
            )

        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        total_steps = max(1, len(tr_loader) * self.cfg.epochs)
        warmup_steps = int(total_steps * self.cfg.warmup_ratio)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * prog))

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
            t0 = time.perf_counter()
            self.net.train()
            r_loss = r_ce = r_cnt = r_aux = 0.0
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
                c_slot = batch["count_slot"].to(self.device, non_blocking=True)
                img_is_fld = batch["img_is_flooded"].to(self.device, non_blocking=True)
                img_has_fb = batch["img_has_fld_bldg"].to(self.device, non_blocking=True)
                img_idx = batch["img_indices"].to(self.device, non_blocking=True) if self.use_multi_q_batching else None

                optimizer.zero_grad(set_to_none=True)
                with self._amp_ctx():
                    img_feat = self.net.encode_image_cache(pv)
                    out = self.net.predict_from_image_cache(img_feat, ids, mask, img_indices=img_idx)

                    ce_term = torch.tensor(0.0, device=self.device)
                    cnt_term = torch.tensor(0.0, device=self.device)
                    aux_term = torch.tensor(0.0, device=self.device)

                    cls_valid = cls_t != -100
                    if cls_valid.any():
                        ce_term = F.cross_entropy(out["logits"], cls_t, ignore_index=-100)

                    # Sample-averaged counting loss across active slots (normalized by train p75 scale)
                    cnt_valid = (is_cnt == 1) & (num_t >= 0)
                    if cnt_valid.any():
                        huber_sum = torch.tensor(0.0, device=self.device)
                        log_sum = torch.tensor(0.0, device=self.device)
                        hurdle_sum = torch.tensor(0.0, device=self.device)
                        dfl_sum = torch.tensor(0.0, device=self.device)
                        cnt_n = 0
                        dfl_logits = out["dfl_logits"]
                        hurdle_l = out["hurdle_logits"]
                        for slot_id, head_key in ((0, "pred_total"), (1, "pred_flooded"), (2, "pred_non_flooded")):
                            sm = cnt_valid & (c_slot == slot_id)
                            if not sm.any():
                                continue
                            n_sm = int(sm.sum().item())
                            cnt_n += n_sm
                            pred_s = out[head_key][sm]
                            y_s = num_t[sm]
                            # SmoothL1 (normalized by p75/4 so FloodNet & AIFloodSense live on same scale)
                            huber_sum = huber_sum + F.smooth_l1_loss(pred_s, y_s, beta=1.0, reduction="sum")
                            # Log-space stabilizes small counts 0..5 while keeping tail gradients smooth
                            log_sum = log_sum + F.smooth_l1_loss(
                                torch.log1p(pred_s), torch.log1p(y_s), beta=0.35, reduction="sum"
                            )
                            if hurdle_l is not None:
                                y_pos = (y_s > 0.0).float()
                                hurdle_sum = hurdle_sum + F.binary_cross_entropy_with_logits(
                                    hurdle_l[sm, slot_id].float(), y_pos, reduction="sum"
                                )
                            if dfl_logits is not None:
                                dfl_sum = dfl_sum + _dfl_loss(dfl_logits[slot_id][sm], y_s, self.max_count_bin) * n_sm
                        denom = float(max(1, cnt_n))
                        cnt_term = 0.5 * (huber_sum / denom) / cnt_scale + 0.35 * (log_sum / denom)
                        if dfl_logits is not None:
                            aux_term = aux_term + 0.35 * (dfl_sum / denom)
                        if hurdle_l is not None:
                            aux_term = aux_term + 0.4 * (hurdle_sum / denom)

                    # Cross-task entailment (zero extra inference cost; exact on same-image batches!)
                    if not self.use_algebraic_density:
                        cons_pen = (
                            F.relu(out["pred_flooded"] - out["pred_total"]).mean()
                            + F.relu(out["pred_non_flooded"] - out["pred_total"]).mean()
                        )
                        aux_term = aux_term + (0.15 / cnt_scale) * cons_pen

                    no_fld = img_is_fld == 0
                    if no_fld.any():
                        aux_term = aux_term + (0.2 / cnt_scale) * F.smooth_l1_loss(
                            out["pred_flooded"][no_fld], torch.zeros_like(out["pred_flooded"][no_fld]), beta=0.5
                        )
                        if out["hurdle_logits"] is not None:
                            aux_term = aux_term + 0.2 * F.binary_cross_entropy_with_logits(
                                out["hurdle_logits"][no_fld, 1].float(),
                                torch.zeros_like(out["hurdle_logits"][no_fld, 1].float()),
                            )

                    no_fb = img_has_fb == 0
                    yes_fb = img_has_fb == 1
                    if self.use_multi_q_batching and no_fb.any():
                        aux_term = aux_term + (0.2 / cnt_scale) * F.smooth_l1_loss(
                            out["pred_flooded"][no_fb], torch.zeros_like(out["pred_flooded"][no_fb]), beta=0.5
                        )
                    if self.use_multi_q_batching and yes_fb.any() and out["hurdle_logits"] is not None:
                        aux_term = aux_term + 0.15 * F.binary_cross_entropy_with_logits(
                            out["hurdle_logits"][yes_fb, 1].float(),
                            torch.ones_like(out["hurdle_logits"][yes_fb, 1].float()),
                        )

                    # Confidence calibration head supervision (both non-counting & counting)
                    if cls_valid.any():
                        is_corr = (out["logits"].detach().argmax(dim=-1)[cls_valid] == cls_t[cls_valid]).float()
                        aux_term = aux_term + 0.2 * F.binary_cross_entropy_with_logits(out["conf_logit"][cls_valid], is_corr)
                    for slot_id, head_key in ((0, "pred_total"), (1, "pred_flooded"), (2, "pred_non_flooded")):
                        sm = cnt_valid & (c_slot == slot_id)
                        if sm.any():
                            is_corr_c = (out[head_key][sm].detach().round() == num_t[sm].round()).float()
                            aux_term = aux_term + 0.1 * F.binary_cross_entropy_with_logits(out["conf_logit"][sm], is_corr_c)

                    if self.net.kendall is not None:
                        loss = (
                            self.net.kendall.combine("cls", ce_term, is_regression=False)
                            + self.net.kendall.combine("cnt", cnt_term, is_regression=True)
                            + self.net.kendall.combine("aux", aux_term, is_regression=True)
                        )
                    else:
                        loss = ce_term + cnt_term + aux_term

                if loss.requires_grad:
                    prev_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    if (not scaler.is_enabled()) or (scaler.get_scale() >= prev_scale):
                        scheduler.step()

                r_loss += float(loss.detach().cpu())
                r_ce += float(ce_term.detach().cpu())
                r_cnt += float(cnt_term.detach().cpu())
                r_aux += float(aux_term.detach().cpu())
                n_batches += 1
                pbar.set_postfix(loss=f"{r_loss / n_batches:.3f}")

            ep_info: Dict[str, Any] = {
                "epoch": ep,
                "train_loss": round(r_loss / max(1, n_batches), 4),
                "ce": round(r_ce / max(1, n_batches), 4),
                "cnt": round(r_cnt / max(1, n_batches), 4),
                "aux": round(r_aux / max(1, n_batches), 4),
                "epoch_sec": round(time.perf_counter() - t0, 2),
            }
            if self.net.kendall is not None:
                ep_info["kw"] = self.net.kendall.current_weights()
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
                        "extra": {
                            "ans2idx": self.ans2idx,
                            "vocab": self.tokenizer.vocab,
                            "max_len": self.tokenizer.max_len,
                            "max_count_bin": self.max_count_bin,
                            "has_slot2_train": self.has_slot2_train,
                        },
                    },
                    Path(self.cfg.resume_dir) / "epoch_state.pt",
                )
            print(f"[{self.model_name}] Epoch {ep}/{self.cfg.epochs} | {ep_info}", flush=True)

        if best_state is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.train_history = history
        return {
            "trained": True,
            "epochs": self.cfg.epochs,
            "resumed_from_epoch": resumed_from,
            "best_val_acc": best_score,
            "kd_mode": "off_single_stage",
            "use_algebraic_density": self.use_algebraic_density,
            "use_hurdle_gate": self.use_hurdle_gate,
            "use_dfl_head": self.use_dfl_head,
            "use_cross_attn": self.use_cross_attn,
            "use_kendall_loss": self.use_kendall_loss,
            "use_multi_q_batching": self.use_multi_q_batching,
            "count_scale": round(cnt_scale, 3),
            "tail_ref_p75": round(tail_ref_p75, 3),
            "max_count_bin": self.max_count_bin,
            "vocab_size": len(self.tokenizer),
            "history": history,
        }

    @torch.no_grad()
    def predict(self, samples: List[VQASample]) -> List[Prediction]:
        if not samples:
            return []
        if self.net is None:
            self._build_vocab(samples)
            self._init_net()
        assert self.net is not None and self.tokenizer is not None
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

        if self.use_multi_q_batching:
            ds = _MultiQImageDataset(
                samples,
                None if use_cache else self.eval_tf,
                self.tokenizer,
                self.ans2idx,
                {},
                {},
                image_cache=img_cache,
                img_size=self.img_size,
            )
            img_bs = max(1, int(self.cfg.eval_batch_size // 4))
            loader = DataLoader(ds, batch_size=img_bs, shuffle=False, num_workers=0, collate_fn=_collate_multi_q)
            out_preds: List[Optional[Prediction]] = [None] * len(samples)
            it = tqdm(loader, desc=f"[{self.model_name}] Eval", leave=False) if len(samples) >= 32 else loader
            for batch in it:
                t0 = time.perf_counter()
                pv = batch["pixel_values"].to(self.device)
                if pv.dtype == torch.uint8:
                    pv = gpu_batch_transform(pv, train=False)
                ids = batch["input_ids"].to(self.device)
                mask = batch["attention_mask"].to(self.device)
                img_idx = batch["img_indices"].to(self.device)
                with self._amp_ctx():
                    img_feat = self.net.encode_image_cache(pv)
                    out = self.net.predict_from_image_cache(img_feat, ids, mask, img_indices=img_idx)
                    probs = F.softmax(out["logits"].float(), dim=-1)
                    conf_cls, idx_cls = probs.max(dim=-1)
                    conf_learned = torch.sigmoid(out["conf_logit"].float())
                    pred_tot = out["pred_total"].float()
                    pred_fld = out["pred_flooded"].float()
                    pred_nf = out["pred_non_flooded"].float()
                    if self.use_count_clamp and not self.use_algebraic_density:
                        pred_fld = torch.minimum(pred_fld, pred_tot)
                        pred_nf = torch.minimum(pred_nf, pred_tot)
                batch_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(ids))
                for i, orig_i in enumerate(batch["sample_idxs"]):
                    s = samples[orig_i]
                    out_preds[orig_i] = self._format_pred(
                        s, i, conf_cls, idx_cls, conf_learned, pred_tot, pred_fld, pred_nf, batch_ms
                    )
            return [p for p in out_preds if p is not None]

        ds_qa = _SingleQADataset(
            samples,
            None if use_cache else self.eval_tf,
            self.tokenizer,
            self.ans2idx,
            {},
            {},
            image_cache=img_cache,
            img_size=self.img_size,
        )
        loader = DataLoader(ds_qa, batch_size=self.cfg.eval_batch_size, shuffle=False, num_workers=0)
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
                out = self.net(pv, ids, mask)
                probs = F.softmax(out["logits"].float(), dim=-1)
                conf_cls, idx_cls = probs.max(dim=-1)
                conf_learned = torch.sigmoid(out["conf_logit"].float())
                pred_tot = out["pred_total"].float()
                pred_fld = out["pred_flooded"].float()
                pred_nf = out["pred_non_flooded"].float()
                if self.use_count_clamp and not self.use_algebraic_density:
                    pred_fld = torch.minimum(pred_fld, pred_tot)
                    pred_nf = torch.minimum(pred_nf, pred_tot)
            batch_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(pv))
            for i in range(len(pv)):
                s = samples[offset + i]
                preds.append(
                    self._format_pred(s, i, conf_cls, idx_cls, conf_learned, pred_tot, pred_fld, pred_nf, batch_ms)
                )
            offset += len(pv)
        return preds

    def _format_pred(
        self,
        s: VQASample,
        i: int,
        conf_cls: torch.Tensor,
        idx_cls: torch.Tensor,
        conf_learned: torch.Tensor,
        pred_tot: torch.Tensor,
        pred_fld: torch.Tensor,
        pred_nf: torch.Tensor,
        latency_ms: float,
    ) -> Prediction:
        if s.is_counting:
            slot = _count_slot(s)
            pick = pred_tot if slot == 0 else (pred_fld if slot == 1 else pred_nf)
            num = float(max(0.0, pick[i].item()))
            raw = str(int(round(num)))
            frac_conf = max(0.1, min(0.99, 1.0 - abs(num - round(num))))
            conf = float(0.5 * conf_learned[i].item() + 0.5 * frac_conf)
            return make_prediction(s, raw, confidence=conf, pred_num_override=num, latency_ms=latency_ms)
        ans = self.idx2ans.get(int(idx_cls[i].item()), "")
        conf = float(0.5 * conf_cls[i].item() + 0.5 * conf_learned[i].item())
        return make_prediction(s, ans, confidence=conf, latency_ms=latency_ms)

    @torch.no_grad()
    def profile_single(self, sample: VQASample) -> Dict[str, float]:
        if self.net is None:
            self._build_vocab([sample])
            self._init_net()
        assert self.net is not None and self.tokenizer is not None
        self.net.eval()

        def _sync():
            if self.device == "cuda":
                torch.cuda.synchronize()

        t_io0 = time.perf_counter()
        pil_img = sample.load_image()
        t0 = time.perf_counter()
        pv = self.eval_tf(pil_img).unsqueeze(0).to(self.device)
        ids, mask = self.tokenizer.batch_encode([sample.question])
        ids = ids.to(self.device)
        mask = mask.to(self.device)
        _sync()
        t1 = time.perf_counter()

        with self._amp_ctx():
            img_feat = self.net.encode_image_cache(pv)
        _sync()
        t2 = time.perf_counter()

        with self._amp_ctx():
            _ = self.net.predict_from_image_cache(img_feat, ids, mask, img_indices=None)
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
        if self.net is None or self.tokenizer is None:
            return
        out = ensure_dir(Path(ckpt_dir))
        torch.save(self.net.state_dict(), out / "model.pt")
        save_json(
            {
                "ans2idx": self.ans2idx,
                "vocab": self.tokenizer.vocab,
                "max_len": self.tokenizer.max_len,
                "max_count_bin": self.max_count_bin,
                "has_slot2_train": self.has_slot2_train,
                "preset": self.preset,
            },
            out / "meta.json",
        )

    def load_checkpoint(self, ckpt_dir: str) -> None:
        p = Path(ckpt_dir)
        meta = load_json(p / "meta.json")
        self.ans2idx = {str(k): int(v) for k, v in meta["ans2idx"].items()}
        self.idx2ans = {v: k for k, v in self.ans2idx.items()}
        self.tokenizer = SimpleWordTokenizer(vocab=meta["vocab"], max_len=int(meta.get("max_len", 20)))
        self.max_count_bin = int(meta.get("max_count_bin", self.max_count_bin))
        self.has_slot2_train = bool(meta.get("has_slot2_train", True))
        self._init_net()
        assert self.net is not None
        state = torch.load(p / "model.pt", map_location=self.device, weights_only=True)
        self.net.load_state_dict(state)
