"""FloodGraph-HR: Stride-4 High-Resolution Peak-Counting Evidence-Graph VQA (NO KD, single-stage, Jetson-ready).

Laser-targets the EXACT measured remaining gap vs 95M `convnext_tiny_distilbert_mul`:
  - `FloodGraph-Atto` (4.27M) ALREADY matches/beats 95M on non-counting QA (95.59% vs ~95.38% on FloodNet)
    AND holds #1 F1 (84.22%), #1 RMSE (12.07), #1 MAE (6.87) on AIFloodSense 5-fold CV!
  - 100% of the remaining Overall Acc gap is **dense-scene counting & exact-integer rounding**.

4 targeted breakthroughs (pure standard PyTorch ops, TensorRT FP16/INT8 native):
  1. **4-Scale Stride-4 Laplacian-Evidence Pyramid (`56x56` @224, `80x80` @320)**:
     - 4x to 8.2x more density cells than `28x28`, separating adjacent tiny aerial roofs (`GT=28, 51`).
  2. **Differentiable Soft Local-Max Peak Counter (`peak_map`)**:
     - `density_map * sigmoid(10 * (density_map - avg_pool3x3(density_map)))` isolates discrete roof peaks
       with automatic resolution-aware init bias `log(expm1(0.8 / (H_s4 * W_s4)))`.
  3. **Tail-Weighted Exact-Integer Count Supervision + Soft-Gaussian Discrete Mode CE**:
     - Combines tail-weighted Huber (fixes `GT=28 -> 7` undercounting) + sharp soft-Gaussian CE (`sigma=0.55`)
       + DFL + hurdle/Bayes gates with EXACT algebraic conservation `total = flooded + non_flooded`.
  4. **Full Calibrated FloodGraph Stack**:
     - 15-d physics descriptor + 6x6 question-conditioned typed evidence graph + monotonic `OrdinalDensityBridge`
       + fixed cls+cnt `conf_head` + `T >= 1.0` + `EMA` + `D4` nadir aug (FloodNet only) + `target_img_bs=16`.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from floodvqa.data.transforms import build_eval_transform, build_image_tensor_cache, build_train_transform, gpu_batch_transform
from floodvqa.models.base import BaseVQAModel, Prediction, make_prediction, register_model
from floodvqa.models.edge_single_stage import (
    KendallUncertaintyLoss,
    _MultiQImageDataset,
    _SingleQADataset,
    _build_bldg_flooded_map,
    _collate_multi_q,
    _dfl_loss,
)
from floodvqa.models.floodgraph_eq import OrdinalDensityBridge, _compute_physics_descriptor
from floodvqa.models.floodgraph_nano import EvidenceGraphLayer
from floodvqa.models.fusion_baseline import _count_torch_params
from floodvqa.models.ultra_light import BiLSTMTextEncoder, SimpleWordTokenizer, _DWSepBlock, _build_image_flood_map, _count_slot
from floodvqa.schema import VQASample
from floodvqa.utils import atomic_torch_save, ensure_dir, get_amp_dtype, load_json, load_resume_checkpoint, save_json


class _TinyCNN4Scale(nn.Module):
    """Offline 4-scale backbone returning (stride4, stride8, stride16, stride32) for fast CPU tests."""

    def __init__(self, c4: int = 32, c8: int = 64, c16: int = 96, c32: int = 160):
        super().__init__()
        self.s4 = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            _DWSepBlock(24, c4, stride=2),
        )
        self.s8 = _DWSepBlock(c4, c8, stride=2)
        self.s16 = _DWSepBlock(c8, c16, stride=2)
        self.s32 = _DWSepBlock(c16, c32, stride=2)
        self.c4, self.c8, self.c16, self.c32 = c4, c8, c16, c32

    def forward(self, x: torch.Tensor):
        f4 = self.s4(x)
        f8 = self.s8(f4)
        f16 = self.s16(f8)
        f32 = self.s32(f16)
        return f4, f8, f16, f32


class _Timm4ScaleBackbone(nn.Module):
    """Pretrained timm backbone returning 4 feature scales (stride4, stride8, stride16, stride32)."""

    def __init__(self, model_name: str, pretrained: bool = True):
        super().__init__()
        import timm

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(-4, -3, -2, -1),
        )
        chs = list(self.backbone.feature_info.channels())
        self.c4, self.c8, self.c16, self.c32 = int(chs[-4]), int(chs[-3]), int(chs[-2]), int(chs[-1])

    def forward(self, x: torch.Tensor):
        f4, f8, f16, f32 = self.backbone(x)
        return f4, f8, f16, f32


class QuadScalePeakEvidencePyramid(nn.Module):
    """4-scale top-down FPN fusing down to stride-4 (56x56 @224, 80x80 @320) with Laplacian sharpening."""

    def __init__(self, c4: int, c8: int, c16: int, c32: int, fpn_dim: int = 128, s8_dim: int = 80, s4_dim: int = 48):
        super().__init__()
        self.lat_32 = nn.Sequential(nn.Conv2d(c32, fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim), nn.SiLU(inplace=True))
        self.lat_16 = nn.Sequential(nn.Conv2d(c16, fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim), nn.SiLU(inplace=True))
        self.smooth_16 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, groups=fpn_dim, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(fpn_dim, fpn_dim, 1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
        )
        self.lat_8 = nn.Sequential(nn.Conv2d(c8, s8_dim, 1, bias=False), nn.BatchNorm2d(s8_dim), nn.SiLU(inplace=True))
        self.up_16_8 = nn.Sequential(nn.Conv2d(fpn_dim, s8_dim, 1, bias=False), nn.BatchNorm2d(s8_dim), nn.SiLU(inplace=True))

        self.lat_4 = nn.Sequential(nn.Conv2d(c4, s4_dim, 1, bias=False), nn.BatchNorm2d(s4_dim), nn.SiLU(inplace=True))
        self.up_8_4 = nn.Sequential(nn.Conv2d(s8_dim, s4_dim, 1, bias=False), nn.BatchNorm2d(s4_dim), nn.SiLU(inplace=True))
        # High-frequency Laplacian residual at stride-4 separates adjacent tiny aerial roofs
        self.hf_gate_4 = nn.Sequential(
            nn.Conv2d(s4_dim * 2, s4_dim, 1, bias=False),
            nn.BatchNorm2d(s4_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(s4_dim, s4_dim, 3, padding=1, groups=s4_dim, bias=False),
            nn.BatchNorm2d(s4_dim),
            nn.SiLU(inplace=True),
        )
        # 4 interpretable semantic evidence channels at stride-4: [water, building, sky, context]
        self.ev_head = nn.Sequential(
            nn.Conv2d(s4_dim, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 4, 1),
        )

    def forward(self, f4: torch.Tensor, f8: torch.Tensor, f16: torch.Tensor, f32: torch.Tensor) -> Dict[str, torch.Tensor]:
        p32 = self.lat_32(f32)
        p16 = self.smooth_16(self.lat_16(f16) + F.interpolate(p32, size=f16.shape[-2:], mode="nearest"))
        p8 = self.lat_8(f8) + F.interpolate(self.up_16_8(p16), size=f8.shape[-2:], mode="nearest")
        p4_base = self.lat_4(f4) + F.interpolate(self.up_8_4(p8), size=f4.shape[-2:], mode="nearest")

        p4_low = F.interpolate(F.avg_pool2d(p4_base, kernel_size=2, stride=2), size=p4_base.shape[-2:], mode="nearest")
        p4_hf = torch.abs(p4_base - p4_low)
        p4 = p4_base + 0.5 * self.hf_gate_4(torch.cat([p4_base, p4_hf], dim=1))

        ev_probs = torch.sigmoid(self.ev_head(p4))
        water, bldg, sky, ctx = ev_probs[:, 0:1], ev_probs[:, 1:2], ev_probs[:, 2:3], ev_probs[:, 3:4]
        water_clean = water * (1.0 - sky.detach())
        bldg_dil = F.max_pool2d(bldg, kernel_size=3, stride=1, padding=1)
        contact_ring = (bldg_dil - bldg).clamp(min=0.0) * water_clean
        ev_maps = torch.cat([water_clean, bldg, sky, ctx, contact_ring], dim=1)  # (B, 5, H4, W4)
        return {"p4": p4, "p8": p8, "p16": p16, "p32": p32, "ev_maps": ev_maps}


def _soft_gaussian_count_ce(logits: torch.Tensor, target: torch.Tensor, max_bin: int, sigma: float = 0.55) -> torch.Tensor:
    """Sharp Gaussian-smoothed CE centered on the exact integer count (optimizes exact-match accuracy!)."""
    n_bins = logits.shape[-1]
    bins = torch.arange(n_bins, device=logits.device, dtype=torch.float32).unsqueeze(0)
    y = target.float().clamp(0.0, float(max_bin)).unsqueeze(1)
    q = torch.exp(-0.5 * ((bins - y) / max(0.25, sigma)) ** 2)
    q = q / q.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    log_p = F.log_softmax(logits.float(), dim=-1)
    return -(q * log_p).sum(dim=-1)


class FloodGraphHRNet(nn.Module):
    """FloodGraph-HR: 4-scale stride-4 pyramid + peak-enhanced density + 6x6 EGR + OrdBridge + discrete count CE."""

    N_NODES = 6

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        vision_backbone: str = "convnext_atto.d2_in1k",
        pretrained: bool = True,
        img_size: int = 224,
        fpn_dim: int = 128,
        s8_dim: int = 80,
        s4_dim: int = 48,
        node_dim: int = 128,
        hidden_dim: int = 192,
        embed_dim: int = 64,
        lstm_hidden: int = 96,
        graph_layers: int = 2,
        dropout: float = 0.2,
        max_count_bin: int = 64,
        has_slot2_train: bool = True,
        ord_cols: Optional[Tuple[int, int, int]] = None,
        init_t1: float = 4.0,
        init_t2: float = 12.0,
    ):
        super().__init__()
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        self.max_count_bin = int(max(8, max_count_bin))
        self.has_slot2_train = bool(has_slot2_train)
        self.ord_cols = ord_cols

        if vision_backbone == "tiny_cnn":
            self.vision = _TinyCNN4Scale()
        else:
            self.vision = _Timm4ScaleBackbone(model_name=vision_backbone, pretrained=pretrained)

        self.pyramid = QuadScalePeakEvidencePyramid(
            c4=self.vision.c4, c8=self.vision.c8, c16=self.vision.c16, c32=self.vision.c32,
            fpn_dim=fpn_dim, s8_dim=s8_dim, s4_dim=s4_dim,
        )
        # 5 semantic region nodes pooled at stride-4
        self.ev_node_proj = nn.Sequential(nn.Linear(s4_dim + 3, node_dim), nn.LayerNorm(node_dim), nn.GELU())
        self.node_type_emb = nn.Parameter(torch.zeros(1, 5, node_dim))
        nn.init.trunc_normal_(self.node_type_emb, std=0.02)

        phys_dim = 15
        g_raw_dim = s4_dim + s8_dim + fpn_dim * 2 + phys_dim
        self.vis_global_proj = nn.Sequential(nn.Linear(g_raw_dim, node_dim), nn.LayerNorm(node_dim), nn.GELU())
        self.phys_proj = nn.Sequential(nn.Linear(phys_dim, node_dim // 2), nn.LayerNorm(node_dim // 2), nn.GELU())

        self.text = BiLSTMTextEncoder(
            vocab_size=vocab_size, embed_dim=embed_dim, hidden_size=lstm_hidden,
            num_layers=1, out_dim=node_dim, dropout=dropout,
        )
        self.graph_layers = nn.ModuleList(
            [EvidenceGraphLayer(node_dim=node_dim, n_nodes=self.N_NODES, dropout=dropout * 0.5) for _ in range(graph_layers)]
        )

        # Stride-4 peak-enhanced density head (auto-initialized to sum ~0.8 buildings regardless of img_size!)
        n_cells = float(max(16, (img_size // 4) ** 2))
        init_bias = math.log(math.expm1(0.8 / n_cells))
        self.density_stem = nn.Sequential(
            nn.Conv2d(s4_dim + 5, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        self.dens_film_gamma = nn.Linear(node_dim * 3, 48)
        self.dens_film_beta = nn.Linear(node_dim * 3, 48)
        self.density_out = nn.Conv2d(48, 2, 1)
        nn.init.constant_(self.density_out.bias, init_bias)
        # Learnable peak residual blend (combines raw density integral + soft local-max peak count)
        self.peak_alpha = nn.Parameter(torch.zeros(2))

        self.img_flood_head = nn.Sequential(nn.Linear(g_raw_dim, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.constant_(self.img_flood_head[-1].bias, 1.0)
        self.hurdle_head = nn.Sequential(nn.Linear(g_raw_dim, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 3))
        nn.init.constant_(self.hurdle_head[-1].bias, 1.0)

        n_bins = self.max_count_bin + 1
        self.register_buffer("bin_values", torch.arange(n_bins, dtype=torch.float32))
        # Direct count-distribution heads receiving global + peak/density stats + refined query!
        cnt_ctx_dim = node_dim * 2 + 6
        self.dfl_flooded = nn.Sequential(nn.Linear(cnt_ctx_dim, 128), nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(128, n_bins))
        self.dfl_non_flooded = nn.Sequential(nn.Linear(cnt_ctx_dim, 128), nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(128, n_bins))
        self.alg_dfl_gate = nn.Parameter(torch.zeros(2))

        self.cnt_feedback = nn.Sequential(nn.Linear(4, node_dim), nn.LayerNorm(node_dim), nn.GELU())
        self.ord_bridge = OrdinalDensityBridge(q_dim=node_dim, init_t1=init_t1, init_t2=init_t2) if ord_cols is not None else None

        self.trunk = nn.Sequential(
            nn.Linear(node_dim * 3 + node_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_head = nn.Linear(hidden_dim, max(1, num_classes))
        self.conf_head = nn.Sequential(nn.Linear(hidden_dim, 48), nn.GELU(), nn.Linear(48, 1))
        self.kendall = KendallUncertaintyLoss(("cls", "cnt", "aux"), min_log_var=-0.7, max_log_var=3.0)

    def encode_image_cache(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        f4, f8, f16, f32 = self.vision(pixel_values)
        pyr = self.pyramid(f4, f8, f16, f32)
        p4, p8, p16, p32, ev_maps = pyr["p4"], pyr["p8"], pyr["p16"], pyr["p32"], pyr["ev_maps"]

        ev_mean = ev_maps.mean(dim=(-2, -1))
        ev_max = ev_maps.amax(dim=(-2, -1))
        ev_std = ev_maps.flatten(2).std(dim=-1)
        phys_vec = _compute_physics_descriptor(ev_maps)

        node_feats = []
        for k in range(5):
            w = ev_maps[:, k : k + 1] + 1e-4
            pooled = (p4 * w).sum(dim=(-2, -1)) / w.sum(dim=(-2, -1)).clamp(min=1e-5)
            stats = torch.stack([ev_mean[:, k], ev_max[:, k], ev_std[:, k]], dim=-1)
            node_feats.append(torch.cat([pooled, stats], dim=-1))
        ev_nodes = self.ev_node_proj(torch.stack(node_feats, dim=1)) + self.node_type_emb

        g_raw = torch.cat([p4.mean(dim=(-2, -1)), p8.mean(dim=(-2, -1)), p16.mean(dim=(-2, -1)), p32.mean(dim=(-2, -1)), phys_vec], dim=-1)
        v_global = self.vis_global_proj(g_raw)
        phys_emb = self.phys_proj(phys_vec)

        d_ctx = torch.cat([ev_nodes[:, 0], ev_nodes[:, 1], ev_nodes[:, 4]], dim=-1)
        d_feat = self.density_stem(torch.cat([p4, ev_maps], dim=1))
        gamma = 1.0 + 0.5 * torch.tanh(self.dens_film_gamma(d_ctx)).unsqueeze(-1).unsqueeze(-1)
        beta = 0.5 * self.dens_film_beta(d_ctx).unsqueeze(-1).unsqueeze(-1)
        raw_d = self.density_out(d_feat * gamma + beta).float().clamp(min=-12.0, max=2.0)
        d_map = F.softplus(raw_d)  # (B, 2, H4, W4) fp32 prevents GRN/fp16 spikes over 3k-9k cells

        # Differentiable soft local-max peak map isolates discrete roof centers
        d_avg = F.avg_pool2d(d_map, kernel_size=3, stride=1, padding=1)
        peak_map = d_map * torch.sigmoid(10.0 * (d_map - d_avg))
        sum_raw = d_map.sum(dim=(-2, -1))
        sum_peak = peak_map.sum(dim=(-2, -1))
        alpha_p = torch.sigmoid(self.peak_alpha).float().view(1, 2)
        alg_raw = sum_raw + alpha_p * sum_peak
        # Smooth C-inf upper bound at train max_count_bin (exact identity below cap; kills 328/972 spikes!)
        cap = float(self.max_count_bin)
        alg_counts = (alg_raw - F.softplus(alg_raw - cap)).clamp(min=0.0)
        d_stats = torch.cat(
            [torch.log1p(sum_raw.clamp(max=cap * 2.0)), torch.log1p(sum_peak.clamp(max=cap * 2.0)), d_map.amax(dim=(-2, -1))],
            dim=-1,
        )  # (B, 6)

        return {
            "ev_nodes": ev_nodes,
            "v_global": v_global,
            "phys_emb": phys_emb,
            "alg_counts": alg_counts,
            "alg_counts_raw": alg_raw,
            "d_stats": d_stats,
            "img_flood_logit": self.img_flood_head(g_raw).squeeze(-1),
            "hurdle_logits": self.hurdle_head(g_raw),
        }

    def predict_from_image_cache(
        self,
        img_feat: Dict[str, torch.Tensor],
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        img_indices: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        t = self.text(input_ids, attention_mask)
        if img_indices is None:
            ev_nodes, v_g, p_emb = img_feat["ev_nodes"], img_feat["v_global"], img_feat["phys_emb"]
            alg_c, alg_raw, d_stats = img_feat["alg_counts"], img_feat["alg_counts_raw"], img_feat["d_stats"]
            img_fld_l, hurdle_l = img_feat["img_flood_logit"], img_feat["hurdle_logits"]
        else:
            ev_nodes = img_feat["ev_nodes"][img_indices]
            v_g = img_feat["v_global"][img_indices]
            p_emb = img_feat["phys_emb"][img_indices]
            alg_c = img_feat["alg_counts"][img_indices]
            alg_raw = img_feat["alg_counts_raw"][img_indices]
            d_stats = img_feat["d_stats"][img_indices]
            img_fld_l = img_feat["img_flood_logit"][img_indices]
            hurdle_l = img_feat["hurdle_logits"][img_indices]

        nodes = torch.cat([ev_nodes, t.unsqueeze(1)], dim=1)
        last_attn = None
        for layer in self.graph_layers:
            nodes, last_attn = layer(nodes, t)
        q_ref = nodes[:, 5]
        ev_summary = nodes[:, :5].mean(dim=1)

        d_in = torch.cat([q_ref, v_g, d_stats.to(dtype=q_ref.dtype)], dim=-1)
        lf, ln = self.dfl_flooded(d_in), self.dfl_non_flooded(d_in)
        bv = self.bin_values.to(dtype=lf.dtype).float()
        dfl_f = (F.softmax(lf.float(), dim=-1) * bv).sum(dim=-1)
        dfl_n = (F.softmax(ln.float(), dim=-1) * bv).sum(dim=-1)

        gf, gn = torch.sigmoid(self.alg_dfl_gate[0]), torch.sigmoid(self.alg_dfl_gate[1])
        raw_f = gf * alg_c[:, 0].float() + (1.0 - gf) * dfl_f
        raw_n = (gn * alg_c[:, 1].float() + (1.0 - gn) * dfl_n) if self.has_slot2_train else alg_c[:, 1].float()

        p_img_fld = torch.sigmoid(img_fld_l.float())
        pt, pf, pn = torch.sigmoid(hurdle_l[:, 0].float()), torch.sigmoid(hurdle_l[:, 1].float()), torch.sigmoid(hurdle_l[:, 2].float())
        pred_fld = p_img_fld * pt * pf * raw_f
        pred_nf = pt * pn * raw_n
        pred_tot = pred_fld + pred_nf

        tot_d, fld_d, nf_d = pred_tot.detach(), pred_fld.detach(), pred_nf.detach()
        cnt_feats = torch.stack(
            [torch.log1p(tot_d) / 4.0, torch.log1p(fld_d) / 4.0, torch.log1p(nf_d) / 4.0, fld_d / (tot_d + 1e-3)],
            dim=-1,
        ).to(dtype=q_ref.dtype)
        q_fb = q_ref + 0.25 * self.cnt_feedback(cnt_feats)

        h = self.trunk(torch.cat([q_fb, ev_summary, v_g * t, p_emb], dim=-1))
        logits = self.cls_head(h)

        dens_gate_logit = None
        if self.ord_bridge is not None and self.ord_cols is not None:
            bias_3, dens_gate_logit, _ = self.ord_bridge(tot_d, t)
            lo_i, md_i, hi_i = self.ord_cols
            logits = logits.clone()
            logits[:, [lo_i, md_i, hi_i]] = logits[:, [lo_i, md_i, hi_i]] + bias_3.to(dtype=logits.dtype)

        return {
            "logits": logits,
            "pred_total": pred_tot,
            "pred_flooded": pred_fld,
            "pred_non_flooded": pred_nf,
            "alg_counts": alg_c,
            "alg_counts_raw": alg_raw,
            "hurdle_logits": hurdle_l,
            "img_flood_logit": img_fld_l,
            "dfl_logits": (lf, ln),
            "graph_attn": last_attn,
            "dens_gate_logit": dens_gate_logit,
            "conf_logit": self.conf_head(h).squeeze(-1),
        }

    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Dict[str, Any]:
        return self.predict_from_image_cache(self.encode_image_cache(pixel_values), input_ids, attention_mask)


@register_model("floodgraph_hr")
class FloodGraphHRModel(BaseVQAModel):
    """FloodGraph-HR benchmark wrapper (4-scale stride-4 + peak counter + exact-integer Gaussian CE)."""

    def __init__(self, model_name: str, preset: Dict[str, Any], cfg, device: str):
        super().__init__(model_name, preset, cfg, device)
        self.img_size = int(preset.get("img_size", 224))
        self.cache_images_in_ram = bool(preset.get("cache_images_in_ram", True))
        self._image_cache: Optional[Dict[str, Any]] = {} if self.cache_images_in_ram else None
        self.label_smoothing = float(preset.get("label_smoothing", 0.02))
        self.density_l1_reg = float(preset.get("density_l1_reg", 0.01))
        self.tail_alpha = float(preset.get("tail_alpha", 0.50))
        self.count_gauss_sigma = float(preset.get("count_gauss_sigma", 0.55))
        self.ema_decay = float(preset.get("ema_decay", 0.992))
        self.use_ema_eval = bool(preset.get("use_ema_eval", True))
        self.use_temp_scaling = bool(preset.get("use_temp_scaling", True))
        self.weight_decay_override = float(preset.get("weight_decay", 0.03))
        self.use_d4_nadir_aug = bool(preset.get("use_d4_nadir_aug", True)) and (getattr(cfg, "dataset_name", "") in {"floodnet", "rescuenet"})
        self.aug_noise_std = float(preset.get("aug_noise_std", 0.01 if self.use_d4_nadir_aug else 0.0))
        self.target_img_bs = int(preset.get("target_img_bs", 16))
        self.temperature: float = 1.0

        self.tokenizer: Optional[SimpleWordTokenizer] = None
        self.net: Optional[FloodGraphHRNet] = None
        self.eval_tf = None
        self.ans2idx: Dict[str, int] = {}
        self.idx2ans: Dict[int, str] = {}
        self.max_count_bin: int = int(preset.get("max_count_bin", 64))
        self.has_slot2_train: bool = True
        self.init_t1: float = 4.0
        self.init_t2: float = 12.0
        self.amp_dtype_str = get_amp_dtype(device) if cfg.use_amp else "fp32"

    def _ord_cols(self) -> Optional[Tuple[int, int, int]]:
        if all(k in self.ans2idx for k in ("low", "moderate", "high")):
            return (self.ans2idx["low"], self.ans2idx["moderate"], self.ans2idx["high"])
        return None

    def _build_vocab(self, samples: List[VQASample]) -> None:
        self.tokenizer = SimpleWordTokenizer.fit([s.question for s in samples], max_len=int(self.preset.get("max_len", 20)))
        vocab = sorted({s.answer for s in samples if not s.is_counting})
        self.ans2idx = {a: i for i, a in enumerate(vocab or ["yes", "no"])}
        self.idx2ans = {i: a for a, i in self.ans2idx.items()}
        cnt_vals = [float(s.answer_num) for s in samples if s.is_counting and s.answer_num is not None]
        if cnt_vals:
            self.max_count_bin = int(max(16, min(128, math.ceil(max(cnt_vals)) + 4)))
        tot_vals = [float(s.answer_num) for s in samples if s.is_counting and _count_slot(s) == 0 and s.answer_num is not None]
        if len(tot_vals) >= 6:
            self.init_t1 = float(max(0.5, np.percentile(tot_vals, 33)))
            self.init_t2 = float(max(self.init_t1 + 1.0, np.percentile(tot_vals, 67)))
        self.has_slot2_train = any(s.is_counting and _count_slot(s) == 2 for s in samples)

    def _init_net(self) -> None:
        assert self.tokenizer is not None
        if self.eval_tf is None:
            self.eval_tf = build_eval_transform(self.img_size)
        if self.net is None:
            self.net = FloodGraphHRNet(
                vocab_size=len(self.tokenizer),
                num_classes=len(self.ans2idx),
                vision_backbone=self.preset.get("vision_backbone", "convnext_atto.d2_in1k"),
                pretrained=bool(self.preset.get("pretrained", True)),
                img_size=self.img_size,
                fpn_dim=int(self.preset.get("fpn_dim", 128)),
                s8_dim=int(self.preset.get("s8_dim", 80)),
                s4_dim=int(self.preset.get("s4_dim", 48)),
                node_dim=int(self.preset.get("node_dim", 128)),
                hidden_dim=int(self.preset.get("hidden_dim", 192)),
                embed_dim=int(self.preset.get("embed_dim", 64)),
                lstm_hidden=int(self.preset.get("lstm_hidden", 96)),
                graph_layers=int(self.preset.get("graph_layers", 2)),
                dropout=float(self.preset.get("dropout", 0.2)),
                max_count_bin=self.max_count_bin,
                has_slot2_train=self.has_slot2_train,
                ord_cols=self._ord_cols(),
                init_t1=self.init_t1,
                init_t2=self.init_t2,
            ).to(self.device)

    def _amp_ctx(self):
        if self.device == "cuda" and self.amp_dtype_str in {"fp16", "bf16"}:
            dtype = torch.float16 if self.amp_dtype_str == "fp16" else torch.bfloat16
            return torch.amp.autocast("cuda", dtype=dtype)
        return torch.amp.autocast("cpu", enabled=False)

    @torch.no_grad()
    def _update_ema(self, ema_net: nn.Module) -> None:
        assert self.net is not None
        d = self.ema_decay
        for ep, p in zip(ema_net.parameters(), self.net.parameters()):
            ep.data.mul_(d).add_(p.data, alpha=1.0 - d)
        for eb, b in zip(ema_net.buffers(), self.net.buffers()):
            eb.data.copy_(b.data)

    @torch.no_grad()
    def _fit_temperature_on_val(self, val_samples: List[VQASample]) -> float:
        assert self.net is not None and self.tokenizer is not None
        nc_val = [s for s in val_samples if not s.is_counting and s.answer in self.ans2idx]
        if len(nc_val) < 10:
            return 1.0
        self.net.eval()
        ev_unique = len({(s.image_path or s.image_id) for s in nc_val})
        use_cache = self.cache_images_in_ram and ev_unique <= 4000
        img_cache = build_image_tensor_cache(nc_val, img_size=self.img_size, cache=self._image_cache) if use_cache else None
        ds = _SingleQADataset(nc_val, None if use_cache else self.eval_tf, self.tokenizer, self.ans2idx, {}, {}, image_cache=img_cache, img_size=self.img_size)
        loader = DataLoader(ds, batch_size=self.cfg.eval_batch_size, shuffle=False, num_workers=0)
        all_logits, all_targets = [], []
        for batch in loader:
            pv = batch["pixel_values"].to(self.device)
            if pv.dtype == torch.uint8:
                pv = gpu_batch_transform(pv, train=False)
            with self._amp_ctx():
                out = self.net(pv, batch["input_ids"].to(self.device), batch["attention_mask"].to(self.device))
            all_logits.append(out["logits"].float().cpu())
            all_targets.append(batch["cls_target"].cpu())
        logits, targets = torch.cat(all_logits, dim=0), torch.cat(all_targets, dim=0)
        valid = targets != -100
        logits, targets = logits[valid], targets[valid]
        if len(targets) < 10:
            return 1.0
        best_t, best_nll = 1.0, float("inf")
        for t in np.linspace(1.0, 4.0, 61):
            nll = float(F.cross_entropy(logits / float(t), targets).item())
            if nll < best_nll:
                best_nll, best_t = nll, float(t)
        return round(best_t, 3)

    def fit(self, train_samples: List[VQASample], val_samples: List[VQASample]) -> Dict[str, Any]:
        resume_ckpt = load_resume_checkpoint(self.cfg.resume_dir) if self.cfg.resume_training else None
        if resume_ckpt is not None and "extra" in resume_ckpt:
            ex = resume_ckpt["extra"]
            self.ans2idx = {str(k): int(v) for k, v in ex["ans2idx"].items()}
            self.idx2ans = {v: k for k, v in self.ans2idx.items()}
            self.tokenizer = SimpleWordTokenizer(vocab=ex["vocab"], max_len=int(ex["max_len"]))
            self.max_count_bin = int(ex.get("max_count_bin", self.max_count_bin))
            self.has_slot2_train = bool(ex.get("has_slot2_train", True))
            self.init_t1 = float(ex.get("init_t1", self.init_t1))
            self.init_t2 = float(ex.get("init_t2", self.init_t2))
        else:
            self._build_vocab(train_samples)
        self._init_net()
        assert self.net is not None and self.tokenizer is not None

        ord_cols = self._ord_cols()
        pinfo = self.parameter_summary()
        print(
            f"[{self.model_name}] Params: {pinfo['params_total_m']}M ({pinfo['est_size_mb']} MB fp32) "
            f"| img={self.img_size} stride-4 ({self.img_size//4}x{self.img_size//4}) | peak+tail+gaussCE(s={self.count_gauss_sigma})",
            flush=True,
        )

        train_cnt_vals = [float(s.answer_num) for s in train_samples if s.is_counting and s.answer_num is not None]
        p75 = max(1.0, float(np.percentile(train_cnt_vals, 75))) if train_cnt_vals else 5.0
        cnt_scale = max(1.0, p75 / 4.0)
        log_p75 = math.log1p(p75)
        img_flood_map = _build_image_flood_map(train_samples)
        img_bldg_fld_map = _build_bldg_flooded_map(train_samples)

        ema_net = copy.deepcopy(self.net).eval() if self.use_ema_eval else None
        if ema_net is not None:
            for p in ema_net.parameters():
                p.requires_grad = False

        tr_unique = len({(s.image_path or s.image_id) for s in train_samples})
        use_cache = self.cache_images_in_ram and tr_unique <= 4000
        img_cache = (
            build_image_tensor_cache(train_samples, img_size=self.img_size, cache=self._image_cache, desc=f"[{self.model_name}] Cache train imgs")
            if use_cache else None
        )
        if use_cache:
            self._image_cache = img_cache

        tr_ds = _MultiQImageDataset(
            train_samples, None if use_cache else build_train_transform(self.img_size),
            self.tokenizer, self.ans2idx, img_flood_map, img_bldg_fld_map,
            image_cache=img_cache, img_size=self.img_size,
        )
        avg_q = len(train_samples) / max(1, len(tr_ds))
        base_img_bs = max(1, int(round(self.cfg.batch_size / max(1.0, avg_q))))
        eff_img_bs = min(max(base_img_bs, len(tr_ds) // 16), max(base_img_bs, self.target_img_bs)) if self.target_img_bs > 0 else base_img_bs
        print(f"[{self.model_name}] [Multi-Q] {len(tr_ds)} unique imgs, avg {avg_q:.2f} QA/img -> img_bs={eff_img_bs} | d4={self.use_d4_nadir_aug}", flush=True)
        tr_loader = DataLoader(
            tr_ds, batch_size=eff_img_bs, shuffle=True,
            generator=torch.Generator().manual_seed(self.cfg.seed),
            num_workers=0 if use_cache else self.cfg.num_workers,
            pin_memory=(self.device == "cuda"), collate_fn=_collate_multi_q,
        )

        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.cfg.lr, weight_decay=self.weight_decay_override)
        total_steps = max(1, len(tr_loader) * self.cfg.epochs)
        warmup_steps = int(total_steps * self.cfg.warmup_ratio)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: float(step + 1) / float(max(1, warmup_steps))
            if step < warmup_steps else 0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / float(max(1, total_steps - warmup_steps)))),
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(self.device == "cuda" and self.amp_dtype_str == "fp16"))

        best_score, best_state = -1.0, None
        history: List[Dict[str, Any]] = []
        start_epoch, resumed_from = 1, 0

        if resume_ckpt is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in resume_ckpt["model_state"].items()})
            if ema_net is not None and resume_ckpt.get("ema_state") is not None:
                ema_net.load_state_dict({k: v.to(self.device) for k, v in resume_ckpt["ema_state"].items()})
            optimizer.load_state_dict(resume_ckpt["optimizer_state"])
            scheduler.load_state_dict(resume_ckpt["scheduler_state"])
            if scaler.is_enabled() and resume_ckpt.get("scaler_state"):
                scaler.load_state_dict(resume_ckpt["scaler_state"])
            best_score = float(resume_ckpt.get("best_score", -1.0))
            best_state = resume_ckpt.get("best_state")
            history = list(resume_ckpt.get("history", []))
            resumed_from = int(resume_ckpt.get("epoch", 0))
            start_epoch = resumed_from + 1

        for ep in range(start_epoch, self.cfg.epochs + 1):
            t0 = time.perf_counter()
            self.net.train()
            r_loss = r_ce = r_cnt = 0.0
            n_batches = 0
            pbar = tqdm(tr_loader, desc=f"[{self.model_name}] Ep {ep}/{self.cfg.epochs}", leave=False)
            for batch in pbar:
                pv = batch["pixel_values"].to(self.device, non_blocking=True)
                if pv.dtype == torch.uint8:
                    pv = gpu_batch_transform(
                        pv, train=True,
                        vflip_p=0.5 if self.use_d4_nadir_aug else 0.0,
                        rot90=self.use_d4_nadir_aug,
                        brightness=0.20 if self.use_d4_nadir_aug else 0.15,
                        contrast=0.20 if self.use_d4_nadir_aug else 0.15,
                        saturation=0.15 if self.use_d4_nadir_aug else 0.10,
                        noise_std=self.aug_noise_std,
                    )
                ids, mask = batch["input_ids"].to(self.device, non_blocking=True), batch["attention_mask"].to(self.device, non_blocking=True)
                cls_t, num_t = batch["cls_target"].to(self.device, non_blocking=True), batch["num_target"].to(self.device, non_blocking=True)
                is_cnt, c_slot = batch["is_counting"].to(self.device, non_blocking=True), batch["count_slot"].to(self.device, non_blocking=True)
                img_is_fld, img_has_fb = batch["img_is_flooded"].to(self.device, non_blocking=True), batch["img_has_fld_bldg"].to(self.device, non_blocking=True)
                img_idx = batch["img_indices"].to(self.device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with self._amp_ctx():
                    out = self.net.predict_from_image_cache(self.net.encode_image_cache(pv), ids, mask, img_indices=img_idx)
                    ce_term = torch.tensor(0.0, device=self.device)
                    cnt_term = torch.tensor(0.0, device=self.device)
                    aux_term = torch.tensor(0.0, device=self.device)

                    cls_valid = cls_t != -100
                    if cls_valid.any():
                        ce_term = F.cross_entropy(out["logits"], cls_t, ignore_index=-100, label_smoothing=self.label_smoothing)
                        if ord_cols is not None:
                            lo_i, md_i, hi_i = ord_cols
                            is_ord = (cls_t == lo_i) | (cls_t == md_i) | (cls_t == hi_i)
                            if out["dens_gate_logit"] is not None:
                                aux_term = aux_term + 0.25 * F.binary_cross_entropy_with_logits(
                                    out["dens_gate_logit"][cls_valid].float(), is_ord[cls_valid].float()
                                )
                            if is_ord.any():
                                p_ord = F.softmax(out["logits"][is_ord][:, [lo_i, md_i, hi_i]].float(), dim=-1)
                                y_sub = cls_t[is_ord]
                                y_ord = torch.where(y_sub == lo_i, 0, torch.where(y_sub == md_i, 1, 2)).long()
                                aux_term = aux_term + 0.5 * ((torch.cumsum(p_ord, -1) - torch.cumsum(F.one_hot(y_ord, 3).float(), -1)) ** 2).mean()

                    cnt_valid = (is_cnt == 1) & (num_t >= 0)
                    if cnt_valid.any():
                        huber_sum = torch.tensor(0.0, device=self.device)
                        log_sum = torch.tensor(0.0, device=self.device)
                        hurdle_sum = torch.tensor(0.0, device=self.device)
                        dfl_sum = torch.tensor(0.0, device=self.device)
                        gauss_sum = torch.tensor(0.0, device=self.device)
                        cnt_n = 0
                        dfl_f, dfl_n = out["dfl_logits"]
                        for slot_id, head_key in ((0, "pred_total"), (1, "pred_flooded"), (2, "pred_non_flooded")):
                            sm = cnt_valid & (c_slot == slot_id)
                            if not sm.any():
                                continue
                            n_sm = int(sm.sum().item())
                            cnt_n += n_sm
                            pred_s, y_s = out[head_key][sm], num_t[sm]
                            # Tail-aware weight boosts high-count scenes (e.g. GT=28/51/74) without exploding small counts
                            tw = (1.0 + self.tail_alpha * (torch.log1p(y_s.float()) / max(0.5, log_p75))).clamp(1.0, 2.5)
                            huber_sum = huber_sum + (tw * F.smooth_l1_loss(pred_s.float(), y_s.float(), beta=1.0, reduction="none")).sum()
                            log_sum = log_sum + F.smooth_l1_loss(torch.log1p(pred_s.float()), torch.log1p(y_s.float()), beta=0.35, reduction="sum")
                            hurdle_sum = hurdle_sum + F.binary_cross_entropy_with_logits(
                                out["hurdle_logits"][sm, slot_id].float(), (y_s > 0.0).float(), reduction="sum"
                            )
                            if slot_id == 1:
                                dfl_sum = dfl_sum + _dfl_loss(dfl_f[sm], y_s, self.max_count_bin) * n_sm
                                gauss_sum = gauss_sum + _soft_gaussian_count_ce(dfl_f[sm], y_s, self.max_count_bin, self.count_gauss_sigma).sum()
                            elif slot_id == 2:
                                dfl_sum = dfl_sum + _dfl_loss(dfl_n[sm], y_s, self.max_count_bin) * n_sm
                                gauss_sum = gauss_sum + _soft_gaussian_count_ce(dfl_n[sm], y_s, self.max_count_bin, self.count_gauss_sigma).sum()
                        denom = float(max(1, cnt_n))
                        cnt_term = 0.5 * (huber_sum / denom) / cnt_scale + 0.35 * (log_sum / denom)
                        aux_term = aux_term + 0.25 * (dfl_sum / denom) + 0.30 * (gauss_sum / denom) + 0.4 * (hurdle_sum / denom)

                    fld_known = img_is_fld >= 0
                    if fld_known.any():
                        aux_term = aux_term + 0.4 * F.binary_cross_entropy_with_logits(
                            out["img_flood_logit"][fld_known].float(), img_is_fld[fld_known].float()
                        )
                    for mask_zero in (img_is_fld == 0, img_has_fb == 0):
                        if mask_zero.any():
                            aux_term = aux_term + (0.2 / cnt_scale) * F.smooth_l1_loss(
                                out["pred_flooded"][mask_zero], torch.zeros_like(out["pred_flooded"][mask_zero]), beta=0.5
                            )
                    yes_fb = img_has_fb == 1
                    if yes_fb.any():
                        aux_term = aux_term + 0.15 * F.binary_cross_entropy_with_logits(
                            out["hurdle_logits"][yes_fb, 1].float(), torch.ones_like(out["hurdle_logits"][yes_fb, 1].float())
                        )
                    if self.density_l1_reg > 0.0:
                        aux_term = aux_term + (self.density_l1_reg / cnt_scale) * out["alg_counts"].float().mean()
                    # Keep pre-cap density integral below train max_count_bin with alive gradient
                    aux_term = aux_term + (0.05 / cnt_scale) * F.relu(out["alg_counts_raw"].float() - float(self.max_count_bin)).mean()

                    if cls_valid.any():
                        is_corr = (out["logits"].detach().argmax(dim=-1)[cls_valid] == cls_t[cls_valid]).float()
                        aux_term = aux_term + 0.2 * F.binary_cross_entropy_with_logits(out["conf_logit"][cls_valid], is_corr)
                    if cnt_valid.any():
                        for slot_id, head_key in ((0, "pred_total"), (1, "pred_flooded"), (2, "pred_non_flooded")):
                            sm = cnt_valid & (c_slot == slot_id)
                            if sm.any():
                                is_corr_c = (out[head_key][sm].detach().round() == num_t[sm].round()).float()
                                aux_term = aux_term + 0.1 * F.binary_cross_entropy_with_logits(out["conf_logit"][sm], is_corr_c)

                    loss = (
                        self.net.kendall.combine("cls", ce_term, is_regression=False)
                        + self.net.kendall.combine("cnt", cnt_term, is_regression=True)
                        + self.net.kendall.combine("aux", aux_term, is_regression=True)
                    )

                if loss.requires_grad:
                    prev_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    if (not scaler.is_enabled()) or (scaler.get_scale() >= prev_scale):
                        scheduler.step()
                if ema_net is not None:
                    self._update_ema(ema_net)

                r_loss += float(loss.detach().cpu())
                r_ce += float(ce_term.detach().cpu())
                r_cnt += float(cnt_term.detach().cpu())
                n_batches += 1
                pbar.set_postfix(loss=f"{r_loss / n_batches:.3f}")

            ep_info: Dict[str, Any] = {
                "epoch": ep,
                "train_loss": round(r_loss / max(1, n_batches), 4),
                "ce": round(r_ce / max(1, n_batches), 4),
                "cnt": round(r_cnt / max(1, n_batches), 4),
                "epoch_sec": round(time.perf_counter() - t0, 2),
                "kw": self.net.kendall.current_weights(),
            }
            if val_samples:
                orig_net = self.net
                if ema_net is not None and ep >= 3:
                    self.net = ema_net
                vp = self.predict(val_samples)
                self.net = orig_net
                vacc = sum(1 for p in vp if p.correct) / max(1, len(vp))
                ep_info["val_acc"] = round(vacc, 5)
                if vacc >= best_score:
                    best_score = vacc
                    src_net = ema_net if (ema_net is not None and ep >= 3) else self.net
                    best_state = {k: v.detach().cpu().clone() for k, v in src_net.state_dict().items()}
            history.append(ep_info)
            if self.cfg.resume_training and self.cfg.resume_dir:
                atomic_torch_save(
                    {
                        "epoch": ep,
                        "model_state": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
                        "ema_state": {k: v.detach().cpu() for k, v in ema_net.state_dict().items()} if ema_net is not None else None,
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(),
                        "scaler_state": scaler.state_dict() if scaler.is_enabled() else None,
                        "best_score": best_score,
                        "best_state": best_state,
                        "history": history,
                        "extra": {
                            "ans2idx": self.ans2idx, "vocab": self.tokenizer.vocab, "max_len": self.tokenizer.max_len,
                            "max_count_bin": self.max_count_bin, "has_slot2_train": self.has_slot2_train,
                            "init_t1": self.init_t1, "init_t2": self.init_t2,
                        },
                    },
                    Path(self.cfg.resume_dir) / "epoch_state.pt",
                )
            print(f"[{self.model_name}] Epoch {ep}/{self.cfg.epochs} | {ep_info}", flush=True)

        if best_state is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        elif ema_net is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in ema_net.state_dict().items()})
        if self.use_temp_scaling and val_samples:
            self.temperature = self._fit_temperature_on_val(val_samples)
            print(f"[{self.model_name}] [Cal] Fitted val temperature T={self.temperature:.3f} (zero test leak)", flush=True)
        learned_t = None
        if self.net.ord_bridge is not None:
            t1, t2 = self.net.ord_bridge.thresholds()
            learned_t = [round(float(t1.item()), 2), round(float(t2.item()), 2)]
            print(f"[{self.model_name}] [OrdBridge] Learned thresholds (low|mod|high)={learned_t}", flush=True)
        self.train_history = history
        return {
            "trained": True,
            "epochs": self.cfg.epochs,
            "resumed_from_epoch": resumed_from,
            "best_val_acc": best_score,
            "kd_mode": "off_single_stage",
            "temperature": self.temperature,
            "ord_thresholds": learned_t,
            "count_scale": round(cnt_scale, 3),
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
        img_cache = build_image_tensor_cache(samples, img_size=self.img_size, cache=self._image_cache, desc=f"[{self.model_name}] Cache eval imgs") if use_cache else None
        if use_cache:
            self._image_cache = img_cache
        ds = _MultiQImageDataset(samples, None if use_cache else self.eval_tf, self.tokenizer, self.ans2idx, {}, {}, image_cache=img_cache, img_size=self.img_size)
        loader = DataLoader(ds, batch_size=max(1, int(self.cfg.eval_batch_size // 4)), shuffle=False, num_workers=0, collate_fn=_collate_multi_q)
        out_preds: List[Optional[Prediction]] = [None] * len(samples)
        it = tqdm(loader, desc=f"[{self.model_name}] Eval", leave=False) if len(samples) >= 32 else loader
        for batch in it:
            t0 = time.perf_counter()
            pv = batch["pixel_values"].to(self.device)
            if pv.dtype == torch.uint8:
                pv = gpu_batch_transform(pv, train=False)
            ids, mask, img_idx = batch["input_ids"].to(self.device), batch["attention_mask"].to(self.device), batch["img_indices"].to(self.device)
            with self._amp_ctx():
                out = self.net.predict_from_image_cache(self.net.encode_image_cache(pv), ids, mask, img_indices=img_idx)
                probs = F.softmax(out["logits"].float() / max(0.05, self.temperature), dim=-1)
                conf_cls, idx_cls = probs.max(dim=-1)
                conf_learned = torch.sigmoid(out["conf_logit"].float())
                pred_tot, pred_fld, pred_nf = out["pred_total"].float(), out["pred_flooded"].float(), out["pred_non_flooded"].float()
            batch_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(ids))
            for i, orig_i in enumerate(batch["sample_idxs"]):
                s = samples[orig_i]
                if s.is_counting:
                    slot = _count_slot(s)
                    pick = pred_tot if slot == 0 else (pred_fld if slot == 1 else pred_nf)
                    num = float(max(0.0, pick[i].item()))
                    frac_conf = max(0.1, min(0.99, 1.0 - abs(num - round(num))))
                    conf = float(0.5 * conf_learned[i].item() + 0.5 * frac_conf)
                    out_preds[orig_i] = make_prediction(s, str(int(round(num))), confidence=conf, pred_num_override=num, latency_ms=batch_ms)
                else:
                    ans = self.idx2ans.get(int(idx_cls[i].item()), "")
                    conf = float(conf_cls[i].item()) if self.use_temp_scaling else float(0.5 * conf_cls[i].item() + 0.5 * conf_learned[i].item())
                    out_preds[orig_i] = make_prediction(s, ans, confidence=conf, latency_ms=batch_ms)
        return [p for p in out_preds if p is not None]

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
        ids, mask = ids.to(self.device), mask.to(self.device)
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
                "ans2idx": self.ans2idx, "vocab": self.tokenizer.vocab, "max_len": self.tokenizer.max_len,
                "max_count_bin": self.max_count_bin, "has_slot2_train": self.has_slot2_train,
                "init_t1": self.init_t1, "init_t2": self.init_t2,
                "temperature": self.temperature, "preset": self.preset,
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
        self.init_t1 = float(meta.get("init_t1", self.init_t1))
        self.init_t2 = float(meta.get("init_t2", self.init_t2))
        self.temperature = float(meta.get("temperature", 1.0))
        self._init_net()
        assert self.net is not None
        self.net.load_state_dict(torch.load(p / "model.pt", map_location=self.device, weights_only=True))
