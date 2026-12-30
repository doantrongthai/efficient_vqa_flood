"""FloodGraph-Nano: Ultra-Light Relational Evidence-Graph Edge VQA (< 2M params, NO KD, single-stage).

Paper-ready modular architecture combining 4 mathematically crisp, Jetson/TensorRT-friendly components:
  1. **TS-LEP** (Tri-Scale Laplacian-Evidence Pyramid, 28x28 / 14x14 / 7x7):
     - Adds high-frequency Laplacian structural residual `|p28 - up(avg_pool2x2(p28))|` to sharpen tiny roofs.
     - Predicts 4 interpretable soft semantic fields `[water, building, sky, context/road]` + differentiable
       morphological flood-building contact boundary `(dilate(building) - building) * water_clean`.
  2. **EGR** (Question-Conditioned Typed Evidence Graph Reasoning, 6 nodes x 2 hops):
     - Nodes: `[water, building, sky, context, contact, query]` (6x6 dense typed adjacency — 0.0001 GFLOPs!).
     - Question-conditioned edge-bias modulation + gated residual message passing (explicit interpretable attention!).
  3. **DPC** (Dual-Path Count-Aware Scene Coupling):
     - FiLM-conditioned 28x28 non-negative density maps `[flooded, non_flooded]` modulated by refined graph nodes.
     - Factorized Bayes flood gate `P(img_flooded) * hurdle_gate` + DFL hybrid readout.
     - **Exact algebraic conservation:** `total = flooded + non_flooded` by construction.
     - 1-step count-to-query feedback injecting `[log1p(tot), log1p(fld), log1p(nf), fld/tot]` into final reasoning.
  4. **UARC** (Uncertainty-Aware Regularization & Calibration):
     - Tight-clamped Kendall homoscedastic loss + ordinal EMD density loss + label smoothing + EMA eval
       + Guo et al. (ICML'17) single-scalar val temperature scaling (zero test leak!).

100% pure standard PyTorch ops (Conv2d, BN, AvgPool, MaxPool, Linear, LSTM, BMM, Softmax, Softplus).
Zero Mamba CUDA kernels, zero `transformers`, zero LLM, zero distillation!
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
    _TimmMultiScaleBackbone,
    _TinyCNNMultiScale,
    _build_bldg_flooded_map,
    _collate_multi_q,
    _dfl_loss,
)
from floodvqa.models.fusion_baseline import _count_torch_params
from floodvqa.models.ultra_light import BiLSTMTextEncoder, SimpleWordTokenizer, _build_image_flood_map, _count_slot
from floodvqa.schema import VQASample
from floodvqa.utils import atomic_torch_save, ensure_dir, get_amp_dtype, load_json, load_resume_checkpoint, save_json


class TriScaleLaplacianEvidencePyramid(nn.Module):
    """TS-LEP: fuses (28x28, 14x14, 7x7) features with Laplacian high-freq residual & shoreline contact map."""

    def __init__(self, c28: int, c14: int, c7: int, fpn_dim: int = 96, fpn28_dim: int = 64):
        super().__init__()
        self.lat_7 = nn.Sequential(nn.Conv2d(c7, fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim), nn.SiLU(inplace=True))
        self.lat_14 = nn.Sequential(nn.Conv2d(c14, fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim), nn.SiLU(inplace=True))
        self.smooth_14 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, groups=fpn_dim, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(fpn_dim, fpn_dim, 1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
        )
        self.lat_28 = nn.Sequential(nn.Conv2d(c28, fpn28_dim, 1, bias=False), nn.BatchNorm2d(fpn28_dim), nn.SiLU(inplace=True))
        self.up_14_28 = nn.Sequential(nn.Conv2d(fpn_dim, fpn28_dim, 1, bias=False), nn.BatchNorm2d(fpn28_dim), nn.SiLU(inplace=True))
        # High-frequency Laplacian residual gate sharpens small aerial roof boundaries
        self.hf_gate = nn.Sequential(
            nn.Conv2d(fpn28_dim * 2, fpn28_dim, 1, bias=False),
            nn.BatchNorm2d(fpn28_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(fpn28_dim, fpn28_dim, 3, padding=1, groups=fpn28_dim, bias=False),
            nn.BatchNorm2d(fpn28_dim),
            nn.SiLU(inplace=True),
        )
        # 4 interpretable semantic evidence logits at 28x28: [water, building, sky, context/road]
        self.ev_head = nn.Sequential(
            nn.Conv2d(fpn28_dim, 32, 3, padding=1, groups=32, bias=False) if fpn28_dim == 32 else nn.Conv2d(fpn28_dim, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 4, 1),
        )
        self.fpn_dim = fpn_dim
        self.fpn28_dim = fpn28_dim

    def forward(self, f28: torch.Tensor, f14: torch.Tensor, f7: torch.Tensor) -> Dict[str, torch.Tensor]:
        p7 = self.lat_7(f7)
        p14 = self.smooth_14(self.lat_14(f14) + F.interpolate(p7, size=f14.shape[-2:], mode="nearest"))
        p28_base = self.lat_28(f28) + F.interpolate(self.up_14_28(p14), size=f28.shape[-2:], mode="nearest")

        # Pure AvgPool + Subtract Laplacian high-frequency cue (TensorRT native!)
        p28_low = F.interpolate(F.avg_pool2d(p28_base, kernel_size=2, stride=2), size=p28_base.shape[-2:], mode="nearest")
        p28_hf = torch.abs(p28_base - p28_low)
        p28 = p28_base + 0.5 * self.hf_gate(torch.cat([p28_base, p28_hf], dim=1))

        ev_probs = torch.sigmoid(self.ev_head(p28))  # (B, 4, 28, 28)
        water = ev_probs[:, 0:1]
        bldg = ev_probs[:, 1:2]
        sky = ev_probs[:, 2:3]
        ctx = ev_probs[:, 3:4]

        # Suppress sky-reflection false positives on water & isolate morphological building shoreline contact
        water_clean = water * (1.0 - sky.detach())
        bldg_dil = F.max_pool2d(bldg, kernel_size=3, stride=1, padding=1)
        contact_ring = (bldg_dil - bldg).clamp(min=0.0) * water_clean
        ev_maps = torch.cat([water_clean, bldg, sky, ctx, contact_ring], dim=1)  # (B, 5, 28, 28)
        return {"p28": p28, "p14": p14, "p7": p7, "ev_maps": ev_maps}


class EvidenceGraphLayer(nn.Module):
    """Single hop of question-conditioned typed dense message passing over 6 semantic nodes."""

    def __init__(self, node_dim: int = 96, n_nodes: int = 6, dropout: float = 0.1):
        super().__init__()
        self.n_nodes = n_nodes
        self.node_dim = node_dim
        self.q_proj = nn.Linear(node_dim, node_dim)
        self.k_proj = nn.Linear(node_dim, node_dim)
        self.v_proj = nn.Linear(node_dim, node_dim)
        self.rel_bias = nn.Parameter(torch.zeros(n_nodes, n_nodes))
        self.q_edge_mod = nn.Linear(node_dim, n_nodes * n_nodes)
        nn.init.zeros_(self.q_edge_mod.weight)
        nn.init.zeros_(self.q_edge_mod.bias)
        self.gate = nn.Linear(node_dim * 2, node_dim)
        self.norm1 = nn.LayerNorm(node_dim)
        self.ffn = nn.Sequential(
            nn.Linear(node_dim, node_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(node_dim * 2, node_dim),
        )
        self.norm2 = nn.LayerNorm(node_dim)

    def forward(self, nodes: torch.Tensor, q_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # nodes: (N, 6, D), q_vec: (N, D)
        q = self.q_proj(nodes)
        k = self.k_proj(nodes)
        v = self.v_proj(nodes)
        logits = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.node_dim)
        edge_bias = self.rel_bias.unsqueeze(0) + self.q_edge_mod(q_vec).view(-1, self.n_nodes, self.n_nodes)
        attn = F.softmax(logits + edge_bias, dim=-1)  # (N, 6, 6) interpretable adjacency!
        msg = torch.bmm(attn, v)
        g = torch.sigmoid(self.gate(torch.cat([nodes, msg], dim=-1)))
        h = self.norm1(nodes + g * msg)
        h = self.norm2(h + self.ffn(h))
        return h, attn


class FloodGraphNanoNet(nn.Module):
    """Unified < 2M-param FloodGraph-Nano Edge VQA network (TS-LEP + EGR + DPC)."""

    N_NODES = 6  # [water, building, sky, context, contact_ring, query]

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        vision_backbone: str = "mobilenetv3_small_100",
        pretrained: bool = True,
        fpn_dim: int = 96,
        fpn28_dim: int = 64,
        node_dim: int = 96,
        hidden_dim: int = 160,
        embed_dim: int = 64,
        lstm_hidden: int = 96,
        graph_layers: int = 2,
        dropout: float = 0.2,
        max_count_bin: int = 64,
        has_slot2_train: bool = True,
    ):
        super().__init__()
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        self.max_count_bin = int(max(8, max_count_bin))
        self.has_slot2_train = bool(has_slot2_train)

        if vision_backbone == "tiny_cnn":
            self.vision = _TinyCNNMultiScale(c28=64, c14=96, c7=192, use_fpn28=True)
        else:
            self.vision = _TimmMultiScaleBackbone(model_name=vision_backbone, pretrained=pretrained, use_fpn28=True)

        self.pyramid = TriScaleLaplacianEvidencePyramid(
            c28=self.vision.c28, c14=self.vision.c14, c7=self.vision.c7,
            fpn_dim=fpn_dim, fpn28_dim=fpn28_dim,
        )
        # Map 5 typed region descriptors [pooled_p28 (fpn28_dim) + mean, max, area_std (3)] -> node_dim
        self.ev_node_proj = nn.Sequential(nn.Linear(fpn28_dim + 3, node_dim), nn.LayerNorm(node_dim), nn.GELU())
        self.node_type_emb = nn.Parameter(torch.zeros(1, 5, node_dim))
        nn.init.trunc_normal_(self.node_type_emb, std=0.02)

        g_raw_dim = fpn28_dim + fpn_dim * 2 + 10  # p28 + p14 + p7 + ev mean/max (5*2)
        self.vis_global_proj = nn.Sequential(nn.Linear(g_raw_dim, node_dim), nn.LayerNorm(node_dim), nn.GELU())

        self.text = BiLSTMTextEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_size=lstm_hidden,
            num_layers=1,
            out_dim=node_dim,
            dropout=dropout,
        )

        self.graph_layers = nn.ModuleList(
            [EvidenceGraphLayer(node_dim=node_dim, n_nodes=self.N_NODES, dropout=dropout * 0.5) for _ in range(graph_layers)]
        )

        # DPC: 28x28 algebraic density head modulated by visual evidence & scene graph nodes
        self.density_stem = nn.Sequential(
            nn.Conv2d(fpn28_dim + 5, 48, 3, padding=1, groups=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        self.dens_film_gamma = nn.Linear(node_dim * 3, 48)  # [water, building, contact] -> channel mod
        self.dens_film_beta = nn.Linear(node_dim * 3, 48)
        self.density_out = nn.Conv2d(48, 2, 1)  # [flooded_density, non_flooded_density]
        # softplus(-6.89) * 784 ≈ 0.8 buildings/channel at init (no 784x explosion!)
        nn.init.constant_(self.density_out.bias, -6.89)

        # Factorized Bayes image-level flood gate & zero-inflated hurdle presence gates
        self.img_flood_head = nn.Sequential(nn.Linear(g_raw_dim, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.constant_(self.img_flood_head[-1].bias, 1.0)
        self.hurdle_head = nn.Sequential(nn.Linear(g_raw_dim, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 3))
        nn.init.constant_(self.hurdle_head[-1].bias, 1.0)

        # Hybrid DFL expectation head conditioned on refined graph query + global context
        n_bins = self.max_count_bin + 1
        self.register_buffer("bin_values", torch.arange(n_bins, dtype=torch.float32))
        self.dfl_flooded = nn.Sequential(nn.Linear(node_dim * 2, 96), nn.GELU(), nn.Linear(96, n_bins))
        self.dfl_non_flooded = nn.Sequential(nn.Linear(node_dim * 2, 96), nn.GELU(), nn.Linear(96, n_bins))
        self.alg_dfl_gate = nn.Parameter(torch.zeros(2))

        # 1-step Count->Query feedback for density/condition/risk reasoning
        self.cnt_feedback = nn.Sequential(nn.Linear(4, node_dim), nn.LayerNorm(node_dim), nn.GELU())
        self.trunk = nn.Sequential(
            nn.Linear(node_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_head = nn.Linear(hidden_dim, max(1, num_classes))
        self.conf_head = nn.Sequential(nn.Linear(hidden_dim, 48), nn.GELU(), nn.Linear(48, 1))

        self.kendall = KendallUncertaintyLoss(("cls", "cnt", "aux"), min_log_var=-0.7, max_log_var=3.0)

    def encode_image_cache(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        f28, f14, f7 = self.vision(pixel_values)
        pyr = self.pyramid(f28, f14, f7)
        p28, p14, p7, ev_maps = pyr["p28"], pyr["p14"], pyr["p7"], pyr["ev_maps"]

        # Construct 5 typed region nodes via masked evidence pooling at 28x28
        ev_mean = ev_maps.mean(dim=(-2, -1))  # (B, 5)
        ev_max = ev_maps.amax(dim=(-2, -1))   # (B, 5)
        ev_std = ev_maps.flatten(2).std(dim=-1)  # (B, 5)
        node_feats = []
        for k in range(5):
            w = ev_maps[:, k : k + 1] + 1e-4
            pooled = (p28 * w).sum(dim=(-2, -1)) / w.sum(dim=(-2, -1)).clamp(min=1e-5)  # (B, fpn28_dim)
            stats = torch.stack([ev_mean[:, k], ev_max[:, k], ev_std[:, k]], dim=-1)
            node_feats.append(torch.cat([pooled, stats], dim=-1))
        ev_nodes = self.ev_node_proj(torch.stack(node_feats, dim=1)) + self.node_type_emb  # (B, 5, node_dim)

        g_raw = torch.cat([p28.mean(dim=(-2, -1)), p14.mean(dim=(-2, -1)), p7.mean(dim=(-2, -1)), ev_mean, ev_max], dim=-1)
        v_global = self.vis_global_proj(g_raw)

        # Graph-conditioned 28x28 algebraic density map [flooded, non_flooded]
        d_ctx = torch.cat([ev_nodes[:, 0], ev_nodes[:, 1], ev_nodes[:, 4]], dim=-1)  # [water, building, contact]
        d_feat = self.density_stem(torch.cat([p28, ev_maps], dim=1))
        gamma = 1.0 + 0.5 * torch.tanh(self.dens_film_gamma(d_ctx)).unsqueeze(-1).unsqueeze(-1)
        beta = 0.5 * self.dens_film_beta(d_ctx).unsqueeze(-1).unsqueeze(-1)
        alg_counts = F.softplus(self.density_out(d_feat * gamma + beta)).sum(dim=(-2, -1))  # (B, 2)

        img_flood_logit = self.img_flood_head(g_raw).squeeze(-1)
        hurdle_logits = self.hurdle_head(g_raw)

        return {
            "ev_nodes": ev_nodes,
            "v_global": v_global,
            "alg_counts": alg_counts,
            "img_flood_logit": img_flood_logit,
            "hurdle_logits": hurdle_logits,
        }

    def predict_from_image_cache(
        self,
        img_feat: Dict[str, torch.Tensor],
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        img_indices: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        t = self.text(input_ids, attention_mask)  # (N_q, node_dim)
        if img_indices is None:
            ev_nodes = img_feat["ev_nodes"]
            v_g = img_feat["v_global"]
            alg_c = img_feat["alg_counts"]
            img_fld_l = img_feat["img_flood_logit"]
            hurdle_l = img_feat["hurdle_logits"]
        else:
            ev_nodes = img_feat["ev_nodes"][img_indices]
            v_g = img_feat["v_global"][img_indices]
            alg_c = img_feat["alg_counts"][img_indices]
            img_fld_l = img_feat["img_flood_logit"][img_indices]
            hurdle_l = img_feat["hurdle_logits"][img_indices]

        # Build 6-node scene graph: [water, building, sky, context, contact_ring, query]
        nodes = torch.cat([ev_nodes, t.unsqueeze(1)], dim=1)  # (N_q, 6, node_dim)
        last_attn = None
        for layer in self.graph_layers:
            nodes, last_attn = layer(nodes, t)
        q_ref = nodes[:, 5]
        ev_summary = nodes[:, :5].mean(dim=1)

        # Dual-path count readout (28x28 algebraic density + DFL bin expectation + Bayes & hurdle gates)
        d_in = torch.cat([q_ref, v_g], dim=-1)
        lf = self.dfl_flooded(d_in)
        ln = self.dfl_non_flooded(d_in)
        bv = self.bin_values.to(dtype=lf.dtype).float()
        dfl_f = (F.softmax(lf.float(), dim=-1) * bv).sum(dim=-1)
        dfl_n = (F.softmax(ln.float(), dim=-1) * bv).sum(dim=-1)

        gf = torch.sigmoid(self.alg_dfl_gate[0])
        gn = torch.sigmoid(self.alg_dfl_gate[1])
        raw_f = gf * alg_c[:, 0].float() + (1.0 - gf) * dfl_f
        raw_n = (gn * alg_c[:, 1].float() + (1.0 - gn) * dfl_n) if self.has_slot2_train else alg_c[:, 1].float()

        p_img_fld = torch.sigmoid(img_fld_l.float())
        pt = torch.sigmoid(hurdle_l[:, 0].float())
        pf = torch.sigmoid(hurdle_l[:, 1].float())
        pn = torch.sigmoid(hurdle_l[:, 2].float())
        pred_fld = p_img_fld * pt * pf * raw_f
        pred_nf = pt * pn * raw_n
        pred_tot = pred_fld + pred_nf  # EXACT algebraic conservation!

        # 1-step Count->Query feedback for sharp density/condition reasoning
        tot_d, fld_d, nf_d = pred_tot.detach(), pred_fld.detach(), pred_nf.detach()
        cnt_feats = torch.stack(
            [torch.log1p(tot_d) / 4.0, torch.log1p(fld_d) / 4.0, torch.log1p(nf_d) / 4.0, fld_d / (tot_d + 1e-3)],
            dim=-1,
        ).to(dtype=q_ref.dtype)
        q_fb = q_ref + 0.25 * self.cnt_feedback(cnt_feats)

        h = self.trunk(torch.cat([q_fb, ev_summary, v_g * t], dim=-1))
        return {
            "logits": self.cls_head(h),
            "pred_total": pred_tot,
            "pred_flooded": pred_fld,
            "pred_non_flooded": pred_nf,
            "alg_counts": alg_c,
            "hurdle_logits": hurdle_l,
            "img_flood_logit": img_fld_l,
            "dfl_logits": (lf, ln),
            "graph_attn": last_attn,
            "conf_logit": self.conf_head(h).squeeze(-1),
        }

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, Any]:
        return self.predict_from_image_cache(self.encode_image_cache(pixel_values), input_ids, attention_mask)


@register_model("floodgraph")
class FloodGraphNanoModel(BaseVQAModel):
    """FloodGraph-Nano (< 2M params, NO KD, Jetson/TensorRT friendly) benchmark wrapper."""

    def __init__(self, model_name: str, preset: Dict[str, Any], cfg, device: str):
        super().__init__(model_name, preset, cfg, device)
        self.img_size = int(preset.get("img_size", 224))
        self.cache_images_in_ram = bool(preset.get("cache_images_in_ram", True))
        self._image_cache: Optional[Dict[str, Any]] = {} if self.cache_images_in_ram else None
        self.label_smoothing = float(preset.get("label_smoothing", 0.02))
        self.density_l1_reg = float(preset.get("density_l1_reg", 0.01))
        self.ema_decay = float(preset.get("ema_decay", 0.992))
        self.use_ema_eval = bool(preset.get("use_ema_eval", True))
        self.use_temp_scaling = bool(preset.get("use_temp_scaling", True))
        self.weight_decay_override = float(preset.get("weight_decay", 0.03))
        self.use_d4_nadir_aug = bool(preset.get("use_d4_nadir_aug", True)) and (getattr(cfg, "dataset_name", "") == "floodnet")
        self.aug_noise_std = float(preset.get("aug_noise_std", 0.01 if self.use_d4_nadir_aug else 0.0))
        self.target_img_bs = int(preset.get("target_img_bs", 16))
        self.temperature: float = 1.0

        self.tokenizer: Optional[SimpleWordTokenizer] = None
        self.net: Optional[FloodGraphNanoNet] = None
        self.eval_tf = None
        self.ans2idx: Dict[str, int] = {}
        self.idx2ans: Dict[int, str] = {}
        self.max_count_bin: int = int(preset.get("max_count_bin", 64))
        self.has_slot2_train: bool = True
        self.amp_dtype_str = get_amp_dtype(device) if cfg.use_amp else "fp32"

    def _build_vocab(self, samples: List[VQASample]) -> None:
        self.tokenizer = SimpleWordTokenizer.fit([s.question for s in samples], max_len=int(self.preset.get("max_len", 20)))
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
            self.net = FloodGraphNanoNet(
                vocab_size=len(self.tokenizer),
                num_classes=len(self.ans2idx),
                vision_backbone=self.preset.get("vision_backbone", "mobilenetv3_small_100"),
                pretrained=bool(self.preset.get("pretrained", True)),
                fpn_dim=int(self.preset.get("fpn_dim", 96)),
                fpn28_dim=int(self.preset.get("fpn28_dim", 64)),
                node_dim=int(self.preset.get("node_dim", 96)),
                hidden_dim=int(self.preset.get("hidden_dim", 160)),
                embed_dim=int(self.preset.get("embed_dim", 64)),
                lstm_hidden=int(self.preset.get("lstm_hidden", 96)),
                graph_layers=int(self.preset.get("graph_layers", 2)),
                dropout=float(self.preset.get("dropout", 0.2)),
                max_count_bin=self.max_count_bin,
                has_slot2_train=self.has_slot2_train,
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
        logits = torch.cat(all_logits, dim=0)
        targets = torch.cat(all_targets, dim=0)
        valid = targets != -100
        logits, targets = logits[valid], targets[valid]
        if len(targets) < 10:
            return 1.0
        best_t, best_nll = 1.0, float("inf")
        # Constrain T >= 1.0 so label smoothing cannot induce over-sharpening (T < 1) on test shift
        for t in np.linspace(1.0, 4.0, 61):
            nll = float(F.cross_entropy(logits / float(t), targets).item())
            if nll < best_nll:
                best_nll = nll
                best_t = float(t)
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
        else:
            self._build_vocab(train_samples)
        self._init_net()
        assert self.net is not None and self.tokenizer is not None

        pinfo = self.parameter_summary()
        print(
            f"[{self.model_name}] Params: {pinfo['params_total_m']}M ({pinfo['est_size_mb']} MB fp32) "
            f"| backbone={self.preset.get('vision_backbone')} | 6x6 EGR + TS-LEP 28x28 + DPC + UARC | bins=0..{self.max_count_bin}",
            flush=True,
        )

        ord_cols: Optional[Tuple[int, int, int]] = (
            (self.ans2idx["low"], self.ans2idx["moderate"], self.ans2idx["high"])
            if all(k in self.ans2idx for k in ("low", "moderate", "high"))
            else None
        )
        train_cnt_vals = [float(s.answer_num) for s in train_samples if s.is_counting and s.answer_num is not None]
        tail_ref_p75 = max(1.0, float(np.percentile(train_cnt_vals, 75))) if train_cnt_vals else 5.0
        cnt_scale = max(1.0, tail_ref_p75 / 4.0)
        img_flood_map = _build_image_flood_map(train_samples)
        img_bldg_fld_map = _build_bldg_flooded_map(train_samples)

        ema_net: Optional[nn.Module] = None
        if self.use_ema_eval:
            ema_net = copy.deepcopy(self.net).eval()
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
        base_img_bs = max(1, int(round(self.cfg.batch_size / max(1.0, avg_q))))
        if self.target_img_bs > 0:
            # Ensure >= 16 steps/epoch on small datasets (e.g. AIFloodSense 176 imgs -> img_bs=11; FloodNet 1364 -> 16)
            cap_bs = max(base_img_bs, len(tr_ds) // 16)
            eff_img_bs = min(cap_bs, max(base_img_bs, self.target_img_bs))
        else:
            eff_img_bs = base_img_bs
        print(
            f"[{self.model_name}] [Multi-Q] {len(tr_ds)} unique imgs, avg {avg_q:.2f} QA/img -> img_bs={eff_img_bs} "
            f"| d4_nadir_aug={self.use_d4_nadir_aug} | ls={self.label_smoothing}",
            flush=True,
        )
        tr_loader = DataLoader(
            tr_ds,
            batch_size=eff_img_bs,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.cfg.seed),
            num_workers=0 if use_cache else self.cfg.num_workers,
            pin_memory=(self.device == "cuda"),
            collate_fn=_collate_multi_q,
        )

        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.cfg.lr, weight_decay=self.weight_decay_override)
        total_steps = max(1, len(tr_loader) * self.cfg.epochs)
        warmup_steps = int(total_steps * self.cfg.warmup_ratio)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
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
                    pv = gpu_batch_transform(
                        pv,
                        train=True,
                        vflip_p=0.5 if self.use_d4_nadir_aug else 0.0,
                        rot90=self.use_d4_nadir_aug,
                        brightness=0.20 if self.use_d4_nadir_aug else 0.15,
                        contrast=0.20 if self.use_d4_nadir_aug else 0.15,
                        saturation=0.15 if self.use_d4_nadir_aug else 0.10,
                        noise_std=self.aug_noise_std,
                    )
                ids = batch["input_ids"].to(self.device, non_blocking=True)
                mask = batch["attention_mask"].to(self.device, non_blocking=True)
                cls_t = batch["cls_target"].to(self.device, non_blocking=True)
                num_t = batch["num_target"].to(self.device, non_blocking=True)
                is_cnt = batch["is_counting"].to(self.device, non_blocking=True)
                c_slot = batch["count_slot"].to(self.device, non_blocking=True)
                img_is_fld = batch["img_is_flooded"].to(self.device, non_blocking=True)
                img_has_fb = batch["img_has_fld_bldg"].to(self.device, non_blocking=True)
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
                        cnt_n = 0
                        dfl_f, dfl_n = out["dfl_logits"]
                        for slot_id, head_key in ((0, "pred_total"), (1, "pred_flooded"), (2, "pred_non_flooded")):
                            sm = cnt_valid & (c_slot == slot_id)
                            if not sm.any():
                                continue
                            n_sm = int(sm.sum().item())
                            cnt_n += n_sm
                            pred_s, y_s = out[head_key][sm], num_t[sm]
                            huber_sum = huber_sum + F.smooth_l1_loss(pred_s, y_s, beta=1.0, reduction="sum")
                            log_sum = log_sum + F.smooth_l1_loss(torch.log1p(pred_s), torch.log1p(y_s), beta=0.35, reduction="sum")
                            hurdle_sum = hurdle_sum + F.binary_cross_entropy_with_logits(
                                out["hurdle_logits"][sm, slot_id].float(), (y_s > 0.0).float(), reduction="sum"
                            )
                            if slot_id == 1:
                                dfl_sum = dfl_sum + _dfl_loss(dfl_f[sm], y_s, self.max_count_bin) * n_sm
                            elif slot_id == 2:
                                dfl_sum = dfl_sum + _dfl_loss(dfl_n[sm], y_s, self.max_count_bin) * n_sm
                        denom = float(max(1, cnt_n))
                        cnt_term = 0.5 * (huber_sum / denom) / cnt_scale + 0.35 * (log_sum / denom)
                        aux_term = aux_term + 0.35 * (dfl_sum / denom) + 0.4 * (hurdle_sum / denom)

                    fld_known = img_is_fld >= 0
                    if fld_known.any():
                        aux_term = aux_term + 0.4 * F.binary_cross_entropy_with_logits(
                            out["img_flood_logit"][fld_known].float(), img_is_fld[fld_known].float()
                        )
                    no_fld = img_is_fld == 0
                    if no_fld.any():
                        aux_term = aux_term + (0.2 / cnt_scale) * F.smooth_l1_loss(
                            out["pred_flooded"][no_fld], torch.zeros_like(out["pred_flooded"][no_fld]), beta=0.5
                        )
                    no_fb = img_has_fb == 0
                    if no_fb.any():
                        aux_term = aux_term + (0.2 / cnt_scale) * F.smooth_l1_loss(
                            out["pred_flooded"][no_fb], torch.zeros_like(out["pred_flooded"][no_fb]), beta=0.5
                        )
                    yes_fb = img_has_fb == 1
                    if yes_fb.any():
                        aux_term = aux_term + 0.15 * F.binary_cross_entropy_with_logits(
                            out["hurdle_logits"][yes_fb, 1].float(), torch.ones_like(out["hurdle_logits"][yes_fb, 1].float())
                        )
                    if self.density_l1_reg > 0.0:
                        aux_term = aux_term + (self.density_l1_reg / cnt_scale) * out["alg_counts"].float().mean()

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
        elif ema_net is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in ema_net.state_dict().items()})
        if self.use_temp_scaling and val_samples:
            self.temperature = self._fit_temperature_on_val(val_samples)
            print(f"[{self.model_name}] [Cal] Fitted val temperature T={self.temperature:.3f} (zero test leak)", flush=True)
        self.train_history = history
        return {
            "trained": True,
            "epochs": self.cfg.epochs,
            "resumed_from_epoch": resumed_from,
            "best_val_acc": best_score,
            "kd_mode": "off_single_stage",
            "temperature": self.temperature,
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
        img_cache = (
            build_image_tensor_cache(samples, img_size=self.img_size, cache=self._image_cache, desc=f"[{self.model_name}] Cache eval imgs")
            if use_cache else None
        )
        if use_cache:
            self._image_cache = img_cache

        ds = _MultiQImageDataset(samples, None if use_cache else self.eval_tf, self.tokenizer, self.ans2idx, {}, {}, image_cache=img_cache, img_size=self.img_size)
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
                out = self.net.predict_from_image_cache(self.net.encode_image_cache(pv), ids, mask, img_indices=img_idx)
                probs = F.softmax(out["logits"].float() / max(0.05, self.temperature), dim=-1)
                conf_cls, idx_cls = probs.max(dim=-1)
                conf_learned = torch.sigmoid(out["conf_logit"].float())
                pred_tot = out["pred_total"].float()
                pred_fld = out["pred_flooded"].float()
                pred_nf = out["pred_non_flooded"].float()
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
                "ans2idx": self.ans2idx,
                "vocab": self.tokenizer.vocab,
                "max_len": self.tokenizer.max_len,
                "max_count_bin": self.max_count_bin,
                "has_slot2_train": self.has_slot2_train,
                "temperature": self.temperature,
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
        self.temperature = float(meta.get("temperature", 1.0))
        self._init_net()
        assert self.net is not None
        self.net.load_state_dict(torch.load(p / "model.pt", map_location=self.device, weights_only=True))
