"""Ultra-light (< 5M params) Edge VQA models using BiLSTM text encoder.

Provides 3 ready-to-run models designed specifically for FloodNet & AIFloodSense (< 50 word vocab!):
  1. `tiny_cnn_bilstm_scratch`  : Tiny Depthwise-Separable CNN + BiLSTM (100% from scratch, no pretraining)
  2. `mobilenetv3_bilstm`       : Pretrained MobileNetV3-Small + BiLSTM + Dual-Head (ultra-light baseline)
  3. `mobilenetv3_bilstm_evkd`  : MobileNetV3-Small + BiLSTM + Micro Evidence + Logic Consistency
                                  + Learned Confidence + Knowledge Distillation (external teacher OR EMA self-KD)

Zero dependency on `transformers`, `mamba-ssm`, or LLMs -> clean PyTorch/ONNX/INT8 Edge deployment!
"""

from __future__ import annotations

import copy
import math
import time
from collections import Counter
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
from floodvqa.schema import VQASample, normalize_text
from floodvqa.utils import atomic_torch_save, ensure_dir, get_amp_dtype, load_json, load_jsonl, load_resume_checkpoint, save_json


class SimpleWordTokenizer:
    """Lightweight word tokenizer built strictly from training questions (zero leakage)."""

    PAD_ID = 0
    UNK_ID = 1

    def __init__(self, vocab: Optional[Dict[str, int]] = None, max_len: int = 20):
        self.vocab: Dict[str, int] = vocab or {"<pad>": 0, "<unk>": 1}
        self.max_len = max_len

    @classmethod
    def fit(cls, texts: List[str], min_freq: int = 1, max_len: int = 20) -> "SimpleWordTokenizer":
        cnt: Counter = Counter()
        for t in texts:
            cnt.update(normalize_text(t).split())
        vocab = {"<pad>": 0, "<unk>": 1}
        for tok, freq in sorted(cnt.items()):
            if freq >= min_freq and tok not in vocab:
                vocab[tok] = len(vocab)
        return cls(vocab=vocab, max_len=max_len)

    def encode(self, text: str) -> Tuple[List[int], List[int]]:
        toks = normalize_text(text).split()[: self.max_len]
        ids = [self.vocab.get(t, self.UNK_ID) for t in toks]
        if not ids:
            ids = [self.UNK_ID]
        mask = [1] * len(ids)
        pad_n = self.max_len - len(ids)
        if pad_n > 0:
            ids.extend([self.PAD_ID] * pad_n)
            mask.extend([0] * pad_n)
        return ids, mask

    def batch_encode(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        all_ids, all_masks = [], []
        for t in texts:
            i, m = self.encode(t)
            all_ids.append(i)
            all_masks.append(m)
        return torch.tensor(all_ids, dtype=torch.long), torch.tensor(all_masks, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.vocab)


class _SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class _DWSepBlock(nn.Module):
    """Depthwise-separable Conv + BN + SiLU + optional SE (ONNX/MCU friendly)."""

    def __init__(self, cin: int, cout: int, stride: int = 1, use_se: bool = True):
        super().__init__()
        self.use_res = (stride == 1 and cin == cout)
        self.dw = nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.SiLU(inplace=True)
        self.se = _SEBlock(cout) if use_se else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.dw(x)))
        h = self.se(self.bn2(self.pw(h)))
        h = self.act(h + x) if self.use_res else self.act(h)
        return h


class TinyCNNBackbone(nn.Module):
    """Custom ~0.5M-param Depthwise-Separable CNN (100% from scratch, 224 -> 7x7 spatial map)."""

    def __init__(self, out_channels: int = 256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),  # 112x112
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.stages = nn.Sequential(
            _DWSepBlock(32, 48, stride=2),   # 56x56
            _DWSepBlock(48, 48, stride=1),
            _DWSepBlock(48, 96, stride=2),   # 28x28
            _DWSepBlock(96, 96, stride=1),
            _DWSepBlock(96, 160, stride=2),  # 14x14
            _DWSepBlock(160, 160, stride=1),
            _DWSepBlock(160, out_channels, stride=2),  # 7x7
            _DWSepBlock(out_channels, out_channels, stride=1),
        )
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stages(self.stem(x))


class MobileNetV3SmallBackbone(nn.Module):
    """Pretrained MobileNetV3-Small spatial feature extractor (~0.93M feature params, 224 -> 7x7)."""

    def __init__(self, pretrained: bool = True, model_name: str = "mobilenetv3_small_100"):
        super().__init__()
        import timm

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(-1,),
        )
        self.out_channels = int(self.backbone.feature_info.channels()[-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)[-1]


class BiLSTMTextEncoder(nn.Module):
    """Compact BiLSTM with attention pooling (ideal for 49-word FloodNet / 25-word AIFloodSense vocab)."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 96,
        hidden_size: int = 128,
        num_layers: int = 1,
        out_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        bi_dim = hidden_size * 2
        self.attn = nn.Linear(bi_dim, 1)
        self.proj = nn.Sequential(nn.Linear(bi_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        emb = self.embed(input_ids)
        seq_out, _ = self.lstm(emb)  # B x L x (2H)
        scores = self.attn(seq_out).squeeze(-1)
        scores = scores.masked_fill(attention_mask == 0, -1e4)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = (seq_out * weights).sum(dim=1)
        return self.proj(pooled)


class UltraLightVQANet(nn.Module):
    """Unified <5M-param Edge VQA network supporting v1 baselines and v2 density-map counting."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        vision_type: str = "mobilenetv3_small",
        pretrained: bool = True,
        hidden_dim: int = 256,
        embed_dim: int = 96,
        lstm_hidden: int = 128,
        lstm_layers: int = 1,
        dropout: float = 0.2,
        use_evidence: bool = False,
        use_density_count: bool = False,
    ):
        super().__init__()
        self.use_evidence = use_evidence
        self.use_density_count = use_density_count

        if vision_type == "tiny_cnn":
            self.vision = TinyCNNBackbone(out_channels=256)
        elif vision_type == "mobilenetv3_small":
            self.vision = MobileNetV3SmallBackbone(pretrained=pretrained, model_name="mobilenetv3_small_100")
        elif vision_type == "mobilenetv4_small":
            self.vision = MobileNetV3SmallBackbone(pretrained=pretrained, model_name="mobilenetv4_conv_small.e2400_r224_in1k")
        else:
            raise ValueError(f"Unknown vision_type: {vision_type}")

        vis_dim = self.vision.out_channels
        self.text = BiLSTMTextEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            out_dim=hidden_dim,
            dropout=dropout,
        )
        self.vis_proj = nn.Sequential(nn.Linear(vis_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        if use_evidence:
            self.evidence = MicroEvidenceModule(vis_dim, mid_channels=48)
            self.ev_proj = nn.Sequential(nn.Linear(8, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            self.film_gamma = nn.Linear(hidden_dim, hidden_dim)
            self.film_beta = nn.Linear(hidden_dim, hidden_dim)
            head_extra = 8
        else:
            self.evidence = None
            head_extra = 0

        if use_density_count:
            dens_in = vis_dim + (4 if use_evidence else 0)
            self.density_head = nn.Sequential(
                nn.Conv2d(dens_in, 64, kernel_size=1, bias=False),
                nn.BatchNorm2d(64),
                nn.SiLU(inplace=True),
                nn.Conv2d(64, 3, kernel_size=1),  # [total, flooded, non_flooded]
            )
            # Keep initial 7x7 spatial sum small (~1.5 buildings) instead of ~34.0
            nn.init.constant_(self.density_head[-1].bias, -3.5)
            self.density_gate = nn.Parameter(torch.zeros(3))
        else:
            self.density_head = None
            self.density_gate = None

        self.trunk = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_head = nn.Linear(hidden_dim, max(1, num_classes))
        # 3 range-free counting slots: total (0), flooded (1), non_flooded (2)
        self.total_count_head = nn.Sequential(nn.Linear(hidden_dim + head_extra, 128), nn.GELU(), nn.Linear(128, 1))
        self.flooded_count_head = nn.Sequential(nn.Linear(hidden_dim + head_extra, 128), nn.GELU(), nn.Linear(128, 1))
        self.non_flooded_count_head = nn.Sequential(nn.Linear(hidden_dim + head_extra, 128), nn.GELU(), nn.Linear(128, 1))
        # Learned confidence head for Edge calibration & abstention
        self.conf_head = nn.Sequential(nn.Linear(hidden_dim + head_extra, 64), nn.GELU(), nn.Linear(64, 1))

    def encode_vision(
        self,
        pixel_values: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        feat_map = self.vision(pixel_values)  # B x C x H x W
        ev_map = self.evidence(feat_map) if self.evidence is not None else None
        if ev_map is not None:
            ev_stats = torch.cat([ev_map.mean(dim=(-2, -1)), ev_map.amax(dim=(-2, -1))], dim=-1)  # B x 8
            attn_w = (ev_map[:, 0:1] + ev_map[:, 1:2] + 0.1).detach()
            vis_pool = (feat_map * attn_w).sum(dim=(-2, -1)) / attn_w.sum(dim=(-2, -1)).clamp(min=1e-6)
            v = self.vis_proj(vis_pool) + 0.25 * self.ev_proj(ev_stats)
        else:
            ev_stats = None
            vis_pool = feat_map.mean(dim=(-2, -1))
            v = self.vis_proj(vis_pool)

        if self.density_head is not None:
            dens_in = torch.cat([feat_map, ev_map], dim=1) if ev_map is not None else feat_map
            # Extensive 7x7 spatial density integral: naturally scales to unseen high counts!
            density_counts = F.softplus(self.density_head(dens_in)).sum(dim=(-2, -1))  # B x 3
        else:
            density_counts = None
        return v, ev_stats, density_counts

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.text(input_ids, attention_mask)

    def fuse_and_predict(
        self,
        v: torch.Tensor,
        t: torch.Tensor,
        ev_stats: Optional[torch.Tensor],
        density_counts: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.use_evidence and ev_stats is not None:
            h_mod = v * (1.0 + 0.5 * torch.tanh(self.film_gamma(t))) + 0.5 * self.film_beta(t)
            h = self.trunk(h_mod * t)
            h_cnt = torch.cat([h, ev_stats], dim=-1)
        else:
            h = self.trunk(v * t)
            h_cnt = h

        mlp_tot = F.softplus(self.total_count_head(h_cnt).squeeze(-1))
        mlp_fld = F.softplus(self.flooded_count_head(h_cnt).squeeze(-1))
        mlp_nf = F.softplus(self.non_flooded_count_head(h_cnt).squeeze(-1))

        if density_counts is not None and self.density_gate is not None:
            g = torch.sigmoid(self.density_gate)
            pred_tot = g[0] * density_counts[:, 0] + (1.0 - g[0]) * mlp_tot
            pred_fld = g[1] * density_counts[:, 1] + (1.0 - g[1]) * mlp_fld
            pred_nf = g[2] * density_counts[:, 2] + (1.0 - g[2]) * mlp_nf
        else:
            pred_tot, pred_fld, pred_nf = mlp_tot, mlp_fld, mlp_nf

        out: Dict[str, torch.Tensor] = {
            "logits": self.cls_head(h),
            "pred_total": pred_tot,
            "pred_flooded": pred_fld,
            "pred_non_flooded": pred_nf,
            "conf_logit": self.conf_head(h_cnt).squeeze(-1),
        }
        if density_counts is not None:
            out["density_counts"] = density_counts
        return out

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        v, ev_stats, density_counts = self.encode_vision(pixel_values)
        t = self.encode_text(input_ids, attention_mask)
        return self.fuse_and_predict(v, t, ev_stats, density_counts)


def _count_slot(sample: VQASample) -> int:
    q = sample.question.lower()
    if "non flooded" in q or "non-flooded" in q or "not flooded" in q:
        return 2
    if sample.shared_task == "flooded_buildings" or (sample.is_counting and "flooded" in q):
        return 1
    return 0


def _build_image_flood_map(samples: List[VQASample]) -> Dict[str, int]:
    """Infer strict image-level is_flooded label from training samples only (0=no, 1=yes)."""
    out: Dict[str, int] = {}
    for s in samples:
        if s.shared_task != "is_flooded":
            continue
        orig_q = str(s.meta.get("original_question", s.question)).lower()
        if "mostly" in orig_q:
            continue
        if s.answer == "yes":
            out[s.image_id] = 1
        elif s.answer == "no" and s.image_id not in out:
            out[s.image_id] = 0
    return out


class _UltraLightDataset(Dataset):
    def __init__(
        self,
        samples: List[VQASample],
        transform,
        tokenizer: SimpleWordTokenizer,
        ans2idx: Dict[str, int],
        teacher_map: Optional[Dict[str, Dict[str, Any]]] = None,
        teacher_vocab: Optional[List[str]] = None,
        img_flood_map: Optional[Dict[str, int]] = None,
        image_cache: Optional[Dict[str, Any]] = None,
        img_size: int = 224,
    ):
        self.samples = samples
        self.transform = transform
        self.ans2idx = ans2idx
        self.num_classes = max(1, len(ans2idx))
        self.ids, self.masks = tokenizer.batch_encode([s.question for s in samples])
        self.slots = [_count_slot(s) for s in samples]
        self.teacher_map = teacher_map or {}
        self.teacher_vocab = teacher_vocab or []
        self.t_col_pairs: List[Tuple[int, int]] = [
            (ti, ans2idx[ans]) for ti, ans in enumerate(self.teacher_vocab) if ans in ans2idx
        ]
        self.img_flood_map = img_flood_map or {}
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
        img_is_flooded = self.img_flood_map.get(s.image_id, -1)

        # External teacher distillation target (strictly mapped by sample_id)
        tr = self.teacher_map.get(str(s.sample_id))
        t_cls = -100
        t_num = -1.0
        t_conf = 0.0
        t_logits = torch.zeros(self.num_classes, dtype=torch.float32)
        t_logits_valid = torch.zeros(self.num_classes, dtype=torch.bool)
        has_t_logits = 0
        if tr is not None:
            t_conf = float(tr.get("confidence", 0.5))
            if s.is_counting and tr.get("pred_num") is not None:
                t_num = float(tr["pred_num"])
            elif not s.is_counting:
                raw_lg = tr.get("logits")
                if raw_lg is not None and self.t_col_pairs and len(raw_lg) == len(self.teacher_vocab):
                    for ti, si in self.t_col_pairs:
                        t_logits[si] = float(raw_lg[ti])
                        t_logits_valid[si] = True
                    has_t_logits = 1 if t_logits_valid.sum().item() >= 2 else 0
                if tr.get("pred_answer") in self.ans2idx:
                    t_cls = self.ans2idx[tr["pred_answer"]]

        return {
            "pixel_values": img,
            "input_ids": self.ids[idx],
            "attention_mask": self.masks[idx],
            "cls_target": torch.tensor(cls_target, dtype=torch.long),
            "num_target": torch.tensor(num_target, dtype=torch.float32),
            "is_counting": torch.tensor(1 if s.is_counting else 0, dtype=torch.long),
            "count_slot": torch.tensor(self.slots[idx], dtype=torch.long),
            "img_is_flooded": torch.tensor(img_is_flooded, dtype=torch.long),
            "teacher_cls": torch.tensor(t_cls, dtype=torch.long),
            "teacher_num": torch.tensor(t_num, dtype=torch.float32),
            "teacher_conf": torch.tensor(t_conf, dtype=torch.float32),
            "teacher_logits": t_logits,
            "teacher_logits_valid": t_logits_valid,
            "has_teacher_logits": torch.tensor(has_t_logits, dtype=torch.long),
        }


@register_model("ultra_light")
class UltraLightBiLSTMModel(BaseVQAModel):
    """Trainable ultra-light (< 5M params) BiLSTM VQA family."""

    def __init__(self, model_name: str, preset: Dict[str, Any], cfg, device: str):
        super().__init__(model_name, preset, cfg, device)
        self.img_size = int(preset.get("img_size", 224))
        self.cache_images_in_ram = bool(preset.get("cache_images_in_ram", True))
        self._image_cache: Optional[Dict[str, Any]] = {} if self.cache_images_in_ram else None
        self.use_evidence = bool(preset.get("use_evidence", False))
        self.use_density_count = bool(preset.get("use_density_count", False))
        self.use_consistency = bool(preset.get("use_consistency", False))
        self.use_count_clamp = bool(preset.get("use_count_clamp", self.use_consistency))
        self.consistency_weight = float(preset.get("consistency_weight", 0.25))
        self.use_decomposition_loss = bool(preset.get("use_decomposition_loss", False))
        self.decomposition_weight = float(preset.get("decomposition_weight", 0.15))
        self.use_entailment_loss = bool(preset.get("use_entailment_loss", False))
        self.entailment_weight = float(preset.get("entailment_weight", 0.25))
        self.tail_count_alpha = float(preset.get("tail_count_alpha", 0.0))
        self.tail_count_max_weight = float(preset.get("tail_count_max_weight", 3.0))
        self.log_count_weight = float(preset.get("log_count_weight", 0.0))
        self.count_beta = float(preset.get("count_beta", 1.0))
        self.normalize_count_loss = bool(preset.get("normalize_count_loss", False))
        self.use_kd = bool(preset.get("use_kd", False))
        self.kd_weight = float(preset.get("kd_weight", 0.3))
        self.kd_temp = float(preset.get("kd_temp", 2.0))
        self.kd_filter_counting = bool(preset.get("kd_filter_counting", True))
        self.ema_decay = float(preset.get("ema_decay", 0.995))

        self.tokenizer: Optional[SimpleWordTokenizer] = None
        self.net: Optional[UltraLightVQANet] = None
        self.eval_tf = None
        self.ans2idx: Dict[str, int] = {}
        self.idx2ans: Dict[int, str] = {}
        self.amp_dtype_str = get_amp_dtype(device) if cfg.use_amp else "fp32"

    def _build_vocab(self, samples: List[VQASample]) -> None:
        self.tokenizer = SimpleWordTokenizer.fit(
            [s.question for s in samples],
            max_len=int(self.preset.get("max_len", 20)),
        )
        vocab = sorted({s.answer for s in samples if not s.is_counting})
        if not vocab:
            vocab = ["yes", "no"]
        self.ans2idx = {a: i for i, a in enumerate(vocab)}
        self.idx2ans = {i: a for a, i in self.ans2idx.items()}

    def _init_net(self) -> None:
        assert self.tokenizer is not None
        if self.eval_tf is None:
            self.eval_tf = build_eval_transform(self.img_size)
        if self.net is None:
            self.net = UltraLightVQANet(
                vocab_size=len(self.tokenizer),
                num_classes=len(self.ans2idx),
                vision_type=self.preset.get("vision_type", "mobilenetv3_small"),
                pretrained=bool(self.preset.get("pretrained", True)),
                hidden_dim=int(self.preset.get("hidden_dim", 256)),
                embed_dim=int(self.preset.get("embed_dim", 96)),
                lstm_hidden=int(self.preset.get("lstm_hidden", 128)),
                lstm_layers=int(self.preset.get("lstm_layers", 1)),
                dropout=float(self.preset.get("dropout", 0.2)),
                use_evidence=self.use_evidence,
                use_density_count=self.use_density_count,
            ).to(self.device)

    def _load_teacher_bundle(
        self,
        train_samples: List[VQASample],
        val_samples: List[VQASample],
    ) -> Tuple[Dict[str, Dict[str, Any]], List[str], bool]:
        """Load teacher targets with strict anti-leakage filtering to train_samples only."""
        t_path = self.preset.get("teacher_preds_path")
        if not t_path:
            return {}, [], False
        p = Path(t_path)
        if not p.exists():
            print(f"[{self.model_name}] WARNING: teacher_preds_path not found: {p}. Falling back to EMA self-KD.", flush=True)
            return {}, [], False

        train_ids = {str(s.sample_id) for s in train_samples}
        val_imgs = {str(s.image_id) for s in val_samples}
        meta_path = p.parent / "teacher_train_meta.json"
        teacher_vocab: List[str] = []
        has_soft_logits = False
        if meta_path.exists():
            meta = load_json(meta_path)
            teacher_vocab = [str(v) for v in meta.get("ans_vocab", [])]
            t_imgs = {str(x) for x in meta.get("train_image_ids", [])}
            if t_imgs and (t_imgs & val_imgs):
                print(
                    f"[{self.model_name}] WARNING: teacher meta overlaps {len(t_imgs & val_imgs)} val images! Disabling external KD to prevent leakage.",
                    flush=True,
                )
                return {}, [], False
            has_soft_logits = bool(meta.get("has_logits", False) and teacher_vocab)

        rows = load_jsonl(p)
        t_map: Dict[str, Dict[str, Any]] = {}
        dropped = 0
        for r in rows:
            sid = str(r.get("sample_id", ""))
            if not sid:
                continue
            if sid not in train_ids:
                dropped += 1
                continue
            t_map[sid] = r
            if not has_soft_logits and r.get("logits") is not None and teacher_vocab:
                has_soft_logits = True
        if dropped > 0:
            print(
                f"[{self.model_name}] [KD Guard] Kept {len(t_map)} train-matched teacher rows, ignored {dropped} non-train rows.",
                flush=True,
            )
        if has_soft_logits:
            has_soft_logits = any(r.get("logits") is not None for r in t_map.values())
        return t_map, teacher_vocab, has_soft_logits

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

    def fit(self, train_samples: List[VQASample], val_samples: List[VQASample]) -> Dict[str, Any]:
        resume_ckpt = load_resume_checkpoint(self.cfg.resume_dir) if self.cfg.resume_training else None
        if resume_ckpt is not None and "extra" in resume_ckpt:
            ex = resume_ckpt["extra"]
            self.ans2idx = {str(k): int(v) for k, v in ex["ans2idx"].items()}
            self.idx2ans = {v: k for k, v in self.ans2idx.items()}
            self.tokenizer = SimpleWordTokenizer(vocab=ex["vocab"], max_len=int(ex["max_len"]))
        else:
            self._build_vocab(train_samples)
        self._init_net()
        assert self.net is not None and self.tokenizer is not None

        pinfo = self.parameter_summary()
        print(f"[{self.model_name}] Params: {pinfo['params_total_m']}M total ({pinfo['est_size_mb']} MB fp32), vocab={len(self.tokenizer)}", flush=True)

        teacher_map, teacher_vocab, has_soft_logits = (
            self._load_teacher_bundle(train_samples, val_samples) if self.use_kd else ({}, [], False)
        )
        kd_mode = "off"
        ema_teacher: Optional[nn.Module] = None
        if self.use_kd:
            if teacher_map and has_soft_logits:
                kd_mode = "external_teacher_soft_kd"
            elif teacher_map:
                kd_mode = "external_teacher_hard_label"
            else:
                kd_mode = "ema_self_kd"
                ema_teacher = copy.deepcopy(self.net).eval()
                for p in ema_teacher.parameters():
                    p.requires_grad = False
        # Compute training-only p75 count threshold for tail-weighted Huber & scale normalization (zero leakage!)
        train_cnt_vals = [float(s.answer_num) for s in train_samples if s.is_counting and s.answer_num is not None]
        tail_ref_p75 = max(1.0, float(np.percentile(train_cnt_vals, 75))) if train_cnt_vals else 5.0
        cnt_scale = max(1.0, tail_ref_p75 / 4.0) if self.normalize_count_loss else 1.0
        img_flood_map = _build_image_flood_map(train_samples) if self.use_entailment_loss else {}
        print(
            f"[{self.model_name}] evidence={self.use_evidence} | density_count={self.use_density_count} "
            f"| consistency={self.use_consistency} (decomp={self.use_decomposition_loss}, entail={self.use_entailment_loss}) "
            f"| tail_alpha={self.tail_count_alpha} (max_w={self.tail_count_max_weight}) | log_w={self.log_count_weight} "
            f"| norm_cnt={self.normalize_count_loss} (p75={tail_ref_p75:.2f}, scale={cnt_scale:.2f}) | kd_mode={kd_mode}",
            flush=True,
        )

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

        tr_ds = _UltraLightDataset(
            train_samples,
            None if use_cache else build_train_transform(self.img_size),
            self.tokenizer,
            self.ans2idx,
            teacher_map=teacher_map,
            teacher_vocab=teacher_vocab,
            img_flood_map=img_flood_map,
            image_cache=img_cache,
            img_size=self.img_size,
        )
        gen = torch.Generator().manual_seed(self.cfg.seed)
        # Keep num_workers=0 when caching images in RAM: eliminates Python 3.13 Colab
        # worker-teardown AssertionError spam and avoids per-epoch disk I/O + fork RAM duplication.
        n_workers = 0 if use_cache else self.cfg.num_workers
        tr_loader = DataLoader(
            tr_ds,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            generator=gen,
            num_workers=n_workers,
            pin_memory=(self.device == "cuda"),
        )

        # Scratch networks typically benefit from slightly higher LR
        lr = self.cfg.lr
        if not bool(self.preset.get("pretrained", True)) and self.cfg.lr < 5e-4:
            lr = float(self.preset.get("default_scratch_lr", self.cfg.lr))
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=self.cfg.weight_decay)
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
            if ema_teacher is not None and resume_ckpt.get("ema_state") is not None:
                ema_teacher.load_state_dict({k: v.to(self.device) for k, v in resume_ckpt["ema_state"].items()})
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
            if start_epoch > self.cfg.epochs:
                print(f"[{self.model_name}] Already completed {resumed_from} epochs (>= {self.cfg.epochs}). Increase EPOCHS or change EXP_NAME/set RESUME_TRAINING=False to retrain.", flush=True)

        for ep in range(start_epoch, self.cfg.epochs + 1):
            t0 = time.perf_counter()
            self.net.train()
            running_loss = 0.0
            running_ce = 0.0
            running_cnt = 0.0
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
                t_cls = batch["teacher_cls"].to(self.device, non_blocking=True)
                t_num = batch["teacher_num"].to(self.device, non_blocking=True)
                t_conf = batch["teacher_conf"].to(self.device, non_blocking=True)
                t_logits = batch["teacher_logits"].to(self.device, non_blocking=True)
                t_logits_valid = batch["teacher_logits_valid"].to(self.device, non_blocking=True)
                has_t_logits = batch["has_teacher_logits"].to(self.device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with self._amp_ctx():
                    out = self.net(pv, ids, mask)
                    loss = torch.tensor(0.0, device=self.device)
                    ce_term = torch.tensor(0.0, device=self.device)
                    cnt_term = torch.tensor(0.0, device=self.device)

                    cls_valid = cls_t != -100
                    if cls_valid.any():
                        ce_term = F.cross_entropy(out["logits"], cls_t, ignore_index=-100)
                        loss = loss + ce_term

                    cnt_valid = (is_cnt == 1) & (num_t >= 0)
                    if cnt_valid.any():
                        if self.normalize_count_loss:
                            # Sample-averaged across active counting slots & normalized by train p75 scale
                            # (prevents 3-slot summation & high-range counting gradients from drowning CE!)
                            num_sum = torch.tensor(0.0, device=self.device)
                            dens_sum = torch.tensor(0.0, device=self.device)
                            log_sum = torch.tensor(0.0, device=self.device)
                            total_cnt_n = 0
                            for slot_id, head_key in ((0, "pred_total"), (1, "pred_flooded"), (2, "pred_non_flooded")):
                                sm = cnt_valid & (c_slot == slot_id)
                                if sm.any():
                                    n_sm = int(sm.sum().item())
                                    total_cnt_n += n_sm
                                    pred_s = out[head_key][sm]
                                    y_s = num_t[sm]
                                    per_err = F.smooth_l1_loss(pred_s, y_s, beta=self.count_beta, reduction="none")
                                    if self.tail_count_alpha > 0.0:
                                        w_tail = (
                                            1.0
                                            + self.tail_count_alpha * ((y_s - tail_ref_p75).clamp(min=0.0) / tail_ref_p75)
                                        ).clamp(max=self.tail_count_max_weight)
                                        num_sum = num_sum + (per_err * w_tail).sum()
                                    else:
                                        num_sum = num_sum + per_err.sum()
                                    if self.log_count_weight > 0.0:
                                        log_sum = log_sum + F.smooth_l1_loss(
                                            torch.log1p(pred_s), torch.log1p(y_s), beta=0.35, reduction="sum"
                                        )
                                    if "density_counts" in out:
                                        d_err = F.smooth_l1_loss(
                                            out["density_counts"][sm, slot_id], y_s, beta=self.count_beta, reduction="none"
                                        )
                                        if self.tail_count_alpha > 0.0:
                                            w_tail_d = (
                                                1.0
                                                + self.tail_count_alpha * ((y_s - tail_ref_p75).clamp(min=0.0) / tail_ref_p75)
                                            ).clamp(max=self.tail_count_max_weight)
                                            dens_sum = dens_sum + (d_err * w_tail_d).sum()
                                        else:
                                            dens_sum = dens_sum + d_err.sum()
                            denom = float(max(1, total_cnt_n))
                            cnt_term = 0.5 * (num_sum / denom) / cnt_scale
                            if "density_counts" in out:
                                cnt_term = cnt_term + 0.25 * (dens_sum / denom) / cnt_scale
                            if self.log_count_weight > 0.0:
                                cnt_term = cnt_term + self.log_count_weight * (log_sum / denom)
                            loss = loss + cnt_term
                        else:
                            for slot_id, head_key in ((0, "pred_total"), (1, "pred_flooded"), (2, "pred_non_flooded")):
                                sm = cnt_valid & (c_slot == slot_id)
                                if sm.any():
                                    pred_s = out[head_key][sm]
                                    y_s = num_t[sm]
                                    per_err = F.smooth_l1_loss(pred_s, y_s, beta=self.count_beta, reduction="none")
                                    if self.tail_count_alpha > 0.0:
                                        w_tail = (
                                            1.0
                                            + self.tail_count_alpha * ((y_s - tail_ref_p75).clamp(min=0.0) / tail_ref_p75)
                                        ).clamp(max=self.tail_count_max_weight)
                                        cnt_loss = (per_err * w_tail).mean()
                                    else:
                                        cnt_loss = per_err.mean()
                                    if self.log_count_weight > 0.0:
                                        cnt_loss = cnt_loss + self.log_count_weight * F.smooth_l1_loss(
                                            torch.log1p(pred_s), torch.log1p(y_s), beta=0.35
                                        )
                                    cnt_term = cnt_term + 0.5 * cnt_loss
                                    if "density_counts" in out:
                                        d_err = F.smooth_l1_loss(
                                            out["density_counts"][sm, slot_id], y_s, beta=self.count_beta, reduction="none"
                                        )
                                        if self.tail_count_alpha > 0.0:
                                            w_tail_d = (
                                                1.0
                                                + self.tail_count_alpha * ((y_s - tail_ref_p75).clamp(min=0.0) / tail_ref_p75)
                                            ).clamp(max=self.tail_count_max_weight)
                                            cnt_term = cnt_term + 0.25 * (d_err * w_tail_d).mean()
                                        else:
                                            cnt_term = cnt_term + 0.25 * d_err.mean()
                            loss = loss + cnt_term

                    if self.use_consistency:
                        cons_pen = (
                            F.relu(out["pred_flooded"] - out["pred_total"]).mean()
                            + F.relu(out["pred_non_flooded"] - out["pred_total"]).mean()
                        )
                        loss = loss + (self.consistency_weight / cnt_scale) * cons_pen

                    if self.use_decomposition_loss:
                        decomp_pen = F.smooth_l1_loss(
                            out["pred_flooded"] + out["pred_non_flooded"],
                            out["pred_total"],
                            beta=1.0,
                        )
                        loss = loss + (self.decomposition_weight / cnt_scale) * decomp_pen

                    if self.use_entailment_loss:
                        no_fld_mask = img_is_fld == 0
                        if no_fld_mask.any():
                            zeros = torch.zeros_like(out["pred_flooded"][no_fld_mask])
                            loss = loss + (self.entailment_weight / cnt_scale) * F.smooth_l1_loss(
                                out["pred_flooded"][no_fld_mask], zeros, beta=0.5
                            )

                    if self.use_evidence:
                        if cls_valid.any():
                            pred_idx = out["logits"].detach().argmax(dim=-1)
                            is_corr = (pred_idx[cls_valid] == cls_t[cls_valid]).float()
                            loss = loss + 0.2 * F.binary_cross_entropy_with_logits(out["conf_logit"][cls_valid], is_corr)
                        # Also supervise confidence head on counting samples so ECE/AURC blending is trained!
                        for slot_id, head_key in ((0, "pred_total"), (1, "pred_flooded"), (2, "pred_non_flooded")):
                            sm = cnt_valid & (c_slot == slot_id)
                            if sm.any():
                                is_corr_cnt = (out[head_key][sm].detach().round() == num_t[sm].round()).float()
                                loss = loss + 0.1 * F.binary_cross_entropy_with_logits(out["conf_logit"][sm], is_corr_cnt)

                    # Knowledge Distillation: soft-logit KL, hard pseudo-label, or EMA self-KD
                    if kd_mode == "external_teacher_soft_kd":
                        sk_cls = cls_valid & (has_t_logits == 1)
                        if sk_cls.any():
                            T = self.kd_temp
                            s_lg = out["logits"][sk_cls].float().masked_fill(~t_logits_valid[sk_cls], -1e4)
                            t_lg = t_logits[sk_cls].float().masked_fill(~t_logits_valid[sk_cls], -1e4)
                            log_p = F.log_softmax(s_lg / T, dim=-1)
                            q_t = F.softmax(t_lg / T, dim=-1)
                            loss = loss + self.kd_weight * (T * T) * F.kl_div(log_p, q_t, reduction="batchmean")
                        tk_num = cnt_valid & (t_num >= 0)
                        if self.kd_filter_counting:
                            # Reliable-teacher filter: skip catastrophic tail under-counts so errors don't propagate!
                            tol = torch.maximum(torch.full_like(num_t, 3.0), 0.4 * num_t)
                            tk_num = tk_num & ((t_num - num_t).abs() <= tol)
                        if tk_num.any():
                            kd_cnt_sum = torch.tensor(0.0, device=self.device)
                            kd_cnt_n = 0
                            for slot_id, head_key in ((0, "pred_total"), (1, "pred_flooded"), (2, "pred_non_flooded")):
                                sm = tk_num & (c_slot == slot_id)
                                if sm.any():
                                    kd_cnt_n += int(sm.sum().item())
                                    kd_cnt_sum = kd_cnt_sum + F.smooth_l1_loss(
                                        out[head_key][sm], t_num[sm], beta=self.count_beta, reduction="sum"
                                    )
                            loss = loss + (0.4 * self.kd_weight / cnt_scale) * (kd_cnt_sum / float(max(1, kd_cnt_n)))
                    elif kd_mode == "external_teacher_hard_label":
                        tk_cls = t_cls != -100
                        if tk_cls.any():
                            ce_t = F.cross_entropy(out["logits"][tk_cls], t_cls[tk_cls], reduction="none")
                            loss = loss + self.kd_weight * (ce_t * t_conf[tk_cls].clamp(min=0.1)).mean()
                        tk_num = (is_cnt == 1) & (t_num >= 0)
                        if self.kd_filter_counting:
                            tol = torch.maximum(torch.full_like(num_t, 3.0), 0.4 * num_t)
                            tk_num = tk_num & (num_t >= 0) & ((t_num - num_t).abs() <= tol)
                        if tk_num.any():
                            for slot_id, head_key in ((0, "pred_total"), (1, "pred_flooded"), (2, "pred_non_flooded")):
                                sm = tk_num & (c_slot == slot_id)
                                if sm.any():
                                    loss = loss + (0.5 * self.kd_weight / cnt_scale) * F.smooth_l1_loss(
                                        out[head_key][sm], t_num[sm], beta=self.count_beta
                                    )
                    elif kd_mode == "ema_self_kd" and ema_teacher is not None and ep >= 2:
                        with torch.no_grad():
                            tout = ema_teacher(pv, ids, mask)
                        if cls_valid.any():
                            T = self.kd_temp
                            log_p = F.log_softmax(out["logits"][cls_valid] / T, dim=-1)
                            q_t = F.softmax(tout["logits"][cls_valid].float() / T, dim=-1)
                            loss = loss + self.kd_weight * (T * T) * F.kl_div(log_p, q_t, reduction="batchmean")
                        if cnt_valid.any():
                            for slot_id, head_key in ((0, "pred_total"), (1, "pred_flooded"), (2, "pred_non_flooded")):
                                sm = cnt_valid & (c_slot == slot_id)
                                if sm.any():
                                    loss = loss + (0.25 * self.kd_weight / cnt_scale) * F.smooth_l1_loss(
                                        out[head_key][sm], tout[head_key][sm].detach(), beta=self.count_beta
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
                if ema_teacher is not None:
                    self._update_ema(ema_teacher)
                running_loss += float(loss.detach().cpu())
                running_ce += float(ce_term.detach().cpu())
                running_cnt += float(cnt_term.detach().cpu())
                n_batches += 1
                pbar.set_postfix(loss=f"{running_loss / n_batches:.4f}")

            ep_info: Dict[str, Any] = {
                "epoch": ep,
                "train_loss": round(running_loss / max(1, n_batches), 5),
                "ce": round(running_ce / max(1, n_batches), 4),
                "cnt": round(running_cnt / max(1, n_batches), 4),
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
                        "ema_state": {k: v.detach().cpu() for k, v in ema_teacher.state_dict().items()} if ema_teacher is not None else None,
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
            "kd_mode": kd_mode,
            "density_count_enabled": self.use_density_count,
            "decomposition_loss_enabled": self.use_decomposition_loss,
            "entailment_loss_enabled": self.use_entailment_loss,
            "tail_count_alpha": self.tail_count_alpha,
            "tail_ref_p75": round(tail_ref_p75, 3),
            "normalize_count_loss": self.normalize_count_loss,
            "count_scale": round(cnt_scale, 3),
            "log_count_weight": self.log_count_weight,
            "kd_filter_counting": self.kd_filter_counting,
            "count_clamp_enabled": bool(self.use_consistency and self.use_count_clamp),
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

        ds = _UltraLightDataset(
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
                out = self.net(pv, ids, mask)
                probs = F.softmax(out["logits"].float(), dim=-1)
                conf_cls, idx_cls = probs.max(dim=-1)
                conf_learned = torch.sigmoid(out["conf_logit"].float())
                pred_tot = out["pred_total"].float()
                if self.use_consistency and self.use_count_clamp:
                    pred_fld = torch.minimum(out["pred_flooded"].float(), pred_tot)
                    pred_nf = torch.minimum(out["pred_non_flooded"].float(), pred_tot)
                else:
                    pred_fld = out["pred_flooded"].float()
                    pred_nf = out["pred_non_flooded"].float()
            batch_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(pv))

            for i in range(len(pv)):
                s = samples[offset + i]
                if s.is_counting:
                    slot = _count_slot(s)
                    pick = pred_tot if slot == 0 else (pred_fld if slot == 1 else pred_nf)
                    num = float(max(0.0, pick[i].item()))
                    raw = str(int(round(num)))
                    frac_conf = max(0.1, min(0.99, 1.0 - abs(num - round(num))))
                    conf = float(0.5 * conf_learned[i].item() + 0.5 * frac_conf) if self.use_evidence else float(frac_conf)
                    preds.append(make_prediction(s, raw, confidence=conf, pred_num_override=num, latency_ms=batch_ms))
                else:
                    ans = self.idx2ans.get(int(idx_cls[i].item()), "")
                    conf = float(0.5 * conf_cls[i].item() + 0.5 * conf_learned[i].item()) if self.use_evidence else float(conf_cls[i].item())
                    preds.append(make_prediction(s, ans, confidence=conf, latency_ms=batch_ms))
            offset += len(pv)
        return preds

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
            v, ev_stats, density_counts = self.net.encode_vision(pv)
            t = self.net.encode_text(ids, mask)
        _sync()
        t2 = time.perf_counter()

        with self._amp_ctx():
            _ = self.net.fuse_and_predict(v, t, ev_stats, density_counts)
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
        self._init_net()
        assert self.net is not None
        state = torch.load(p / "model.pt", map_location=self.device, weights_only=True)
        self.net.load_state_dict(state)
