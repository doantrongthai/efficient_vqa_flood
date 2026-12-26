"""Wrappers for vendored OFFICIAL published baseline implementations.

Every core neural architecture wrapped here is vendored verbatim (with minimal documented
interface diffs — see `src/floodvqa/third_party/THIRD_PARTY_NOTICES.md`) rather than
re-implemented from scratch:

  1. `kane2022`     -> `sahilkhose/floodnet_vqa` (commit `baff897cb12a`, Apache-2.0)
                       `VQAModel` (cat), `VQAModelProduct` (mul), `VQAModelAdd` (add),
                       `VQAModelAttention` (attn) over frozen timm vision + RoBERTa-large
                       pooler features.
  2. `openvqa_mfb`  -> `MILVLG/openvqa` (commit `f8f9966f202d`, Apache-2.0 / MIT)
                       `Net` + `OpenVQAMFBCfgs` (`HIGH_ORDER=False` MFB, `HIGH_ORDER=True` MFH)
                       over frozen ResNet50 7x7 spatial grid features `(N, 49, 2048)` and
                       scratch word embeddings (no Faster-RCNN / GloVe on FloodNet).

For fair Edge VQA comparison, `parameter_summary()`, `profile_single()`, and `FlopCounterMode`
always include the FULL end-to-end pipeline (frozen encoder(s) + trainable head/network).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from floodvqa.data.transforms import build_eval_transform
from floodvqa.models.base import BaseVQAModel, Prediction, make_prediction, register_model
from floodvqa.models.fusion_baseline import _logical_param_count
from floodvqa.models.ultra_light import SimpleWordTokenizer
from floodvqa.schema import VQASample
from floodvqa.third_party.kane2022_floodnet_vqa import (
    VQAModel,
    VQAModelAdd,
    VQAModelAttention,
    VQAModelProduct,
)
from floodvqa.third_party.openvqa_mfb.net import Net as OpenVQAMFBNet
from floodvqa.third_party.openvqa_mfb.net import OpenVQAMFBCfgs
from floodvqa.utils import atomic_torch_save, ensure_dir, get_amp_dtype, load_json, load_resume_checkpoint, save_json


def _sum_module_params(modules: List[Optional[nn.Module]]) -> Dict[str, Any]:
    total = 0
    trainable = 0
    size_bytes = 0
    for mod in modules:
        if mod is None:
            continue
        for p in mod.parameters():
            n = _logical_param_count(p)
            total += n
            size_bytes += p.numel() * p.element_size()
            if p.requires_grad:
                trainable += n
    return {
        "params_total": int(total),
        "params_trainable": int(trainable),
        "params_total_m": round(total / 1e6, 3),
        "params_trainable_m": round(trainable / 1e6, 3),
        "est_size_mb": round(size_bytes / (1024**2), 2),
    }


def _sync_device(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _amp_ctx(device: str, amp_dtype_str: str):
    if device == "cuda" and amp_dtype_str in {"fp16", "bf16"}:
        dtype = torch.float16 if amp_dtype_str == "fp16" else torch.bfloat16
        return torch.amp.autocast("cuda", dtype=dtype)
    return torch.amp.autocast("cpu", enabled=False)


_KANE_VARIANTS = {
    "cat": VQAModel,
    "mul": VQAModelProduct,
    "add": VQAModelAdd,
    "attn": VQAModelAttention,
}


@register_model("kane2022")
class Kane2022OfficialModel(BaseVQAModel):
    """Official Kane & Khose (2022) FloodNet-VQA baselines (`sahilkhose/floodnet_vqa`).

    Extracts frozen `timm` vision features (`convnext_large.fb_in22k_ft_in1k` 1536-d or
    `resnet50` 2048-d) and frozen `roberta-large` `pooler_output` (1024-d) once — matching
    upstream `Floodnet_inference.ipynb` / `Floodnet_simple_combination.ipynb` — then trains
    the vendored head with `CrossEntropyLoss` and `Adam`.

    Note on `variant="attn"` (`VQAModelAttention`, Cell 25):
      Upstream passes 2D `(B, embed_dim)` into `nn.MultiheadAttention(batch_first=False)`,
      which PyTorch executes in unbatched 2D sequence mode (attending across batch entries).
      That behavior is intentionally preserved verbatim for upstream fidelity; `kane2022_cnx_mul`
      and `kane2022_r50_mul` are the primary top-performing rows reported in Table 1 of the paper.
    """

    def __init__(self, model_name: str, preset: Dict[str, Any], cfg, device: str):
        super().__init__(model_name, preset, cfg, device)
        self.img_size = int(preset.get("img_size", 224))
        self.variant = str(preset.get("variant", "mul"))
        if self.variant not in _KANE_VARIANTS:
            raise ValueError(f"Unknown kane2022 variant='{self.variant}'. Choose from {sorted(_KANE_VARIANTS)}.")
        self.amp_dtype_str = get_amp_dtype(device) if cfg.use_amp else "fp32"

        self.vision_encoder: Optional[nn.Module] = None
        self.text_encoder: Optional[nn.Module] = None
        self.tokenizer = None
        self.eval_tf = None
        self.head: Optional[nn.Module] = None
        self.img_dim: Optional[int] = None
        self.txt_dim: Optional[int] = None
        self.ans2idx: Dict[str, int] = {}
        self.idx2ans: Dict[int, str] = {}

        # Per-run feature cache (frozen encoders -> identical across epochs!)
        self._img_feat_cache: Dict[str, torch.Tensor] = {}
        self._txt_feat_cache: Dict[str, torch.Tensor] = {}

    def _load_encoders(self) -> None:
        if self.eval_tf is None:
            self.eval_tf = build_eval_transform(self.img_size)
        if self.vision_encoder is None:
            import timm

            v_name = self.preset.get("vision_backbone", "convnext_large.fb_in22k_ft_in1k")
            print(f"[{self.model_name}] Loading frozen vision encoder: {v_name}", flush=True)
            v = timm.create_model(v_name, pretrained=True, num_classes=0).to(self.device).eval()
            for p in v.parameters():
                p.requires_grad = False
            self.vision_encoder = v
            self.img_dim = int(v.num_features)
        if self.text_encoder is None or self.tokenizer is None:
            from transformers import AutoModel, AutoTokenizer

            t_name = self.preset.get("text_backbone", "roberta-large")
            print(f"[{self.model_name}] Loading frozen text encoder: {t_name}", flush=True)
            self.tokenizer = AutoTokenizer.from_pretrained(t_name)
            t = AutoModel.from_pretrained(t_name).to(self.device).eval()
            for p in t.parameters():
                p.requires_grad = False
            self.text_encoder = t
            self.txt_dim = int(t.config.hidden_size)

    def _build_vocab(self, samples: List[VQASample]) -> None:
        # Upstream Kane & Khose (2022) uses a single classification head over all train answers.
        vocab = sorted({s.answer for s in samples})
        if not vocab:
            vocab = ["yes", "no"]
        self.ans2idx = {a: i for i, a in enumerate(vocab)}
        self.idx2ans = {i: a for a, i in self.ans2idx.items()}

    def _init_head(self) -> None:
        assert self.img_dim is not None and self.txt_dim is not None
        cls = _KANE_VARIANTS[self.variant]
        kwargs: Dict[str, Any] = {
            "img_dim": self.img_dim,
            "txt_dim": self.txt_dim,
            "num_classes": max(1, len(self.ans2idx)),
        }
        if self.variant == "attn":
            kwargs["embed_dim"] = int(self.preset.get("embed_dim", 512))
            kwargs["num_heads"] = int(self.preset.get("num_heads", 4))
            kwargs["num_blocks"] = int(self.preset.get("num_blocks", 1))
        self.head = cls(**kwargs).to(self.device)

    @torch.no_grad()
    def _encode_image_batch(self, pixel_values: torch.Tensor) -> torch.Tensor:
        assert self.vision_encoder is not None
        with _amp_ctx(self.device, self.amp_dtype_str):
            feat = self.vision_encoder(pixel_values)
        return feat.float()

    @torch.no_grad()
    def _encode_text_batch(self, questions: List[str]) -> torch.Tensor:
        assert self.text_encoder is not None and self.tokenizer is not None
        enc = self.tokenizer(
            questions,
            padding=True,
            truncation=True,
            max_length=int(self.preset.get("max_len", 64)),
            return_tensors="pt",
        )
        enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
        with _amp_ctx(self.device, self.amp_dtype_str):
            out = self.text_encoder(**enc)
            if getattr(out, "pooler_output", None) is not None:
                feat = out.pooler_output
            else:
                feat = out.last_hidden_state[:, 0]
        return feat.float()

    def _extract_features(self, samples: List[VQASample], desc_prefix: str = "Extract") -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract & cache frozen image and text features matching upstream pipeline."""
        self._load_encoders()
        assert self.eval_tf is not None

        # 1. Unique images
        missing_imgs: Dict[str, VQASample] = {}
        for s in samples:
            key = s.image_path or s.image_id
            if key not in self._img_feat_cache and key not in missing_imgs:
                missing_imgs[key] = s
        if missing_imgs:
            keys = list(missing_imgs.keys())
            bs = max(8, int(self.cfg.eval_batch_size))
            pbar = tqdm(range(0, len(keys), bs), desc=f"[{self.model_name}] {desc_prefix} imgs", leave=False)
            for start in pbar:
                batch_keys = keys[start : start + bs]
                pvs = torch.stack([self.eval_tf(missing_imgs[k].load_image()) for k in batch_keys]).to(
                    self.device, non_blocking=True
                )
                feats = self._encode_image_batch(pvs).cpu()
                for k, f in zip(batch_keys, feats):
                    self._img_feat_cache[k] = f

        # 2. Unique questions
        missing_qs: List[str] = []
        seen_q = set(self._txt_feat_cache.keys())
        for s in samples:
            if s.question not in seen_q:
                seen_q.add(s.question)
                missing_qs.append(s.question)
        if missing_qs:
            bs = max(16, int(self.cfg.eval_batch_size))
            for start in range(0, len(missing_qs), bs):
                batch_qs = missing_qs[start : start + bs]
                feats = self._encode_text_batch(batch_qs).cpu()
                for q, f in zip(batch_qs, feats):
                    self._txt_feat_cache[q] = f

        img_feats = torch.stack([self._img_feat_cache[s.image_path or s.image_id] for s in samples])
        txt_feats = torch.stack([self._txt_feat_cache[s.question] for s in samples])
        return img_feats, txt_feats

    def fit(self, train_samples: List[VQASample], val_samples: List[VQASample]) -> Dict[str, Any]:
        self._load_encoders()
        resume_ckpt = load_resume_checkpoint(self.cfg.resume_dir) if self.cfg.resume_training else None
        if resume_ckpt is not None and "extra" in resume_ckpt:
            self.ans2idx = {str(k): int(v) for k, v in resume_ckpt["extra"]["ans2idx"].items()}
            self.idx2ans = {v: k for k, v in self.ans2idx.items()}
        else:
            self._build_vocab(train_samples)
        if self.head is None:
            self._init_head()
        assert self.head is not None

        pinfo = self.parameter_summary()
        print(
            f"[{self.model_name}] Official sahilkhose/floodnet_vqa ({self.variant}) | "
            f"End-to-end params: {pinfo['params_total_m']}M total, {pinfo['params_trainable_m']}M trainable "
            f"({pinfo['est_size_mb']} MB fp32) | classes={len(self.ans2idx)}",
            flush=True,
        )

        tr_img, tr_txt = self._extract_features(train_samples, desc_prefix="Train")
        tr_y = torch.tensor([self.ans2idx[s.answer] for s in train_samples], dtype=torch.long)

        if val_samples:
            val_img, val_txt = self._extract_features(val_samples, desc_prefix="Val")
        else:
            val_img = val_txt = None

        gen = torch.Generator().manual_seed(self.cfg.seed)
        tr_loader = DataLoader(
            TensorDataset(tr_img, tr_txt, tr_y),
            batch_size=self.cfg.batch_size,
            shuffle=True,
            generator=gen,
        )

        # Upstream uses Adam(lr=3e-4) & CrossEntropyLoss
        lr = float(self.cfg.lr)
        optimizer = torch.optim.Adam(self.head.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        best_score = -1.0
        best_state = None
        history: List[Dict[str, Any]] = []
        start_epoch = 1
        resumed_from = 0

        if resume_ckpt is not None:
            self.head.load_state_dict({k: v.to(self.device) for k, v in resume_ckpt["model_state"].items()})
            optimizer.load_state_dict(resume_ckpt["optimizer_state"])
            best_score = float(resume_ckpt.get("best_score", -1.0))
            best_state = resume_ckpt.get("best_state")
            history = list(resume_ckpt.get("history", []))
            resumed_from = int(resume_ckpt.get("epoch", 0))
            start_epoch = resumed_from + 1
            print(f"[{self.model_name}] Resumed from epoch {resumed_from}/{self.cfg.epochs} (best_val={best_score:.5f})", flush=True)

        for ep in range(start_epoch, self.cfg.epochs + 1):
            t0 = time.perf_counter()
            self.head.train()
            running_loss = 0.0
            n_batches = 0
            pbar = tqdm(tr_loader, desc=f"[{self.model_name}] Ep {ep}/{self.cfg.epochs}", leave=False)
            for bi, bt, by in pbar:
                bi = bi.to(self.device)
                bt = bt.to(self.device)
                by = by.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = self.head((bi, bt))
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.detach().cpu())
                n_batches += 1
                pbar.set_postfix(loss=f"{running_loss / n_batches:.4f}")

            ep_info: Dict[str, Any] = {
                "epoch": ep,
                "train_loss": round(running_loss / max(1, n_batches), 5),
                "epoch_sec": round(time.perf_counter() - t0, 2),
            }
            if val_samples and val_img is not None and val_txt is not None:
                vp = self._predict_from_features(val_samples, val_img, val_txt)
                vacc = sum(1 for p in vp if p.correct) / max(1, len(vp))
                ep_info["val_acc"] = round(vacc, 5)
                if vacc >= best_score:
                    best_score = vacc
                    best_state = {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()}
            history.append(ep_info)
            if self.cfg.resume_training and self.cfg.resume_dir:
                atomic_torch_save(
                    {
                        "epoch": ep,
                        "model_state": {k: v.detach().cpu() for k, v in self.head.state_dict().items()},
                        "optimizer_state": optimizer.state_dict(),
                        "best_score": best_score,
                        "best_state": best_state,
                        "history": history,
                        "extra": {"ans2idx": self.ans2idx},
                    },
                    Path(self.cfg.resume_dir) / "epoch_state.pt",
                )
            print(f"[{self.model_name}] Epoch {ep}/{self.cfg.epochs} | {ep_info}", flush=True)

        if best_state is not None:
            self.head.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.train_history = history
        return {
            "trained": True,
            "epochs": self.cfg.epochs,
            "resumed_from_epoch": resumed_from,
            "best_val_acc": best_score,
            "lr_used": lr,
            "num_classes": len(self.ans2idx),
            "upstream_repo": "https://github.com/sahilkhose/floodnet_vqa@baff897cb12a",
            "history": history,
        }

    @torch.no_grad()
    def _predict_from_features(
        self,
        samples: List[VQASample],
        img_feats: torch.Tensor,
        txt_feats: torch.Tensor,
    ) -> List[Prediction]:
        assert self.head is not None
        self.head.eval()
        bs = max(1, int(self.cfg.eval_batch_size))
        preds: List[Prediction] = []
        for start in range(0, len(samples), bs):
            t0 = time.perf_counter()
            bi = img_feats[start : start + bs].to(self.device)
            bt = txt_feats[start : start + bs].to(self.device)
            logits = self.head((bi, bt))
            probs = F.softmax(logits.float(), dim=-1)
            confs, idxs = probs.max(dim=-1)
            batch_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(bi))
            for i in range(len(bi)):
                s = samples[start + i]
                ans = self.idx2ans.get(int(idxs[i].item()), "")
                preds.append(make_prediction(s, ans, confidence=float(confs[i].item()), latency_ms=batch_ms))
        return preds

    def predict(self, samples: List[VQASample]) -> List[Prediction]:
        if not samples:
            return []
        self._load_encoders()
        if self.head is None:
            self._build_vocab(samples)
            self._init_head()
        img_feats, txt_feats = self._extract_features(samples, desc_prefix="Eval")
        return self._predict_from_features(samples, img_feats, txt_feats)

    @torch.no_grad()
    def profile_single(self, sample: VQASample) -> Dict[str, float]:
        """Measure FULL end-to-end batch=1 latency (frozen vision + text + head)."""
        self._load_encoders()
        if self.head is None:
            self._build_vocab([sample])
            self._init_head()
        assert self.head is not None and self.eval_tf is not None and self.tokenizer is not None
        self.head.eval()

        t_io0 = time.perf_counter()
        pil_img = sample.load_image()
        t0 = time.perf_counter()
        pv = self.eval_tf(pil_img).unsqueeze(0).to(self.device)
        enc = self.tokenizer([sample.question], return_tensors="pt", truncation=True, max_length=64)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        _sync_device(self.device)
        t1 = time.perf_counter()

        img_f = self._encode_image_batch(pv)
        with _amp_ctx(self.device, self.amp_dtype_str):
            txt_out = self.text_encoder(**enc)
            txt_f = txt_out.pooler_output if getattr(txt_out, "pooler_output", None) is not None else txt_out.last_hidden_state[:, 0]
        txt_f = txt_f.float()
        _sync_device(self.device)
        t2 = time.perf_counter()

        _ = self.head((img_f, txt_f))
        _sync_device(self.device)
        t3 = time.perf_counter()

        return {
            "io_ms": (t0 - t_io0) * 1000.0,
            "preprocess_ms": (t1 - t0) * 1000.0,
            "encode_ms": (t2 - t1) * 1000.0,
            "head_or_decode_ms": (t3 - t2) * 1000.0,
            "total_ms": (t3 - t0) * 1000.0,
        }

    def parameter_summary(self) -> Dict[str, Any]:
        return _sum_module_params([self.vision_encoder, self.text_encoder, self.head])

    def get_torch_module(self):
        return self.head

    def save_checkpoint(self, ckpt_dir: str) -> None:
        if self.head is None:
            return
        out = ensure_dir(Path(ckpt_dir))
        torch.save(self.head.state_dict(), out / "head.pt")
        save_json(
            {
                "ans2idx": self.ans2idx,
                "img_dim": self.img_dim,
                "txt_dim": self.txt_dim,
                "variant": self.variant,
                "preset": self.preset,
            },
            out / "meta.json",
        )

    def load_checkpoint(self, ckpt_dir: str) -> None:
        p = Path(ckpt_dir)
        meta = load_json(p / "meta.json")
        self.ans2idx = {str(k): int(v) for k, v in meta["ans2idx"].items()}
        self.idx2ans = {v: k for k, v in self.ans2idx.items()}
        self.variant = str(meta.get("variant", self.variant))
        self.img_dim = int(meta["img_dim"])
        self.txt_dim = int(meta["txt_dim"])
        self._load_encoders()
        self._init_head()
        assert self.head is not None
        state = torch.load(p / "head.pt", map_location=self.device, weights_only=True)
        self.head.load_state_dict(state)


@register_model("openvqa_mfb")
class OpenVQAMFBOfficialModel(BaseVQAModel):
    """Official OpenVQA MFB / MFH + CoAtt model (`MILVLG/openvqa`).

    Differences from original VQA-v2 setup (documented explicitly in THIRD_PARTY_NOTICES.md):
      - FloodNet-VQA has no Faster-RCNN bbox labels, so we feed frozen `resnet50` 7x7 spatial
        grid features reshaped `(N, 49, 2048)` as `FRCN_FEAT_SIZE=(49, 2048)`.
      - `USE_GLOVE=False`: word embeddings are learned from scratch on the train split vocab.
      - The vendored `Net` (`Embedding -> Dropout -> LSTM -> QAtt -> IAtt -> MFB/MFH -> Linear`)
        runs verbatim in FP32 to avoid FP16 `sqrt(0)` NaN gradients in signed-sqrt pooling.
    """

    def __init__(self, model_name: str, preset: Dict[str, Any], cfg, device: str):
        super().__init__(model_name, preset, cfg, device)
        self.img_size = int(preset.get("img_size", 224))
        self.high_order = bool(preset.get("high_order", False))
        self.max_len = int(preset.get("max_len", 20))
        self.amp_dtype_str = get_amp_dtype(device) if cfg.use_amp else "fp32"

        self.vision_encoder: Optional[nn.Module] = None
        self.eval_tf = None
        self.tokenizer: Optional[SimpleWordTokenizer] = None
        self.net: Optional[OpenVQAMFBNet] = None
        self.feat_shape: Optional[Tuple[int, int]] = None  # (num_regions, feat_dim)
        self.ans2idx: Dict[str, int] = {}
        self.idx2ans: Dict[int, str] = {}
        self._img_feat_cache: Dict[str, torch.Tensor] = {}

    def _load_vision_encoder(self) -> None:
        if self.eval_tf is None:
            self.eval_tf = build_eval_transform(self.img_size)
        if self.vision_encoder is None:
            import timm

            v_name = self.preset.get("vision_backbone", "resnet50")
            print(f"[{self.model_name}] Loading frozen spatial vision encoder: {v_name}", flush=True)
            v = timm.create_model(
                v_name,
                pretrained=True,
                features_only=True,
                out_indices=(-1,),
            ).to(self.device).eval()
            for p in v.parameters():
                p.requires_grad = False
            self.vision_encoder = v
            # Probe spatial shape once at target img_size
            with torch.no_grad():
                dummy = torch.zeros(1, 3, self.img_size, self.img_size, device=self.device)
                fmap = v(dummy)[-1]  # (1, C, H, W)
            self.feat_shape = (int(fmap.shape[2] * fmap.shape[3]), int(fmap.shape[1]))

    def _build_vocab(self, samples: List[VQASample]) -> None:
        self.tokenizer = SimpleWordTokenizer.fit([s.question for s in samples], max_len=self.max_len)
        vocab = sorted({s.answer for s in samples})
        if not vocab:
            vocab = ["yes", "no"]
        self.ans2idx = {a: i for i, a in enumerate(vocab)}
        self.idx2ans = {i: a for a, i in self.ans2idx.items()}

    def _init_net(self) -> None:
        assert self.tokenizer is not None and self.feat_shape is not None
        cfgs = OpenVQAMFBCfgs(
            DATASET="floodvqa",
            HIGH_ORDER=self.high_order,
            HIDDEN_SIZE=int(self.preset.get("hidden_size", 512)),
            MFB_K=int(self.preset.get("mfb_k", 5)),
            MFB_O=int(self.preset.get("mfb_o", 1000)),
            LSTM_OUT_SIZE=int(self.preset.get("lstm_out_size", 1024)),
            WORD_EMBED_SIZE=int(self.preset.get("word_embed_size", 300)),
            USE_GLOVE=False,
            DROPOUT_R=float(self.preset.get("dropout_r", 0.1)),
            I_GLIMPSES=int(self.preset.get("i_glimpses", 2)),
            Q_GLIMPSES=int(self.preset.get("q_glimpses", 2)),
            FEAT_SIZE={"floodvqa": {"FRCN_FEAT_SIZE": self.feat_shape}},
        )
        # Positional args because upstream `Net.__init__(self, __C, ...)` name-mangles `__C`.
        self.net = OpenVQAMFBNet(
            cfgs,
            None,
            len(self.tokenizer),
            max(1, len(self.ans2idx)),
        ).to(self.device)

    @torch.no_grad()
    def _encode_spatial_batch(self, pixel_values: torch.Tensor) -> torch.Tensor:
        assert self.vision_encoder is not None
        with _amp_ctx(self.device, self.amp_dtype_str):
            fmap = self.vision_encoder(pixel_values)[-1]  # (B, C, H, W)
        # Flatten spatial grid to (B, H*W, C) matching OpenVQA FRCN_FEAT_SIZE contract
        b, c, h, w = fmap.shape
        return fmap.flatten(2).transpose(1, 2).contiguous().float()

    def _extract_image_features(self, samples: List[VQASample], desc_prefix: str = "Extract") -> torch.Tensor:
        self._load_vision_encoder()
        assert self.eval_tf is not None

        missing_imgs: Dict[str, VQASample] = {}
        for s in samples:
            key = s.image_path or s.image_id
            if key not in self._img_feat_cache and key not in missing_imgs:
                missing_imgs[key] = s
        if missing_imgs:
            keys = list(missing_imgs.keys())
            bs = max(8, int(self.cfg.eval_batch_size))
            pbar = tqdm(range(0, len(keys), bs), desc=f"[{self.model_name}] {desc_prefix} imgs", leave=False)
            for start in pbar:
                batch_keys = keys[start : start + bs]
                pvs = torch.stack([self.eval_tf(missing_imgs[k].load_image()) for k in batch_keys]).to(
                    self.device, non_blocking=True
                )
                feats = self._encode_spatial_batch(pvs).cpu()
                for k, f in zip(batch_keys, feats):
                    self._img_feat_cache[k] = f

        return torch.stack([self._img_feat_cache[s.image_path or s.image_id] for s in samples])

    def fit(self, train_samples: List[VQASample], val_samples: List[VQASample]) -> Dict[str, Any]:
        self._load_vision_encoder()
        resume_ckpt = load_resume_checkpoint(self.cfg.resume_dir) if self.cfg.resume_training else None
        if resume_ckpt is not None and "extra" in resume_ckpt:
            ex = resume_ckpt["extra"]
            self.ans2idx = {str(k): int(v) for k, v in ex["ans2idx"].items()}
            self.idx2ans = {v: k for k, v in self.ans2idx.items()}
            self.tokenizer = SimpleWordTokenizer(vocab=ex["vocab"], max_len=int(ex["max_len"]))
            if ex.get("feat_shape"):
                self.feat_shape = (int(ex["feat_shape"][0]), int(ex["feat_shape"][1]))
        else:
            self._build_vocab(train_samples)
        if self.net is None:
            self._init_net()
        assert self.net is not None and self.tokenizer is not None

        mode = "MFH" if self.high_order else "MFB"
        pinfo = self.parameter_summary()
        print(
            f"[{self.model_name}] Official MILVLG/openvqa {mode}+CoAtt | feat_shape={self.feat_shape} | "
            f"End-to-end params: {pinfo['params_total_m']}M total, {pinfo['params_trainable_m']}M trainable "
            f"({pinfo['est_size_mb']} MB fp32) | vocab={len(self.tokenizer)} | classes={len(self.ans2idx)}",
            flush=True,
        )

        tr_img = self._extract_image_features(train_samples, desc_prefix="Train")
        tr_q, _ = self.tokenizer.batch_encode([s.question for s in train_samples])
        tr_y = torch.tensor([self.ans2idx[s.answer] for s in train_samples], dtype=torch.long)

        if val_samples:
            val_img = self._extract_image_features(val_samples, desc_prefix="Val")
            val_q, _ = self.tokenizer.batch_encode([s.question for s in val_samples])
        else:
            val_img = val_q = None

        gen = torch.Generator().manual_seed(self.cfg.seed)
        tr_loader = DataLoader(
            TensorDataset(tr_img, tr_q, tr_y),
            batch_size=self.cfg.batch_size,
            shuffle=True,
            generator=gen,
        )

        lr = float(self.cfg.lr)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        best_score = -1.0
        best_state = None
        history: List[Dict[str, Any]] = []
        start_epoch = 1
        resumed_from = 0

        if resume_ckpt is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in resume_ckpt["model_state"].items()})
            optimizer.load_state_dict(resume_ckpt["optimizer_state"])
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
            for bi, bq, by in pbar:
                bi = bi.to(self.device)
                bq = bq.to(self.device)
                by = by.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = self.net(bi, bq)
                loss = criterion(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                optimizer.step()
                running_loss += float(loss.detach().cpu())
                n_batches += 1
                pbar.set_postfix(loss=f"{running_loss / n_batches:.4f}")

            ep_info: Dict[str, Any] = {
                "epoch": ep,
                "train_loss": round(running_loss / max(1, n_batches), 5),
                "epoch_sec": round(time.perf_counter() - t0, 2),
            }
            if val_samples and val_img is not None and val_q is not None:
                vp = self._predict_from_features(val_samples, val_img, val_q)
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
                        "best_score": best_score,
                        "best_state": best_state,
                        "history": history,
                        "extra": {
                            "ans2idx": self.ans2idx,
                            "vocab": self.tokenizer.vocab,
                            "max_len": self.tokenizer.max_len,
                            "feat_shape": list(self.feat_shape) if self.feat_shape else None,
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
            "lr_used": lr,
            "mode": mode,
            "vocab_size": len(self.tokenizer),
            "num_classes": len(self.ans2idx),
            "upstream_repo": "https://github.com/MILVLG/openvqa@f8f9966f202d",
            "history": history,
        }

    @torch.no_grad()
    def _predict_from_features(
        self,
        samples: List[VQASample],
        img_feats: torch.Tensor,
        ques_ix: torch.Tensor,
    ) -> List[Prediction]:
        assert self.net is not None
        self.net.eval()
        bs = max(1, int(self.cfg.eval_batch_size))
        preds: List[Prediction] = []
        for start in range(0, len(samples), bs):
            t0 = time.perf_counter()
            bi = img_feats[start : start + bs].to(self.device)
            bq = ques_ix[start : start + bs].to(self.device)
            logits = self.net(bi, bq)
            probs = F.softmax(logits.float(), dim=-1)
            confs, idxs = probs.max(dim=-1)
            batch_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(bi))
            for i in range(len(bi)):
                s = samples[start + i]
                ans = self.idx2ans.get(int(idxs[i].item()), "")
                preds.append(make_prediction(s, ans, confidence=float(confs[i].item()), latency_ms=batch_ms))
        return preds

    def predict(self, samples: List[VQASample]) -> List[Prediction]:
        if not samples:
            return []
        self._load_vision_encoder()
        if self.net is None:
            self._build_vocab(samples)
            self._init_net()
        assert self.tokenizer is not None
        img_feats = self._extract_image_features(samples, desc_prefix="Eval")
        q_ix, _ = self.tokenizer.batch_encode([s.question for s in samples])
        return self._predict_from_features(samples, img_feats, q_ix)

    @torch.no_grad()
    def profile_single(self, sample: VQASample) -> Dict[str, float]:
        """Measure FULL end-to-end batch=1 latency (frozen ResNet50 spatial + MFB/MFH Net)."""
        self._load_vision_encoder()
        if self.net is None:
            self._build_vocab([sample])
            self._init_net()
        assert self.net is not None and self.eval_tf is not None and self.tokenizer is not None
        self.net.eval()

        t_io0 = time.perf_counter()
        pil_img = sample.load_image()
        t0 = time.perf_counter()
        pv = self.eval_tf(pil_img).unsqueeze(0).to(self.device)
        q_ix, _ = self.tokenizer.batch_encode([sample.question])
        q_ix = q_ix.to(self.device)
        _sync_device(self.device)
        t1 = time.perf_counter()

        img_f = self._encode_spatial_batch(pv)
        _sync_device(self.device)
        t2 = time.perf_counter()

        _ = self.net(img_f, q_ix)
        _sync_device(self.device)
        t3 = time.perf_counter()

        return {
            "io_ms": (t0 - t_io0) * 1000.0,
            "preprocess_ms": (t1 - t0) * 1000.0,
            "encode_ms": (t2 - t1) * 1000.0,
            "head_or_decode_ms": (t3 - t2) * 1000.0,
            "total_ms": (t3 - t0) * 1000.0,
        }

    def parameter_summary(self) -> Dict[str, Any]:
        return _sum_module_params([self.vision_encoder, self.net])

    def get_torch_module(self):
        return self.net

    def save_checkpoint(self, ckpt_dir: str) -> None:
        if self.net is None or self.tokenizer is None:
            return
        out = ensure_dir(Path(ckpt_dir))
        torch.save(self.net.state_dict(), out / "net.pt")
        save_json(
            {
                "ans2idx": self.ans2idx,
                "vocab": self.tokenizer.vocab,
                "max_len": self.tokenizer.max_len,
                "feat_shape": list(self.feat_shape) if self.feat_shape else None,
                "high_order": self.high_order,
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
        self.high_order = bool(meta.get("high_order", self.high_order))
        self._load_vision_encoder()
        if meta.get("feat_shape"):
            self.feat_shape = (int(meta["feat_shape"][0]), int(meta["feat_shape"][1]))
        self._init_net()
        assert self.net is not None
        state = torch.load(p / "net.pt", map_location=self.device, weights_only=True)
        self.net.load_state_dict(state)
