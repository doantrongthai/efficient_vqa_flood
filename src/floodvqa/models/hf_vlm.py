"""Unified HuggingFace Classic & Edge VLM adapters (T4 16GB ready).

Supports:
  - `vilt`    :
      * `vilt_b32` on `aifloodsense`: exact `arXiv:2512.17432` Sec 4.3 (`dandelin/vilt-b32-mlm`,
        native `ViltProcessor`, `eff_bs=72` via `18x4`, `lr=5e-6`, `60` epochs, native ViLT BCE loss).
      * `kane2022_vilt`: exact `sahilkhose/floodnet_vqa` `Floodnet_vilt.ipynb` (`dandelin/vilt-b32-finetuned-vqa`
        with frozen ViLT backbone + appended `LayerNorm(3129)->GELU->Linear(3129, C)` head, `512x512`,
        `max_length=40`, `bs=1`, `AdamW(lr=5e-5)`, `CrossEntropyLoss`, `5` epochs).
      * `vilt_b32` default: end-to-end `dandelin/vilt-b32-finetuned-vqa` with target-vocab head adaptation.
  - `blip2`   : `Salesforce/blip2-opt-2.7b` (zero-shot & exact `arXiv:2512.17432` Sec 4.3 FP16 rank-8 LoRA
                `r=8, alpha=16, dropout=0.05` on `q_proj, v_proj`, full 32-query-token prompt masking + `</s>` EOS).
  - `smolvlm` : `HuggingFaceTB/SmolVLM-500M-Instruct`, `SmolVLM-Instruct` (2B)
  - `qwen_vl` : `Qwen/Qwen2-VL-2B-Instruct`, `Qwen2.5-VL-3B-Instruct`, `Qwen2.5-VL-7B-Instruct`
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional

from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from floodvqa.models.base import BaseVQAModel, Prediction, _count_torch_params, make_prediction, register_model
from floodvqa.schema import VQASample
from floodvqa.utils import atomic_torch_save, ensure_dir, load_json, load_resume_checkpoint, save_json


def _resize_to_target(img: Image.Image, img_size: int) -> Image.Image:
    """Resize PIL RGB image when uniform resolution is requested."""
    rgb = img.convert("RGB")
    if rgb.size != (img_size, img_size):
        return rgb.resize((img_size, img_size), Image.BICUBIC)
    return rgb


def _format_concise_prompt(sample: VQASample) -> str:
    """Short, deterministic instruction yielding parseable answers for zero-shot / instruction VLMs."""
    if sample.is_counting:
        return f"{sample.question}\nReply with only a single non-negative integer."
    if sample.category in {"yes_no", "sky_presence", "risk_assessment", "change_detection"}:
        return f"{sample.question}\nReply with only 'yes' or 'no'."
    if sample.category == "environment_type":
        return f"{sample.question}\nReply with only 'rural' or 'urban/peri-urban'."
    if sample.category == "density_estimation":
        return f"{sample.question}\nReply with only 'low', 'moderate', or 'high'."
    return f"{sample.question}\nAnswer concisely with a short word or phrase."


def _compute_gen_confidence(scores: Optional[tuple]) -> float:
    """Geometric mean of top-token probabilities across generated answer tokens."""
    if not scores:
        return 0.5
    log_probs: List[float] = []
    for step_logits in scores:
        probs = F.softmax(step_logits[0].float(), dim=-1)
        top_p = float(probs.max().item())
        log_probs.append(math.log(max(1e-8, top_p)))
    return float(min(1.0, max(0.0, math.exp(sum(log_probs) / len(log_probs)))))


@register_model("vilt")
class ViLTModel(BaseVQAModel):
    """ViLT-B/32 VQA adapter supporting AIFloodSense (`vilt-b32-mlm`), Kane2022 (`Floodnet_vilt.ipynb`), and zero-shot."""

    def __init__(self, model_name: str, preset: Dict[str, Any], cfg, device: str):
        super().__init__(model_name, preset, cfg, device)
        self.processor = None
        self.model = None
        self.img_size = int(preset.get("img_size", 224))
        self.use_native_processor = bool(preset.get("use_native_processor", False))
        self.adapt_head_to_vocab = bool(preset.get("adapt_head_to_vocab", True))
        self.head_mode = str(preset.get("head_mode", "replace_warmstart" if self.adapt_head_to_vocab else "fixed_vqa_v2"))
        default_loss = "hf_bce" if "mlm" in str(preset.get("hf_model_id", "")).lower() else "ce"
        self.loss_type = str(preset.get("loss_type", default_loss))
        self.max_text_len: Optional[int] = int(preset["max_text_len"]) if preset.get("max_text_len") is not None else None
        self.padding_mode = str(preset.get("padding_mode", "longest"))
        self.grad_norm_clip = float(preset.get("grad_norm_clip", cfg.max_grad_norm))
        self.reproduce_totensor_bug = bool(preset.get("reproduce_totensor_bug", False))
        self.id2label: Dict[int, str] = {}
        self._head_adapted = False
        self._logged_input_shape = False

    def _ensure_loaded(self):
        if self.model is not None:
            return
        from transformers import ViltForQuestionAnswering, ViltProcessor

        mid = self.preset["hf_model_id"]
        self.processor = ViltProcessor.from_pretrained(mid)
        if not self.use_native_processor and hasattr(self.processor, "image_processor") and hasattr(self.processor.image_processor, "do_resize"):
            self.processor.image_processor.do_resize = False
        self.model = ViltForQuestionAnswering.from_pretrained(mid).to(self.device)
        self.id2label = {int(k): str(v) for k, v in self.model.config.id2label.items()}

    def _prepare_image(self, sample: VQASample):
        img = sample.load_image().convert("RGB")
        if self.use_native_processor:
            return img
        if self.reproduce_totensor_bug:
            from torchvision import transforms as T

            return T.Compose([T.ToTensor(), T.Resize((self.img_size, self.img_size), antialias=False)])(img)
        return _resize_to_target(img, self.img_size)

    def _encode_batch(self, samples: List[VQASample]):
        assert self.processor is not None
        imgs = [self._prepare_image(s) for s in samples]
        qs = [s.question for s in samples]
        kwargs: Dict[str, Any] = {
            "return_tensors": "pt",
            "truncation": True,
        }
        if self.max_text_len is not None:
            kwargs["max_length"] = self.max_text_len
            kwargs["padding"] = self.padding_mode
        else:
            kwargs["padding"] = True
        enc = self.processor(imgs, qs, **kwargs).to(self.device)
        if not self._logged_input_shape and "pixel_values" in enc:
            print(f"[{self.model_name}] Verified runtime pixel_values shape: {tuple(enc['pixel_values'].shape)}", flush=True)
            self._logged_input_shape = True
        return enc

    def _adapt_classifier_head(self, train_samples: List[VQASample]) -> int:
        """Adapt ViLT classifier according to `self.head_mode`."""
        assert self.model is not None
        if self._head_adapted:
            return len(self.id2label)
        vocab = sorted({s.answer for s in train_samples})
        if not vocab:
            vocab = ["yes", "no"]

        if self.head_mode == "kane2022_append_frozen":
            # Exact `Floodnet_vilt.ipynb` Cell 12: append LayerNorm(3129) -> GELU -> Linear(3129, C) & freeze ViLT backbone
            in_dim = int(self.model.classifier[-1].out_features)
            self.model.classifier.append(nn.LayerNorm((in_dim,), eps=1e-5, elementwise_affine=True).to(self.device))
            self.model.classifier.append(nn.GELU().to(self.device))
            self.model.classifier.append(nn.Linear(in_dim, len(vocab)).to(self.device))
            for p in self.model.parameters():
                p.requires_grad = False
            for p in self.model.classifier.parameters():
                p.requires_grad = True
            self.id2label = {i: a for i, a in enumerate(vocab)}
            self.model.config.num_labels = len(vocab)
            self.model.config.id2label = dict(self.id2label)
            self.model.config.label2id = {a: i for i, a in self.id2label.items()}
            self._head_adapted = True
            print(
                f"[ViLT] Kane2022 official frozen-backbone mode: appended LayerNorm({in_dim})->GELU->Linear({in_dim}, {len(vocab)}); "
                f"trainable={sum(p.numel() for p in self.model.parameters() if p.requires_grad):,} params.",
                flush=True,
            )
            return len(vocab)

        # Standard end-to-end head replacement (`dandelin/vilt-b32-mlm` fresh head OR `vilt-b32-finetuned-vqa` warm-start)
        old_label2id = {v.lower(): k for k, v in self.id2label.items()}
        old_head = self.model.classifier[-1]
        in_features = int(old_head.in_features)
        new_head = nn.Linear(in_features, len(vocab)).to(self.device)
        copied = 0
        with torch.no_grad():
            for new_idx, ans in enumerate(vocab):
                old_idx = old_label2id.get(ans.lower())
                if old_idx is not None and old_idx < old_head.out_features:
                    new_head.weight[new_idx].copy_(old_head.weight[old_idx])
                    if old_head.bias is not None and new_head.bias is not None:
                        new_head.bias[new_idx].copy_(old_head.bias[old_idx])
                    copied += 1
        self.model.classifier[-1] = new_head
        self.id2label = {i: a for i, a in enumerate(vocab)}
        self.model.config.num_labels = len(vocab)
        self.model.config.id2label = dict(self.id2label)
        self.model.config.label2id = {a: i for i, a in self.id2label.items()}
        self._head_adapted = True
        print(
            f"[ViLT] Adapted classifier head ({self.preset.get('hf_model_id')}) to {len(vocab)} target answers "
            f"(warm-started {copied} overlapping rows; loss={self.loss_type}; native_proc={self.use_native_processor}).",
            flush=True,
        )
        return len(vocab)

    def fit(self, train_samples: List[VQASample], val_samples: List[VQASample]) -> Dict[str, Any]:
        self._ensure_loaded()
        assert self.model is not None and self.processor is not None

        if self.head_mode != "fixed_vqa_v2" and self.adapt_head_to_vocab:
            self._adapt_classifier_head(train_samples)
            trainable = list(train_samples)
            use_ce = self.loss_type == "ce"
        else:
            label2id = {v.lower(): k for k, v in self.id2label.items()}
            trainable = [s for s in train_samples if s.answer.lower() in label2id]
            skipped = len(train_samples) - len(trainable)
            if skipped:
                print(f"[ViLT] Fine-tuning on {len(trainable)}/{len(train_samples)} samples ({skipped} answers outside ViLT vocab).", flush=True)
            use_ce = False

        if not trainable:
            return {"trained": False, "epochs": 0, "history": []}

        label2id = {v.lower(): k for k, v in self.id2label.items()}
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        lr = float(self.cfg.lr)
        bs = max(1, int(self.cfg.batch_size))
        accum = max(1, int(self.cfg.grad_accum_steps))
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=self.cfg.weight_decay)

        history: List[Dict[str, Any]] = []
        best_acc = -1.0
        best_state = None
        start_epoch = 1
        resumed_from = 0

        resume_ckpt = load_resume_checkpoint(self.cfg.resume_dir) if self.cfg.resume_training else None
        if resume_ckpt is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in resume_ckpt["model_state"].items()})
            optimizer.load_state_dict(resume_ckpt["optimizer_state"])
            best_acc = float(resume_ckpt.get("best_score", -1.0))
            best_state = resume_ckpt.get("best_state")
            history = list(resume_ckpt.get("history", []))
            resumed_from = int(resume_ckpt.get("epoch", 0))
            start_epoch = resumed_from + 1
            print(f"[{self.model_name}] Resumed from epoch {resumed_from}/{self.cfg.epochs} (best_val={best_acc:.5f})", flush=True)

        for ep in range(start_epoch, self.cfg.epochs + 1):
            t0 = time.perf_counter()
            self.model.train()
            rng = list(range(len(trainable)))
            random.Random(self.cfg.seed + ep).shuffle(rng)
            total_loss = 0.0
            n_batches = max(1, math.ceil(len(rng) / float(bs)))
            optimizer.zero_grad(set_to_none=True)

            pbar = tqdm(enumerate(range(0, len(rng), bs), start=1), total=n_batches, desc=f"[{self.model_name}] Ep {ep}/{self.cfg.epochs}", leave=False)
            for step_idx, start in pbar:
                batch_s = [trainable[i] for i in rng[start : start + bs]]
                enc = self._encode_batch(batch_s)
                if use_ce:
                    logits = self.model(**enc).logits
                    target_idx = torch.tensor([label2id[s.answer.lower()] for s in batch_s], dtype=torch.long, device=self.device)
                    raw_loss = F.cross_entropy(logits, target_idx)
                else:
                    targets = torch.zeros((len(batch_s), len(self.id2label)), device=self.device)
                    for bi, s in enumerate(batch_s):
                        targets[bi, label2id[s.answer.lower()]] = 1.0
                    out = self.model(**enc, labels=targets)
                    raw_loss = out.loss if getattr(out, "loss", None) is not None else (
                        F.binary_cross_entropy_with_logits(out.logits, targets, reduction="mean") * targets.shape[1]
                    )

                rem = n_batches % accum
                cur_accum = rem if (rem != 0 and step_idx > (n_batches - rem)) else accum
                (raw_loss / float(cur_accum)).backward()
                total_loss += float(raw_loss.detach().cpu())

                if step_idx % accum == 0 or step_idx == n_batches:
                    if self.grad_norm_clip > 0:
                        torch.nn.utils.clip_grad_norm_(trainable_params, self.grad_norm_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                pbar.set_postfix(loss=f"{total_loss / step_idx:.4f}")

            ep_info: Dict[str, Any] = {
                "epoch": ep,
                "train_loss": round(total_loss / max(1, n_batches), 5),
                "epoch_sec": round(time.perf_counter() - t0, 2),
            }
            if val_samples:
                vp = self.predict(val_samples)
                vacc = sum(1 for p in vp if p.correct) / max(1, len(vp))
                ep_info["val_acc"] = round(vacc, 5)
                if vacc >= best_acc:
                    best_acc = vacc
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            history.append(ep_info)
            if self.cfg.resume_training and self.cfg.resume_dir:
                atomic_torch_save(
                    {
                        "epoch": ep,
                        "model_state": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                        "optimizer_state": optimizer.state_dict(),
                        "best_score": best_acc,
                        "best_state": best_state,
                        "history": history,
                    },
                    Path(self.cfg.resume_dir) / "epoch_state.pt",
                )
            print(f"[{self.model_name}] Epoch {ep}/{self.cfg.epochs} | {ep_info}", flush=True)

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.train_history = history
        return {
            "trained": True,
            "epochs": self.cfg.epochs,
            "resumed_from_epoch": resumed_from,
            "best_val_acc": best_acc if best_state is not None else None,
            "hf_model_id": self.preset.get("hf_model_id"),
            "head_mode": self.head_mode,
            "loss_type": "ce" if use_ce else "hf_bce",
            "effective_batch_size": bs * accum,
            "lr_used": lr,
            "history": history,
        }

    @torch.no_grad()
    def predict(self, samples: List[VQASample]) -> List[Prediction]:
        if not samples:
            return []
        self._ensure_loaded()
        assert self.model is not None and self.processor is not None
        self.model.eval()
        eval_bs = 1 if len(samples) == 1 else max(1, int(self.cfg.eval_batch_size))
        preds: List[Prediction] = []
        rng = range(0, len(samples), eval_bs)
        it = tqdm(rng, desc=f"[{self.model_name}] Eval", leave=False) if len(samples) >= 16 else rng
        for start in it:
            batch_s = samples[start : start + eval_bs]
            t0 = time.perf_counter()
            enc = self._encode_batch(batch_s)
            t1 = time.perf_counter()
            logits = self.model(**enc).logits
            probs = F.softmax(logits.float(), dim=-1)
            confs, idxs = probs.max(dim=-1)
            t2 = time.perf_counter()
            n_b = max(1, len(batch_s))
            for i, s in enumerate(batch_s):
                raw = self.id2label.get(int(idxs[i].item()), "")
                preds.append(
                    make_prediction(
                        s,
                        raw_prediction=raw,
                        confidence=float(confs[i].item()),
                        latency_ms=((t2 - t0) * 1000.0) / n_b,
                        preprocess_ms=((t1 - t0) * 1000.0) / n_b,
                        head_or_decode_ms=((t2 - t1) * 1000.0) / n_b,
                    )
                )
        return preds

    def parameter_summary(self) -> Dict[str, Any]:
        return _count_torch_params(self.model) if self.model is not None else super().parameter_summary()

    def get_torch_module(self):
        return self.model

    def save_checkpoint(self, ckpt_dir: str) -> None:
        if self.model is None:
            return
        out = ensure_dir(Path(ckpt_dir))
        if self.head_mode == "kane2022_append_frozen":
            torch.save(self.model.state_dict(), out / "vilt_kane2022_state.pt")
            save_json(
                {
                    "head_mode": self.head_mode,
                    "id2label": {str(k): v for k, v in self.id2label.items()},
                    "hf_model_id": self.preset["hf_model_id"],
                },
                out / "vilt_meta.json",
            )
            return
        self.model.save_pretrained(str(out))
        if self.processor is not None:
            self.processor.save_pretrained(str(out))

    def load_checkpoint(self, ckpt_dir: str) -> None:
        p = Path(ckpt_dir)
        if (p / "vilt_kane2022_state.pt").exists():
            meta = load_json(p / "vilt_meta.json")
            self._ensure_loaded()
            vocab = [meta["id2label"][str(i)] for i in range(len(meta["id2label"]))]
            dummy_samples = [VQASample(str(i), "ds", "train", "im", "q", a, a, "yes_no") for i, a in enumerate(vocab)]
            self._adapt_classifier_head(dummy_samples)
            self.id2label = {int(k): str(v) for k, v in meta["id2label"].items()}
            state = torch.load(p / "vilt_kane2022_state.pt", map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
        elif (p / "adapter_config.json").exists():
            from peft import PeftModel

            self._ensure_loaded()
            self.model = PeftModel.from_pretrained(self.model, str(p))
        elif (p / "config.json").exists():
            from transformers import ViltForQuestionAnswering, ViltProcessor

            self.processor = ViltProcessor.from_pretrained(str(p))
            if not self.use_native_processor and hasattr(self.processor, "image_processor") and hasattr(self.processor.image_processor, "do_resize"):
                self.processor.image_processor.do_resize = False
            self.model = ViltForQuestionAnswering.from_pretrained(str(p)).to(self.device)
            self.id2label = {int(k): str(v) for k, v in self.model.config.id2label.items()}
            self._head_adapted = True
        else:
            raise NotImplementedError(f"Expected HF model or PEFT adapter checkpoint under {p}.")


class _GenerativeHFVLMBase(BaseVQAModel):
    """Shared LoRA/QLoRA fine-tuning & greedy confidence inference for generative VLMs."""

    def __init__(self, model_name: str, preset: Dict[str, Any], cfg, device: str):
        super().__init__(model_name, preset, cfg, device)
        self.processor = None
        self.model = None
        self.img_size = int(preset.get("img_size", 224))
        self.max_new_tokens = int(preset.get("max_new_tokens", 16))
        self.use_4bit = (
            bool(cfg.load_in_4bit) if cfg.load_in_4bit is not None else bool(preset.get("load_in_4bit", False))
        ) and (device == "cuda")
        self._logged_input_shape = False

    def _resolved_lora_hparams(self) -> Dict[str, Any]:
        r = int(self.cfg.lora_r) if self.cfg.lora_r is not None else int(self.preset.get("lora_r", 16))
        alpha = int(self.cfg.lora_alpha) if self.cfg.lora_alpha is not None else int(self.preset.get("lora_alpha", 2 * r))
        dropout = float(self.cfg.lora_dropout) if self.cfg.lora_dropout is not None else float(self.preset.get("lora_dropout", 0.05))
        return {
            "r": r,
            "lora_alpha": alpha,
            "lora_dropout": dropout,
            "target_modules": list(self.preset.get("lora_target_modules", ["q_proj", "v_proj"])),
        }

    def _quant_config(self):
        if not self.use_4bit:
            return None
        from transformers import BitsAndBytesConfig

        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

    def _maybe_attach_lora(self):
        if not self.cfg.use_lora or self.cfg.run_mode == "zero_shot":
            return
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if self.use_4bit:
            self.model = prepare_model_for_kbit_training(self.model)
        lh = self._resolved_lora_hparams()
        lcfg = LoraConfig(
            r=lh["r"],
            lora_alpha=lh["lora_alpha"],
            lora_dropout=lh["lora_dropout"],
            target_modules=lh["target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        print(
            f"[{self.model_name}] Attaching LoRA: r={lh['r']}, alpha={lh['lora_alpha']}, "
            f"dropout={lh['lora_dropout']}, targets={lh['target_modules']}, 4bit={self.use_4bit}",
            flush=True,
        )
        self.model = get_peft_model(self.model, lcfg)
        self.model.print_trainable_parameters()

    def _ensure_loaded(self):
        raise NotImplementedError

    def _prepare_infer_inputs(self, sample: VQASample) -> Dict[str, Any]:
        raise NotImplementedError

    def _prepare_train_inputs(self, sample: VQASample) -> Dict[str, Any]:
        raise NotImplementedError

    def _decode_generated(self, generated_ids: torch.Tensor, prompt_len: int) -> str:
        new_tokens = generated_ids[0, prompt_len:]
        return self.processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def _move_inputs(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Move inputs to model device & cast float pixel_values to fp16 when running CUDA fp16/4-bit."""
        target_dev = self.model.device
        out: Dict[str, Any] = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                if v.is_floating_point() and self.device == "cuda":
                    out[k] = v.to(device=target_dev, dtype=torch.float16)
                else:
                    out[k] = v.to(device=target_dev)
            else:
                out[k] = v
        return out

    def _log_runtime_image_shape(self, inputs: Dict[str, Any]) -> None:
        if self._logged_input_shape:
            return
        pv = inputs.get("pixel_values")
        grid = inputs.get("image_grid_thw")
        msg = f"[{self.model_name}] Verified runtime vision inputs:"
        if isinstance(pv, torch.Tensor):
            msg += f" pixel_values={tuple(pv.shape)}"
        if isinstance(grid, torch.Tensor):
            msg += f" image_grid_thw={grid.tolist()}"
        print(msg, flush=True)
        self._logged_input_shape = True

    def fit(self, train_samples: List[VQASample], val_samples: List[VQASample]) -> Dict[str, Any]:
        self._ensure_loaded()
        self._maybe_attach_lora()
        assert self.model is not None
        if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False

        if self.cfg.batch_size > 1:
            print(
                f"[{self.model_name}] NOTE: Generative VLM uses micro-batch=1 with grad_accum_steps={self.cfg.grad_accum_steps} "
                f"(ignoring cfg.batch_size={self.cfg.batch_size} for VRAM safety).",
                flush=True,
            )

        params = [p for p in self.model.parameters() if p.requires_grad]
        trainable_named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        accum = max(1, self.cfg.grad_accum_steps)
        history: List[Dict[str, Any]] = []
        best_score = -1.0
        best_trainable_state = None
        start_epoch = 1
        resumed_from = 0

        resume_ckpt = load_resume_checkpoint(self.cfg.resume_dir) if self.cfg.resume_training else None
        if resume_ckpt is not None and "trainable_state" in resume_ckpt:
            with torch.no_grad():
                for n, p in trainable_named:
                    if n in resume_ckpt["trainable_state"]:
                        p.copy_(resume_ckpt["trainable_state"][n].to(p.device, dtype=p.dtype))
            optimizer.load_state_dict(resume_ckpt["optimizer_state"])
            best_score = float(resume_ckpt.get("best_score", -1.0))
            best_trainable_state = resume_ckpt.get("best_state")
            history = list(resume_ckpt.get("history", []))
            resumed_from = int(resume_ckpt.get("epoch", 0))
            start_epoch = resumed_from + 1
            print(f"[{self.model_name}] Resumed LoRA/trainable state from epoch {resumed_from}/{self.cfg.epochs} (best_val_sub={best_score:.5f})", flush=True)

        val_slice = []
        if val_samples:
            max_v = int(self.preset.get("val_select_cap", 100))
            if len(val_samples) <= max_v:
                val_slice = list(val_samples)
            else:
                step_sz = max(1, len(val_samples) // max_v)
                val_slice = val_samples[::step_sz][:max_v]

        n_tr = len(train_samples)
        for ep in range(start_epoch, self.cfg.epochs + 1):
            t0 = time.perf_counter()
            self.model.train()
            order = list(range(n_tr))
            random.Random(self.cfg.seed + ep).shuffle(order)
            running_loss = 0.0
            optimizer.zero_grad(set_to_none=True)

            pbar = tqdm(enumerate(order, start=1), total=n_tr, desc=f"[{self.model_name}] Ep {ep}/{self.cfg.epochs}", leave=False)
            for step, idx in pbar:
                batch = self._prepare_train_inputs(train_samples[idx])
                self._log_runtime_image_shape(batch)
                out = self.model(**batch)
                rem = n_tr % accum
                is_last_window = rem != 0 and step > (n_tr - rem)
                cur_accum = rem if is_last_window else accum
                if out.loss.requires_grad:
                    loss = out.loss / float(cur_accum)
                    loss.backward()
                running_loss += float(out.loss.detach().cpu())
                if step % accum == 0 or step == n_tr:
                    torch.nn.utils.clip_grad_norm_(params, self.cfg.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                pbar.set_postfix(loss=f"{running_loss / step:.4f}")

            ep_info: Dict[str, Any] = {
                "epoch": ep,
                "train_loss": round(running_loss / max(1, n_tr), 5),
                "epoch_sec": round(time.perf_counter() - t0, 2),
            }
            if val_slice:
                vp = self.predict(val_slice)
                vacc = sum(1 for p in vp if p.correct) / max(1, len(vp))
                ep_info["val_acc_subset"] = round(vacc, 5)
                ep_info["val_n"] = len(val_slice)
                if vacc >= best_score:
                    best_score = vacc
                    best_trainable_state = {n: p.detach().cpu().clone() for n, p in trainable_named}
                if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
                    self.model.config.use_cache = False
            history.append(ep_info)
            if self.cfg.resume_training and self.cfg.resume_dir:
                atomic_torch_save(
                    {
                        "epoch": ep,
                        "trainable_state": {n: p.detach().cpu() for n, p in trainable_named},
                        "optimizer_state": optimizer.state_dict(),
                        "best_score": best_score,
                        "best_state": best_trainable_state,
                        "history": history,
                    },
                    Path(self.cfg.resume_dir) / "epoch_state.pt",
                )
            print(f"[{self.model_name}] Epoch {ep}/{self.cfg.epochs} | {ep_info}", flush=True)

        if best_trainable_state is not None:
            with torch.no_grad():
                for n, p in trainable_named:
                    p.copy_(best_trainable_state[n].to(p.device, dtype=p.dtype))
        self.train_history = history
        return {
            "trained": True,
            "epochs": self.cfg.epochs,
            "resumed_from_epoch": resumed_from,
            "best_val_acc_subset": best_score if best_trainable_state is not None else None,
            "lora": self._resolved_lora_hparams() if (self.cfg.use_lora and self.cfg.run_mode != "zero_shot") else None,
            "use_4bit": self.use_4bit,
            "history": history,
        }

    @torch.no_grad()
    def predict(self, samples: List[VQASample]) -> List[Prediction]:
        self._ensure_loaded()
        assert self.model is not None
        self.model.eval()
        if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = True
        tok = getattr(self.processor, "tokenizer", None)
        gen_extra: Dict[str, Any] = {}
        if tok is not None and getattr(tok, "eos_token_id", None) is not None:
            gen_extra["eos_token_id"] = tok.eos_token_id
            if getattr(tok, "pad_token_id", None) is not None:
                gen_extra["pad_token_id"] = tok.pad_token_id
        preds: List[Prediction] = []
        it = tqdm(samples, desc=f"[{self.model_name}] Eval", leave=False) if len(samples) >= 2 else samples
        for s in it:
            t0 = time.perf_counter()
            inputs = self._prepare_infer_inputs(s)
            self._log_runtime_image_shape(inputs)
            prompt_len = int(inputs["input_ids"].shape[1])
            if self.device == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            gen = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                **gen_extra,
            )
            if self.device == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            raw = self._decode_generated(gen.sequences, prompt_len)
            conf = _compute_gen_confidence(getattr(gen, "scores", None))
            preds.append(
                make_prediction(
                    s,
                    raw_prediction=raw,
                    confidence=conf,
                    latency_ms=(t2 - t0) * 1000.0,
                    preprocess_ms=(t1 - t0) * 1000.0,
                    head_or_decode_ms=(t2 - t1) * 1000.0,
                )
            )
        return preds

    def parameter_summary(self) -> Dict[str, Any]:
        return _count_torch_params(self.model) if self.model is not None else super().parameter_summary()

    def get_torch_module(self):
        return self.model

    def save_checkpoint(self, ckpt_dir: str) -> None:
        if self.model is None:
            return
        out = ensure_dir(Path(ckpt_dir))
        self.model.save_pretrained(str(out))
        if self.processor is not None:
            self.processor.save_pretrained(str(out))

    def load_checkpoint(self, ckpt_dir: str) -> None:
        from peft import PeftModel

        p = Path(ckpt_dir)
        if (p / "adapter_config.json").exists():
            self._ensure_loaded()
            self.model = PeftModel.from_pretrained(self.model, str(p))
        elif (p / "config.json").exists():
            self.model = None
            self.preset = {**self.preset, "hf_model_id": str(p)}
            self._ensure_loaded()
        else:
            raise NotImplementedError(f"Expected HF model or PEFT adapter checkpoint under {p}.")


@register_model("blip2")
class BLIP2Model(_GenerativeHFVLMBase):
    """Salesforce BLIP-2 (OPT-2.7B) adapter matching AIFloodSense (`arXiv:2512.17432` Sec 4.3)."""

    def _ensure_loaded(self):
        if self.model is not None:
            return
        from transformers import Blip2ForConditionalGeneration, Blip2Processor

        mid = self.preset["hf_model_id"]
        self.processor = Blip2Processor.from_pretrained(mid)
        if hasattr(self.processor, "image_processor") and hasattr(self.processor.image_processor, "do_resize"):
            self.processor.image_processor.do_resize = False
        kwargs: Dict[str, Any] = {"device_map": "auto"} if self.device == "cuda" else {}
        qcfg = self._quant_config()
        if qcfg is not None:
            kwargs["quantization_config"] = qcfg
        elif self.device == "cuda":
            kwargs["torch_dtype"] = torch.float16
        self.model = Blip2ForConditionalGeneration.from_pretrained(mid, **kwargs)
        if self.device != "cuda":
            self.model = self.model.to(self.device)

    def _format_prompt(self, sample: VQASample) -> str:
        # Use concise output format hint ONLY for zero-shot; supervised LoRA uses standard BLIP-2 VQA prompt!
        use_concise = (self.cfg.run_mode == "zero_shot") or bool(self.preset.get("use_concise_instruction", False))
        q = _format_concise_prompt(sample) if use_concise else sample.question
        return f"Question: {q} Answer:"

    def _prepare_infer_inputs(self, sample: VQASample) -> Dict[str, Any]:
        img = _resize_to_target(sample.load_image(), self.img_size)
        prompt = self._format_prompt(sample)
        inputs = self.processor(images=img, text=prompt, return_tensors="pt")
        return self._move_inputs(inputs)

    def _prepare_train_inputs(self, sample: VQASample) -> Dict[str, Any]:
        img = _resize_to_target(sample.load_image(), self.img_size)
        prompt = self._format_prompt(sample)
        tok = self.processor.tokenizer
        eos = getattr(tok, "eos_token", None) or "</s>"
        # Include EOS token so OPT-2.7B learns when to halt generation!
        full_text = f"{prompt} {sample.answer}{eos}"
        inputs = self.processor(images=img, text=full_text, return_tensors="pt")
        # Measure prompt length through full Blip2Processor so all 32 prepended `<image>` query tokens are included!
        p_inputs = self.processor(images=img, text=prompt, return_tensors="pt")
        labels = inputs["input_ids"].clone()
        prompt_len = int(p_inputs["input_ids"].shape[1])
        mask_upto = min(max(0, int(labels.shape[1]) - 1), prompt_len)
        labels[:, :mask_upto] = -100
        inputs["labels"] = labels
        return self._move_inputs(inputs)


@register_model("smolvlm")
class SmolVLMModel(_GenerativeHFVLMBase):
    """HuggingFace SmolVLM (500M / 2B) ultra-compact Edge VLM adapter."""

    def _ensure_loaded(self):
        if self.model is not None:
            return
        from transformers import AutoModelForImageTextToText, AutoProcessor

        mid = self.preset["hf_model_id"]
        self.processor = AutoProcessor.from_pretrained(mid)
        if hasattr(self.processor, "image_processor"):
            ip = self.processor.image_processor
            if hasattr(ip, "do_image_splitting"):
                ip.do_image_splitting = False
            if hasattr(ip, "do_resize"):
                ip.do_resize = False
            elif hasattr(ip, "size") and isinstance(ip.size, dict) and "longest_edge" in ip.size:
                ip.size = {"longest_edge": self.img_size}
        kwargs: Dict[str, Any] = {"device_map": "auto"} if self.device == "cuda" else {}
        qcfg = self._quant_config()
        if qcfg is not None:
            kwargs["quantization_config"] = qcfg
        elif self.device == "cuda":
            kwargs["torch_dtype"] = torch.float16
        self.model = AutoModelForImageTextToText.from_pretrained(mid, **kwargs)
        if self.device != "cuda":
            self.model = self.model.to(self.device)

    def _prepare_infer_inputs(self, sample: VQASample) -> Dict[str, Any]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": _format_concise_prompt(sample)},
                ],
            }
        ]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=prompt, images=[_resize_to_target(sample.load_image(), self.img_size)], return_tensors="pt")
        return self._move_inputs(inputs)

    def _prepare_train_inputs(self, sample: VQASample) -> Dict[str, Any]:
        img = _resize_to_target(sample.load_image(), self.img_size)
        prompt_msgs = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": _format_concise_prompt(sample)}]}
        ]
        full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": sample.answer}]}]
        prompt_str = self.processor.apply_chat_template(prompt_msgs, add_generation_prompt=True)
        full_str = self.processor.apply_chat_template(full_msgs, add_generation_prompt=False)
        inputs = self.processor(text=full_str, images=[img], return_tensors="pt")
        p_inputs = self.processor(text=prompt_str, images=[img], return_tensors="pt")
        labels = inputs["input_ids"].clone()
        mask_upto = min(max(0, int(labels.shape[1]) - 1), int(p_inputs["input_ids"].shape[1]))
        labels[:, :mask_upto] = -100
        inputs["labels"] = labels
        return self._move_inputs(inputs)


@register_model("qwen_vl")
class QwenVLModel(_GenerativeHFVLMBase):
    """Qwen2-VL / Qwen2.5-VL (2B / 3B / 7B) Edge VLM adapter (NF4 4-bit + LoRA on T4)."""

    def _ensure_loaded(self):
        if self.model is not None:
            return
        from transformers import AutoProcessor

        mid = self.preset["hf_model_id"]
        if "Qwen2.5" in mid:
            from transformers import Qwen2_5_VLForConditionalGeneration as QwenCls
        else:
            from transformers import Qwen2VLForConditionalGeneration as QwenCls

        try:
            self.processor = AutoProcessor.from_pretrained(
                mid,
                min_pixels=self.img_size * self.img_size,
                max_pixels=self.img_size * self.img_size,
            )
        except TypeError:
            self.processor = AutoProcessor.from_pretrained(mid)
        kwargs: Dict[str, Any] = {"device_map": "auto"} if self.device == "cuda" else {}
        qcfg = self._quant_config()
        if qcfg is not None:
            kwargs["quantization_config"] = qcfg
        elif self.device == "cuda":
            kwargs["torch_dtype"] = torch.float16
        self.model = QwenCls.from_pretrained(mid, **kwargs)
        if self.device != "cuda":
            self.model = self.model.to(self.device)

    def _prepare_infer_inputs(self, sample: VQASample) -> Dict[str, Any]:
        img = _resize_to_target(sample.load_image(), self.img_size)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": _format_concise_prompt(sample)},
                ],
            }
        ]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=[img], return_tensors="pt", padding=True)
        return self._move_inputs(inputs)

    def _prepare_train_inputs(self, sample: VQASample) -> Dict[str, Any]:
        img = _resize_to_target(sample.load_image(), self.img_size)
        prompt_msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": _format_concise_prompt(sample)},
                ],
            }
        ]
        full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": sample.answer}]}]
        prompt_str = self.processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_str = self.processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        inputs = self.processor(text=[full_str], images=[img], return_tensors="pt", padding=True)
        p_inputs = self.processor(text=[prompt_str], images=[img], return_tensors="pt", padding=True)
        labels = inputs["input_ids"].clone()
        mask_upto = min(max(0, int(labels.shape[1]) - 1), int(p_inputs["input_ids"].shape[1]))
        labels[:, :mask_upto] = -100
        inputs["labels"] = labels
        return self._move_inputs(inputs)
