"""Unified HuggingFace Edge VLM adapter (T4 16GB safe: NF4 4-bit + LoRA).

Supports:
  - `vilt`    : dandelin/vilt-b32-finetuned-vqa (bridge to FloodNet & AIFloodSense papers)
  - `blip2`   : Salesforce/blip2-opt-2.7b (zero-shot & LoRA)
  - `smolvlm` : HuggingFaceTB/SmolVLM-500M-Instruct, SmolVLM-Instruct (2B)
  - `qwen_vl` : Qwen/Qwen2-VL-2B-Instruct, Qwen2.5-VL-3B-Instruct, Qwen2.5-VL-7B-Instruct
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from floodvqa.models.base import BaseVQAModel, Prediction, make_prediction, register_model
from floodvqa.models.fusion_baseline import _count_torch_params
from floodvqa.schema import VQASample
from floodvqa.utils import atomic_torch_save, load_resume_checkpoint


from PIL import Image
from tqdm.auto import tqdm


def _resize_to_target(img: Image.Image, img_size: int) -> Image.Image:
    """Enforce uniform image resolution across ALL models for fair benchmarking (default 224x224)."""
    if img.size != (img_size, img_size):
        return img.resize((img_size, img_size), Image.BICUBIC)
    return img


def _format_concise_prompt(sample: VQASample) -> str:
    """Short, deterministic instruction yielding parseable answers for exact-match & counting."""
    if sample.is_counting:
        return f"{sample.question}\nReply with only a single non-negative integer."
    if sample.category in {"yes_no", "sky_presence", "risk_assessment"}:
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
    """ViLT-B/32 VQA model (supports zero-shot and supervised fine-tuning on T4)."""

    def __init__(self, model_name: str, preset: Dict[str, Any], cfg, device: str):
        super().__init__(model_name, preset, cfg, device)
        self.processor = None
        self.model = None
        self.img_size = int(preset.get("img_size", 224))
        self.adapt_head_to_vocab = bool(preset.get("adapt_head_to_vocab", True))
        self.id2label: Dict[int, str] = {}
        self._logged_input_shape = False

    def _ensure_loaded(self):
        if self.model is not None:
            return
        from transformers import ViltForQuestionAnswering, ViltProcessor

        mid = self.preset["hf_model_id"]
        self.processor = ViltProcessor.from_pretrained(mid)
        if hasattr(self.processor, "image_processor") and hasattr(self.processor.image_processor, "do_resize"):
            self.processor.image_processor.do_resize = False
        self.model = ViltForQuestionAnswering.from_pretrained(mid).to(self.device)
        self.id2label = {int(k): str(v) for k, v in self.model.config.id2label.items()}

    def _adapt_classifier_head(self, train_samples: List[VQASample]) -> int:
        """Replace ViLT's final linear layer with target-dataset vocab (warm-starting overlapping VQA-v2 rows)."""
        assert self.model is not None
        vocab = sorted({s.answer for s in train_samples})
        if not vocab:
            vocab = ["yes", "no"]
        old_label2id = {v.lower(): k for k, v in self.id2label.items()}
        old_head = self.model.classifier[-1]
        in_features = int(old_head.in_features)
        new_head = torch.nn.Linear(in_features, len(vocab)).to(self.device)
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
        print(
            f"[ViLT] Adapted classifier head to {len(vocab)} target answers "
            f"(warm-started {copied} overlapping VQA-v2 rows; ZERO train samples dropped).",
            flush=True,
        )
        return len(vocab)

    def fit(self, train_samples: List[VQASample], val_samples: List[VQASample]) -> Dict[str, Any]:
        self._ensure_loaded()
        assert self.model is not None and self.processor is not None

        if self.adapt_head_to_vocab:
            self._adapt_classifier_head(train_samples)
            trainable = list(train_samples)
            use_ce = True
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
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=min(self.cfg.lr, 5e-5), weight_decay=self.cfg.weight_decay)
        bs = max(2, min(self.cfg.batch_size, 16))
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
            self.model.train()
            rng = list(range(len(trainable)))
            import random

            random.Random(self.cfg.seed + ep).shuffle(rng)
            total_loss = 0.0
            steps = 0
            pbar = tqdm(range(0, len(rng), bs), desc=f"[{self.model_name}] Ep {ep}/{self.cfg.epochs}", leave=False)
            for start in pbar:
                batch_s = [trainable[i] for i in rng[start : start + bs]]
                imgs = [_resize_to_target(s.load_image(), self.img_size) for s in batch_s]
                qs = [s.question for s in batch_s]
                enc = self.processor(imgs, qs, return_tensors="pt", padding=True, truncation=True).to(self.device)
                if not self._logged_input_shape and "pixel_values" in enc:
                    print(f"[{self.model_name}] Verified runtime pixel_values shape: {tuple(enc['pixel_values'].shape)}", flush=True)
                    self._logged_input_shape = True
                optimizer.zero_grad(set_to_none=True)
                if use_ce:
                    logits = self.model(**enc).logits
                    target_idx = torch.tensor([label2id[s.answer.lower()] for s in batch_s], dtype=torch.long, device=self.device)
                    loss = F.cross_entropy(logits, target_idx)
                else:
                    targets = torch.zeros((len(batch_s), len(self.id2label)), device=self.device)
                    for bi, s in enumerate(batch_s):
                        targets[bi, label2id[s.answer.lower()]] = 1.0
                    loss = self.model(**enc, labels=targets).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                optimizer.step()
                total_loss += float(loss.detach().cpu())
                steps += 1
                pbar.set_postfix(loss=f"{total_loss / steps:.4f}")
            ep_info: Dict[str, Any] = {"epoch": ep, "train_loss": round(total_loss / max(1, steps), 5)}
            if val_samples:
                vp = self.predict(val_samples)
                vacc = sum(1 for p in vp if p.correct) / max(1, len(vp))
                ep_info["val_acc"] = round(vacc, 5)
                if vacc >= best_acc:
                    best_acc = vacc
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            history.append(ep_info)
            if self.cfg.resume_training and self.cfg.resume_dir:
                from pathlib import Path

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
        return {"trained": True, "epochs": self.cfg.epochs, "resumed_from_epoch": resumed_from, "best_val_acc": best_acc, "history": history}

    @torch.no_grad()
    def predict(self, samples: List[VQASample]) -> List[Prediction]:
        self._ensure_loaded()
        assert self.model is not None and self.processor is not None
        self.model.eval()
        preds: List[Prediction] = []
        it = tqdm(samples, desc=f"[{self.model_name}] Eval", leave=False) if len(samples) >= 8 else samples
        for s in it:
            t_io0 = time.perf_counter()
            img = _resize_to_target(s.load_image(), self.img_size)
            t0 = time.perf_counter()
            enc = self.processor(img, s.question, return_tensors="pt", truncation=True).to(self.device)
            if not self._logged_input_shape and "pixel_values" in enc:
                print(f"[{self.model_name}] Verified runtime pixel_values shape: {tuple(enc['pixel_values'].shape)}", flush=True)
                self._logged_input_shape = True
            t1 = time.perf_counter()
            logits = self.model(**enc).logits
            probs = F.softmax(logits[0].float(), dim=-1)
            conf, idx = probs.max(dim=-1)
            raw = self.id2label.get(int(idx.item()), "")
            t2 = time.perf_counter()
            preds.append(
                make_prediction(
                    s,
                    raw_prediction=raw,
                    confidence=float(conf.item()),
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
        from pathlib import Path
        from floodvqa.utils import ensure_dir

        out = ensure_dir(Path(ckpt_dir))
        self.model.save_pretrained(str(out))
        if self.processor is not None:
            self.processor.save_pretrained(str(out))

    def load_checkpoint(self, ckpt_dir: str) -> None:
        from pathlib import Path
        from peft import PeftModel
        from transformers import ViltForQuestionAnswering, ViltProcessor

        p = Path(ckpt_dir)
        if (p / "adapter_config.json").exists():
            self._ensure_loaded()
            self.model = PeftModel.from_pretrained(self.model, str(p))
        elif (p / "config.json").exists():
            self.processor = ViltProcessor.from_pretrained(str(p))
            if hasattr(self.processor, "image_processor") and hasattr(self.processor.image_processor, "do_resize"):
                self.processor.image_processor.do_resize = False
            self.model = ViltForQuestionAnswering.from_pretrained(str(p)).to(self.device)
            self.id2label = {int(k): str(v) for k, v in self.model.config.id2label.items()}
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
        lcfg = LoraConfig(
            r=self.cfg.lora_r,
            lora_alpha=self.cfg.lora_alpha,
            lora_dropout=self.cfg.lora_dropout,
            target_modules=self.preset.get("lora_target_modules", ["q_proj", "v_proj"]),
            bias="none",
            task_type="CAUSAL_LM",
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
        import random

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

        # Deterministic fixed validation slice for checkpoint selection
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
                # Normalize final partial accumulation window accurately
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
                from pathlib import Path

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
            "history": history,
        }

    @torch.no_grad()
    def predict(self, samples: List[VQASample]) -> List[Prediction]:
        self._ensure_loaded()
        assert self.model is not None
        self.model.eval()
        if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = True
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
        from pathlib import Path
        from floodvqa.utils import ensure_dir

        out = ensure_dir(Path(ckpt_dir))
        self.model.save_pretrained(str(out))
        if self.processor is not None:
            self.processor.save_pretrained(str(out))

    def load_checkpoint(self, ckpt_dir: str) -> None:
        from pathlib import Path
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
    """Salesforce BLIP-2 (OPT-2.7B) adapter matching AIFloodSense baseline."""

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

    def _prepare_infer_inputs(self, sample: VQASample) -> Dict[str, Any]:
        prompt = f"Question: {_format_concise_prompt(sample)} Answer:"
        inputs = self.processor(images=_resize_to_target(sample.load_image(), self.img_size), text=prompt, return_tensors="pt")
        return self._move_inputs(inputs)

    def _prepare_train_inputs(self, sample: VQASample) -> Dict[str, Any]:
        prompt = f"Question: {_format_concise_prompt(sample)} Answer:"
        full_text = f"{prompt} {sample.answer}"
        inputs = self.processor(images=_resize_to_target(sample.load_image(), self.img_size), text=full_text, return_tensors="pt")
        p_ids = self.processor.tokenizer(prompt, return_tensors="pt")["input_ids"]
        labels = inputs["input_ids"].clone()
        labels[:, : min(labels.shape[1], p_ids.shape[1])] = -100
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
        labels[:, : min(labels.shape[1], p_inputs["input_ids"].shape[1])] = -100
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
        labels[:, : min(labels.shape[1], p_inputs["input_ids"].shape[1])] = -100
        inputs["labels"] = labels
        return self._move_inputs(inputs)
