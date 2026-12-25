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
        self.id2label: Dict[int, str] = {}

    def _ensure_loaded(self):
        if self.model is not None:
            return
        from transformers import ViltForQuestionAnswering, ViltProcessor

        mid = self.preset["hf_model_id"]
        self.processor = ViltProcessor.from_pretrained(mid)
        if hasattr(self.processor, "image_processor"):
            self.processor.image_processor.do_resize = False
        self.model = ViltForQuestionAnswering.from_pretrained(mid).to(self.device)
        self.id2label = {int(k): str(v) for k, v in self.model.config.id2label.items()}

    def fit(self, train_samples: List[VQASample], val_samples: List[VQASample]) -> Dict[str, Any]:
        self._ensure_loaded()
        assert self.model is not None and self.processor is not None
        label2id = {v.lower(): k for k, v in self.id2label.items()}

        # Build soft label targets aligned with ViLT's 3129-class head
        trainable = [s for s in train_samples if s.answer.lower() in label2id]
        skipped = len(train_samples) - len(trainable)
        if skipped:
            print(f"[ViLT] Fine-tuning on {len(trainable)}/{len(train_samples)} samples ({skipped} answers outside ViLT vocab).")
        if not trainable:
            return {"trained": False, "epochs": 0, "history": []}

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=min(self.cfg.lr, 5e-5), weight_decay=self.cfg.weight_decay)
        bs = max(2, min(self.cfg.batch_size, 16))
        history: List[Dict[str, Any]] = []
        best_acc = -1.0
        best_state = None

        for ep in range(1, self.cfg.epochs + 1):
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
                targets = torch.zeros((len(batch_s), len(self.id2label)), device=self.device)
                for bi, s in enumerate(batch_s):
                    targets[bi, label2id[s.answer.lower()]] = 1.0
                optimizer.zero_grad(set_to_none=True)
                out = self.model(**enc, labels=targets)
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                optimizer.step()
                total_loss += float(out.loss.detach().cpu())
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
            print(f"[{self.model_name}] Epoch {ep}/{self.cfg.epochs} | {ep_info}", flush=True)

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.train_history = history
        return {"trained": True, "epochs": self.cfg.epochs, "best_val_acc": best_acc, "history": history}

    @torch.no_grad()
    def predict(self, samples: List[VQASample]) -> List[Prediction]:
        self._ensure_loaded()
        assert self.model is not None and self.processor is not None
        self.model.eval()
        preds: List[Prediction] = []
        it = tqdm(samples, desc=f"[{self.model_name}] Eval", leave=False) if len(samples) >= 8 else samples
        for s in it:
            t0 = time.perf_counter()
            enc = self.processor(_resize_to_target(s.load_image(), self.img_size), s.question, return_tensors="pt", truncation=True).to(self.device)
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

        self._ensure_loaded()
        p = Path(ckpt_dir)
        if (p / "adapter_config.json").exists():
            self.model = PeftModel.from_pretrained(self.model, str(p))
        else:
            raise NotImplementedError(f"Expected PEFT adapter checkpoint under {p}.")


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

    def fit(self, train_samples: List[VQASample], val_samples: List[VQASample]) -> Dict[str, Any]:
        self._ensure_loaded()
        self._maybe_attach_lora()
        assert self.model is not None
        if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False

        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        accum = max(1, self.cfg.grad_accum_steps)
        history: List[Dict[str, Any]] = []
        import random

        for ep in range(1, self.cfg.epochs + 1):
            t0 = time.perf_counter()
            self.model.train()
            order = list(range(len(train_samples)))
            random.Random(self.cfg.seed + ep).shuffle(order)
            running_loss = 0.0
            optimizer.zero_grad(set_to_none=True)

            pbar = tqdm(enumerate(order, start=1), total=len(order), desc=f"[{self.model_name}] Ep {ep}/{self.cfg.epochs}", leave=False)
            for step, idx in pbar:
                batch = self._prepare_train_inputs(train_samples[idx])
                out = self.model(**batch)
                loss = out.loss / accum
                loss.backward()
                running_loss += float(out.loss.detach().cpu())
                if step % accum == 0 or step == len(order):
                    torch.nn.utils.clip_grad_norm_(params, self.cfg.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                pbar.set_postfix(loss=f"{running_loss / step:.4f}")

            ep_info: Dict[str, Any] = {
                "epoch": ep,
                "train_loss": round(running_loss / max(1, len(order)), 5),
                "epoch_sec": round(time.perf_counter() - t0, 2),
            }
            if val_samples and ep == self.cfg.epochs:
                # Avoid slow autoregressive decoding every epoch on T4 unless small val
                vp = self.predict(val_samples[: min(len(val_samples), 150)])
                ep_info["val_acc_subset"] = round(sum(1 for p in vp if p.correct) / max(1, len(vp)), 5)
            history.append(ep_info)
            print(f"[{self.model_name}] Epoch {ep}/{self.cfg.epochs} | {ep_info}", flush=True)

        self.train_history = history
        return {"trained": True, "epochs": self.cfg.epochs, "history": history}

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

        self._ensure_loaded()
        p = Path(ckpt_dir)
        if (p / "adapter_config.json").exists():
            self.model = PeftModel.from_pretrained(self.model, str(p))
        else:
            raise NotImplementedError(f"Expected PEFT adapter checkpoint under {p}.")


@register_model("blip2")
class BLIP2Model(_GenerativeHFVLMBase):
    """Salesforce BLIP-2 (OPT-2.7B) adapter matching AIFloodSense baseline."""

    def _ensure_loaded(self):
        if self.model is not None:
            return
        from transformers import Blip2ForConditionalGeneration, Blip2Processor

        mid = self.preset["hf_model_id"]
        self.processor = Blip2Processor.from_pretrained(mid)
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
        if hasattr(self.processor, "image_processor") and hasattr(self.processor.image_processor, "do_image_splitting"):
            self.processor.image_processor.do_image_splitting = False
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
