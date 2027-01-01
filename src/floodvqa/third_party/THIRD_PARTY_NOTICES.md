# Third-Party Official Baseline Sources

This repository strictly audits and adapts baselines from **official public GitHub source code and primary paper specifications** rather than re-implementing custom proxy baselines.

## Vendored Official Code

### 1. `kane2022_floodnet_vqa.py` & `kane2022_vilt`
- **Paper**: Aditya Kane & Sahil Khose, *"An Efficient Modern Baseline for FloodNet VQA"*, ICML Workshop 2022 ([arXiv:2205.15025](https://arxiv.org/abs/2205.15025))
- **Official Repo**: https://github.com/sahilkhose/floodnet_vqa
- **Pinned Commit**: `baff897cb12a`
- **License**: Apache License 2.0
- **Source Files**:
  - `Floodnet_simple_combination.ipynb` (Cells 19, 20, 22, 25) + `Floodnet_inference.ipynb` (Cells 8, 13): vendored in `kane2022_floodnet_vqa.py` and wrapped by `Kane2022OfficialModel` (`official_baselines.py`). Frozen FP32 `timm` (`convnext_large.fb_in22k_ft_in1k` 1536-d or `resnet50` 2048-d) with exact `ToTensor() -> Resize([224, 224], antialias=False) -> Normalize` + frozen FP32 `roberta-large` `pooler_output` (`outputs[1]`, 1024-d), trained with `Adam(lr=3e-4)`, `CrossEntropyLoss()`, `batch_size=128`, `100` epochs. Layer definitions, `Dropout(0.2)`, no hidden ReLU in `linstack`, and `VQAModelAttention` 2D `(B, embed_dim)` `MultiheadAttention(batch_first=False)` are preserved verbatim.
  - `Floodnet_vilt.ipynb` (Cells 7, 12, 23): reproduced verbatim via preset `kane2022_vilt` (`hf_vlm.py`): `dandelin/vilt-b32-finetuned-vqa` with `LayerNorm(3129, eps=1e-5) -> GELU -> Linear(3129, num_classes)` appended to `model.classifier`, frozen ViLT backbone (`requires_grad=False`) except `model.classifier`, `512x512` input, `max_length=40, padding='max_length'`, `batch_size=1`, `AdamW(lr=5e-5)`, `CrossEntropyLoss()`, `5` epochs (using clean PIL `512x512` resize by default to avoid Cell 7's `ToTensor()` double-rescaling artifact; toggleable via `reproduce_totensor_bug: true`).
  - *Dataset split note*: Kane & Khose (2022) split FloodNet V1.0 `Training Question.json` 80/20 by question (with image overlap across train/val, 5 categories, 56 classes), whereas our benchmark evaluates on official image-disjoint FloodNet-VQA V2.0 (`9,537` QA, 7 categories).

### 2. `openvqa_mfb/` (`fc.py`, `mfb.py`, `net.py`)
- **Paper**: Zhou Yu et al., *"Multi-modal Factorized Bilinear Pooling with Co-Attention Learning for Visual Question Answering (MFB)"*, ICCV 2017 ([arXiv:1708.01471](https://arxiv.org/abs/1708.01471)) and *"Beyond Bilinear (MFH)"*, IEEE TNNLS 2018
- **Official Repo**: https://github.com/MILVLG/openvqa (official PyTorch successor designated inside `yuzcccc/vqa-mfb/README.md`)
- **Pinned Commit**: `f8f9966f202d`
- **License**: Apache License 2.0 / MIT notice preserved in original file headers
- **Source Files**: `openvqa/ops/fc.py`, `openvqa/models/mfb/{mfb.py,net.py,model_cfgs.py}`, `configs/vqa/{mfb.yml,mfh.yml}`, `openvqa/utils/optim.py`, `openvqa/datasets/vqa/vqa_loader.py`
- **Exact Upstream Alignment**:
  - Core `Net`, `CoAtt`, `MFB`, `QAtt`, `IAtt`, `MLP` tensor operations are 100% identical to upstream.
  - Wrapper `OpenVQAMFBOfficialModel` matches upstream `mfb.yml` / `mfh.yml`: `LR_BASE = 7e-4`, `Adam(betas=(0.9, 0.99), eps=1e-9)`, `CrossEntropyLoss(reduction="sum")`, `WarmupOptimizer` (`WARMUP_EPOCH = 3` quarter-steps), step LR decay (`LR_DECAY_R = 0.5` at `[6, 12]` for MFB; `0.25` at `[10, 12]` for MFH at 13 epochs, scaled proportionally when `epochs != 13`), `GRAD_NORM_CLIP = -1` (no grad clip), and upstream punctuation-stripped `max_token = 14` question tokenizer.
  - Documented domain adaptation: since FloodNet / AIFloodSense / RescueNet have no Faster-RCNN object proposals, frozen FP32 `resnet50` `7x7` spatial grid features `(N, 49, 2048)` replace `FRCN_FEAT_SIZE=(100, 2048)` with `USE_GLOVE=False`.

### 3. Official Pretrained VLM Baselines (`transformers` + `peft`)
- **ViLT (`vilt_b32`)**:
  - On **AIFloodSense** (Simantiris et al. 2026, `arXiv:2512.17432` Sec 4.3, p. 14): exact `dandelin/vilt-b32-mlm` initialization, native `ViltProcessor` pipeline (`do_resize=True`, shorter-edge 384), `effective_batch_size = 72` (`batch_size=18, grad_accum_steps=4`), `lr = 5e-6`, `60` epochs, native `ViltForQuestionAnswering` BCE loss (`val_ratio_if_missing=0.0` on official split so all 251 train images = 1,255 QA are trained on).
  - On **FloodNet / RescueNet**: end-to-end `dandelin/vilt-b32-finetuned-vqa` with target-vocab head adaptation.
- **BLIP-2 OPT-2.7B (`blip2_opt_2_7b`)**:
  - Matches Simantiris et al. 2026 (`arXiv:2512.17432` Sec 4.3, p. 14): `Salesforce/blip2-opt-2.7b` in FP16 (`load_in_4bit: false`), frozen vision encoder, **rank-8 LoRA (`r=8, alpha=16, dropout=0.05`)** on `["q_proj", "v_proj"]` of OPT, `lr = 1e-4`, `15` epochs on AIFloodSense, full 32-`<image>`-token prompt label masking + `</s>` EOS supervision.
- **SmolVLM** (`HuggingFaceTB/SmolVLM-500M-Instruct`, `HuggingFaceTB/SmolVLM-Instruct`) — Edge VLM baseline.
- **Qwen2-VL / Qwen2.5-VL** (`Qwen/Qwen2-VL-2B-Instruct`, `Qwen/Qwen2.5-VL-3B-Instruct`, `Qwen/Qwen2.5-VL-7B-Instruct`) — Modern Edge/Foundation VLM baseline (overlapping ZeShot-VQA / ThiFAN-VQA).

## Papers With NO Public Official Source Code (Verified — Cite Published Numbers With `*`)
- **SAM-VQA** (Sarkar et al., *IEEE TGRS* 2023) & **RescueNet-VQA baselines** (Sarkar & Rahnemoonfar, *IGARSS* 2023): `BinaLab/FloodNet-VQA` and `BinaLab/RescueNet-VQA-Dataset` host dataset links only (no model code).
- **TinyVQA** (Bhattacharya et al., *CVPRW EarthVision* 2024, `arXiv:2404.03574`): no public GitHub repo released; cite `79.5%` FloodNet accuracy directly.
- **DiViNeCaps** (*IEEE ICCP* 2024), **DeVANet** (*TechRxiv / IEEE JSTARS*), **ZeShot-VQA** (*IGARSS* 2025, `arXiv:2506.00238`), **ThiFAN-VQA** (`arXiv:2511.19557`): no public model code released.
