# Third-Party Official Baseline Sources

This repository strictly adapts baselines from **official public source code** rather than re-implementing them from scratch.

## Vendored Official Code

### 1. `kane2022_floodnet_vqa.py`
- **Paper**: Aditya Kane & Sahil Khose, *"An Efficient Modern Baseline for FloodNet VQA"*, ICML Workshop 2022 ([arXiv:2205.15025](https://arxiv.org/abs/2205.15025))
- **Official Repo**: https://github.com/sahilkhose/floodnet_vqa
- **Pinned Commit**: `baff897cb12a`
- **License**: Apache License 2.0
- **Source Files**: `Floodnet_simple_combination.ipynb` (Cells 19, 20, 22, 25)
- **Minimal Diff**: Parameterized `img_dim`, `txt_dim`, and `num_classes` (defaulting to original `1536`, `1024`, `56`) and removed embedded notebook `.fit()`/`.evaluate()`. Layer definitions, dropouts, and forward pass are identical to upstream (including `VQAModelAttention` passing 2D `(B, embed_dim)` into `nn.MultiheadAttention(batch_first=False)`). In `official_baselines.py`, features come from frozen `timm` (`convnext_large.fb_in22k_ft_in1k` or `resnet50`) at `224x224` and frozen `roberta-large` `pooler_output`.

### 2. `openvqa_mfb/` (`fc.py`, `mfb.py`, `net.py`)
- **Paper**: Zhou Yu et al., *"Multi-modal Factorized Bilinear Pooling with Co-Attention Learning for Visual Question Answering (MFB)"*, ICCV 2017 ([arXiv:1708.01471](https://arxiv.org/abs/1708.01471)) and *"Beyond Bilinear (MFH)"*
- **Official Repo**: https://github.com/MILVLG/openvqa (explicitly designated official PyTorch successor inside deprecated `yuzcccc/vqa-mfb/README.md`)
- **Pinned Commit**: `f8f9966f202d`
- **License**: Apache License 2.0 (repo license) / MIT notice preserved in original file headers
- **Source Files**: `openvqa/ops/fc.py`, `openvqa/models/mfb/mfb.py`, `openvqa/models/mfb/net.py`
- **Minimal Diff**: Relative import `from .fc import MLP` in `mfb.py`, and direct `(img_feat, ques_ix)` input in `net.py` bypassing OpenVQA's dataset-specific `Adapter` class (exact same tensor contract `(N, C, FRCN_FEAT_SIZE)` and `(N, T)`). Because FloodNet-VQA has no Faster-RCNN bbox features or GloVe alignment, `official_baselines.py` feeds frozen `resnet50` `7x7` spatial grid features `(N, 49, 2048)` with `USE_GLOVE=False` (scratch word embeddings) and runs `Net` in FP32 to prevent FP16 `sqrt(0)` NaN gradients in signed-sqrt pooling.

### 3. Official Pretrained Foundation/VLM Baselines (loaded directly from `transformers`)
- **ViLT** (`dandelin/vilt-b32-finetuned-vqa`) — FloodNet (Kane & Khose 2022) & AIFloodSense (Simantiris et al. 2026). *Note*: `vilt_b32` in `hf_vlm.py` fine-tunes the standard HuggingFace `ViltForQuestionAnswering` 3,129-class head (skipping out-of-vocab FloodNet answers); it does not vendor `Floodnet_vilt.ipynb`.
- **BLIP-2 OPT-2.7B** (`Salesforce/blip2-opt-2.7b`) — AIFloodSense (Simantiris et al. 2026)
- **SmolVLM** (`HuggingFaceTB/SmolVLM-500M-Instruct`, `SmolVLM-Instruct`) — Edge VLM baseline
- **Qwen2-VL / Qwen2.5-VL** (`Qwen/Qwen2-VL-2B-Instruct`, `Qwen2.5-VL-3B-Instruct`, `Qwen2.5-VL-7B-Instruct`) — ZeShot-VQA comparison & Edge VLM baseline

## Papers With NO Public Official Source Code (Verified — NOT Re-implemented)
- **SAM-VQA** (Sarkar et al., *IEEE TGRS* 2023): `BinaLab/FloodNet-VQA` hosts only dataset link + `README.md` + `floodnet.png` (no model code). Cite published numbers separately in tables with `*`.
- **DiViNeCaps** (Blaga & Nedevschi, *IEEE ICCP* 2024) & **DeVANet** (*TechRxiv / IEEE JSTARS*): no public GitHub code released.
- **ZeShot-VQA** (Karimi & Rahnemoonfar, *IGARSS* 2025, `arXiv:2506.00238`) & **ThiFAN-VQA** (`arXiv:2511.19557`): no public model code released (`simkarwin/ThiFAN-VQA` contains only `README.md` / `LICENSE`).
- **TMN-FloodNet-VQA** (`FujitsuResearch/TMN-FloodNet-VQA`): requires separate `Program_Generator` pre-parsed program matrices & legacy Track-2 layout; not vendored to avoid partial distortion.
