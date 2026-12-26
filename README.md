# Efficient VQA for Flood Disaster Assessment (`efficient_vqa_flood`)

Modular, **A\*/Q1-ready Edge VQA benchmark framework** for **FloodNet-VQA** and **AIFloodSense-VQA** — designed to run end-to-end on **Google Colab T4 (16 GB VRAM)** and let you plug in a new proposed method in **one file**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/doantrongthai/efficient_vqa_flood/blob/main/notebooks/Efficient_VQA_Flood_Colab_T4.ipynb)
[![CI](https://github.com/doantrongthai/efficient_vqa_flood/actions/workflows/ci.yml/badge.svg)](https://github.com/doantrongthai/efficient_vqa_flood/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Key Features

- **One-cell switchboard** (Colab Notebook Cell 1): change `DATASET_NAME`, `MODEL_NAME`, `RUN_MODE` (`zero_shot` / `train_and_eval`), optional `EVAL_DATASET_NAME` (cross-dataset!), or `USE_CV=True` (5-fold CV for AIFloodSense) → **Run All**.
- **2 clean datasets** (`DATASET_NAME`):
  - `floodnet`: **FloodNet-VQA** — verified **1:1 exact match** with the official [BinaLab/FloodNet-VQA](https://github.com/BinaLab/FloodNet-VQA) Dropbox release (`data.zip`, 68.9 MB): **2,188 images** (`1,364 / 413 / 411`), **9,537 QA pairs** (`train: 5,898`, `val: 1,806`, `test: 1,833`), all **7 question types**, **224×224 RGB** (`Original_Image_Final_Reshape`). *(Pass `LOCAL_DATASET_DIR` if you prefer loading the extracted BinaLab Dropbox folder directly.)*
  - `aifloodsense`: **AIFloodSense-VQA** — auto-downloads from [official Google Drive](https://sites.google.com/site/costaspanagiotakis/research/aifloodsense) (`gdown`) or Kaggle (`cpanag/aifloodsense`) fallback with schema auto-discovery.
- **Cross-dataset alignment** on the 3 shared semantic tasks: `total_buildings`, `flooded_buildings`, `is_flooded`.
- **Edge-ready model zoo** (`configs/models.yaml`, all standardized to **224×224** input):
  - Tier 1 Sanity: `majority_class`
  - **Official Vendored Published Baselines** (verbatim from official repos — see [`THIRD_PARTY_NOTICES.md`](src/floodvqa/third_party/THIRD_PARTY_NOTICES.md)):
    - `sahilkhose/floodnet_vqa@baff897cb12a` (Apache-2.0): `kane2022_cnx_mul`, `kane2022_r50_mul`, `kane2022_cnx_cat`, `kane2022_cnx_attn`
    - `MILVLG/openvqa@f8f9966f202d` (Apache-2.0/MIT): `mfb_coatt_official`, `mfh_coatt_official`
    - *(Verified NO public official code released for SAM-VQA, DiViNeCaps, DeVANet, ZeShot-VQA, ThiFAN-VQA — cite published numbers separately with `*`, never re-implemented.)*
  - **Tier 2 Ultra-Light BiLSTM (< 5M params, ONNX/MCU friendly!)**: `tiny_cnn_bilstm_scratch` (100% from scratch), `mobilenetv3_bilstm`, **`mobilenetv3_bilstm_evkd`** (Evidence + Logic Consistency + Confidence + External/EMA KD)
  - Tier 3 Lightweight Non-LLM: `convnext_tiny_distilbert_mul`, `resnet50_roberta_mul`, `mobilenetv4_minilm_mul`, `fastvit_minilm_mul`
  - Tier 4 Classic & Edge VLMs (T4 4-bit QLoRA/LoRA): `vilt_b32`, `blip2_opt_2_7b`, `smolvlm_500m`, `smolvlm_2b`, `qwen2_vl_2b`, `qwen2_5_vl_3b`
  - Tier 5 Heavy Ref: `qwen2_5_vl_7b`
  - **Plug-in Proposed Method**: `proposed_edge_vqa` (`src/floodvqa/models/proposed_template.py`) — working Evidence-Guided Dual-Path skeleton!
- **A\*/Q1 Evaluation & Paper Exports** (saved automatically per run):
  - Overall Exact-Match Acc (with **image-clustered 95% bootstrap CI**)
  - Non-counting Acc, Precision/Recall/F1 (**macro & weighted**)
  - Counting Exact-Match, **±1 Acc, RMSE, MAE, MedianAE, sMAPE, Count Bias**, Parse-Fail Rate
  - **Cross-Question Logic Consistency Rate** (`flooded_buildings ≤ total_buildings`; `is_flooded = no ⇒ flooded_buildings = 0`)
  - **Calibration & Edge Safety**: `ECE (15-bin)`, `Brier Score`, `AURC` (Risk–Coverage)
  - **Edge Profiling (`batch_size=1`)**: Params (total/trainable), model weight MB, Latency (`mean/p50/p95/p99` + preprocess/encode/decode breakdown), Throughput (`q/s`), Peak VRAM/RAM, GPU Energy (`mJ/query` via `pynvml`)
  - **Statistical Tests**: Exact **McNemar's test** & **Paired Bootstrap** vs reference baseline
  - **Ready-to-paste outputs**: `summary.json`, `predictions.jsonl`, `metrics_*.csv`, `efficiency.csv`, **`table_per_category.tex`**, **`master_comparison.tex`**, `report.md`, and **300 DPI PNG+PDF figures** (category CI bars, counting scatter/error histogram, confusion matrix, reliability & risk-coverage, Edge Pareto front).

---

## Quickstart (CLI)

```bash
pip install -r requirements.txt

# 1. Sanity baseline on FloodNet-VQA (auto-download, 334 MB)
python scripts/run_benchmark.py --dataset floodnet --model majority_class --mode zero_shot

# 2. Fast Edge non-LLM baseline (Kane & Khose style)
python scripts/run_benchmark.py --dataset floodnet --model convnext_tiny_distilbert_mul --epochs 5 --batch-size 32

# 3. Edge VLM zero-shot / LoRA on Colab T4
python scripts/run_benchmark.py --dataset floodnet --model qwen2_vl_2b --mode zero_shot --max-eval 500

# 4. AIFloodSense with 5-fold CV (recommended due to 43-image test set!)
python scripts/run_benchmark.py --dataset aifloodsense --model convnext_tiny_distilbert_mul --use-cv --n-folds 5

# 5. Cross-dataset evaluation (shared 3 tasks: total_buildings, flooded_buildings, is_flooded)
python scripts/run_benchmark.py --dataset floodnet --eval-dataset aifloodsense --model proposed_edge_vqa

# 6. Aggregate all runs -> Master LaTeX table + Pareto front plot
python scripts/aggregate_results.py --outputs-dir ./outputs --dataset-filter floodnet
```

---

## How to Add Your Proposed Method (in 1 File)

1. Copy `src/floodvqa/models/proposed_template.py` → `src/floodvqa/models/my_method.py` (or edit `proposed_template.py` directly).
2. Implement `fit()`, `predict()`, `parameter_summary()`, and optionally `profile_single()`, decorated with `@register_model("my_method")`.
3. Import it in `src/floodvqa/models/__init__.py` and add a preset entry in `configs/models.yaml`.
4. Set `MODEL_NAME = "my_method"` in Colab Cell 1 and hit **Run All** — every metric, CI, LaTeX table, Pareto plot, and significance test runs automatically.

---

## Important Dataset Caveats for Paper Writing

1. **`floodnet`** (`ljx620/FloodNet-VQA`) was **verified sample-for-sample against the official `BinaLab/FloodNet-VQA` Dropbox release (`data.zip`)**: both have **2,188 images** (`1,364 / 413 / 411`), **9,537 QA pairs** (`5,898 / 1,806 / 1,833`), 7 question types, and **224×224 RGB** (`Original_Image_Final_Reshape`). Note that the SAM-VQA paper text mentions 10,480 QA / 2,348 images, whereas the publicly released official archive contains 9,537 QA / 2,188 images — report the exact released split count when benchmarking.
2. **AIFloodSense** has **43 test images** in the official VQA split (~2.3% swing per image). Always report **5-fold CV on the 294 images** (or multi-seed + 95% bootstrap CI) alongside the official split.
3. **Cross-dataset** only compares the 3 overlapping semantic tasks (`total_buildings`, `flooded_buildings`, `is_flooded`).

---

## A*/Q1 Reproducibility Checklist

- [x] **Packaging & CI**: `pyproject.toml` (`pip install -e .`), `CITATION.cff`, MIT `LICENSE`, GitHub Actions CI (`pytest` on Python 3.10 & 3.12).
- [x] **Determinism & Seeds**: `set_seed(..., deterministic=...)`, seeded PyTorch `DataLoader` generator, `--seeds 42 43 44` multi-seed mean ± std loop.
- [x] **Run Snapshots**: Every run saves `config.yaml`, `env_freeze.txt` (`pip freeze`), `dataset_report.json` (image-level leakage audit!), `hardware.json` (GPU, CUDA, PyTorch, git commit), `predictions.jsonl`, and optional `--save-ckpt` / `--ckpt-path`.
- [x] **Statistical Rigor**: Image-clustered 95% bootstrap CIs, exact **McNemar's test**, **paired bootstrap p-values**, and image-disjoint **5-fold CV** (`--use-cv --n-folds 5`) for AIFloodSense's 43-image test split.
- [x] **Edge Deployment Profiling**: `batch_size=1` warmup + timed breakdown (`preprocess`, `encode`, `head/decode`), `p50/p95/p99` latency, throughput, Peak VRAM/RSS, best-effort FLOPs (`FlopCounterMode`), and GPU energy (`mJ/query` via `pynvml`).
- [x] **Trustworthiness & Consistency**: Cross-question logic consistency rate (`flooded_buildings <= total_buildings`, `is_flooded=no => flooded_buildings=0`), 15-bin `ECE`, `Brier`, and `AURC` (risk–coverage).
- [x] **Publication Artifacts**: Auto-exported LaTeX `booktabs` tables (`table_per_category.tex`, `master_comparison.tex` with `\textbf{}` best highlighting) + 300 DPI PNG/PDF figures (including training curve & Pareto front).
- [ ] **Manual Verification Needed Before Paper Submission**: Run live end-to-end training/eval on Colab T4 (and verify AIFloodSense downloaded split matches 294 images: 251/43), tune baseline hyperparameters fairly on `val`, disclose precision (`FP16` vs `NF4 4-bit`) & input resolution per model, and re-time Edge latency on the exact target hardware (`batch_size=1`).

---

## Tests

```bash
pytest -q
```

---

## Citations

```bibtex
@article{rahnemoonfar2021floodnet,
  title   = {FloodNet: A High Resolution Aerial Imagery Dataset for Post Flood Scene Understanding},
  author  = {Rahnemoonfar, Maryam and Chowdhury, Tashnim and Sarkar, Argho and Varshney, Debvrat and Yari, Masoud and Murphy, Robin Roberson},
  journal = {IEEE Access},
  volume  = {9},
  pages   = {89644--89654},
  year    = {2021},
  doi     = {10.1109/ACCESS.2021.3090981}
}

@article{sarkar2023samvqa,
  title   = {SAM-VQA: Supervised Attention-Based Visual Question Answering Model for Post-Disaster Damage Assessment on Remote Sensing Imagery},
  author  = {Sarkar, Argho and Chowdhury, Tashnim and Murphy, Robin Roberson and Gangopadhyay, Aryya and Rahnemoonfar, Maryam},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  volume  = {61},
  pages   = {1--16},
  year    = {2023},
  doi     = {10.1109/TGRS.2023.3276293}
}

@article{simantiris2026aifloodsense,
  title   = {AIFloodSense: A Global Aerial Imagery Dataset for Semantic Segmentation and Understanding of Flooded Environments},
  author  = {Simantiris, Georgios and Bacharidis, Konstantinos and Papanikolaou, Apostolos and Giannakakis, Petros and Panagiotakis, Costas},
  journal = {Remote Sensing},
  volume  = {18},
  number  = {6},
  pages   = {938},
  year    = {2026},
  doi     = {10.3390/rs18060938}
}

@article{kane2022efficient,
  title   = {An Efficient Modern Baseline for FloodNet VQA},
  author  = {Kane, Aditya and Khose, Sahil},
  journal = {arXiv preprint arXiv:2205.15025},
  year    = {2022}
}
```
