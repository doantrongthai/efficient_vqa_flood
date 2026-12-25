"""Comprehensive end-to-end tests for efficient_vqa_flood (no network/GPU required)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from floodvqa.config import ExperimentConfig, get_dataset_presets, get_model_presets
from floodvqa.data.aifloodsense import load_aifloodsense
from floodvqa.data.floodnet import load_floodnet_local
from floodvqa.data.registry import DatasetBundle, build_integrity_report, make_kfold_bundles
from floodvqa.eval.metrics import (
    compute_all_metrics,
    compute_calibration_metrics,
    compute_consistency_metrics,
    compute_counting_metrics,
)
from floodvqa.eval.stats import aggregate_seed_summaries, bootstrap_ci, mcnemar_test, paired_bootstrap_test
from floodvqa.models.base import Prediction, build_model, list_registered_backends, make_prediction
from floodvqa.models.fusion_baseline import DualHeadFusionNet
from floodvqa.models.proposed_template import MicroEvidenceModule
from floodvqa.reporting import export_master_comparison, export_run_tables, generate_all_plots, plot_pareto_comparison
from floodvqa.runner import run_experiment
from floodvqa.schema import (
    CanonicalCategory,
    VQASample,
    filter_shared_subset,
    infer_shared_task,
    map_canonical_category,
    normalize_answer,
    parse_number,
)


def _make_dummy_image(path: Path, color=(120, 140, 160), size=(64, 64)) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path)
    return str(path)


def _build_synthetic_samples(tmp_path: Path) -> list[VQASample]:
    samples: list[VQASample] = []
    for i in range(12):
        img_id = f"img_{i:02d}.jpg"
        ip = _make_dummy_image(tmp_path / "imgs" / img_id, color=(i * 15 % 255, 100, 180))
        flooded = "yes" if i % 2 == 0 else "no"
        tot = i + 2
        fld = (i // 2) if flooded == "yes" else 0
        split = "train" if i < 6 else ("val" if i < 9 else "test")
        for j, (q, a, rt) in enumerate(
            [
                ("How many buildings are present in the image?", str(tot), "Simple_Counting"),
                ("How many buildings are flooded?", str(fld), "Complex_Counting"),
                ("Is the image flooded?", flooded, "Yes_No"),
                ("Does the image depict a rural or urban/peri-urban region?", "rural" if i % 3 == 0 else "urban/peri-urban", "environment_type"),
                ("Does the image contain visible sky?", "no" if i % 4 else "yes", "sky_presence"),
            ]
        ):
            cat = map_canonical_category(rt, q, a)
            ans_n, is_c, num = normalize_answer(a, cat, q)
            samples.append(
                VQASample(
                    sample_id=f"{split}_{i}_{j}",
                    dataset="synthetic",
                    split=split,
                    image_id=img_id,
                    question=q,
                    answer=ans_n,
                    raw_answer=a,
                    category=cat,
                    raw_question_type=rt,
                    shared_task=infer_shared_task(q, cat),
                    is_counting=is_c,
                    answer_num=num,
                    image_path=ip,
                )
            )
    return samples


def test_presets_and_registry():
    ds = get_dataset_presets()
    ms = get_model_presets()
    assert list(ds.keys()) == ["floodnet", "aifloodsense"]
    assert "majority_class" in ms
    assert "convnext_tiny_distilbert_mul" in ms
    assert "qwen2_vl_2b" in ms
    assert "proposed_edge_vqa" in ms
    backends = list_registered_backends()
    for b in ("majority", "fusion", "vilt", "blip2", "smolvlm", "qwen_vl", "proposed_template"):
        assert b in backends


def test_answer_and_number_normalization():
    assert parse_number("There are 7 flooded buildings.") == 7.0
    assert parse_number("three") == 3.0
    assert parse_number("4.0") == 4.0
    assert normalize_answer("Yes.", "yes_no", "Is the road flooded?") == ("yes", False, None)
    assert normalize_answer("non-flooded", "road_condition", "What is the condition?") == ("non flooded", False, None)
    assert normalize_answer("urban", "environment_type", "rural or urban?") == ("urban/peri-urban", False, None)
    assert normalize_answer("5", "simple_counting", "How many buildings?") == ("5", True, 5.0)


def test_shared_subset_alignment():
    s1 = VQASample(
        sample_id="1", dataset="fn", split="test", image_id="a.jpg",
        question="What is the overall condition of the given image?",
        answer="flooded", raw_answer="flooded",
        category=CanonicalCategory.IMAGE_CONDITION.value,
        shared_task=infer_shared_task("What is the overall condition of the given image?", CanonicalCategory.IMAGE_CONDITION.value),
    )
    s2 = VQASample(
        sample_id="2", dataset="fn", split="test", image_id="a.jpg",
        question="How many flooded buildings are in the image?",
        answer="3", raw_answer="3",
        category=CanonicalCategory.COMPLEX_COUNTING.value,
        is_counting=True, answer_num=3.0,
        shared_task=infer_shared_task("How many flooded buildings are in the image?", CanonicalCategory.COMPLEX_COUNTING.value),
    )
    s3 = VQASample(
        sample_id="3", dataset="fn", split="test", image_id="a.jpg",
        question="What is the condition of the road?",
        answer="non flooded", raw_answer="non flooded",
        category=CanonicalCategory.ROAD_CONDITION.value,
        shared_task=infer_shared_task("What is the condition of the road?", CanonicalCategory.ROAD_CONDITION.value),
    )
    shared = filter_shared_subset([s1, s2, s3])
    assert len(shared) == 2
    assert shared[0].shared_task == "is_flooded" and shared[0].answer == "yes"
    assert shared[1].shared_task == "flooded_buildings" and shared[1].answer == "3"


def test_metrics_consistency_calibration_and_stats(tmp_path: Path):
    samples = _build_synthetic_samples(tmp_path)
    test_s = [s for s in samples if s.split == "test"]
    preds_good = [
        make_prediction(s, s.answer, confidence=0.92, pred_num_override=s.answer_num)
        for s in test_s
    ]
    preds_bad = [
        make_prediction(
            s,
            "99" if s.shared_task == "flooded_buildings" else ("no" if s.shared_task == "is_flooded" else "wrong"),
            confidence=0.9,
            pred_num_override=99.0 if s.shared_task == "flooded_buildings" else (0.0 if s.is_counting else None),
        )
        for s in test_s
    ]

    mg = compute_all_metrics(preds_good)
    assert mg["overall_accuracy"] == 1.0
    assert mg["counting"]["rmse"] == 0.0
    assert mg["consistency"]["overall_consistency_rate"] == 1.0
    assert mg["calibration"]["aurc"] == 0.0

    mb = compute_all_metrics(preds_bad)
    assert mb["consistency"]["rule_flooded_le_total_rate"] == 0.0
    assert mb["consistency"]["rule_no_flood_zero_bldg_rate"] == 0.0

    ci = bootstrap_ci(preds_good, n_iters=100, seed=0)
    assert ci["ci_low"] == 1.0 and ci["ci_high"] == 1.0

    mc = mcnemar_test([p.to_dict() for p in preds_good], [p.to_dict() for p in preds_bad])
    assert mc["significant_0_05"] is True
    pb = paired_bootstrap_test([p.to_dict() for p in preds_good], [p.to_dict() for p in preds_bad], n_iters=200)
    assert pb["diff_a_minus_b"] == pytest.approx(13 / 15, abs=1e-5) and pb["significant_0_05"] is True

    agg = aggregate_seed_summaries([{"metrics": mg, "efficiency": {"latency_mean_ms": 10.0}}, {"metrics": mb, "efficiency": {"latency_mean_ms": 12.0}}])
    assert agg["overall_accuracy"]["mean"] == pytest.approx((1.0 + 2 / 15) / 2, abs=1e-5)


def test_aifloodsense_wide_and_floodnet_local_parsers(tmp_path: Path):
    # AIFloodSense wide CSV test
    aifs_dir = tmp_path / "aifs"
    img_dir = aifs_dir / "images"
    for i in range(6):
        _make_dummy_image(img_dir / f"flood_{i}.jpg")
    pd.DataFrame(
        [
            {"image": f"flood_{i}.jpg", "buildings": 10 + i, "flooded_buildings": i, "environment": "rural" if i % 2 == 0 else "urban/peri-urban", "sky": "yes", "flooded": "yes" if i > 0 else "no", "split": "train" if i < 4 else "test"}
            for i in range(6)
        ]
    ).to_csv(aifs_dir / "metadata.csv", index=False)

    splits = load_aifloodsense(cache_dir=tmp_path / "cache", local_dir=aifs_dir)
    assert len(splits["train"]) == 20  # 4 images x 5 questions
    assert len(splits["test"]) == 10   # 2 images x 5 questions

    # FloodNet local JSON (with missing test GT warning)
    fn_dir = tmp_path / "fn"
    _make_dummy_image(fn_dir / "train_image" / "img" / "1.JPG")
    _make_dummy_image(fn_dir / "test_image" / "img" / "2.JPG")
    (fn_dir / "train_image" / "ann").mkdir(parents=True)
    (fn_dir / "test_image" / "ann").mkdir(parents=True)
    (fn_dir / "train_image" / "ann" / "1.JPG.json").write_text(
        json.dumps({"tags": [{"value": "{'Question_ID': '0', 'Question': 'How many buildings?', 'Ground_Truth': '4', 'Question_Type': 'Simple_Counting'}"}]}),
        encoding="utf-8",
    )
    (fn_dir / "test_image" / "ann" / "2.JPG.json").write_text(
        json.dumps({"tags": [{"value": "{'Question_ID': '0', 'Question': 'How many buildings?', 'Question_Type': 'Simple_Counting'}"}]}),
        encoding="utf-8",
    )
    fn_splits = load_floodnet_local(fn_dir)
    assert len(fn_splits["train"]) == 1
    assert len(fn_splits["test"]) == 0  # missing GT safely skipped with warning


def test_kfold_and_integrity_report(tmp_path: Path):
    samples = _build_synthetic_samples(tmp_path)
    bundle = DatasetBundle(name="synthetic", splits={"train": samples, "val": [], "test": []})
    rep = build_integrity_report(bundle)
    assert rep["image_leakage"]["train_test_overlap"] == 0
    folds = make_kfold_bundles(bundle, n_folds=3, seed=42)
    assert len(folds) == 3
    for fb in folds:
        r = build_integrity_report(fb)
        assert r["image_leakage"]["train_test_overlap"] == 0
        assert r["image_leakage"]["train_val_overlap"] == 0
        assert r["image_leakage"]["val_test_overlap"] == 0


def test_micro_evidence_module_shapes():
    mod = MicroEvidenceModule(in_channels=16, mid_channels=8)
    x = torch.randn(2, 16, 7, 7)
    y = mod(x)
    assert y.shape == (2, 4, 7, 7)
    assert (y >= 0.0).all() and (y <= 1.0).all()


def test_end_to_end_runner_tables_and_plots(tmp_path: Path):
    # Create local AIFloodSense-format dataset & run majority_class end-to-end (incl. CV + tables + plots + master aggregation)
    aifs_dir = tmp_path / "aifs_e2e"
    img_dir = aifs_dir / "images"
    rows = []
    for i in range(15):
        _make_dummy_image(img_dir / f"f_{i}.jpg")
        rows.append(
            {
                "image": f"f_{i}.jpg",
                "buildings": 5 + (i % 6),
                "flooded_buildings": i % 3,
                "environment": "rural" if i % 2 == 0 else "urban/peri-urban",
                "sky": "yes" if i % 3 == 0 else "no",
                "flooded": "yes" if i % 3 != 0 else "no",
                "split": "train" if i < 10 else "test",
            }
        )
    pd.DataFrame(rows).to_csv(aifs_dir / "annotations.csv", index=False)

    cfg = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="majority_class",
        run_mode="zero_shot",
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "outputs"),
        data_root=str(tmp_path / "data"),
        bootstrap_iters=100,
        profile_warmup=1,
        profile_iters=5,
        save_plots=True,
    )
    summary = run_experiment(cfg)
    out_dir = tmp_path / "outputs" / cfg.resolved_exp_name()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "predictions.jsonl").exists()
    assert (out_dir / "metrics_overall.csv").exists()
    assert (out_dir / "metrics_per_category.csv").exists()
    assert (out_dir / "table_per_category.tex").exists()
    assert (out_dir / "report.md").exists()
    assert (out_dir / "fig_category_accuracy.png").exists()
    assert (out_dir / "fig_counting_scatter.pdf").exists()
    assert (out_dir / "config.yaml").exists()
    assert (out_dir / "env_freeze.txt").exists()

    # AIFloodSense wide CSV WITHOUT split column under Windows temp dir containing "test_"
    aifs_nosplit = tmp_path / "aifs_nosplit"
    _make_dummy_image(aifs_nosplit / "images" / "a.jpg")
    pd.DataFrame([{"image": "a.jpg", "buildings": 3, "flooded_buildings": 1, "environment": "rural", "sky": "no", "flooded": "yes"}]).to_csv(
        aifs_nosplit / "meta.csv", index=False
    )
    ns_splits = load_aifloodsense(cache_dir=tmp_path / "cache2", local_dir=aifs_nosplit)
    assert len(ns_splits["train"]) == 5 and len(ns_splits["test"]) == 0

    # Multi-seed smoke test
    cfg_ms = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="majority_class",
        run_mode="zero_shot",
        seeds=[1, 2],
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "outputs_ms"),
        data_root=str(tmp_path / "data"),
        bootstrap_iters=50,
        profile_warmup=1,
        profile_iters=3,
        save_plots=False,
        save_env_freeze=False,
    )
    ms_sum = run_experiment(cfg_ms)
    assert ms_sum["aggregate"]["n_runs"] == 2

    master = export_master_comparison([summary], tmp_path / "master")
    assert master["master_tex"].exists()
    pfigs = plot_pareto_comparison([summary], tmp_path / "master")
    assert len(pfigs) == 2

    # 3-fold CV smoke test
    cfg_cv = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="majority_class",
        run_mode="zero_shot",
        use_cv=True,
        n_folds=3,
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "outputs_cv"),
        data_root=str(tmp_path / "data"),
        bootstrap_iters=50,
        profile_warmup=1,
        profile_iters=3,
        save_plots=False,
    )
    cv_sum = run_experiment(cfg_cv)
    assert cv_sum["aggregate"]["n_runs"] == 3
    assert (tmp_path / "outputs_cv" / cfg_cv.resolved_exp_name() / "cv_summary.json").exists()


def test_ultra_light_bilstm_end_to_end_and_kd(tmp_path: Path):
    # Create tiny local AIFloodSense-format dataset
    aifs_dir = tmp_path / "aifs_ul"
    img_dir = aifs_dir / "images"
    rows = []
    for i in range(12):
        _make_dummy_image(img_dir / f"u_{i}.jpg", size=(224, 224))
        rows.append(
            {
                "image": f"u_{i}.jpg",
                "buildings": 4 + (i % 5),
                "flooded_buildings": i % 3,
                "environment": "rural" if i % 2 == 0 else "urban/peri-urban",
                "sky": "yes" if i % 3 == 0 else "no",
                "flooded": "yes" if i % 3 != 0 else "no",
                "split": "train" if i < 8 else "test",
            }
        )
    pd.DataFrame(rows).to_csv(aifs_dir / "meta.csv", index=False)

    # 1. TinyCNN + BiLSTM (100% scratch, save checkpoint!)
    cfg1 = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="tiny_cnn_bilstm_scratch",
        run_mode="train_and_eval",
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "out_ul"),
        data_root=str(tmp_path / "data_ul"),
        epochs=2,
        batch_size=8,
        eval_batch_size=8,
        bootstrap_iters=50,
        profile_warmup=1,
        profile_iters=2,
        save_checkpoint=True,
        save_plots=False,
        save_env_freeze=False,
        device="cpu",
    )
    s1 = run_experiment(cfg1)
    assert s1["efficiency"]["params_total_m"] < 5.0
    ckpt_dir = s1["train_info"]["checkpoint_dir"]
    teacher_preds = str(Path(tmp_path / "out_ul" / cfg1.resolved_exp_name() / "predictions.jsonl"))

    # 2. Reload checkpoint via eval_only!
    cfg1_eval = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="tiny_cnn_bilstm_scratch",
        run_mode="eval_only",
        checkpoint_path=ckpt_dir,
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "out_ul_eval"),
        data_root=str(tmp_path / "data_ul"),
        bootstrap_iters=50,
        profile_warmup=1,
        profile_iters=2,
        save_plots=False,
        save_env_freeze=False,
        device="cpu",
    )
    s1_eval = run_experiment(cfg1_eval)
    assert s1_eval["metrics"]["overall_accuracy"] == s1["metrics"]["overall_accuracy"]

    # 3. Evidence + Consistency + EMA self-KD (using tiny_cnn locally so CI needs no timm download)
    cfg_ema = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="mobilenetv3_bilstm_evkd",
        run_mode="train_and_eval",
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "out_ul"),
        data_root=str(tmp_path / "data_ul"),
        epochs=2,
        batch_size=8,
        eval_batch_size=8,
        bootstrap_iters=50,
        profile_warmup=1,
        profile_iters=2,
        save_plots=False,
        save_env_freeze=False,
        device="cpu",
        model_overrides={"vision_type": "tiny_cnn", "pretrained": False},
    )
    s_ema = run_experiment(cfg_ema)
    assert s_ema["train_info"]["kd_mode"] == "ema_self_kd"
    assert s_ema["efficiency"]["params_total_m"] < 5.0
    assert s_ema["metrics"]["consistency"]["rule_flooded_le_total_rate"] == 1.0

    # 4. Evidence + Consistency + External Teacher KD (using teacher predictions.jsonl)
    cfg_kd = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="mobilenetv3_bilstm_evkd",
        run_mode="train_and_eval",
        exp_name="evkd_external_test",
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "out_ul"),
        data_root=str(tmp_path / "data_ul"),
        epochs=2,
        batch_size=8,
        eval_batch_size=8,
        bootstrap_iters=50,
        profile_warmup=1,
        profile_iters=2,
        save_plots=False,
        save_env_freeze=False,
        device="cpu",
        model_overrides={"vision_type": "tiny_cnn", "pretrained": False, "teacher_preds_path": teacher_preds},
    )
    s_kd = run_experiment(cfg_kd)
    assert s_kd["train_info"]["kd_mode"] == "external_teacher"


def test_notebook_json_is_valid():
    nb_path = REPO_ROOT / "notebooks" / "Efficient_VQA_Flood_Colab_T4.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for i, c in enumerate(code_cells):
        src = "".join(c["source"])
        # Replace Colab shell magics with `pass` (preserving indentation) before syntax check
        clean_lines = [
            (ln[: len(ln) - len(ln.lstrip())] + "pass") if ln.lstrip().startswith(("!", "%")) else ln
            for ln in src.splitlines()
        ]
        compile("\n".join(clean_lines), f"cell_{i}", "exec")
