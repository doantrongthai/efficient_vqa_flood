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
    for name in (
        "kane2022_cnx_mul",
        "kane2022_r50_mul",
        "kane2022_cnx_cat",
        "kane2022_cnx_attn",
        "mfb_coatt_official",
        "mfh_coatt_official",
    ):
        assert name in ms
    backends = list_registered_backends()
    for b in ("majority", "fusion", "vilt", "blip2", "smolvlm", "qwen_vl", "proposed_template", "ultra_light", "kane2022", "openvqa_mfb"):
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

    # Real official AIFloodSense split CSV filenames & verbatim question headers regression test
    aifs_real = tmp_path / "aifs_real_schema"
    for i in range(5):
        _make_dummy_image(aifs_real / "imgs" / f"{i:03d}.jpg")
    pd.DataFrame(
        [
            {
                "Img Name": f"{i:03d}.jpg",
                "How many buildings are in the image?": 10 + i,
                "What environment is flooded?": "rural" if i % 2 == 0 else "urban/peri-urban",
                "Is there sky present?": "yes" if i % 2 == 0 else "no",
                "Is the image flooded?": "yes" if i > 0 else "no",
                "How many buildings are flooded?": i,
            }
            for i in range(3)
        ]
    ).to_csv(aifs_real / "AIFloodSense-VQA-train.csv", index=False)
    pd.DataFrame(
        [
            {
                "Img Name": f"{i:03d}.jpg",
                "How many buildings are in the image?": 20 + i,
                "What environment is flooded?": "urban/peri-urban",
                "Is there sky present?": "no",
                "Is the image flooded?": "yes",
                "How many buildings are flooded?": 5,
            }
            for i in range(3, 5)
        ]
    ).to_csv(aifs_real / "AIFloodSense-VQA-test.csv", index=False)
    real_splits = load_aifloodsense(cache_dir=tmp_path / "cache_real", local_dir=aifs_real)
    assert len(real_splits["train"]) == 15  # 3 images x 5 questions
    assert len(real_splits["test"]) == 10   # 2 images x 5 questions
    tr_is_fl = [s for s in real_splits["train"] if s.shared_task == "is_flooded"]
    tr_fld_b = [s for s in real_splits["train"] if s.shared_task == "flooded_buildings"]
    assert len(tr_is_fl) == 3 and {s.answer for s in tr_is_fl} <= {"yes", "no"}
    assert len(tr_fld_b) == 3 and all(s.is_counting for s in tr_fld_b)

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
        use_cv=False,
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
        use_cv=False,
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
        use_cv=False,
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
        use_cv=False,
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
        use_cv=False,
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
    assert s_ema["train_info"]["count_clamp_enabled"] is True
    assert s_ema["efficiency"]["params_total_m"] < 5.0
    assert s_ema["metrics"]["consistency"]["rule_flooded_le_total_rate"] == 1.0

    # 3b. Verify use_count_clamp=False ablation toggle works cleanly
    cfg_noclamp = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="mobilenetv3_bilstm_evkd",
        run_mode="train_and_eval",
        use_cv=False,
        exp_name="evkd_noclamp_test",
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "out_ul"),
        data_root=str(tmp_path / "data_ul"),
        epochs=1,
        batch_size=8,
        eval_batch_size=8,
        bootstrap_iters=20,
        profile_warmup=1,
        profile_iters=1,
        save_plots=False,
        save_env_freeze=False,
        device="cpu",
        model_overrides={"vision_type": "tiny_cnn", "pretrained": False, "use_count_clamp": False},
    )
    s_nc = run_experiment(cfg_noclamp)
    assert s_nc["train_info"]["count_clamp_enabled"] is False
    assert s_nc["eval_split"] == "test"

    # 4a. [KD Guard] blocks accidentally passing TEST-split predictions.jsonl (zero leakage!)
    cfg_leak = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="mobilenetv3_bilstm_evkd",
        run_mode="train_and_eval",
        use_cv=False,
        exp_name="evkd_leak_guard_test",
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "out_ul"),
        data_root=str(tmp_path / "data_ul"),
        epochs=1,
        batch_size=8,
        eval_batch_size=8,
        bootstrap_iters=20,
        profile_warmup=1,
        profile_iters=1,
        save_plots=False,
        save_env_freeze=False,
        device="cpu",
        model_overrides={"vision_type": "tiny_cnn", "pretrained": False, "teacher_preds_path": teacher_preds},
    )
    s_leak = run_experiment(cfg_leak)
    assert s_leak["train_info"]["kd_mode"] == "ema_self_kd"

    # 4b. Valid TRAIN-split hard-label teacher activates external_teacher_hard_label
    from floodvqa.data.registry import load_dataset_bundle
    from floodvqa.utils import save_jsonl

    ul_bundle = load_dataset_bundle("aifloodsense", cfg1)
    hard_teacher_file = tmp_path / "out_ul" / "train_hard_teacher.jsonl"
    save_jsonl(
        [
            {
                "sample_id": s.sample_id,
                "pred_answer": s.answer,
                "pred_num": s.answer_num,
                "confidence": 0.9,
            }
            for s in ul_bundle.train
        ],
        hard_teacher_file,
    )
    cfg_kd = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="mobilenetv3_bilstm_evkd",
        run_mode="train_and_eval",
        use_cv=False,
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
        model_overrides={"vision_type": "tiny_cnn", "pretrained": False, "teacher_preds_path": str(hard_teacher_file)},
    )
    s_kd = run_experiment(cfg_kd)
    assert s_kd["train_info"]["kd_mode"] == "external_teacher_hard_label"


def test_kane2022_official_forward_equivalence():
    """Verify vendored sahilkhose/floodnet_vqa models match upstream equations identically."""
    from floodvqa.third_party.kane2022_floodnet_vqa import (
        VQAModel,
        VQAModelAdd,
        VQAModelAttention,
        VQAModelProduct,
    )

    torch.manual_seed(0)
    img_1536 = torch.randn(4, 1536)
    img_2048 = torch.randn(4, 2048)
    txt_1024 = torch.randn(4, 1024)

    # 1. Concat (Cell 19)
    m_cat = VQAModel().eval()
    assert m_cat.linstack[0].in_features == 1536 + 1024
    assert m_cat.linstack[-1].out_features == 56
    with torch.no_grad():
        got = m_cat((img_1536, txt_1024))
        ref = m_cat.linstack(torch.concat([img_1536, txt_1024], dim=-1))
    assert got.shape == (4, 56)
    assert torch.allclose(got, ref, atol=1e-6)

    # 2. Product / CNX-mul (Cell 20)
    m_mul = VQAModelProduct().eval()
    with torch.no_grad():
        got = m_mul((img_1536, txt_1024))
        ref = m_mul.linstack(m_mul.image(img_1536) * m_mul.txt(txt_1024))
    assert got.shape == (4, 56)
    assert torch.allclose(got, ref, atol=1e-6)

    # 3. Add (Cell 22)
    m_add = VQAModelAdd().eval()
    with torch.no_grad():
        got = m_add((img_1536, txt_1024))
        ref = m_add.linstack(m_add.image(img_1536) + m_add.txt(txt_1024))
    assert got.shape == (4, 56)
    assert torch.allclose(got, ref, atol=1e-6)

    # 4. Attention (Cell 25)
    m_attn = VQAModelAttention().eval()
    with torch.no_grad():
        got = m_attn((img_2048, txt_1024))
        img_p = m_attn.image(img_2048)
        txt_p = m_attn.txt(txt_1024)
        blk = m_attn.attn[0]
        ao, _ = blk.multihead_attn(query=txt_p, key=img_p, value=img_p)
        ao = blk.lnorm(ao + txt_p)
        ao = blk.lnorm(blk.feed_forward(ao) + ao)
        ref = m_attn.linstack(ao)
        got_b1 = m_attn((img_2048[:1], txt_1024[:1]))
    assert got.shape == (4, 56) and got_b1.shape == (1, 56)
    assert torch.allclose(got, ref, atol=1e-6)


def test_openvqa_mfb_official_forward_equivalence():
    """Verify vendored MILVLG/openvqa MFB/MFH + CoAtt defaults & exact upstream forward trace."""
    import torch.nn.functional as F
    from floodvqa.third_party.openvqa_mfb.net import Net, OpenVQAMFBCfgs

    # Verify upstream OpenVQA default hyperparameters
    defaults = OpenVQAMFBCfgs()
    assert defaults.MFB_K == 5
    assert defaults.MFB_O == 1000
    assert defaults.LSTM_OUT_SIZE == 1024
    assert defaults.HIDDEN_SIZE == 512
    assert defaults.WORD_EMBED_SIZE == 300
    assert defaults.I_GLIMPSES == 2
    assert defaults.Q_GLIMPSES == 2
    assert defaults.DROPOUT_R == pytest.approx(0.1)

    def _mfb_step(mod, img_f, q_f, exp_in=1.0):
        bs = img_f.shape[0]
        exp_out = mod.proj_i(img_f) * mod.proj_q(q_f)
        if not mod.is_first:
            exp_out = exp_out * exp_in
        z = mod.pool(exp_out) * mod._MFB__C.MFB_K
        z = torch.sqrt(F.relu(z)) - torch.sqrt(F.relu(-z))
        z = F.normalize(z.view(bs, -1)).view(bs, -1, mod._MFB__C.MFB_O)
        return z, exp_out

    for high_order in (False, True):
        torch.manual_seed(7)
        cfg = OpenVQAMFBCfgs(
            DATASET="floodvqa",
            HIGH_ORDER=high_order,
            HIDDEN_SIZE=32,
            MFB_K=4,
            MFB_O=16,
            LSTM_OUT_SIZE=24,
            WORD_EMBED_SIZE=12,
            DROPOUT_R=0.1,
            I_GLIMPSES=2,
            Q_GLIMPSES=2,
            FEAT_SIZE={"floodvqa": {"FRCN_FEAT_SIZE": (9, 20)}},
        )
        net = Net(cfg, pretrained_emb=None, token_size=30, answer_size=11).eval()
        img_f = torch.randn(3, 9, 20)
        q_ix = torch.randint(0, 30, (3, 7))

        with torch.no_grad():
            got = net(img_f, q_ix)
            # Manual upstream trace
            qf, _ = net.lstm(net.embedding(q_ix))
            q_maps = F.softmax(net.backbone.q_att.mlp(qf), dim=1)
            q_att = torch.cat([(q_maps[:, :, i : i + 1] * qf).sum(dim=1) for i in range(cfg.Q_GLIMPSES)], dim=1)
            iz, _ = _mfb_step(net.backbone.i_att.mfb, img_f, q_att.unsqueeze(1))
            i_maps = F.softmax(net.backbone.i_att.mlp(iz), dim=1)
            i_att = torch.cat([(i_maps[:, :, i : i + 1] * img_f).sum(dim=1) for i in range(cfg.I_GLIMPSES)], dim=1)
            if high_order:
                z1, exp1 = _mfb_step(net.backbone.mfh1, i_att.unsqueeze(1), q_att.unsqueeze(1))
                z2, _ = _mfb_step(net.backbone.mfh2, i_att.unsqueeze(1), q_att.unsqueeze(1), exp1)
                z = torch.cat((z1.squeeze(1), z2.squeeze(1)), dim=1)
            else:
                z, _ = _mfb_step(net.backbone.mfb, i_att.unsqueeze(1), q_att.unsqueeze(1))
                z = z.squeeze(1)
            ref = net.proj(z)

        assert got.shape == (3, 11)
        assert torch.allclose(got, ref, atol=1e-6)


def test_official_baseline_wrappers_end_to_end(tmp_path: Path):
    """Test Kane2022 and OpenVQA MFB/MFH wrappers offline with tiny stub encoders."""
    from types import SimpleNamespace
    from torchvision import transforms

    samples = _build_synthetic_samples(tmp_path)
    tr_s = [s for s in samples if s.split == "train"]
    va_s = [s for s in samples if s.split == "val"]
    te_s = [s for s in samples if s.split == "test"]

    class _StubVecVision(nn.Module):
        def __init__(self, out_dim=16):
            super().__init__()
            self.conv = nn.Conv2d(3, out_dim, kernel_size=3, padding=1)
            self.num_features = out_dim

        def forward(self, x):
            return self.conv(x).mean(dim=(-2, -1))

    class _StubSpatialVision(nn.Module):
        def __init__(self, out_dim=16):
            super().__init__()
            self.conv = nn.Conv2d(3, out_dim, kernel_size=3, stride=4, padding=1)

        def forward(self, x):
            return [self.conv(x)]  # (B, 16, H', W')

    class _StubTok:
        def __call__(self, texts, padding=True, truncation=True, max_length=64, return_tensors="pt"):
            ids = torch.stack([torch.tensor([len(t) % 19 + 1, (ord(t[0]) % 19) + 1], dtype=torch.long) for t in texts])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    class _StubTextEnc(nn.Module):
        def __init__(self, out_dim=12):
            super().__init__()
            self.emb = nn.Embedding(32, out_dim)

        def forward(self, input_ids, attention_mask=None):
            return SimpleNamespace(pooler_output=self.emb(input_ids).mean(dim=1))

    # 1. Kane2022 Official wrapper
    cfg_k = ExperimentConfig(
        dataset_name="floodnet",
        model_name="kane2022_cnx_mul",
        epochs=2,
        batch_size=8,
        eval_batch_size=8,
        lr=1e-3,
        device="cpu",
    )
    mk = build_model(cfg_k, "cpu")
    mk.eval_tf = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    mk.vision_encoder = _StubVecVision(16).eval()
    for p in mk.vision_encoder.parameters():
        p.requires_grad = False
    mk.text_encoder = _StubTextEnc(12).eval()
    for p in mk.text_encoder.parameters():
        p.requires_grad = False
    mk.tokenizer = _StubTok()
    mk.img_dim = 16
    mk.txt_dim = 12

    info_k = mk.fit(tr_s, va_s)
    assert info_k["trained"] is True and info_k["epochs"] == 2
    ps_k = mk.parameter_summary()
    assert ps_k["params_total"] > ps_k["params_trainable"] > 0
    prof_k = mk.profile_single(te_s[0])
    assert prof_k["total_ms"] >= prof_k["encode_ms"] >= 0.0
    preds_k = mk.predict(te_s)
    assert len(preds_k) == len(te_s)

    ckpt_k = tmp_path / "ckpt_kane"
    mk.save_checkpoint(str(ckpt_k))
    mk2 = build_model(cfg_k, "cpu")
    mk2.eval_tf = mk.eval_tf
    mk2.vision_encoder = mk.vision_encoder
    mk2.text_encoder = mk.text_encoder
    mk2.tokenizer = mk.tokenizer
    mk2.load_checkpoint(str(ckpt_k))
    preds_k2 = mk2.predict(te_s)
    assert [p.pred_answer for p in preds_k2] == [p.pred_answer for p in preds_k]

    # 2. OpenVQA MFB & MFH Official wrappers
    for model_name in ("mfb_coatt_official", "mfh_coatt_official"):
        cfg_m = ExperimentConfig(
            dataset_name="floodnet",
            model_name=model_name,
            epochs=2,
            batch_size=8,
            eval_batch_size=8,
            lr=1e-3,
            device="cpu",
            model_overrides={
                "hidden_size": 32,
                "mfb_k": 4,
                "mfb_o": 16,
                "lstm_out_size": 24,
                "word_embed_size": 12,
            },
        )
        mm = build_model(cfg_m, "cpu")
        mm.eval_tf = transforms.Compose([transforms.Resize((28, 28)), transforms.ToTensor()])
        mm.vision_encoder = _StubSpatialVision(16).eval()
        for p in mm.vision_encoder.parameters():
            p.requires_grad = False
        mm.feat_shape = (49, 16)

        info_m = mm.fit(tr_s, va_s)
        assert info_m["trained"] is True and info_m["epochs"] == 2
        ps_m = mm.parameter_summary()
        assert ps_m["params_total"] > ps_m["params_trainable"] > 0
        prof_m = mm.profile_single(te_s[0])
        assert prof_m["total_ms"] >= prof_m["encode_ms"] >= 0.0
        preds_m = mm.predict(te_s)
        assert len(preds_m) == len(te_s)

        ckpt_m = tmp_path / f"ckpt_{model_name}"
        mm.save_checkpoint(str(ckpt_m))
        mm2 = build_model(cfg_m, "cpu")
        mm2.eval_tf = mm.eval_tf
        mm2.vision_encoder = mm.vision_encoder
        mm2.load_checkpoint(str(ckpt_m))
        preds_m2 = mm2.predict(te_s)
        assert [p.pred_answer for p in preds_m2] == [p.pred_answer for p in preds_m]


def test_audit_fixes_regression(tmp_path: Path):
    """Regression tests covering every red/yellow A*/Q1 audit fix."""
    import subprocess
    from types import SimpleNamespace
    from floodvqa.models.fusion_baseline import _count_torch_params
    from floodvqa.models.hf_vlm import ViLTModel
    from floodvqa.eval.profiler import profile_model_efficiency

    # 1. 4-bit packed parameter counting (uint8 holding 2x 4-bit weights)
    class _Fake4BitModule(nn.Module):
        def __init__(self):
            super().__init__()
            packed = torch.zeros(4096, dtype=torch.uint8)
            p = nn.Parameter(packed, requires_grad=False)
            p.quant_state = SimpleNamespace(shape=(64, 128))  # 8192 logical params in 4096 bytes
            self.qweight = p
            self.lora = nn.Linear(8, 4, bias=False)  # 32 trainable logical params

    pinfo = _count_torch_params(_Fake4BitModule())
    assert pinfo["quantized_4bit_detected"] is True
    assert pinfo["params_total"] == 8192 + 32
    assert pinfo["params_trainable"] == 32
    assert pinfo["est_size_mb"] == round((4096 + 32 * 4) / (1024**2), 2)

    # 2. Profiler skips FlopCounterMode when 4-bit quantization is detected
    class _Fake4BitModel:
        device = "cpu"
        def parameter_summary(self):
            return pinfo
        def profile_single(self, sample):
            return {"io_ms": 1.0, "preprocess_ms": 2.0, "encode_ms": 3.0, "head_or_decode_ms": 4.0, "total_ms": 9.0}
        def get_torch_module(self):
            return _Fake4BitModule()

    dummy_s = _build_synthetic_samples(tmp_path)[:2]
    prof = profile_model_efficiency(_Fake4BitModel(), dummy_s, warmup=1, iters=2)
    assert prof["io_ms_mean"] == 1.0
    assert prof["gflops"] is None
    assert prof["gflops_note"] == "skipped_quantized_4bit_nf4"

    # 3. Image-clustered paired bootstrap test
    pa = [make_prediction(s, s.answer, pred_num_override=s.answer_num).to_dict() for s in dummy_s]
    pb = [make_prediction(s, "wrong", pred_num_override=99.0 if s.is_counting else None).to_dict() for s in dummy_s]
    pboot = paired_bootstrap_test(pa, pb, n_iters=100, seed=42, cluster_by_image=True)
    assert pboot["cluster_by_image"] is True
    assert pboot["diff_a_minus_b"] == 1.0

    # 4. Consistency checks ALL is_flooded questions (even when "mostly" appears first)
    s_mostly = VQASample(
        sample_id="c1", dataset="fn", split="test", image_id="dup.jpg",
        question="Is the image flooded?", answer="no", raw_answer="no",
        category="yes_no", shared_task="is_flooded",
        meta={"original_question": "Is the area mostly flooded?"},
    )
    s_strict = VQASample(
        sample_id="c2", dataset="fn", split="test", image_id="dup.jpg",
        question="Is the image flooded?", answer="no", raw_answer="no",
        category="yes_no", shared_task="is_flooded",
        meta={"original_question": "Is the image flooded?"},
    )
    s_fld = VQASample(
        sample_id="c3", dataset="fn", split="test", image_id="dup.jpg",
        question="How many buildings are flooded?", answer="2", raw_answer="2",
        category="complex_counting", shared_task="flooded_buildings", is_counting=True, answer_num=2.0,
    )
    cons = compute_consistency_metrics([
        make_prediction(s_mostly, "no"),
        make_prediction(s_strict, "no"),
        make_prediction(s_fld, "2", pred_num_override=2.0),
    ])
    assert cons["rule_no_flood_zero_bldg_checked"] == 1
    assert cons["rule_no_flood_zero_bldg_rate"] == 0.0

    # 5. Pure counting categories report None for sparse-integer macro F1/Pr/Rec
    all_m = compute_all_metrics([make_prediction(s_fld, "2", pred_num_override=2.0)])
    assert all_m["per_category"]["complex_counting"]["f1_macro"] is None
    assert all_m["per_category"]["complex_counting"]["precision_macro"] is None

    # 6. ViLT head adaptation keeps ALL target classes and warm-starts overlapping rows
    cfg_v = ExperimentConfig(dataset_name="floodnet", model_name="vilt_b32", device="cpu")
    vm = ViLTModel("vilt_b32", {"img_size": 224, "hf_model_id": "dummy"}, cfg_v, "cpu")
    old_lin = nn.Linear(8, 2)
    with torch.no_grad():
        old_lin.weight[0].fill_(1.25)
        old_lin.bias[0] = 0.5
    vm.model = SimpleNamespace(
        classifier=nn.Sequential(nn.Linear(8, 8), nn.GELU(), old_lin),
        config=SimpleNamespace(num_labels=2, id2label={0: "yes", 1: "no"}),
    )
    vm.id2label = {0: "yes", 1: "no"}
    tr_v = [
        VQASample("1", "fn", "train", "i1", "q", "moderate", "moderate", "density_estimation"),
        VQASample("2", "fn", "train", "i1", "q", "yes", "yes", "yes_no"),
        VQASample("3", "fn", "train", "i1", "q", "flooded, non flooded", "flooded, non flooded", "building_condition"),
    ]
    n_cls = vm._adapt_classifier_head(tr_v)
    assert n_cls == 3
    assert vm.model.classifier[-1].out_features == 3
    yes_idx = vm.model.config.label2id["yes"]
    assert torch.allclose(vm.model.classifier[-1].weight[yes_idx], torch.full((8,), 1.25))

    # 7. master_comparison.tex excludes majority_class from stealing bold best params/latency
    s_maj = {
        "exp_name": "maj", "dataset_name": "floodnet", "model_name": "majority_class", "run_mode": "zero_shot",
        "metrics": {"overall_accuracy": 0.4, "non_counting": {"f1_macro": 0.3}, "counting": {"exact_acc": 0.1, "within_1_acc": 0.2, "rmse": 5.0, "mae": 4.0}, "consistency": {"overall_consistency_rate": 1.0}, "calibration": {"ece": 0.1, "aurc": 0.5}},
        "efficiency": {"params_total_m": 0.0, "latency_mean_ms": 0.01},
    }
    s_real = {
        "exp_name": "real", "dataset_name": "floodnet", "model_name": "mobilenetv3_bilstm", "run_mode": "train_and_eval",
        "metrics": {"overall_accuracy": 0.85, "non_counting": {"f1_macro": 0.8}, "counting": {"exact_acc": 0.35, "within_1_acc": 0.6, "rmse": 2.0, "mae": 1.5}, "consistency": {"overall_consistency_rate": 0.99}, "calibration": {"ece": 0.05, "aurc": 0.1}},
        "efficiency": {"params_total_m": 1.95, "latency_mean_ms": 3.5},
    }
    master_out = export_master_comparison([s_maj, s_real], tmp_path / "master_fix")
    tex = master_out["master_tex"].read_text(encoding="utf-8")
    maj_line = next(ln for ln in tex.splitlines() if "majority\\_class" in ln)
    real_line = next(ln for ln in tex.splitlines() if "mobilenetv3\\_bilstm" in ln)
    assert "\\textbf{0.00}" not in maj_line
    assert "\\textbf{1.95}" in real_line
    assert "\\textbf{3.5}" in real_line

    # 8. aggregate_results.py skips seed_* inside *__multiseed and writes multiseed_master.csv
    agg_root = tmp_path / "agg_root"
    (agg_root / "run_a").mkdir(parents=True)
    (agg_root / "run_a" / "summary.json").write_text(json.dumps(s_real), encoding="utf-8")
    ms_dir = agg_root / "run_ms__multiseed"
    (ms_dir / "seed_1").mkdir(parents=True)
    (ms_dir / "seed_1" / "summary.json").write_text(json.dumps({**s_real, "exp_name": "seed_1"}), encoding="utf-8")
    (ms_dir / "multiseed_summary.json").write_text(
        json.dumps({"exp_name": "run_ms__multiseed", "seeds": [1, 2], "aggregate": aggregate_seed_summaries([s_real, s_real])}),
        encoding="utf-8",
    )
    agg_out = tmp_path / "agg_out"
    subprocess.check_call([
        sys.executable, str(REPO_ROOT / "scripts" / "aggregate_results.py"),
        "--outputs-dir", str(agg_root), "--out-dir", str(agg_out),
    ])
    master_df = pd.read_csv(agg_out / "master_comparison.csv")
    assert list(master_df["exp_name"]) == ["real"]
    assert (agg_out / "multiseed_master.csv").exists()


def test_recommended_recipe_auto_resolution():
    """Verify every model preset defines a recommended_recipe and resolves per (model, dataset)."""
    from floodvqa.config import get_recommended_recipe, resolve_config_recipe

    ms = get_model_presets()
    for name, preset in ms.items():
        assert "recommended_recipe" in preset, f"Missing recommended_recipe on {name}"

    r_kane = get_recommended_recipe("kane2022_cnx_mul", "floodnet")
    assert (r_kane["epochs"], r_kane["batch_size"], r_kane["lr"]) == (100, 128, 3e-4)

    r_mfb = get_recommended_recipe("mfb_coatt_official", "floodnet")
    assert (r_mfb["epochs"], r_mfb["batch_size"], r_mfb["lr"]) == (40, 64, 1e-4)

    r_mv3 = get_recommended_recipe("mobilenetv3_bilstm", "floodnet")
    r_evkd = get_recommended_recipe("mobilenetv3_bilstm_evkd", "floodnet")
    assert (r_mv3["epochs"], r_mv3["batch_size"], r_mv3["lr"]) == (r_evkd["epochs"], r_evkd["batch_size"], r_evkd["lr"]) == (40, 32, 3e-4)

    r_vilt_fn = get_recommended_recipe("vilt_b32", "floodnet")
    r_vilt_ai = get_recommended_recipe("vilt_b32", "aifloodsense")
    assert (r_vilt_fn["epochs"], r_vilt_fn["lr"]) == (5, 5e-5)
    assert (r_vilt_ai["epochs"], r_vilt_ai["lr"]) == (60, 2e-5)

    r_blip_fn = get_recommended_recipe("blip2_opt_2_7b", "floodnet")
    r_blip_ai = get_recommended_recipe("blip2_opt_2_7b", "aifloodsense")
    assert (r_blip_fn["epochs"], r_blip_fn["grad_accum_steps"]) == (3, 8)
    assert (r_blip_ai["epochs"], r_blip_ai["lr"]) == (15, 1e-4)

    # Auto-resolve fills None values and respects explicit manual overrides
    cfg = ExperimentConfig(dataset_name="floodnet", model_name="kane2022_cnx_mul", epochs=25)
    cfg = resolve_config_recipe(cfg)
    assert cfg.epochs == 25  # explicit override wins
    assert cfg.batch_size == 128
    assert cfg.lr == 3e-4
    assert "manual overrides: epochs=25" in (cfg.recipe_source or "")

    # Auto CV resolution: aifloodsense -> 5-fold CV ON, floodnet -> OFF, cross-dataset -> OFF
    c_ai = resolve_config_recipe(ExperimentConfig(dataset_name="aifloodsense", model_name="kane2022_cnx_mul"))
    assert c_ai.use_cv is True and c_ai.n_folds == 5
    c_fn = resolve_config_recipe(ExperimentConfig(dataset_name="floodnet", model_name="kane2022_cnx_mul"))
    assert c_fn.use_cv is False
    c_cross = resolve_config_recipe(ExperimentConfig(dataset_name="aifloodsense", eval_dataset_name="floodnet", model_name="kane2022_cnx_mul"))
    assert c_cross.use_cv is False
    c_override = resolve_config_recipe(ExperimentConfig(dataset_name="aifloodsense", model_name="kane2022_cnx_mul", use_cv=False))
    assert c_override.use_cv is False


def test_resume_continue_training(tmp_path: Path):
    """Verify atomic per-epoch checkpointing, continue training (2 -> 4 ep), and val_acc_subset plotting."""
    from floodvqa.reporting.plots import plot_training_curve

    aifs_dir = tmp_path / "aifs_res"
    img_dir = aifs_dir / "images"
    rows = []
    for i in range(10):
        _make_dummy_image(img_dir / f"r_{i}.jpg", size=(224, 224))
        rows.append(
            {
                "image": f"r_{i}.jpg",
                "buildings": 3 + (i % 4),
                "flooded_buildings": i % 2,
                "environment": "rural" if i % 2 == 0 else "urban/peri-urban",
                "sky": "yes",
                "flooded": "yes" if i % 2 == 0 else "no",
                "split": "train" if i < 7 else "test",
            }
        )
    pd.DataFrame(rows).to_csv(aifs_dir / "meta.csv", index=False)

    base_kwargs = dict(
        dataset_name="aifloodsense",
        model_name="tiny_cnn_bilstm_scratch",
        run_mode="train_and_eval",
        use_cv=False,
        exp_name="resume_smoke",
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "out_res"),
        data_root=str(tmp_path / "data_res"),
        batch_size=8,
        eval_batch_size=8,
        lr=1e-3,
        bootstrap_iters=20,
        profile_warmup=1,
        profile_iters=1,
        resume_training=True,
        save_plots=False,
        save_env_freeze=False,
        device="cpu",
    )

    s2 = run_experiment(ExperimentConfig(**base_kwargs, epochs=2))
    assert s2["train_info"]["resumed_from_epoch"] == 0
    assert len(s2["train_info"]["history"]) == 2
    assert (tmp_path / "out_res" / "resume_smoke" / "_resume" / "epoch_state.pt").exists()

    # Bump epochs 2 -> 4 on same exp_name -> seamlessly continues from epoch 3!
    s4 = run_experiment(ExperimentConfig(**base_kwargs, epochs=4))
    assert s4["train_info"]["resumed_from_epoch"] == 2
    assert [h["epoch"] for h in s4["train_info"]["history"]] == [1, 2, 3, 4]

    # Re-running with epochs=4 again skips training cleanly (already completed)
    s4_again = run_experiment(ExperimentConfig(**base_kwargs, epochs=4))
    assert s4_again["train_info"]["resumed_from_epoch"] == 4
    assert len(s4_again["train_info"]["history"]) == 4

    # Corrupt / 0-byte primary epoch_state.pt (e.g., Colab Drive FUSE disconnect) falls back to .bak, then None
    from floodvqa.utils import atomic_torch_save, load_resume_checkpoint

    rdir = tmp_path / "corrupt_resume"
    rfile = rdir / "epoch_state.pt"
    atomic_torch_save({"epoch": 1}, rfile)
    atomic_torch_save({"epoch": 2}, rfile)  # rotates epoch 1 -> .bak
    assert load_resume_checkpoint(rdir)["epoch"] == 2
    rfile.write_bytes(b"")  # simulate truncated 0-byte Drive flush
    assert load_resume_checkpoint(rdir)["epoch"] == 1
    (rdir / "epoch_state.pt.bak").write_bytes(b"corrupt")
    assert load_resume_checkpoint(rdir) is None

    # Verify plot_training_curve handles generative VLM `val_acc_subset`
    curve_dir = tmp_path / "curve_out"
    curve_dir.mkdir(parents=True, exist_ok=True)
    saved_figs = plot_training_curve(
        {
            "model_name": "qwen2_vl_2b",
            "train_info": {
                "history": [
                    {"epoch": 1, "train_loss": 1.5, "val_acc_subset": 0.4},
                    {"epoch": 2, "train_loss": 1.1, "val_acc_subset": 0.55},
                ]
            },
        },
        curve_dir,
    )
    assert len(saved_figs) == 2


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


def test_v2_cache_density_tail_entail_and_soft_kd(tmp_path: Path):
    """Verify uint8 RAM cache + GPU aug, density-map counting, tail/decomp/entail losses, and zero-leakage soft-KD."""
    from floodvqa.data.transforms import gpu_batch_transform, pil_to_uint8_tensor
    from floodvqa.models.fusion_baseline import FusionBaselineModel
    from floodvqa.models.ultra_light import UltraLightVQANet
    from floodvqa.runner import _discover_teacher_train_outputs

    # 1. uint8 cache + GPU batch transform
    img_path = _make_dummy_image(tmp_path / "t_img.jpg", size=(128, 96))
    u8 = pil_to_uint8_tensor(Image.open(img_path), img_size=64)
    assert u8.dtype == torch.uint8 and u8.shape == (3, 64, 64)
    batch = torch.stack([u8, u8])
    out_tr = gpu_batch_transform(batch, train=True)
    out_ev = gpu_batch_transform(batch, train=False)
    assert out_tr.shape == (2, 3, 64, 64) and torch.isfinite(out_tr).all()
    assert out_ev.shape == (2, 3, 64, 64) and torch.isfinite(out_ev).all()
    assert torch.allclose(out_ev[0], out_ev[1], atol=1e-6)

    # 2. Spatial density-map head initialization stays small (no softplus 49x explosion)
    net = UltraLightVQANet(
        vocab_size=20, num_classes=6, vision_type="tiny_cnn", pretrained=False,
        use_evidence=True, use_density_count=True,
    ).eval()
    with torch.no_grad():
        dout = net(torch.randn(2, 3, 224, 224), torch.ones(2, 10, dtype=torch.long), torch.ones(2, 10, dtype=torch.long))
    assert dout["density_counts"].shape == (2, 3)
    assert (dout["density_counts"] >= 0.0).all()
    assert dout["density_counts"].mean().item() < 10.0

    # 3. Synthetic dataset with extreme tail counts + no-flood samples
    aifs_dir = tmp_path / "aifs_v2"
    rows = []
    for i in range(12):
        _make_dummy_image(aifs_dir / "images" / f"v_{i}.jpg", size=(224, 224), color=(i * 20 % 255, 80, 140))
        flooded = "yes" if i % 3 != 0 else "no"
        tot = 45 if i == 2 else (3 + (i % 5))
        fld = (tot // 2) if flooded == "yes" else 0
        rows.append(
            {
                "image": f"v_{i}.jpg",
                "buildings": tot,
                "flooded_buildings": fld,
                "environment": "rural" if i % 2 == 0 else "urban/peri-urban",
                "sky": "yes" if i % 2 == 0 else "no",
                "flooded": flooded,
                "split": "train" if i < 8 else "test",
            }
        )
    pd.DataFrame(rows).to_csv(aifs_dir / "meta.csv", index=False)

    # 4. Run V2 standalone (no teacher file yet -> graceful EMA self-KD fallback!)
    cfg_v2 = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="mobilenetv3_bilstm_v2",
        run_mode="train_and_eval",
        use_cv=False,
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "out_v2"),
        data_root=str(tmp_path / "data_v2"),
        epochs=2,
        batch_size=8,
        eval_batch_size=8,
        bootstrap_iters=30,
        profile_warmup=1,
        profile_iters=1,
        save_plots=False,
        save_env_freeze=False,
        device="cpu",
        model_overrides={"vision_type": "tiny_cnn", "pretrained": False},
    )
    s_v2 = run_experiment(cfg_v2)
    assert s_v2["train_info"]["kd_mode"] == "ema_self_kd"
    assert s_v2["train_info"]["density_count_enabled"] is True
    assert s_v2["train_info"]["decomposition_loss_enabled"] is True
    assert s_v2["train_info"]["entailment_loss_enabled"] is True
    assert s_v2["train_info"]["tail_count_alpha"] == pytest.approx(0.35)
    assert s_v2["train_info"]["normalize_count_loss"] is True
    assert s_v2["train_info"]["count_scale"] >= 1.0
    assert "ce" in s_v2["train_info"]["history"][0] and "cnt" in s_v2["train_info"]["history"][0]
    assert s_v2["efficiency"]["params_total_m"] < 5.0
    assert s_v2["metrics"]["consistency"]["rule_flooded_le_total_rate"] == 1.0

    # 5. Export zero-leakage teacher soft targets (with stub FusionBaselineModel) + verify leakage guard + auto-discovery
    samples = _build_synthetic_samples(tmp_path)
    tr_s = [s for s in samples if s.split == "train"]
    va_s = [s for s in samples if s.split == "val"]

    class _StubFusionNet(nn.Module):
        def __init__(self, num_classes):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))
            self.num_classes = num_classes

        def forward(self, pv, ids, mask):
            b = pv.shape[0]
            logits = torch.randn(b, self.num_classes)
            cnt = torch.full((b,), 4.0)
            return logits, cnt

    class _StubHFTok:
        def __call__(self, texts, padding=True, truncation=True, max_length=32, return_tensors="pt"):
            ids = torch.ones((len(texts), 4), dtype=torch.long)
            return {"input_ids": ids, "attention_mask": ids}

    teacher_dir = tmp_path / "out_kd" / "aifloodsense__convnext_tiny_distilbert_mul__train_and_eval__s42"
    teacher_dir.mkdir(parents=True, exist_ok=True)
    fm = FusionBaselineModel(
        "convnext_tiny_distilbert_mul",
        {"img_size": 32, "dual_head": True},
        ExperimentConfig(dataset_name="aifloodsense", model_name="convnext_tiny_distilbert_mul", eval_batch_size=8, device="cpu"),
        "cpu",
    )
    fm._build_vocab(tr_s)
    fm.tokenizer = _StubHFTok()
    fm.eval_tf = None
    fm.net = _StubFusionNet(len(fm.ans2idx))

    # Leakage guard refuses val overlap
    with pytest.raises(ValueError):
        fm.export_train_soft_targets(tr_s + va_s, teacher_dir / "bad.jsonl", forbidden_image_ids={s.image_id for s in va_s})

    # Clean export works for train split
    t_file = fm.export_train_soft_targets(tr_s, teacher_dir / "teacher_train_outputs.jsonl", forbidden_image_ids={s.image_id for s in va_s})
    assert t_file is not None and t_file.exists()
    assert (teacher_dir / "teacher_train_meta.json").exists()

    # Auto-discovery matches exact dataset/model/seed (and CV fold variant!)
    cfg_disc = ExperimentConfig(
        dataset_name="aifloodsense", model_name="mobilenetv3_bilstm_v2",
        run_mode="train_and_eval", use_cv=False, seed=42, output_root=str(tmp_path / "out_kd"),
    )
    assert _discover_teacher_train_outputs(cfg_disc) == str(t_file)

    cv_fold_file = tmp_path / "out_kd" / "aifloodsense_5fold__convnext_tiny_distilbert_mul__train_and_eval__s42" / "fold_2" / "teacher_train_outputs.jsonl"
    cv_fold_file.parent.mkdir(parents=True, exist_ok=True)
    cv_fold_file.write_text("", encoding="utf-8")
    cfg_disc_cv = ExperimentConfig(
        dataset_name="aifloodsense", model_name="mobilenetv3_bilstm_v2",
        run_mode="train_and_eval", use_cv=True, n_folds=5, seed=42, output_root=str(tmp_path / "out_kd"),
    )
    assert _discover_teacher_train_outputs(cfg_disc_cv, fold_idx=2) == str(cv_fold_file)

    # 6. Run V2 student directly against exported soft logits (external_teacher_soft_kd!)
    # Also test UltraLight [KD Guard] drops non-train sample_ids cleanly
    t_rows = [json.loads(ln) for ln in t_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    t_rows.append({"sample_id": "leaked_val_999", "logits": [0.0] * len(fm.ans2idx), "pred_answer": "yes", "confidence": 0.9})
    from floodvqa.utils import save_jsonl
    save_jsonl(t_rows, teacher_dir / "teacher_with_extra.jsonl")

    from floodvqa.data.registry import load_dataset_bundle
    aifs_v2_samples = load_dataset_bundle("aifloodsense", cfg_v2)
    fm2 = FusionBaselineModel(
        "convnext_tiny_distilbert_mul",
        {"img_size": 32, "dual_head": True},
        ExperimentConfig(dataset_name="aifloodsense", model_name="convnext_tiny_distilbert_mul", eval_batch_size=8, device="cpu"),
        "cpu",
    )
    fm2._build_vocab(aifs_v2_samples.train)
    fm2.tokenizer = _StubHFTok()
    fm2.net = _StubFusionNet(len(fm2.ans2idx))
    soft_dir = tmp_path / "soft_aifs"
    soft_dir.mkdir(parents=True, exist_ok=True)
    soft_path = fm2.export_train_soft_targets(
        aifs_v2_samples.train,
        soft_dir / "teacher_train_outputs.jsonl",
        forbidden_image_ids={s.image_id for s in (aifs_v2_samples.val + aifs_v2_samples.test)},
    )
    cfg_v2_kd = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="mobilenetv3_bilstm_v2",
        run_mode="train_and_eval",
        use_cv=False,
        exp_name="v2_soft_kd_smoke",
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "out_v2"),
        data_root=str(tmp_path / "data_v2"),
        epochs=2,
        batch_size=8,
        eval_batch_size=8,
        bootstrap_iters=20,
        profile_warmup=1,
        profile_iters=1,
        save_plots=False,
        save_env_freeze=False,
        device="cpu",
        model_overrides={"vision_type": "tiny_cnn", "pretrained": False, "teacher_preds_path": str(soft_path)},
    )
    s_v2_kd = run_experiment(cfg_v2_kd)
    assert s_v2_kd["train_info"]["kd_mode"] == "external_teacher_soft_kd"
    assert s_v2_kd["train_info"]["kd_filter_counting"] is True


def test_edge_single_stage_directions_a_to_e(tmp_path: Path):
    """Verify ALL 5 single-stage (no-KD) Edge VQA directions (A-E) + full combo offline."""
    from floodvqa.models.edge_single_stage import EdgeSingleStageNet

    ms = get_model_presets()
    expected_presets = (
        "edge_ss_a_decomp",
        "edge_ss_b_hurdle_dfl",
        "edge_ss_c_cross_attn",
        "edge_ss_d_mnv4_kendall",
        "edge_ss_e_multiq",
        "edge_ss_full_mv3",
        "edge_ss_full_mnv4",
        "edge_ss_full_cnx_atto",
        "edge_ss_full_repvit",
    )
    for name in expected_presets:
        assert name in ms, f"Missing preset {name}"
        assert ms[name]["backend"] == "edge_ss"
    assert "edge_ss" in list_registered_backends()

    # 1. Exact algebraic conservation (total == flooded + non_flooded) & sane init on 14x14 grid
    net_full = EdgeSingleStageNet(
        vocab_size=24, num_classes=6, vision_backbone="tiny_cnn", pretrained=False,
        max_count_bin=40, has_slot2_train=False,
        use_evidence=True, use_algebraic_density=True, use_hurdle_gate=True,
        use_dfl_head=True, use_cross_attn=True, use_kendall_loss=True,
    ).eval()
    with torch.no_grad():
        pv = torch.randn(2, 3, 224, 224)
        ids = torch.ones(5, 8, dtype=torch.long)
        mask = torch.ones(5, 8, dtype=torch.long)
        img_idx = torch.tensor([0, 0, 0, 1, 1], dtype=torch.long)
        cache = net_full.encode_image_cache(pv)
        out_mq = net_full.predict_from_image_cache(cache, ids, mask, img_indices=img_idx)
    assert out_mq["pred_total"].shape == (5,)
    assert out_mq["alg_counts"].shape == (5, 2)
    assert out_mq["hurdle_logits"].shape == (5, 3)
    assert out_mq["dfl_logits"][0].shape == (5, 41)
    assert torch.allclose(out_mq["pred_total"], out_mq["pred_flooded"] + out_mq["pred_non_flooded"], atol=1e-5)
    assert out_mq["pred_total"].mean().item() < 15.0  # no 196x softplus explosion!

    # 2. End-to-end synthetic AIFloodSense (no slot-2 non_flooded questions!)
    aifs_dir = tmp_path / "aifs_ss"
    rows = []
    for i in range(10):
        _make_dummy_image(aifs_dir / "images" / f"s_{i}.jpg", size=(224, 224), color=(i * 23 % 255, 90, 130))
        flooded = "yes" if i % 2 == 0 else "no"
        tot = 0 if i == 1 else (3 + i * 3)
        fld = (tot // 2) if (flooded == "yes" and tot > 0) else 0
        rows.append(
            {
                "image": f"s_{i}.jpg",
                "buildings": tot,
                "flooded_buildings": fld,
                "environment": "rural" if i % 2 == 0 else "urban/peri-urban",
                "sky": "yes" if i % 3 == 0 else "no",
                "flooded": flooded,
                "split": "train" if i < 7 else "test",
            }
        )
    pd.DataFrame(rows).to_csv(aifs_dir / "meta.csv", index=False)

    last_ckpt = None
    last_acc = None
    for preset_name in ("edge_ss_a_decomp", "edge_ss_b_hurdle_dfl", "edge_ss_c_cross_attn", "edge_ss_d_mnv4_kendall", "edge_ss_e_multiq", "edge_ss_full_cnx_atto"):
        cfg_ss = ExperimentConfig(
            dataset_name="aifloodsense",
            model_name=preset_name,
            run_mode="train_and_eval",
            use_cv=False,
            exp_name=f"ss_{preset_name}",
            local_dataset_dir=str(aifs_dir),
            output_root=str(tmp_path / "out_ss"),
            data_root=str(tmp_path / "data_ss"),
            epochs=2,
            batch_size=8,
            eval_batch_size=8,
            bootstrap_iters=20,
            profile_warmup=1,
            profile_iters=1,
            save_checkpoint=(preset_name == "edge_ss_full_cnx_atto"),
            save_plots=False,
            save_env_freeze=False,
            device="cpu",
            model_overrides={"vision_backbone": "tiny_cnn", "pretrained": False},
        )
        s = run_experiment(cfg_ss)
        assert s["train_info"]["kd_mode"] == "off_single_stage"
        assert s["efficiency"]["params_total_m"] < 5.0
        if preset_name in ("edge_ss_a_decomp", "edge_ss_full_cnx_atto"):
            assert s["metrics"]["consistency"]["rule_flooded_le_total_rate"] == 1.0
        if preset_name in ("edge_ss_d_mnv4_kendall", "edge_ss_full_cnx_atto"):
            assert "kw" in s["train_info"]["history"][-1]
        if preset_name == "edge_ss_full_cnx_atto":
            last_ckpt = s["train_info"]["checkpoint_dir"]
            last_acc = s["metrics"]["overall_accuracy"]

    # 3. Checkpoint reload round-trip on full multi-Q model
    cfg_reload = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="edge_ss_full_cnx_atto",
        run_mode="eval_only",
        use_cv=False,
        exp_name="ss_reload_check",
        checkpoint_path=last_ckpt,
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "out_ss"),
        data_root=str(tmp_path / "data_ss"),
        eval_batch_size=8,
        bootstrap_iters=20,
        profile_warmup=1,
        profile_iters=1,
        save_plots=False,
        save_env_freeze=False,
        device="cpu",
        model_overrides={"vision_backbone": "tiny_cnn", "pretrained": False},
    )
    sr = run_experiment(cfg_reload)
    assert sr["metrics"]["overall_accuracy"] == last_acc


def test_edge_ss_v3_fpn28_bayes_ordinal_cal(tmp_path: Path):
    """Verify V3 (FPN 28x28, Bayes flood-gate, count->cls, ordinal density, EMA, val temp scaling, checkpoint reload)."""
    from floodvqa.models.edge_single_stage import EdgeSingleStageNet

    ms = get_model_presets()
    for name in ("edge_ss_v3_mv3", "edge_ss_v3_cnx_atto", "edge_ss_v3_repvit"):
        assert name in ms and ms[name]["use_fpn28"] is True and ms[name]["use_bayes_flood_gate"] is True

    # 1. Check 28x28 init avoids 784x softplus explosion & exact algebraic conservation holds
    net = EdgeSingleStageNet(
        vocab_size=24, num_classes=6, vision_backbone="tiny_cnn", pretrained=False,
        max_count_bin=40, has_slot2_train=True,
        use_evidence=True, use_algebraic_density=True, use_fpn28=True,
        use_hurdle_gate=True, use_bayes_flood_gate=True, use_dfl_head=True,
        use_cross_attn=True, use_count_to_cls=True, use_kendall_loss=True,
        kendall_tight_clamp=True,
    ).eval()
    with torch.no_grad():
        out = net(torch.randn(2, 3, 224, 224), torch.ones(2, 8, dtype=torch.long), torch.ones(2, 8, dtype=torch.long))
    assert out["img_flood_logit"].shape == (2,)
    assert torch.allclose(out["pred_total"], out["pred_flooded"] + out["pred_non_flooded"], atol=1e-5)
    assert out["pred_total"].mean().item() < 10.0

    # 2. End-to-end training on synthetic dataset with density_estimation (low/moderate/high) + dry/flooded images
    aifs_dir = tmp_path / "aifs_v3"
    rows = []
    for i in range(14):
        _make_dummy_image(aifs_dir / "images" / f"v3_{i}.jpg", size=(224, 224), color=(i * 17 % 255, 110, 150))
        flooded = "yes" if i % 2 == 0 else "no"
        tot = 0 if i == 3 else (4 + i * 2)
        fld = (tot // 2) if (flooded == "yes" and tot > 0) else 0
        env = "low" if i % 3 == 0 else ("moderate" if i % 3 == 1 else "high")
        rows.append(
            {
                "image": f"v3_{i}.jpg",
                "buildings": tot,
                "flooded_buildings": fld,
                "environment": env,
                "sky": "yes" if i % 2 == 0 else "no",
                "flooded": flooded,
                "split": "train" if i < 10 else "test",
            }
        )
    pd.DataFrame(rows).to_csv(aifs_dir / "meta.csv", index=False)

    cfg = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="edge_ss_v3_repvit",
        run_mode="train_and_eval",
        use_cv=False,
        exp_name="ss_v3_smoke",
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "out_v3"),
        data_root=str(tmp_path / "data_v3"),
        epochs=4,
        batch_size=8,
        eval_batch_size=8,
        bootstrap_iters=20,
        profile_warmup=1,
        profile_iters=1,
        save_checkpoint=True,
        save_plots=False,
        save_env_freeze=False,
        device="cpu",
        model_overrides={"vision_backbone": "tiny_cnn", "pretrained": False},
    )
    s = run_experiment(cfg)
    assert s["train_info"]["use_fpn28"] is True
    assert s["train_info"]["use_bayes_flood_gate"] is True
    assert s["train_info"]["use_count_to_cls"] is True
    assert s["train_info"]["use_ordinal_density"] is True
    assert s["train_info"]["use_ema_eval"] is True
    assert 1.0 <= s["train_info"]["temperature"] <= 4.0
    assert s["train_info"]["history"][-1]["kw"]["cls"] <= 2.05
    assert s["metrics"]["consistency"]["rule_flooded_le_total_rate"] == 1.0

    # 3. Verify temperature-scaled checkpoint reload reproduces exact predictions/accuracy
    cfg_r = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="edge_ss_v3_repvit",
        run_mode="eval_only",
        use_cv=False,
        exp_name="ss_v3_reload",
        checkpoint_path=s["train_info"]["checkpoint_dir"],
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "out_v3"),
        data_root=str(tmp_path / "data_v3"),
        eval_batch_size=8,
        bootstrap_iters=20,
        profile_warmup=1,
        profile_iters=1,
        save_plots=False,
        save_env_freeze=False,
        device="cpu",
        model_overrides={"vision_backbone": "tiny_cnn", "pretrained": False},
    )
    sr = run_experiment(cfg_r)
    assert sr["metrics"]["overall_accuracy"] == s["metrics"]["overall_accuracy"]


def test_floodgraph_nano_end_to_end(tmp_path: Path):
    """Verify FloodGraph-Nano (TS-LEP 28x28 + 6x6 EGR + DPC + UARC) shapes, interpretability, exact conservation & reload."""
    from floodvqa.data.transforms import gpu_batch_transform
    from floodvqa.models.floodgraph_nano import FloodGraphNanoNet

    ms = get_model_presets()
    for k in ("floodgraph_nano", "floodgraph_mnv4", "floodgraph_atto", "floodgraph_repvit"):
        assert k in ms
    assert "floodgraph" in list_registered_backends()

    aug = gpu_batch_transform(torch.randint(0, 256, (6, 3, 224, 224), dtype=torch.uint8), train=True, vflip_p=0.5, rot90=True, noise_std=0.01)
    assert aug.shape == (6, 3, 224, 224) and aug.dtype == torch.float32 and torch.isfinite(aug).all()

    net = FloodGraphNanoNet(vocab_size=24, num_classes=6, vision_backbone="tiny_cnn", pretrained=False, max_count_bin=40).eval()
    with torch.no_grad():
        pv = torch.randn(2, 3, 224, 224)
        ids = torch.ones(5, 8, dtype=torch.long)
        mask = torch.ones(5, 8, dtype=torch.long)
        img_idx = torch.tensor([0, 0, 0, 1, 1], dtype=torch.long)
        out = net.predict_from_image_cache(net.encode_image_cache(pv), ids, mask, img_indices=img_idx)
    assert out["graph_attn"].shape == (5, 6, 6)
    assert torch.allclose(out["graph_attn"].sum(dim=-1), torch.ones(5, 6), atol=1e-5)
    assert torch.allclose(out["pred_total"], out["pred_flooded"] + out["pred_non_flooded"], atol=1e-5)
    assert out["pred_total"].mean().item() < 10.0

    aifs_dir = tmp_path / "aifs_fg"
    rows = []
    for i in range(12):
        _make_dummy_image(aifs_dir / "images" / f"g_{i}.jpg", size=(224, 224), color=(i * 19 % 255, 100, 160))
        flooded = "yes" if i % 2 == 0 else "no"
        tot = 0 if i == 3 else (4 + i * 2)
        fld = (tot // 2) if (flooded == "yes" and tot > 0) else 0
        env = "low" if i % 3 == 0 else ("moderate" if i % 3 == 1 else "high")
        rows.append({"image": f"g_{i}.jpg", "buildings": tot, "flooded_buildings": fld, "environment": env, "sky": "yes", "flooded": flooded, "split": "train" if i < 8 else "test"})
    pd.DataFrame(rows).to_csv(aifs_dir / "meta.csv", index=False)

    cfg = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="floodgraph_nano",
        run_mode="train_and_eval",
        use_cv=False,
        exp_name="fg_nano_smoke",
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "out_fg"),
        data_root=str(tmp_path / "data_fg"),
        epochs=3,
        batch_size=8,
        eval_batch_size=8,
        bootstrap_iters=20,
        profile_warmup=1,
        profile_iters=1,
        save_checkpoint=True,
        save_plots=False,
        save_env_freeze=False,
        device="cpu",
        model_overrides={"vision_backbone": "tiny_cnn", "pretrained": False},
    )
    s = run_experiment(cfg)
    assert s["efficiency"]["params_total_m"] < 2.0
    assert s["train_info"]["kd_mode"] == "off_single_stage"
    assert s["metrics"]["consistency"]["rule_flooded_le_total_rate"] == 1.0
    assert 1.0 <= s["train_info"]["temperature"] <= 4.0

    cfg_r = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="floodgraph_nano",
        run_mode="eval_only",
        use_cv=False,
        exp_name="fg_nano_reload",
        checkpoint_path=s["train_info"]["checkpoint_dir"],
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "out_fg"),
        data_root=str(tmp_path / "data_fg"),
        eval_batch_size=8,
        bootstrap_iters=20,
        profile_warmup=1,
        profile_iters=1,
        save_plots=False,
        save_env_freeze=False,
        device="cpu",
        model_overrides={"vision_backbone": "tiny_cnn", "pretrained": False},
    )
    sr = run_experiment(cfg_r)
    assert sr["metrics"]["overall_accuracy"] == s["metrics"]["overall_accuracy"]


def test_floodgraph_eq_and_floodproto_end_to_end(tmp_path: Path):
    """Verify FloodGraph-EQ (CVEGC + 15d physics + OrdBridge) & FloodProto-Edge (Prototypes + Axial + Micro-MoE)."""
    from floodvqa.models.floodgraph_eq import FloodGraphEQNet, _apply_exact_group_geom
    from floodvqa.models.floodproto_edge import FloodProtoEdgeNet

    ms = get_model_presets()
    for k in ("floodgraph_eq_nano", "floodgraph_eq_atto", "floodproto_nano", "floodproto_atto"):
        assert k in ms
    assert "floodgraph_eq" in list_registered_backends()
    assert "floodproto" in list_registered_backends()

    # Exact dihedral equivariance helper check
    x = torch.randn(2, 2, 28, 28)
    xg = _apply_exact_group_geom(x, k_rot90=1, do_hflip=True)
    assert xg.shape == x.shape and torch.allclose(xg.sum(dim=(-2, -1)), x.sum(dim=(-2, -1)), atol=1e-4)

    eq_net = FloodGraphEQNet(vocab_size=24, num_classes=6, vision_backbone="tiny_cnn", pretrained=False, ord_cols=(0, 1, 2), max_count_bin=40).eval()
    pr_net = FloodProtoEdgeNet(vocab_size=24, num_classes=6, vision_backbone="tiny_cnn", pretrained=False, ord_cols=(0, 1, 2), max_count_bin=40).eval()
    with torch.no_grad():
        pv = torch.randn(2, 3, 224, 224)
        ids = torch.ones(4, 8, dtype=torch.long)
        mask = torch.ones(4, 8, dtype=torch.long)
        img_idx = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        oe = eq_net.predict_from_image_cache(eq_net.encode_image_cache(pv), ids, mask, img_indices=img_idx)
        ce = pr_net.encode_image_cache(pv)
        op = pr_net.predict_from_image_cache(ce, ids, mask, img_indices=img_idx)
    assert torch.allclose(oe["pred_total"], oe["pred_flooded"] + oe["pred_non_flooded"], atol=1e-5)
    t1, t2 = eq_net.ord_bridge.thresholds()
    assert t2.item() > t1.item() > 0.0
    assert ce["proto_maps"].shape == (2, 16, 28, 28)
    assert op["moe_weights"].shape == (4, 4) and torch.allclose(op["moe_weights"].sum(dim=-1), torch.ones(4), atol=1e-5)
    assert torch.allclose(op["pred_total"], op["pred_flooded"] + op["pred_non_flooded"], atol=1e-5)

    aifs_dir = tmp_path / "aifs_new2"
    rows = []
    for i in range(12):
        _make_dummy_image(aifs_dir / "images" / f"n_{i}.jpg", size=(224, 224), color=(i * 21 % 255, 110, 150))
        flooded = "yes" if i % 2 == 0 else "no"
        tot = 0 if i == 3 else (4 + i * 2)
        fld = (tot // 2) if (flooded == "yes" and tot > 0) else 0
        env = "low" if i % 3 == 0 else ("moderate" if i % 3 == 1 else "high")
        rows.append({"image": f"n_{i}.jpg", "buildings": tot, "flooded_buildings": fld, "environment": env, "sky": "yes", "flooded": flooded, "split": "train" if i < 8 else "test"})
    pd.DataFrame(rows).to_csv(aifs_dir / "meta.csv", index=False)

    for model_name in ("floodgraph_eq_nano", "floodproto_nano"):
        cfg = ExperimentConfig(
            dataset_name="aifloodsense",
            model_name=model_name,
            run_mode="train_and_eval",
            use_cv=False,
            exp_name=f"{model_name}_smoke",
            local_dataset_dir=str(aifs_dir),
            output_root=str(tmp_path / f"out_{model_name}"),
            data_root=str(tmp_path / f"data_{model_name}"),
            epochs=2,
            batch_size=8,
            eval_batch_size=8,
            bootstrap_iters=20,
            profile_warmup=1,
            profile_iters=1,
            save_checkpoint=True,
            save_plots=False,
            save_env_freeze=False,
            device="cpu",
            model_overrides={"vision_backbone": "tiny_cnn", "pretrained": False},
        )
        s = run_experiment(cfg)
        assert s["train_info"]["kd_mode"] == "off_single_stage"
        assert s["metrics"]["consistency"]["rule_flooded_le_total_rate"] == 1.0
        assert 1.0 <= s["train_info"]["temperature"] <= 4.0
        cfg_r = ExperimentConfig(
            dataset_name="aifloodsense",
            model_name=model_name,
            run_mode="eval_only",
            use_cv=False,
            exp_name=f"{model_name}_reload",
            checkpoint_path=s["train_info"]["checkpoint_dir"],
            local_dataset_dir=str(aifs_dir),
            output_root=str(tmp_path / f"out_{model_name}"),
            data_root=str(tmp_path / f"data_{model_name}"),
            eval_batch_size=8,
            bootstrap_iters=20,
            profile_warmup=1,
            profile_iters=1,
            save_plots=False,
            save_env_freeze=False,
            device="cpu",
            model_overrides={"vision_backbone": "tiny_cnn", "pretrained": False},
        )
        sr = run_experiment(cfg_r)
        assert sr["metrics"]["overall_accuracy"] == s["metrics"]["overall_accuracy"]


def test_floodgraph_hr_end_to_end(tmp_path: Path):
    """Verify FloodGraph-HR (stride-4 56x56/80x80 peak counter + tail Huber + soft-Gaussian count CE)."""
    from floodvqa.models.floodgraph_hr import FloodGraphHRNet

    ms = get_model_presets()
    for k in ("floodgraph_hr_atto", "floodgraph_hr_femto", "floodgraph_hr_pico", "floodgraph_hr_atto_320"):
        assert k in ms
    assert "floodgraph_hr" in list_registered_backends()

    net = FloodGraphHRNet(vocab_size=24, num_classes=6, vision_backbone="tiny_cnn", pretrained=False, img_size=224, ord_cols=(0, 1, 2), max_count_bin=40).eval()
    with torch.no_grad():
        pv = torch.randn(2, 3, 224, 224)
        ids = torch.ones(4, 8, dtype=torch.long)
        mask = torch.ones(4, 8, dtype=torch.long)
        img_idx = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        out = net.predict_from_image_cache(net.encode_image_cache(pv), ids, mask, img_indices=img_idx)
    assert torch.allclose(out["pred_total"], out["pred_flooded"] + out["pred_non_flooded"], atol=1e-5)
    assert out["pred_total"].mean().item() < 15.0
    assert (out["alg_counts"] <= 40.0).all()

    aifs_dir = tmp_path / "aifs_hr"
    rows = []
    for i in range(12):
        _make_dummy_image(aifs_dir / "images" / f"h_{i}.jpg", size=(224, 224), color=(i * 17 % 255, 130, 140))
        flooded = "yes" if i % 2 == 0 else "no"
        tot = 0 if i == 3 else (4 + i * 2)
        fld = (tot // 2) if (flooded == "yes" and tot > 0) else 0
        env = "low" if i % 3 == 0 else ("moderate" if i % 3 == 1 else "high")
        rows.append({"image": f"h_{i}.jpg", "buildings": tot, "flooded_buildings": fld, "environment": env, "sky": "yes", "flooded": flooded, "split": "train" if i < 8 else "test"})
    pd.DataFrame(rows).to_csv(aifs_dir / "meta.csv", index=False)

    cfg = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="floodgraph_hr_atto",
        run_mode="train_and_eval",
        use_cv=False,
        exp_name="fg_hr_smoke",
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "out_hr"),
        data_root=str(tmp_path / "data_hr"),
        epochs=2,
        batch_size=8,
        eval_batch_size=8,
        bootstrap_iters=20,
        profile_warmup=1,
        profile_iters=1,
        save_checkpoint=True,
        save_plots=False,
        save_env_freeze=False,
        device="cpu",
        model_overrides={"vision_backbone": "tiny_cnn", "pretrained": False},
    )
    s = run_experiment(cfg)
    assert s["train_info"]["kd_mode"] == "off_single_stage"
    assert s["metrics"]["consistency"]["rule_flooded_le_total_rate"] == 1.0
    assert 1.0 <= s["train_info"]["temperature"] <= 4.0

    cfg_r = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="floodgraph_hr_atto",
        run_mode="eval_only",
        use_cv=False,
        exp_name="fg_hr_reload",
        checkpoint_path=s["train_info"]["checkpoint_dir"],
        local_dataset_dir=str(aifs_dir),
        output_root=str(tmp_path / "out_hr"),
        data_root=str(tmp_path / "data_hr"),
        eval_batch_size=8,
        bootstrap_iters=20,
        profile_warmup=1,
        profile_iters=1,
        save_plots=False,
        save_env_freeze=False,
        device="cpu",
        model_overrides={"vision_backbone": "tiny_cnn", "pretrained": False},
    )
    sr = run_experiment(cfg_r)
    assert sr["metrics"]["overall_accuracy"] == s["metrics"]["overall_accuracy"]

def test_rescuenet_zip_loader_and_binned_counts(tmp_path: Path):
    import io
    import zipfile

    from floodvqa.data.rescuenet import load_rescuenet

    raw_zip = tmp_path / "RescueNet-VQA.zip"
    nested_buf = io.BytesIO()
    with zipfile.ZipFile(nested_buf, "w") as nz:
        nz.writestr(
            "data/train_annotations.json",
            json.dumps(
                [
                    {"Image_ID": 1001, "Question": "How many buildings?", "Ground_Truth": "5-10", "Question_Type": "Simple_Counting"},
                    {"Image_ID": 1001, "Question": "How many damaged buildings?", "Ground_Truth": "10+", "Question_Type": "Complex_Counting"},
                    {"Image_ID": 1002, "Question": "Are there destroyed buildings?", "Ground_Truth": "yes", "Question_Type": "Building_Condition_Recognition"},
                    {"Image_ID": 1002, "Question": "What is the condition of road?", "Ground_Truth": "Covered in Debris", "Question_Type": "Road_Condition_Recognition"},
                    {"Image_ID": 1003, "Question": "Level of damage?", "Ground_Truth": "Major Damage", "Question_Type": "Level_of_Damage"},
                    {"Image_ID": 1003, "Question": "Need urgent recovery?", "Ground_Truth": "no", "Question_Type": "Risk_Assessment"},
                    {"Image_ID": 1004, "Question": "How dense is the area?", "Ground_Truth": "high", "Question_Type": "Density_Estimation"},
                    {"Image_ID": 1004, "Question": "Damage of largest building?", "Ground_Truth": "no damaged buildings/houses", "Question_Type": "Positional"},
                    {"Image_ID": 1005, "Question": "Change in building count?", "Ground_Truth": "yes", "Question_Type": "Change_Detection"},
                ]
            ),
        )
        nz.writestr(
            "data/val_annotations.json",
            json.dumps(
                [
                    {"Image_ID": 2001, "Question": "How many buildings?", "Ground_Truth": "5-10", "Question_Type": "Simple_Counting"},
                    {"Image_ID": 2001, "Question": "Level of damage?", "Ground_Truth": "Minor Damage", "Question_Type": "Level_of_Damage"},
                ]
            ),
        )

    def _jpg_bytes(color):
        buf = io.BytesIO()
        Image.new("RGB", (640, 480), color=color).save(buf, format="JPEG")
        return buf.getvalue()

    img_zip_buf = io.BytesIO()
    with zipfile.ZipFile(img_zip_buf, "w", compression=zipfile.ZIP_STORED) as iz:
        for iid, col in ((1001, (10, 20, 30)), (1002, (40, 50, 60)), (1003, (70, 80, 90)), (1004, (100, 110, 120)), (1005, (130, 140, 150)), (2001, (160, 170, 180)), (3001, (190, 200, 210)), (3002, (220, 230, 240))):
            if iid == 1001:
                iz.writestr(f"Images/michael_{iid}_orig.JPG", _jpg_bytes(col))
            else:
                iz.writestr(f"Images/michael_{iid}.JPG", _jpg_bytes(col))
        iz.writestr("Images/1001_mask.png", _jpg_bytes((0, 0, 0)))

    with zipfile.ZipFile(raw_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("data.zip", nested_buf.getvalue())
        zf.writestr("data/label_to_class.json", json.dumps({"0": "5-10", "1": "10+"}))
        zf.writestr(
            "data/test_annotations.json",
            json.dumps(
                [
                    {"Image_ID": 3001, "Question": "How many buildings?", "Ground_Truth": "5-10", "Question_Type": "Simple_Counting"},
                    {"Image_ID": 3001, "Question": "How many buildings are damaged?", "Ground_Truth": "10+", "Question_Type": "Complex_Counting"},
                    {"Image_ID": 3002, "Question": "Level of damage?", "Ground_Truth": "Major Damage", "Question_Type": "Level_of_Damage"},
                ]
            ),
        )
        zf.writestr("Images/images.zip", img_zip_buf.getvalue())

    splits = load_rescuenet(cache_dir=tmp_path / "rn_cache", local_dir=raw_zip, prepack_size=320)
    assert len(splits["train"]) == 9 and len(splits["val"]) == 2 and len(splits["test"]) == 3
    answers = {s.answer for s in splits["train"]}
    assert "5-10" in answers and "10+" in answers
    assert "covered in debris" in answers and "major damage" in answers
    assert "no damaged buildings/houses" in answers
    assert all((not s.is_counting and s.answer_num is None) for s in splits["train"] + splits["test"])
    cats = {s.category for s in splits["train"]}
    assert {"simple_counting", "complex_counting", "building_condition", "road_condition", "level_of_damage", "risk_assessment", "density_estimation", "positional", "change_detection"} == cats
    with Image.open(splits["train"][0].image_path) as im:
        assert max(im.size) == 320

    cfg = ExperimentConfig(
        dataset_name="rescuenet",
        model_name="floodgraph_hr_femto_320",
        run_mode="train_and_eval",
        use_cv=None,
        exp_name="rn_hr_smoke",
        local_dataset_dir=str(tmp_path / "rn_cache" / "rescuenet"),
        output_root=str(tmp_path / "out_rn"),
        data_root=str(tmp_path / "data_rn"),
        epochs=1,
        batch_size=4,
        eval_batch_size=4,
        bootstrap_iters=20,
        profile_warmup=1,
        profile_iters=1,
        save_checkpoint=False,
        save_plots=False,
        save_env_freeze=False,
        device="cpu",
        model_overrides={"vision_backbone": "tiny_cnn", "pretrained": False},
    )
    sr = run_experiment(cfg)
    assert sr["metrics"]["counting"].get("rmse") is None
    assert sr["metrics"]["counting"]["n"] == 0
    assert sr["metrics"]["n_total"] == 3
