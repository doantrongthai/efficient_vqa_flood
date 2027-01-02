"""Comprehensive end-to-end tests for efficient_vqa_flood (no network/GPU required)."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from floodvqa.config import ExperimentConfig, get_dataset_presets, get_model_presets, get_recommended_recipe, resolve_config_recipe
from floodvqa.data.aifloodsense import load_aifloodsense
from floodvqa.data.floodnet import load_floodnet_local
from floodvqa.data.registry import DatasetBundle, build_integrity_report, load_dataset_bundle, make_kfold_bundles
from floodvqa.data.rescuenet import load_rescuenet
from floodvqa.data.transforms import gpu_batch_transform, pil_to_uint8_tensor
from floodvqa.eval.metrics import (
    compute_all_metrics,
    compute_consistency_metrics,
)
from floodvqa.eval.profiler import profile_model_efficiency
from floodvqa.eval.stats import aggregate_seed_summaries, bootstrap_ci, mcnemar_test, paired_bootstrap_test
from floodvqa.models.base import (
    _count_torch_params,
    build_model,
    list_registered_backends,
    make_prediction,
)
from floodvqa.models.floodgraph_hr import FloodGraphHRNet
from floodvqa.models.hf_vlm import BLIP2Model, ViLTModel
from floodvqa.models.official_baselines import OpenVQAQuestionTokenizer, OpenVQAWarmupOptimizer
from floodvqa.reporting import export_master_comparison, plot_pareto_comparison
from floodvqa.reporting.plots import plot_training_curve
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
from floodvqa.utils import atomic_torch_save, load_resume_checkpoint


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
    assert list(ds.keys()) == ["floodnet", "aifloodsense", "rescuenet"]

    expected_models = {
        "majority_class",
        "kane2022_cnx_mul",
        "kane2022_r50_mul",
        "kane2022_cnx_cat",
        "kane2022_cnx_attn",
        "kane2022_vilt",
        "mfb_coatt_official",
        "mfh_coatt_official",
        "vilt_b32",
        "blip2_opt_2_7b",
        "smolvlm_500m",
        "smolvlm_2b",
        "qwen2_vl_2b",
        "qwen2_5_vl_3b",
        "qwen2_5_vl_7b",
        "floodgraph_hr_femto_320",
        "floodgraph_hr_femto",
        "floodgraph_hr_v2_femto_320",
        "floodgraph_hr_v2_femto",
    }
    assert set(ms.keys()) == expected_models
    assert list_registered_backends() == [
        "blip2",
        "floodgraph_hr",
        "kane2022",
        "majority",
        "openvqa_mfb",
        "qwen_vl",
        "smolvlm",
        "vilt",
    ]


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
    # 1. AIFloodSense wide CSV with short non-question column headers -> fallback canonical questions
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
    assert len(splits["train"]) == 20
    assert len(splits["test"]) == 10
    assert all(s.question.endswith("?") for s in splits["train"])

    # 2. Official AIFloodSense-VQA-*.csv -> MUST preserve exact paper question headers verbatim!
    aifs_real = tmp_path / "aifs_real_schema"
    for i in range(5):
        _make_dummy_image(aifs_real / "imgs" / f"{i:03d}.jpg")
    official_qs = {
        "How many buildings are in the image?",
        "What environment is flooded?",
        "Is there sky present?",
        "Is the image flooded?",
        "How many buildings are flooded?",
    }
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
    assert len(real_splits["train"]) == 15
    assert len(real_splits["test"]) == 10
    assert {s.question for s in real_splits["train"]} == official_qs
    assert {s.question for s in real_splits["test"]} == official_qs

    # 3. FloodNet local JSON (with missing test GT warning)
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
    assert len(fn_splits["test"]) == 0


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


def test_end_to_end_runner_tables_and_plots(tmp_path: Path):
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

    aifs_nosplit = tmp_path / "aifs_nosplit"
    _make_dummy_image(aifs_nosplit / "images" / "a.jpg")
    pd.DataFrame([{"image": "a.jpg", "buildings": 3, "flooded_buildings": 1, "environment": "rural", "sky": "no", "flooded": "yes"}]).to_csv(
        aifs_nosplit / "meta.csv", index=False
    )
    ns_splits = load_aifloodsense(cache_dir=tmp_path / "cache2", local_dir=aifs_nosplit)
    assert len(ns_splits["train"]) == 5 and len(ns_splits["test"]) == 0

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

    m_cat = VQAModel().eval()
    assert m_cat.linstack[0].in_features == 1536 + 1024
    assert m_cat.linstack[-1].out_features == 56
    with torch.no_grad():
        got = m_cat((img_1536, txt_1024))
        ref = m_cat.linstack(torch.concat([img_1536, txt_1024], dim=-1))
    assert got.shape == (4, 56)
    assert torch.allclose(got, ref, atol=1e-6)

    m_mul = VQAModelProduct().eval()
    with torch.no_grad():
        got = m_mul((img_1536, txt_1024))
        ref = m_mul.linstack(m_mul.image(img_1536) * m_mul.txt(txt_1024))
    assert got.shape == (4, 56)
    assert torch.allclose(got, ref, atol=1e-6)

    m_add = VQAModelAdd().eval()
    with torch.no_grad():
        got = m_add((img_1536, txt_1024))
        ref = m_add.linstack(m_add.image(img_1536) + m_add.txt(txt_1024))
    assert got.shape == (4, 56)
    assert torch.allclose(got, ref, atol=1e-6)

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


def test_openvqa_mfb_official_forward_and_optim_equivalence():
    """Verify vendored MILVLG/openvqa MFB/MFH + CoAtt defaults, tokenizer, WarmupOptimizer & forward trace."""
    import torch.nn.functional as F
    from floodvqa.third_party.openvqa_mfb.net import Net, OpenVQAMFBCfgs

    defaults = OpenVQAMFBCfgs()
    assert (defaults.MFB_K, defaults.MFB_O, defaults.LSTM_OUT_SIZE, defaults.HIDDEN_SIZE, defaults.WORD_EMBED_SIZE) == (
        5, 1000, 1024, 512, 300
    )
    assert (defaults.I_GLIMPSES, defaults.Q_GLIMPSES) == (2, 2)
    assert defaults.DROPOUT_R == pytest.approx(0.1)

    # Exact upstream tokenizer behavior (max_token=14, strip punctuation, split '-' and '/')
    tok = OpenVQAQuestionTokenizer.fit(["Is this urban/peri-urban, or non-flooded?"], max_len=14)
    assert tok.vocab["PAD"] == 0 and tok.vocab["UNK"] == 1 and tok.vocab["CLS"] == 2
    ids, mask = tok.encode("Is this urban/peri-urban, or non-flooded?")
    assert len(ids) == 14 and len(mask) == 14
    assert "urban" in tok.vocab and "peri" in tok.vocab and "non" in tok.vocab

    # Exact upstream WarmupOptimizer quarter-steps over warmup_epoch=3 (4-epoch span)
    dummy_p = nn.Parameter(torch.zeros(2))
    raw_opt = torch.optim.Adam([dummy_p], lr=0.0, betas=(0.9, 0.99), eps=1e-9)
    wopt = OpenVQAWarmupOptimizer(lr_base=7e-4, optimizer=raw_opt, data_size=640, batch_size=64, warmup_epoch=3)
    # 10 steps/epoch * 4 = 40 steps -> quarter milestones at steps 10, 20, 30
    assert wopt.rate(1) == pytest.approx(7e-4 * 0.25)
    assert wopt.rate(10) == pytest.approx(7e-4 * 0.25)
    assert wopt.rate(11) == pytest.approx(7e-4 * 0.50)
    assert wopt.rate(21) == pytest.approx(7e-4 * 0.75)
    assert wopt.rate(31) == pytest.approx(7e-4 * 1.00)
    wopt.adjust_lr(0.5)
    assert wopt.rate(35) == pytest.approx(3.5e-4)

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
        q_ix = torch.randint(0, 30, (3, 14))

        with torch.no_grad():
            got = net(img_f, q_ix)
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
            return [self.conv(x)]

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
        cfg_m = resolve_config_recipe(
            ExperimentConfig(
                dataset_name="rescuenet",
                model_name=model_name,
                epochs=2,
                batch_size=8,
                eval_batch_size=8,
                device="cpu",
                model_overrides={
                    "hidden_size": 32,
                    "mfb_k": 4,
                    "mfb_o": 16,
                    "lstm_out_size": 24,
                    "word_embed_size": 12,
                },
            )
        )
        assert cfg_m.lr == pytest.approx(7e-4)
        mm = build_model(cfg_m, "cpu")
        mm.eval_tf = transforms.Compose([transforms.Resize((28, 28)), transforms.ToTensor()])
        mm.vision_encoder = _StubSpatialVision(16).eval()
        for p in mm.vision_encoder.parameters():
            p.requires_grad = False
        mm.feat_shape = (49, 16)

        info_m = mm.fit(tr_s, va_s)
        assert info_m["trained"] is True and info_m["epochs"] == 2
        assert info_m["loss_reduction"] == "sum"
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


def test_vilt_and_blip2_upstream_fidelity_fixes(tmp_path: Path):
    """Offline unit tests verifying BLIP-2 32-<image>-token masking + EOS + rank-8 LoRA and ViLT upstream modes."""
    samples = _build_synthetic_samples(tmp_path)
    tr_s = [s for s in samples if s.split == "train"][:10]
    va_s = [s for s in samples if s.split == "val"][:4]

    # --- 1. BLIP-2 upstream fixes (arXiv:2512.17432 Sec 4.3) ---
    cfg_b = resolve_config_recipe(ExperimentConfig(dataset_name="aifloodsense", model_name="blip2_opt_2_7b", use_cv=False, device="cpu"))
    assert (cfg_b.epochs, cfg_b.lr, cfg_b.val_ratio_if_missing) == (15, 1e-4, 0.0)
    bm: BLIP2Model = build_model(cfg_b, "cpu")  # type: ignore[assignment]
    lh = bm._resolved_lora_hparams()
    assert (lh["r"], lh["lora_alpha"], lh["lora_dropout"], lh["target_modules"]) == (8, 16, 0.05, ["q_proj", "v_proj"])
    assert bm.use_4bit is False

    # Supervised prompt uses exact question (no verbose output hint); zero-shot uses concise instruction
    assert bm._format_prompt(tr_s[0]) == f"Question: {tr_s[0].question} Answer:"
    cfg_b_zs = ExperimentConfig(dataset_name="aifloodsense", model_name="blip2_opt_2_7b", run_mode="zero_shot", device="cpu")
    bm_zs: BLIP2Model = build_model(cfg_b_zs, "cpu")  # type: ignore[assignment]
    assert "Reply with only" in bm_zs._format_prompt(tr_s[0])

    # Simulate HuggingFace Blip2Processor prepending 32 `<image>` query tokens (id=50265) + BOS (id=2) + EOS (id=2 / 50118)
    class _FakeBlip2Tok:
        eos_token = "</s>"
        eos_token_id = 999
        pad_token_id = 1

        def encode_text(self, text: str) -> list[int]:
            has_eos = text.endswith("</s>")
            core = text[: -len("</s>")] if has_eos else text
            toks = [10 + (abs(hash(w)) % 80) for w in core.split()]
            if has_eos:
                toks.append(self.eos_token_id)
            return [2] + toks

    class _FakeBlip2Proc:
        def __init__(self):
            self.tokenizer = _FakeBlip2Tok()

        def __call__(self, images, text, return_tensors="pt"):
            # Prepend 32 `<image>` query tokens just like transformers>=4.43 Blip2Processor!
            ids = [50265] * 32 + self.tokenizer.encode_text(text)
            return {
                "pixel_values": torch.zeros(1, 3, 224, 224),
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
            }

    bm.processor = _FakeBlip2Proc()
    bm.model = SimpleNamespace(device=torch.device("cpu"))
    tr_batch = bm._prepare_train_inputs(tr_s[2])  # answer = "yes"
    in_ids = tr_batch["input_ids"][0].tolist()
    lbls = tr_batch["labels"][0].tolist()
    # All 32 `<image>` tokens AND all prompt tokens must be masked (-100), leaving ONLY `[ans_tok, 999 (</s>)]`!
    unmasked = [x for x in lbls if x != -100]
    assert len(unmasked) == 2
    assert unmasked[-1] == 999  # EOS token is explicitly supervised!
    assert all(x == -100 for x in lbls[:32])  # zero `<image>` tokens leaked into CausalLM loss!
    assert in_ids[-2:] == unmasked

    # --- 2. ViLT AIFloodSense mode (arXiv:2512.17432 Sec 4.3: vilt-b32-mlm, native proc, eff_bs=72, lr=5e-6, ep=60) ---
    cfg_va = resolve_config_recipe(ExperimentConfig(dataset_name="aifloodsense", model_name="vilt_b32", use_cv=False, device="cpu"))
    assert (cfg_va.epochs, cfg_va.batch_size, cfg_va.grad_accum_steps, cfg_va.lr, cfg_va.val_ratio_if_missing) == (
        60, 18, 4, 5e-6, 0.0
    )
    vm_a: ViLTModel = build_model(cfg_va, "cpu")  # type: ignore[assignment]
    assert vm_a.preset["hf_model_id"] == "dandelin/vilt-b32-mlm"
    assert vm_a.use_native_processor is True
    assert vm_a.loss_type == "hf_bce"

    # Verify ViLT grad_accum_steps=2 executes cleanly without clamping batch_size or lr
    class _StubViltBatch(dict):
        def to(self, device):
            return self

    class _StubViltProc:
        def __call__(self, imgs, qs, **kwargs):
            b = len(imgs)
            return _StubViltBatch(
                pixel_values=torch.zeros(b, 3, 32, 32),
                input_ids=torch.ones(b, 6, dtype=torch.long),
            )

    class _StubViltNet(nn.Module):
        def __init__(self, hidden=8, num_labels=2):
            super().__init__()
            self.backbone = nn.Linear(32, hidden)
            self.classifier = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, num_labels))
            self.config = SimpleNamespace(num_labels=num_labels, id2label={i: f"LABEL_{i}" for i in range(num_labels)}, label2id={})

        def forward(self, pixel_values, input_ids, labels=None):
            x = pixel_values.mean(dim=(1, 2))  # (B, 32)
            logits = self.classifier(self.backbone(x))
            loss = None
            if labels is not None:
                loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="mean") * labels.shape[1]
            return SimpleNamespace(logits=logits, loss=loss)

    cfg_v_fit = ExperimentConfig(
        dataset_name="aifloodsense",
        model_name="vilt_b32",
        epochs=2,
        batch_size=3,
        eval_batch_size=4,
        grad_accum_steps=2,
        lr=5e-6,
        resume_training=False,
        device="cpu",
    )
    vm_fit: ViLTModel = build_model(cfg_v_fit, "cpu")  # type: ignore[assignment]
    vm_fit.processor = _StubViltProc()
    vm_fit.model = _StubViltNet(hidden=8, num_labels=2)
    vm_fit.id2label = {0: "LABEL_0", 1: "LABEL_1"}
    info_vf = vm_fit.fit(tr_s, va_s)
    assert info_vf["trained"] is True
    assert info_vf["loss_type"] == "hf_bce"
    assert info_vf["effective_batch_size"] == 6
    assert info_vf["lr_used"] == pytest.approx(5e-6)

    # --- 3. Kane2022 Official ViLT mode (Floodnet_vilt.ipynb Cells 7, 12, 23: frozen backbone + appended 3129->C head) ---
    cfg_kv = resolve_config_recipe(ExperimentConfig(dataset_name="floodnet", model_name="kane2022_vilt", epochs=1, resume_training=False, device="cpu"))
    assert (cfg_kv.batch_size, cfg_kv.lr) == (1, 5e-5)
    vm_k: ViLTModel = build_model(cfg_kv, "cpu")  # type: ignore[assignment]
    assert vm_k.head_mode == "kane2022_append_frozen" and vm_k.img_size == 512 and vm_k.max_text_len == 40
    vm_k.processor = _StubViltProc()
    vm_k.model = _StubViltNet(hidden=8, num_labels=12)  # pretend 12-class pretrained VQA-v2 head
    vm_k.id2label = {i: f"old_{i}" for i in range(12)}
    info_kv = vm_k.fit(tr_s, va_s)
    assert info_kv["trained"] is True and info_kv["loss_type"] == "ce"
    assert all(not p.requires_grad for p in vm_k.model.backbone.parameters())
    assert all(p.requires_grad for p in vm_k.model.classifier.parameters())
    assert len(vm_k.model.classifier) == 7  # original 4 + appended LayerNorm, GELU, Linear

    ckpt_kv = tmp_path / "ckpt_kane_vilt"
    vm_k.save_checkpoint(str(ckpt_kv))
    preds_kv1 = vm_k.predict(va_s)
    vm_k2: ViLTModel = build_model(cfg_kv, "cpu")  # type: ignore[assignment]
    vm_k2.processor = _StubViltProc()
    vm_k2.model = _StubViltNet(hidden=8, num_labels=12)
    vm_k2.load_checkpoint(str(ckpt_kv))
    preds_kv2 = vm_k2.predict(va_s)
    assert [p.pred_answer for p in preds_kv1] == [p.pred_answer for p in preds_kv2]


def test_audit_fixes_regression(tmp_path: Path):
    """Regression tests covering 4-bit param counting, profiler guard, clustered bootstrap, consistency & aggregation."""
    class _Fake4BitModule(nn.Module):
        def __init__(self):
            super().__init__()
            packed = torch.zeros(4096, dtype=torch.uint8)
            p = nn.Parameter(packed, requires_grad=False)
            p.quant_state = SimpleNamespace(shape=(64, 128))
            self.qweight = p
            self.lora = nn.Linear(8, 4, bias=False)

    pinfo = _count_torch_params(_Fake4BitModule())
    assert pinfo["quantized_4bit_detected"] is True
    assert pinfo["params_total"] == 8192 + 32
    assert pinfo["params_trainable"] == 32
    assert pinfo["est_size_mb"] == round((4096 + 32 * 4) / (1024**2), 2)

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

    pa = [make_prediction(s, s.answer, pred_num_override=s.answer_num).to_dict() for s in dummy_s]
    pb = [make_prediction(s, "wrong", pred_num_override=99.0 if s.is_counting else None).to_dict() for s in dummy_s]
    pboot = paired_bootstrap_test(pa, pb, n_iters=100, seed=42, cluster_by_image=True)
    assert pboot["cluster_by_image"] is True and pboot["diff_a_minus_b"] == 1.0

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

    all_m = compute_all_metrics([make_prediction(s_fld, "2", pred_num_override=2.0)])
    assert all_m["per_category"]["complex_counting"]["f1_macro"] is None

    # ViLT head warm-start check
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
    assert n_cls == 3 and vm.model.classifier[-1].out_features == 3
    yes_idx = vm.model.config.label2id["yes"]
    assert torch.allclose(vm.model.classifier[-1].weight[yes_idx], torch.full((8,), 1.25))

    s_maj = {
        "exp_name": "maj", "dataset_name": "floodnet", "model_name": "majority_class", "run_mode": "zero_shot",
        "metrics": {"overall_accuracy": 0.4, "non_counting": {"f1_macro": 0.3}, "counting": {"exact_acc": 0.1, "within_1_acc": 0.2, "rmse": 5.0, "mae": 4.0}, "consistency": {"overall_consistency_rate": 1.0}, "calibration": {"ece": 0.1, "aurc": 0.5}},
        "efficiency": {"params_total_m": 0.0, "latency_mean_ms": 0.01},
    }
    s_real = {
        "exp_name": "real", "dataset_name": "floodnet", "model_name": "floodgraph_hr_femto_320", "run_mode": "train_and_eval",
        "metrics": {"overall_accuracy": 0.85, "non_counting": {"f1_macro": 0.8}, "counting": {"exact_acc": 0.35, "within_1_acc": 0.6, "rmse": 2.0, "mae": 1.5}, "consistency": {"overall_consistency_rate": 0.99}, "calibration": {"ece": 0.05, "aurc": 0.1}},
        "efficiency": {"params_total_m": 5.77, "latency_mean_ms": 20.4},
    }
    master_out = export_master_comparison([s_maj, s_real], tmp_path / "master_fix")
    tex = master_out["master_tex"].read_text(encoding="utf-8")
    maj_line = next(ln for ln in tex.splitlines() if "majority\\_class" in ln)
    real_line = next(ln for ln in tex.splitlines() if "floodgraph\\_hr\\_femto\\_320" in ln)
    assert "\\textbf{0.00}" not in maj_line
    assert "\\textbf{5.77}" in real_line
    assert "\\textbf{20.4}" in real_line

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
    ms = get_model_presets()
    for name, preset in ms.items():
        assert "recommended_recipe" in preset, f"Missing recommended_recipe on {name}"

    r_kane = get_recommended_recipe("kane2022_cnx_mul", "floodnet")
    assert (r_kane["epochs"], r_kane["batch_size"], r_kane["lr"]) == (100, 128, 3e-4)

    r_kvilt = get_recommended_recipe("kane2022_vilt", "floodnet")
    assert (r_kvilt["epochs"], r_kvilt["batch_size"], r_kvilt["lr"]) == (5, 1, 5e-5)

    r_mfb_fn = get_recommended_recipe("mfb_coatt_official", "floodnet")
    r_mfb_rn = get_recommended_recipe("mfb_coatt_official", "rescuenet")
    assert (r_mfb_fn["epochs"], r_mfb_fn["batch_size"], r_mfb_fn["lr"]) == (26, 64, 7e-4)
    assert (r_mfb_rn["epochs"], r_mfb_rn["batch_size"], r_mfb_rn["lr"]) == (13, 64, 7e-4)

    r_vilt_fn = get_recommended_recipe("vilt_b32", "floodnet")
    r_vilt_ai = get_recommended_recipe("vilt_b32", "aifloodsense")
    assert (r_vilt_fn["epochs"], r_vilt_fn["lr"]) == (15, 2e-5)
    assert (r_vilt_ai["epochs"], r_vilt_ai["batch_size"], r_vilt_ai["grad_accum_steps"], r_vilt_ai["lr"], r_vilt_ai["val_ratio_if_missing"]) == (
        60, 18, 4, 5e-6, 0.0
    )

    r_blip_fn = get_recommended_recipe("blip2_opt_2_7b", "floodnet")
    r_blip_ai = get_recommended_recipe("blip2_opt_2_7b", "aifloodsense")
    assert (r_blip_fn["epochs"], r_blip_fn["grad_accum_steps"]) == (3, 8)
    assert (r_blip_ai["epochs"], r_blip_ai["lr"], r_blip_ai["val_ratio_if_missing"]) == (15, 1e-4, 0.0)

    r_hr_rn = get_recommended_recipe("floodgraph_hr_femto_320", "rescuenet")
    assert (r_hr_rn["epochs"], r_hr_rn["lr"]) == (45, 3.5e-4)

    cfg = resolve_config_recipe(ExperimentConfig(dataset_name="floodnet", model_name="kane2022_cnx_mul", epochs=25))
    assert cfg.epochs == 25 and cfg.batch_size == 128 and cfg.lr == 3e-4
    assert "manual overrides: epochs=25" in (cfg.recipe_source or "")

    c_ai = resolve_config_recipe(ExperimentConfig(dataset_name="aifloodsense", model_name="kane2022_cnx_mul"))
    assert c_ai.use_cv is True and c_ai.n_folds == 5
    c_fn = resolve_config_recipe(ExperimentConfig(dataset_name="floodnet", model_name="kane2022_cnx_mul"))
    assert c_fn.use_cv is False
    c_rn = resolve_config_recipe(ExperimentConfig(dataset_name="rescuenet", model_name="floodgraph_hr_femto_320"))
    assert c_rn.use_cv is False


def test_resume_continue_training_and_cache_transforms(tmp_path: Path):
    """Verify uint8 RAM cache + GPU aug, atomic per-epoch resume (2 -> 4 ep), corrupt .bak fallback, and VLM curve plot."""
    img_path = _make_dummy_image(tmp_path / "t_img.jpg", size=(128, 96))
    u8 = pil_to_uint8_tensor(Image.open(img_path), img_size=64)
    assert u8.dtype == torch.uint8 and u8.shape == (3, 64, 64)
    batch = torch.stack([u8, u8])
    out_tr = gpu_batch_transform(batch, train=True, vflip_p=0.5, rot90=True, noise_std=0.01)
    out_ev = gpu_batch_transform(batch, train=False)
    assert out_tr.shape == (2, 3, 64, 64) and torch.isfinite(out_tr).all()
    assert out_ev.shape == (2, 3, 64, 64) and torch.allclose(out_ev[0], out_ev[1], atol=1e-6)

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

    # Also verify val_ratio_if_missing=0.0 keeps full official train split uncarved when use_cv=False!
    b_full = load_dataset_bundle(
        "aifloodsense",
        ExperimentConfig(dataset_name="aifloodsense", model_name="blip2_opt_2_7b", use_cv=False, val_ratio_if_missing=0.0, local_dataset_dir=str(aifs_dir)),
    )
    assert len(b_full.train) == 35 and len(b_full.val) == 0 and len(b_full.test) == 15

    base_kwargs = dict(
        dataset_name="aifloodsense",
        model_name="floodgraph_hr_femto",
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
        model_overrides={"vision_backbone": "tiny_cnn", "pretrained": False},
    )

    s2 = run_experiment(ExperimentConfig(**base_kwargs, epochs=2))
    assert s2["train_info"]["resumed_from_epoch"] == 0
    assert len(s2["train_info"]["history"]) == 2
    assert (tmp_path / "out_res" / "resume_smoke" / "_resume" / "epoch_state.pt").exists()

    s4 = run_experiment(ExperimentConfig(**base_kwargs, epochs=4))
    assert s4["train_info"]["resumed_from_epoch"] == 2
    assert [h["epoch"] for h in s4["train_info"]["history"]] == [1, 2, 3, 4]

    s4_again = run_experiment(ExperimentConfig(**base_kwargs, epochs=4))
    assert s4_again["train_info"]["resumed_from_epoch"] == 4
    assert len(s4_again["train_info"]["history"]) == 4

    rdir = tmp_path / "corrupt_resume"
    rfile = rdir / "epoch_state.pt"
    atomic_torch_save({"epoch": 1}, rfile)
    atomic_torch_save({"epoch": 2}, rfile)
    assert load_resume_checkpoint(rdir)["epoch"] == 2
    rfile.write_bytes(b"")
    assert load_resume_checkpoint(rdir)["epoch"] == 1
    (rdir / "epoch_state.pt.bak").write_bytes(b"corrupt")
    assert load_resume_checkpoint(rdir) is None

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
        clean_lines = [
            (ln[: len(ln) - len(ln.lstrip())] + "pass") if ln.lstrip().startswith(("!", "%")) else ln
            for ln in src.splitlines()
        ]
        compile("\n".join(clean_lines), f"cell_{i}", "exec")


def test_floodgraph_hr_end_to_end(tmp_path: Path):
    """Verify FloodGraph-HR (stride-4 56x56/80x80 peak counter + 6x6 EGR + tail Huber + soft-Gaussian count CE)."""
    ms = get_model_presets()
    for k in ("floodgraph_hr_femto_320", "floodgraph_hr_femto", "floodgraph_hr_v2_femto_320", "floodgraph_hr_v2_femto"):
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
        model_name="floodgraph_hr_femto",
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
        model_name="floodgraph_hr_femto",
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


def test_floodgraph_hr_ablation_switches(tmp_path: Path):
    """Verify every FloodGraph-HR ablation flag runs cleanly & preserves default champion layout."""
    pv = torch.randn(2, 3, 224, 224)
    ids = torch.ones(4, 8, dtype=torch.long)
    mask = torch.ones(4, 8, dtype=torch.long)
    img_idx = torch.tensor([0, 0, 1, 1], dtype=torch.long)

    # 1. Pyramid stride ablations change spatial resolution cleanly and drop unused conv layers
    for mode, expected_hw in (("stride4", (56, 56)), ("stride8", (28, 28)), ("stride16", (14, 14))):
        net = FloodGraphHRNet(vocab_size=24, num_classes=6, vision_backbone="tiny_cnn", pretrained=False, img_size=224, pyr_mode=mode, ord_cols=(0, 1, 2)).eval()
        with torch.no_grad():
            f4, f8, f16, f32 = net.vision(pv)
            pyr = net.pyramid(f4, f8, f16, f32)
            assert pyr["p4"].shape[-2:] == expected_hw
            out = net.predict_from_image_cache(net.encode_image_cache(pv), ids, mask, img_indices=img_idx)
            assert torch.allclose(out["pred_total"], out["pred_flooded"] + out["pred_non_flooded"], atol=1e-5)

    # 2. All single-component disable flags work on synthetic AIFloodSense end-to-end (fit + predict + ablation_config logged)
    aifs_dir = tmp_path / "aifs_abl"
    rows = []
    for i in range(10):
        _make_dummy_image(aifs_dir / "images" / f"a_{i}.jpg", size=(224, 224), color=(i * 19 % 255, 110, 140))
        flooded = "yes" if i % 2 == 0 else "no"
        tot = 0 if i == 1 else (4 + i * 2)
        fld = (tot // 2) if (flooded == "yes" and tot > 0) else 0
        env = "low" if i % 3 == 0 else ("moderate" if i % 3 == 1 else "high")
        rows.append({"image": f"a_{i}.jpg", "buildings": tot, "flooded_buildings": fld, "environment": env, "sky": "yes", "flooded": flooded, "split": "train" if i < 7 else "test"})
    pd.DataFrame(rows).to_csv(aifs_dir / "meta.csv", index=False)

    ablation_cases = [
        {"pyr_mode": "stride16"},
        {"use_hf_laplacian": False, "use_peak_counter": False},
        {"use_contact_ring": False, "graph_layers": 0, "use_physics_desc": False},
        {"use_density_head": False, "use_ord_bridge": False, "use_cnt_feedback": False},
        {"use_dfl_head": False, "use_bayes_hurdle": False, "use_kendall": False, "use_ema_eval": False, "use_temp_scaling": False},
        {"use_gauss_count_ce": False, "use_dfl_loss": False, "tail_alpha": 0.0},
    ]
    for idx, ov in enumerate(ablation_cases):
        cfg = ExperimentConfig(
            dataset_name="aifloodsense",
            model_name="floodgraph_hr_femto",
            run_mode="train_and_eval",
            use_cv=False,
            exp_name=f"abl_{idx}",
            local_dataset_dir=str(aifs_dir),
            output_root=str(tmp_path / "out_abl"),
            data_root=str(tmp_path / "data_abl"),
            epochs=1,
            batch_size=8,
            eval_batch_size=8,
            bootstrap_iters=10,
            profile_warmup=1,
            profile_iters=1,
            save_checkpoint=False,
            save_plots=False,
            save_env_freeze=False,
            device="cpu",
            model_overrides={"vision_backbone": "tiny_cnn", "pretrained": False, **ov},
        )
        s = run_experiment(cfg)
        for k, v in ov.items():
            assert s["train_info"]["ablation_config"][k] == v
        if ov.get("use_kendall") is False:
            assert s["train_info"]["history"][-1]["kw"] == {"aux": 1.0, "cls": 1.0, "cnt": 1.0}
        if ov.get("use_temp_scaling") is False:
            assert s["train_info"]["temperature"] == 1.0

