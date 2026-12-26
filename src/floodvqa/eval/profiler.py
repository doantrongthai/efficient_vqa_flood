"""Edge efficiency profiler: params, memory, batch=1 latency breakdown, throughput & GPU energy."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

from floodvqa.models.base import BaseVQAModel
from floodvqa.schema import VQASample


def _get_process_rss_mb() -> Optional[float]:
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 2)
    except Exception:
        return None


def _try_nvml_power_mw() -> Optional[float]:
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        return float(pynvml.nvmlDeviceGetPowerUsage(handle))
    except Exception:
        return None


def profile_model_efficiency(
    model: BaseVQAModel,
    samples: List[VQASample],
    warmup: int = 5,
    iters: int = 30,
) -> Dict[str, Any]:
    """Measure edge deployment footprint and batch=1 latency distribution."""
    out: Dict[str, Any] = dict(model.parameter_summary())
    out["device"] = model.device
    out["batch_size_profiled"] = 1

    if not samples:
        return out

    try:
        import torch

        if model.device == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        torch = None

    # Warmup (exclude JIT / CUDA kernel init overhead)
    w_n = min(warmup, len(samples))
    for i in range(w_n):
        _ = model.profile_single(samples[i])

    # Timed iterations
    io_ms: List[float] = []
    p_ms: List[float] = []
    e_ms: List[float] = []
    d_ms: List[float] = []
    t_ms: List[float] = []
    power_samples_mw: List[float] = []

    run_n = min(iters, max(1, len(samples)))
    t_wall_start = time.perf_counter()
    for i in range(run_n):
        pw = _try_nvml_power_mw()
        if pw is not None:
            power_samples_mw.append(pw)
        brk = model.profile_single(samples[i % len(samples)])
        if "io_ms" in brk:
            io_ms.append(float(brk["io_ms"]))
        p_ms.append(float(brk.get("preprocess_ms", 0.0)))
        e_ms.append(float(brk.get("encode_ms", 0.0)))
        d_ms.append(float(brk.get("head_or_decode_ms", 0.0)))
        t_ms.append(float(brk.get("total_ms", 0.0)))
    total_wall_s = time.perf_counter() - t_wall_start

    arr = np.asarray(t_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    out.update(
        {
            "profile_warmup": w_n,
            "profile_iters": run_n,
            "io_ms_mean": round(float(np.mean(io_ms)), 3) if io_ms else None,
            "preprocess_ms_mean": round(float(np.mean(p_ms)), 3),
            "encode_ms_mean": round(float(np.mean(e_ms)), 3),
            "head_or_decode_ms_mean": round(float(np.mean(d_ms)), 3),
            "latency_mean_ms": round(mean_ms, 3),
            "latency_std_ms": round(float(np.std(arr, ddof=1)), 3) if len(arr) > 1 else 0.0,
            "latency_p50_ms": round(float(np.percentile(arr, 50)), 3),
            "latency_p95_ms": round(float(np.percentile(arr, 95)), 3),
            "latency_p99_ms": round(float(np.percentile(arr, 99)), 3),
            "throughput_qps": round(run_n / max(1e-9, total_wall_s), 3),
        }
    )

    if power_samples_mw:
        avg_w = float(np.mean(power_samples_mw)) / 1000.0
        out["avg_gpu_power_w"] = round(avg_w, 2)
        out["est_energy_mj_per_query"] = round(avg_w * mean_ms, 3)  # W * ms = mJ
    else:
        out["avg_gpu_power_w"] = None
        out["est_energy_mj_per_query"] = None

    peak_vram_mb = None
    if torch is not None and model.device == "cuda" and torch.cuda.is_available():
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
    out["peak_vram_mb"] = peak_vram_mb
    out["process_rss_mb"] = _get_process_rss_mb()

    # Best-effort FLOPs measurement via PyTorch built-in FlopCounterMode (batch=1)
    # Note: FlopCounterMode cannot count custom bitsandbytes 4-bit NF4 kernels accurately.
    gflops = None
    gflops_note = None
    if out.get("quantized_4bit_detected"):
        gflops_note = "skipped_quantized_4bit_nf4"
    else:
        try:
            import torch as _t
            from torch.utils.flop_counter import FlopCounterMode

            if model.get_torch_module() is not None:
                with FlopCounterMode(display=False) as fc:
                    _ = model.profile_single(samples[0])
                total_flops = fc.get_total_flops()
                if total_flops and total_flops > 0:
                    gflops = round(total_flops / 1e9, 4)
        except Exception:
            gflops = None
    out["gflops"] = gflops
    if gflops_note:
        out["gflops_note"] = gflops_note
    return out
