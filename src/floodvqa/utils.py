"""Reproducibility, hardware telemetry, and safe IO utilities."""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_device(prefer_cuda: bool = True) -> str:
    try:
        import torch

        if prefer_cuda and torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def get_amp_dtype(device: str) -> str:
    """Return optimal AMP dtype string ('fp16', 'bf16', or 'fp32').

    NVIDIA T4 (compute capability 7.5) lacks native BF16 tensor cores, so FP16 is chosen.
    """
    if device != "cuda":
        return "fp32"
    try:
        import torch

        major, _ = torch.cuda.get_device_capability(0)
        return "bf16" if major >= 8 else "fp16"
    except Exception:
        return "fp16"


def get_hardware_info() -> Dict[str, Any]:
    """Capture hardware and software stack metadata for paper reproducibility."""
    info: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "cuda_available": False,
        "gpu_name": None,
        "gpu_memory_gb": None,
        "gpu_compute_cap": None,
        "amp_recommended": "fp32",
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["cuda_available"] = True
            info["gpu_name"] = props.name
            info["gpu_memory_gb"] = round(props.total_memory / (1024**3), 2)
            info["gpu_compute_cap"] = f"{props.major}.{props.minor}"
            info["amp_recommended"] = get_amp_dtype("cuda")
    except ImportError:
        info["torch"] = None

    for pkg in ("transformers", "timm", "peft", "bitsandbytes", "datasets", "sklearn"):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            info[pkg] = None

    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
        info["git_commit"] = commit
    except Exception:
        info["git_commit"] = None

    return info


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Any, path: str | Path, indent: int = 2) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False, default=_json_default)
    os.replace(tmp, p)
    return p


def atomic_torch_save(obj: Any, path: str | Path) -> Path:
    """Write a PyTorch checkpoint atomically with fsync and O(1) .bak rotation (safe on Colab Drive FUSE)."""
    import torch

    p = Path(path)
    ensure_dir(p.parent)
    tmp = p.with_name(p.name + ".tmp")
    bak = p.with_name(p.name + ".bak")
    with tmp.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    if p.exists():
        try:
            if p.stat().st_size > 0:
                os.replace(p, bak)
        except OSError:
            pass
    os.replace(tmp, p)
    return p


def load_resume_checkpoint(resume_dir: Optional[str | Path], device: str = "cpu") -> Optional[Dict[str, Any]]:
    """Load `<resume_dir>/epoch_state.pt`, falling back to `.bak` or fresh start if empty/corrupt."""
    if not resume_dir:
        return None
    import pickle
    import zipfile
    import torch

    base = Path(resume_dir)
    for cand in (base / "epoch_state.pt", base / "epoch_state.pt.bak"):
        if not cand.exists():
            continue
        try:
            if cand.stat().st_size == 0:
                raise EOFError("0-byte file")
            return torch.load(cand, map_location="cpu", weights_only=False)
        except (EOFError, RuntimeError, OSError, pickle.UnpicklingError, zipfile.BadZipFile) as exc:
            print(f"[Resume WARNING] Corrupt/incomplete checkpoint {cand} ({type(exc).__name__}: {exc}); ignoring.", flush=True)
    return None


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_jsonl(rows: Iterable[Dict[str, Any]], path: str | Path) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
    return p


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
