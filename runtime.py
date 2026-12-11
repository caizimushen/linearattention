"""Shared execution metadata and atomic result writing for the experiment CLIs."""

import json
import platform
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this PyTorch environment")
    if device.type == "cpu":
        torch.set_num_threads(4)
    return device


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def environment_metadata(device: torch.device) -> dict:
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "pytorch": str(torch.__version__),
        "cuda_build": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cpu_threads": torch.get_num_threads(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def write_json(path: Path, report: dict) -> None:
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        temporary.write(payload)
    staged = Path(temporary.name)
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
