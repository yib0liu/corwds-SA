from __future__ import annotations

from pathlib import Path

import torch
import yaml

_MATH_DIR = Path(__file__).resolve().parent

_DTYPE_BY_NAME = {
    "float32": torch.float32,
    "float64": torch.float64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def load_config(config_path: str | Path) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


CONFIG = load_config(_MATH_DIR / "config.yml")


def cfg_dtype() -> torch.dtype:
    name = str(CONFIG.get("dtype", "float32")).lower()
    try:
        return _DTYPE_BY_NAME[name]
    except KeyError as exc:
        raise ValueError(f"unknown dtype in config.yml: {name!r}") from exc


def cfg_device() -> torch.device:
    name = str(CONFIG.get("device", "cpu")).lower()
    dev = torch.device(name)
    if dev.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("config.yml device=mps but MPS is not available")
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("config.yml device=cuda but CUDA is not available")
    return dev


def apply_torch_defaults() -> None:
    dtype = cfg_dtype()
    device = cfg_device()
    if device.type == "mps" and dtype == torch.float64:
        raise ValueError("config.yml: device=mps requires dtype=float32")
    torch.set_default_dtype(dtype)
    torch.set_default_device(device)


apply_torch_defaults()
