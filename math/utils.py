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


_INT_KEYS = frozenset({
    "k", "n_spans_spatial", "n_spans_temporal",
    "viz_n_t", "viz_n_s", "viz_n_plot", "viz_decimals", "viz_print_quad_rows",
})
_FLOAT_KEYS = frozenset({"traj_duration", "init_traj_start_x_min", "traj_plot_xy_max"})
_STR_KEYS = frozenset({"reparam", "dtype", "device"})


def load_config(config_path: str | Path) -> dict:
    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}
    out: dict = {}
    for key, val in raw.items():
        if key in _INT_KEYS:
            out[key] = int(val)
        elif key in _FLOAT_KEYS:
            out[key] = float(val)
        elif key in _STR_KEYS:
            out[key] = str(val).strip()
        else:
            out[key] = val
    return out


CONFIG = load_config(_MATH_DIR / "config.yml")


def cfg_dtype() -> torch.dtype:
    name = CONFIG["dtype"].lower()
    try:
        return _DTYPE_BY_NAME[name]
    except KeyError as exc:
        raise ValueError(f"unknown dtype in config.yml: {name!r}") from exc


def cfg_device() -> torch.device:
    name = CONFIG["device"].lower()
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


####### bspline utils
def n_spans2n_cp(n_spans: int, k: int) -> int:
    assert n_spans >= 1
    return n_spans + k - 1

def n_cp2n_spans(k: int, n: int) -> int:
    return n - k + 1