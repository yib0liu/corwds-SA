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
_FLOAT_KEYS = frozenset({
    "traj_duration", "init_traj_start_x_min", "traj_plot_xy_max",
    "wall_x", "d_wall", "wall_x0", "coll_tau", "pair_beta", "attr_sigma",
    "attr_t0", "attr_t1_frac",
})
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


def max_abs_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a - b).abs().max().item()


def rel_err(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> float:
    return (a - b).norm().item() / (a.norm().item() + b.norm().item() + eps)


####### bspline utils
def n_spans2n_cp(n_spans: int, k: int) -> int:
    assert n_spans >= 1
    return n_spans + k - 1

def n_cp2n_spans(k: int, n: int) -> int:
    return n - k + 1


####### flat pack/unpack (optimizer boundary: [c_g, c_d] per agent)
def agent_flat(cg: torch.Tensor, cd: torch.Tensor) -> torch.Tensor:
    return torch.cat([cg.reshape(-1), cd.reshape(-1)])


def agent_from_flat(flat: torch.Tensor, n_cd: int) -> tuple[torch.Tensor, torch.Tensor]:
    flat = flat.reshape(-1)
    n_cg = flat.numel() - n_cd
    return flat[:n_cg].reshape(-1, 2), flat[n_cg:]


def pack_flat(cgs: list[torch.Tensor], cds: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([agent_flat(cg, cd) for cg, cd in zip(cgs, cds)])


def split_flat(
    flat: torch.Tensor,
    cgs: list[torch.Tensor],
    cds: list[torch.Tensor],
    reparam: str,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    flat = flat.reshape(-1)
    out_cgs: list[torch.Tensor] = []
    out_cds: list[torch.Tensor] = []
    off = 0
    for cg, cd in zip(cgs, cds):
        n_d = 0 if reparam in ("linear", "constant") else cd.numel()
        n = cg.numel() + n_d
        cg_f, cd_f = agent_from_flat(flat[off : off + n], n_d)
        out_cgs.append(cg_f)
        out_cds.append(cd_f)
        off += n
    if off != flat.numel():
        raise ValueError(f"flat length {flat.numel()} != sum of agent blocks {off}")
    return out_cgs, out_cds