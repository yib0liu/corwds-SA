from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, TextIO

import torch
import yaml

_MATH_DIR = Path(__file__).resolve().parent

_DTYPE_BY_NAME = {
    "float32": torch.float32,
    "float64": torch.float64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


_FLOAT_KEYS = frozenset({
    "traj_duration", "coll_horizon", "traj_plot_xy_max",
    "d_wall", "wall_x0", "cd_box_x0", "coll_tau", "coll_x0", "pair_beta", "attr_sigma",
    "ccd_margin", "ccd_box_ftb",
    "cp_spacing_cg_m", "cp_spacing_cd_m",         # traj_init control-point sizing
    "v_min", "v_max", "vel_beta", "freeze_cell",
    "wp_seg",
    "tol_solo", "tol_block", "tol_full",          # per-stage grad_norm_tol
})
_STR_KEYS = frozenset({
    "reparam", "dtype", "device", "backend", "map_path", "sdf_interp",
    "agents_init_path", "cd_box_mode",
})
_INT_KEYS = frozenset({
    "k",
    "viz_n_t", "viz_n_s", "viz_n_plot", "viz_decimals", "viz_print_quad_rows",
    "wall_n_samples", "len_n_samples", "coll_n_t", "freeze_max_block",
    "max_iter_solo", "max_iter_block", "max_iter_full",   # per-stage
    "log_every",
})
_BOOL_KEYS = frozenset({
    "log_steps", "viz_before_after", "verify_grad_hess",
    "stage_solo", "stage_block", "stage_full",    # per-stage switches
    "log_per_agent",                              # per-agent grad/hess figures
})


def load_agents_init(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = _MATH_DIR / p
    if not p.is_file():
        raise FileNotFoundError(
            f"agents_init not found: {p}  (run: python gen_agents_init.py -n <N>)"
        )
    return json.loads(p.read_text())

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
        elif key in _BOOL_KEYS:
            out[key] = bool(val)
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


class _TeeIO:
    """Write to several text streams (e.g. terminal + log file)."""

    def __init__(self, *streams: TextIO) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        n = 0
        for s in self.streams:
            n = s.write(data)
            s.flush()
        return n

    def flush(self) -> None:
        for s in self.streams:
            s.flush()

    def isatty(self) -> bool:
        return any(getattr(s, "isatty", lambda: False)() for s in self.streams)


@contextmanager
def tee_stdio(log_path: str | Path) -> Iterator[Path]:
    """Mirror stdout/stderr to ``log_path`` while keeping the terminal."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("w", encoding="utf-8")
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = _TeeIO(old_out, f)  # type: ignore[assignment]
    sys.stderr = _TeeIO(old_err, f)  # type: ignore[assignment]
    try:
        yield path
    finally:
        sys.stdout, sys.stderr = old_out, old_err
        f.close()


def max_abs_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a - b).abs().max().item()


def rel_err(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> float:
    return (a - b).norm().item() / (a.norm().item() + b.norm().item() + eps)


####### pinned start
def pin_mask(n_cgs, n_cds, reparam: str) -> np.ndarray:
    """Which packed DOFs are FREE. Every agent pins c_g[0] and (when spline) c_d[0].

    Lives here because both the optimizer and the derivative cross-checks need it: the
    comparison must be made on the DOFs the solver actually moves. c_d[0] is pinned at 0,
    which puts s(0) exactly on the boundary of the spline's parameter domain -- the energy
    has a kink in that one direction (outside the domain the B-spline is extrapolated), so a
    two-sided finite difference across it is meaningless and the pinned column must go.
    """
    import numpy as _np

    mask = _np.ones(sum(int(a) + int(b) for a, b in zip(n_cgs, n_cds)), dtype=bool)
    off = 0
    for n_cg, n_cd in zip(n_cgs, n_cds):
        mask[off:off + 2] = False
        if reparam == "spline" and n_cd > 0:
            mask[off + int(n_cg)] = False
        off += int(n_cg) + int(n_cd)
    return mask


####### bspline utils
def n_spans2n_cp(n_spans: int, k: int) -> int:
    assert n_spans >= 1
    return n_spans + k - 1

def n_cp2n_spans(k: int, n: int) -> int:
    return n - k + 1


####### flat pack/unpack (optimizer boundary: [c_g, c_d] per agent)
def pack(cg: torch.Tensor, cd: torch.Tensor) -> torch.Tensor:
    return torch.cat([cg.reshape(-1), cd.reshape(-1)])


def unpack(flat: torch.Tensor, n_cg, n_cd) -> tuple[torch.Tensor, torch.Tensor]:
    flat = flat.reshape(-1)
    return flat[:n_cg].reshape(-1, 2), flat[n_cg:]


def pack_hess(
    H_cg_cg: torch.Tensor,
    H_cd_cd: torch.Tensor,
    H_cg_cd: torch.Tensor,
    H_cd_cg: torch.Tensor,
) -> torch.Tensor:
    """Assemble flat H for x=[c_g, c_d] from (cg,cg),(cd,cd),(cg,cd),(cd,cg) blocks."""
    n_cg = H_cg_cg.shape[0]
    n_cd = H_cd_cd.shape[0]
    n = n_cg + n_cd
    H = H_cg_cg.new_zeros(n, n)
    H[:n_cg, :n_cg] = H_cg_cg
    H[n_cg:, n_cg:] = H_cd_cd
    H[:n_cg, n_cg:] = H_cg_cd
    H[n_cg:, :n_cg] = H_cd_cg
    return H


def unpack_hess(
    H: torch.Tensor, n_cg: int, n_cd: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split flat H for x=[c_g, c_d] into (H_cg_cg, H_cd_cd, H_cg_cd, H_cd_cg) blocks."""
    n = n_cg + n_cd
    H = H.reshape(n, n)
    return H[:n_cg, :n_cg], H[n_cg:, n_cg:], H[:n_cg, n_cg:], H[n_cg:, :n_cg]


def pack_batch(cgs: list[torch.Tensor], cds: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([pack(cg, cd) for cg, cd in zip(cgs, cds)])


def pair_min_dists(P: torch.Tensor) -> torch.Tensor:
    """P (n_agents, n_t, 2) -> the n(n-1)/2 values min_t |p_i(t) - p_j(t)|, i<j."""
    n = P.shape[0]
    D = (P.unsqueeze(0) - P.unsqueeze(1)).norm(dim=-1).min(dim=-1).values
    iu = torch.triu_indices(n, n, offset=1)
    return D[iu[0], iu[1]]


def unpack_batch_np(flat, n_cgs, n_cds) -> tuple[list, list]:
    """numpy sibling of unpack_batch: zero-copy 1-D views, no (n,2) reshape.

    The C++ entry points want flat float64 arrays per agent, so reshaping to (n,2) and back
    through torch would only add copies. Same layout, same offsets, same name family.
    """
    import numpy as np

    flat = np.asarray(flat, dtype=np.float64).reshape(-1)
    cgs, cds, off = [], [], 0
    for n_cg, n_cd in zip(n_cgs, n_cds):
        cgs.append(flat[off : off + n_cg])
        cds.append(flat[off + n_cg : off + n_cg + n_cd])
        off += n_cg + n_cd
    if off != flat.size:
        raise ValueError(f"flat length {flat.size} != sum of agent blocks {off}")
    return cgs, cds


def unpack_batch(
    flat: torch.Tensor,
    n_cgs: list[int],
    n_cds: list[int],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    if len(n_cgs) != len(n_cds):
        raise ValueError(f"n_cgs length {len(n_cgs)} != n_cds length {len(n_cds)}")
    flat = flat.reshape(-1)
    out_cgs: list[torch.Tensor] = []
    out_cds: list[torch.Tensor] = []
    off = 0
    for n_cg, n_cd in zip(n_cgs, n_cds):
        n = n_cg + n_cd
        cg_f, cd_f = unpack(flat[off : off + n], n_cg, n_cd)
        out_cgs.append(cg_f)
        out_cds.append(cd_f)
        off += n
    if off != flat.numel():
        raise ValueError(f"flat length {flat.numel()} != sum of agent blocks {off}")
    return out_cgs, out_cds