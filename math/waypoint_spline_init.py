from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import Tensor

_MATH_DIR = Path(__file__).resolve().parent
if str(_MATH_DIR) not in sys.path:
    sys.path.insert(0, str(_MATH_DIR))

from utils import n_spans2n_cp
from trajectory import SpatialCurve

def chord_length_params(waypoints: Tensor) -> tuple[Tensor, Tensor]:
    wp = waypoints.reshape(-1, waypoints.shape[-1])
    if wp.shape[0] <= 1:
        s = torch.zeros(wp.shape[0], dtype=wp.dtype, device=wp.device)
        return s, torch.zeros(1, dtype=wp.dtype, device=wp.device)
    seg = wp[1:] - wp[:-1]
    lens = seg.norm(dim=-1)
    cum = torch.cat([torch.zeros(1, dtype=wp.dtype, device=wp.device), lens.cumsum(0)])
    total = cum[-1].item()
    if total < 1e-15:
        s = torch.zeros(wp.shape[0], dtype=wp.dtype, device=wp.device)
        return s, cum
    return cum / total, cum

def resample_polyline(waypoints: Tensor, n) -> Tensor:
    """Place n control points along a polyline (uniform in cumulative chord length)."""
    wp = waypoints.reshape(-1, waypoints.shape[-1])
    if n <= 1:
        return wp[:1].clone()
    if wp.shape[0] == 1:
        return wp.repeat(n, 1)
    seg = wp[1:] - wp[:-1]
    lens = seg.norm(dim=-1)
    cum = torch.cat([torch.zeros(1, dtype=wp.dtype, device=wp.device), lens.cumsum(0)])
    total = cum[-1].item()
    if total < 1e-15:
        return wp[0:1].repeat(n, 1)
    targets = torch.linspace(0.0, total, n, dtype=wp.dtype, device=wp.device)
    out = torch.zeros(n, wp.shape[-1], dtype=wp.dtype, device=wp.device)
    j = 0
    for i, t in enumerate(targets):
        while j + 1 < cum.numel() - 1 and float(cum[j + 1].item()) < float(t.item()):
            j += 1
        seg_len = float(lens[j].item())
        if seg_len < 1e-15:
            out[i] = wp[j]
        else:
            alpha = (float(t.item()) - float(cum[j].item())) / seg_len
            out[i] = wp[j] + alpha * seg[j]
    return out


def init_spatial_cg_from_waypoints(
    waypoints: Tensor,
    *,
    n_spans: int,
    k: int,
) -> Tensor:
    """Init c_g on polyline (chord) + snap interior waypoints to nearest CP.

    n_spans is the TOTAL number of B-spline spans across the whole path (caller decides it,
    e.g. from path length: ~1 span per cp_spacing_m of arc length).
    """
    wp = waypoints.reshape(-1, waypoints.shape[-1])

    n = n_spans2n_cp(max(int(n_spans), 1), k)
    cg = resample_polyline(wp, n)
    cg[0] = wp[0]
    cg[-1] = wp[-1]

    s_wp, _ = chord_length_params(wp)
    s_cp = torch.linspace(0.0, 1.0, n, dtype=wp.dtype, device=wp.device)
    for wj, sj in zip(wp[1:-1], s_wp[1:-1]):
        i = int((s_cp - sj).abs().argmin().item())
        i = max(1, min(n - 2, i))
        cg[i] = wj
    return cg
