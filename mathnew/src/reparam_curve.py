"""Position and physical-time derivatives from TIME_REPARAMETERIZATION_EN.md §5.

For one path, c_g has shape (7, 2) and c_d has shape (7,).
Time samples t have shape (...); each output has shape (..., 2).
Inputs are floating tensors with matching dtype and device.

The scalar spline g maps physical time directly to the spatial parameter:
s(t) = g(t; c_d), p(t) = gamma(g(t; c_d); c_g).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .bspline import basis, basis_s, basis_ss


def arc_length_table(c_g: Tensor, num_samples: int = 1001) -> tuple[Tensor, Tensor]:
    """Return (s_samples, cumulative_lengths), including both ends.

    L = cumulative_lengths[-1]. This is an independent geometry utility;
    reparameterization does not use it. Geometry gradients are preserved.
    A caller may save the output as a cache, using torch.no_grad() explicitly
    when a frozen snapshot is wanted. num_samples counts sampled points.
    """
    if num_samples < 2:
        raise ValueError(f"Expected num_samples >= 2, got {num_samples}")
    s = torch.linspace(0, 1, num_samples, dtype=c_g.dtype, device=c_g.device)
    points = basis(s) @ c_g
    chords = torch.linalg.vector_norm(points.diff(dim=0), dim=-1)
    lengths = torch.cat((s.new_zeros(1), chords.cumsum(0)))
    if not torch.all(torch.isfinite(lengths)):
        raise ValueError(f"Expected finite arc lengths, got {lengths}")
    return s, lengths


def spatial_parameter(
    t: Tensor,
    c_d: Tensor,
    t1: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return (s, ds/dt, d²s/dt²) for s(t) = g(t; c_d).

    g is the cubic time spline evaluated at t / t1. Its first two derivatives
    are continuous across its internal knots. c_d must define s in [0, 1];
    monotonicity is the caller's constraint.
    Out-of-range and nonfinite values raise ValueError, without clipping.
    """
    if not math.isfinite(t1) or t1 <= 0:
        raise ValueError(f"Expected finite t1 > 0, got {t1}")
    if not torch.all(torch.isfinite(t) & (t >= 0) & (t <= t1)):
        raise ValueError(f"Expected finite t in [0, {t1}], got {t}")
    tau = t / t1
    interval = torch.bucketize(tau.contiguous(), tau.new_tensor([.25, .5, .75]), right=True)
    reference = c_d[interval]
    offsets = c_d - reference.unsqueeze(-1)
    # Sum N_i = 1 and sum N_i' = sum N_i'' = 0: constant spans stay exact.
    g = reference + (basis(tau) * offsets).sum(-1)
    g_t = (basis_s(tau) * offsets).sum(-1) / t1
    g_tt = (basis_ss(tau) * offsets).sum(-1) / t1**2
    if not torch.all(torch.isfinite(g) & (g >= 0) & (g <= 1)):
        raise ValueError(f"Expected finite s = g(t) in [0, 1], got {g}")
    return g, g_t, g_tt


def evaluate(
    t: Tensor,
    c_g: Tensor,
    c_d: Tensor,
    t1: float,
    *,
    s_values: tuple[Tensor, Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return (p, dp/dt, d²p/dt²) using one shared parameter evaluation.

    t is physical time in [0, t1]. Optional s_values supplies (s, ds/dt,
    d²s/dt²), each with t.shape; the caller supplies consistent derivatives
    with respect to physical time. Otherwise s = g(t; c_d), independently of
    the spatial control points c_g.
    """
    if not math.isfinite(t1) or t1 <= 0:
        raise ValueError(f"Expected finite t1 > 0, got {t1}")

    if s_values is None:
        s_values = spatial_parameter(t, c_d, t1)
    elif not torch.all(torch.isfinite(t) & (t >= 0) & (t <= t1)):
        raise ValueError(f"Expected finite t in [0, {t1}], got {t}")
    s, s_t, s_tt = s_values
    assert s.shape == s_t.shape == s_tt.shape == t.shape, (
        f"Expected shape {t.shape}; got s={s.shape}, s_t={s_t.shape}, s_tt={s_tt.shape}"
    )

    gamma_s = basis_s(s) @ c_g
    p = basis(s) @ c_g
    p_t = gamma_s * s_t.unsqueeze(-1)
    p_tt = (
        (basis_ss(s) @ c_g) * s_t.unsqueeze(-1).square()
        + gamma_s * s_tt.unsqueeze(-1)
    )
    return p, p_t, p_tt
