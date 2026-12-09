"""Curve evaluation and explicit derivatives from TIME_REPARAMETERIZATION_EN.md.

For one path, c_g has shape (n_g, 2) and c_d has shape (n_d,).
Time samples t have shape (...); evaluate returns outputs of shape (..., 2).
Inputs are floating tensors with matching dtype and device.
Choose n_g and n_d independently in 5..15; defaults are k_g=5, k_d=4.

The scalar spline g maps physical time directly to the spatial parameter:
s(t) = g(t; c_d), p(t) = gamma(g(t; c_d); c_g).

Control derivatives use theta = (P_0x, P_0y, ..., P_last_x, P_last_y, d_0, ..., d_last).
jacobian and hessian return derivatives of (p, dp/dt) with respect
to theta, using formulas from §6 without automatic differentiation.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .bspline import basis, basis_s


def _time_spline(
    t: Tensor,
    c_d: Tensor,
    t1: float,
    n_d: int,
    k_d: int,
) -> tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]:
    """Evaluate g and its time derivatives, retaining their control weights."""
    if not math.isfinite(t1) or t1 <= 0:
        raise ValueError(f"Expected finite t1 > 0, got {t1}")
    if not torch.all(torch.isfinite(t) & (t >= 0) & (t <= t1)):
        raise ValueError(f"Expected finite t in [0, {t1}], got {t}")
    tau = t / t1
    assert c_d.shape == (n_d,), f"Expected c_d {(n_d,)}, got {c_d.shape}"
    T = basis(tau, n_d, k_d)
    T_t = basis_s(tau, n_d, k_d) / t1
    spans = n_d-k_d+1
    breaks = torch.arange(1, spans, dtype=t.dtype, device=t.device)/spans
    interval = torch.bucketize(tau.contiguous(), breaks, right=True)
    reference = c_d[interval]
    offsets = c_d - reference.unsqueeze(-1)
    # Sum N_i = 1 and sum N_i' = 0: constant spans stay exact.
    g = reference + (T * offsets).sum(-1)
    g_t = (T_t * offsets).sum(-1)
    if not torch.all(torch.isfinite(g) & (g >= 0) & (g <= 1)):
        raise ValueError(f"Expected finite s = g(t) in [0, 1], got {g}")
    return (g, g_t), (T, T_t)


def spatial_parameter(
    t: Tensor,
    c_d: Tensor,
    t1: float,
    *, n_d: int = 7, k_d: int = 4,
) -> tuple[Tensor, Tensor]:
    """Return (s, ds/dt) for s(t) = g(t; c_d).

    g is the order-k_d time spline evaluated at t / t1. Its first two derivatives
    are continuous across its internal knots. c_d must define s in [0, 1];
    monotonicity is the caller's constraint.
    Out-of-range and nonfinite values raise ValueError, without clipping.
    """
    values, _ = _time_spline(t, c_d, t1, n_d, k_d)
    return values


def evaluate(
    t: Tensor,
    c_g: Tensor,
    c_d: Tensor,
    t1: float,
    *,
    s_values: tuple[Tensor, Tensor] | None = None,
    n_g: int = 7,
    n_d: int = 7,
    k_g: int = 5,
    k_d: int = 4,
) -> tuple[Tensor, Tensor]:
    """Return (p, dp/dt) using one shared parameter evaluation.

    t is physical time in [0, t1]. Optional s_values supplies (s, ds/dt),
    each with t.shape; the caller supplies consistent derivatives
    with respect to physical time. Otherwise s = g(t; c_d), independently of
    the spatial control points c_g.
    """
    if not math.isfinite(t1) or t1 <= 0:
        raise ValueError(f"Expected finite t1 > 0, got {t1}")

    assert c_d.shape == (n_d,), f"Expected c_d {(n_d,)}, got {c_d.shape}"
    if s_values is None:
        s_values = spatial_parameter(t, c_d, t1, n_d=n_d, k_d=k_d)
    elif not torch.all(torch.isfinite(t) & (t >= 0) & (t <= t1)):
        raise ValueError(f"Expected finite t in [0, {t1}], got {t}")
    s, s_t = s_values
    assert s.shape == s_t.shape == t.shape, (
        f"Expected shape {t.shape}; got s={s.shape}, s_t={s_t.shape}"
    )
    if not torch.all(torch.isfinite(s_t)):
        raise ValueError(f"Expected finite s_t, got {s_t}")

    assert c_g.shape == (n_g, 2), f"Expected c_g {(n_g,2)}, got {c_g.shape}"
    gamma_s = basis_s(s, n_g, k_g) @ c_g
    p = basis(s, n_g, k_g) @ c_g
    p_t = gamma_s * s_t.unsqueeze(-1)
    return p, p_t


def jacobian(
    t: Tensor, c_g: Tensor, c_d: Tensor, t1: float, *, n_g: int = 7, n_d: int = 7, k_g: int = 5, k_d: int = 4
) -> tuple[Tensor, Tensor]:
    """Return explicit control Jacobians (J_p, J_pt), each (..., 2, D), D=2*n_g+n_d.

    Controls follow (P_0x, P_0y, ..., P_last_x, P_last_y, d_0, ..., d_last).
    Both Jacobians are continuous across the spatial knots.
    """
    (s, s_t), (T, T_t) = _time_spline(t, c_d, t1, n_d, k_d)
    assert c_g.shape == (n_g, 2), f"Expected c_g {(n_g,2)}, got {c_g.shape}"
    spatial_size, dimension = 2*n_g, 2*n_g+n_d
    N, N_s, N_ss = (basis(s, n_g, k_g, derivative=r) for r in range(3))
    s_t = s_t.unsqueeze(-1)
    gamma_s, gamma_ss = N_s @ c_g, N_ss @ c_g

    # Scalar weights multiplying the identity in the spatial-control blocks.
    spatial = (N, N_s * s_t)
    T, T_t = T.unsqueeze(-2), T_t.unsqueeze(-2)
    temporal = (
        gamma_s.unsqueeze(-1) * T,
        (gamma_ss * s_t).unsqueeze(-1) * T + gamma_s.unsqueeze(-1) * T_t,
    )

    result = []
    for spatial_block, temporal_block in zip(spatial, temporal):
        J = c_g.new_zeros(t.shape + (2, dimension))
        J[..., 0, :spatial_size:2] = spatial_block
        J[..., 1, 1:spatial_size:2] = spatial_block
        J[..., spatial_size:] = temporal_block
        result.append(J)
    return tuple(result)


def hessian(
    t: Tensor, c_g: Tensor, c_d: Tensor, t1: float, *, n_g: int = 7, n_d: int = 7, k_g: int = 5, k_d: int = 4
) -> tuple[Tensor, Tensor]:
    """Return explicit control Hessians (H_p, H_pt), each (..., 2, D, D), D=2*n_g+n_d.

    Controls follow the same order as jacobian. For the default k_g=5, H_pt
    is continuous across simple spatial knots. With an explicit k_g=4 override,
    knot values use the right polynomial internally and the left one at s=1.
    """
    (s, s_t), (T, T_t) = _time_spline(t, c_d, t1, n_d, k_d)
    assert c_g.shape == (n_g, 2), f"Expected c_g {(n_g,2)}, got {c_g.shape}"
    spatial_size, dimension = 2*n_g, 2*n_g+n_d
    N_s, N_ss, N_sss = (basis(s, n_g, k_g, derivative=r) for r in range(1,4))
    s_t = s_t.unsqueeze(-1)
    gamma_ss, gamma_sss = N_ss @ c_g, N_sss @ c_g

    # Mixed blocks: rows are spatial controls, columns are temporal controls.
    mixed = (
        N_s.unsqueeze(-1) * T.unsqueeze(-2),
        (N_ss * s_t).unsqueeze(-1) * T.unsqueeze(-2)
        + N_s.unsqueeze(-1) * T_t.unsqueeze(-2),
    )

    TT = T.unsqueeze(-1) * T.unsqueeze(-2)
    TtT = T_t.unsqueeze(-1) * T.unsqueeze(-2) + T.unsqueeze(-1) * T_t.unsqueeze(-2)
    temporal = (
        gamma_ss[..., :, None, None] * TT.unsqueeze(-3),
        (gamma_sss * s_t)[..., :, None, None] * TT.unsqueeze(-3)
        + gamma_ss[..., :, None, None] * TtT.unsqueeze(-3),
    )

    result = []
    for mixed_block, temporal_block in zip(mixed, temporal):
        H = c_g.new_zeros(t.shape + (2, dimension, dimension))
        H[..., 0, :spatial_size:2, spatial_size:] = mixed_block
        H[..., 1, 1:spatial_size:2, spatial_size:] = mixed_block
        H[..., spatial_size:, :spatial_size] = H[..., :spatial_size, spatial_size:].transpose(-1, -2)
        H[..., spatial_size:, spatial_size:] = temporal_block
        result.append(H)
    return tuple(result)
