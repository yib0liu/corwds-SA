"""Explicit B-spline bases with clamped, uniform knots.

Supported configurations: (5 <= n <= 15, k=4 or k=5).
The default (n=7, k=4) preserves the existing cubic time/spatial splines.
Quartic evaluation uses the verified tables in spline_basis/coefficients.py.
All derivatives are with respect to s. Interior knots use the right-hand
polynomial; derivatives at 0 and 1 are the limits from within [0, 1].

Each function accepts a scalar or a tensor of shape (...) and returns a
tensor of shape (..., n). Floating tensors retain their dtype, device, and
autograd connection. Other real inputs are converted to float64; float64
is recommended for evaluating these expanded polynomials.
"""

from __future__ import annotations

import torch
from torch import Tensor

from mathnew.src.spline_basis import basis as _table_basis


def _configuration(n: int, k: int) -> None:
    if not (k in (4, 5) and n in range(5, 16)):
        raise ValueError(f"Supported: n=5..15, k=4 or 5; got n={n}, k={k}")


def knots(n: int, k: int) -> tuple[float, ...]:
    """Return the knot vector for a supported explicit-polynomial configuration."""
    _configuration(n, k)
    spans = n - k + 1
    return (0.0,)*k + tuple(i/spans for i in range(1, spans)) + (1.0,)*k


def _parameter(s: float | Tensor, n: int, k: int) -> Tensor:
    """Convert real inputs and enforce the parameter domain without clamping."""
    _configuration(n, k)
    if not isinstance(s, Tensor):
        s = torch.as_tensor(s, dtype=torch.float64)
    if s.is_complex():
        raise TypeError("s must be real")
    if not s.is_floating_point():
        s = s.to(dtype=torch.float64)
    if not torch.all(torch.isfinite(s) & (s >= 0) & (s <= 1)):
        raise ValueError("s must contain only finite values in [0, 1]")
    return s


def basis(s: float | Tensor, n: int = 7, k: int = 4, derivative: int = 0) -> Tensor:
    """Return all n bases or their s derivatives (0 <= derivative < k).

    Example: basis(s, n=15, k=5, derivative=2).
    At knots, derivatives above the continuity order use the selected span.
    """
    s = _parameter(s, n, k)
    if derivative not in range(k):
        raise ValueError(f"Expected derivative in 0..{k-1}, got {derivative}")
    if k == 5 or n != 7:
        return _table_basis(s, n, derivative, k=k)
    if derivative:
        return (basis_s, basis_ss, basis_sss)[derivative-1](s, n, k)
    shape = s.shape
    s = s.reshape(-1)
    N = s.new_zeros((s.numel(), 7))

    # 0 <= s < 1/4
    mask = s < 0.25
    s0 = s[mask]
    N[mask, 0] = -64*s0**3 + 48*s0**2 - 12*s0 + 1
    N[mask, 1] = 112*s0**3 - 72*s0**2 + 12*s0
    N[mask, 2] = -(176/3)*s0**3 + 24*s0**2
    N[mask, 3] = (32/3)*s0**3

    # 1/4 <= s < 1/2
    mask = (s >= 0.25) & (s < 0.5)
    s1 = s[mask]
    N[mask, 1] = -16*s1**3 + 24*s1**2 - 12*s1 + 2
    N[mask, 2] = (112/3)*s1**3 - 48*s1**2 + 18*s1 - 3/2
    N[mask, 3] = -32*s1**3 + 32*s1**2 - 8*s1 + 2/3
    N[mask, 4] = (32/3)*s1**3 - 8*s1**2 + 2*s1 - 1/6

    # 1/2 <= s < 3/4
    mask = (s >= 0.5) & (s < 0.75)
    s2 = s[mask]
    N[mask, 2] = -(32/3)*s2**3 + 24*s2**2 - 18*s2 + 9/2
    N[mask, 3] = 32*s2**3 - 64*s2**2 + 40*s2 - 22/3
    N[mask, 4] = -(112/3)*s2**3 + 64*s2**2 - 34*s2 + 35/6
    N[mask, 5] = 16*s2**3 - 24*s2**2 + 12*s2 - 2

    # 3/4 <= s <= 1
    mask = s >= 0.75
    s3 = s[mask]
    N[mask, 3] = -(32/3)*s3**3 + 32*s3**2 - 32*s3 + 32/3
    N[mask, 4] = (176/3)*s3**3 - 152*s3**2 + 128*s3 - 104/3
    N[mask, 5] = -112*s3**3 + 264*s3**2 - 204*s3 + 52
    N[mask, 6] = 64*s3**3 - 144*s3**2 + 108*s3 - 27

    return N.reshape(shape + (7,))


def basis_s(s: float | Tensor, n: int = 7, k: int = 4) -> Tensor:
    """Return dN[..., i] = d N_{i,k}(s) / ds."""
    s = _parameter(s, n, k)
    if k == 5 or n != 7:
        return _table_basis(s, n, derivative=1, k=k)
    shape = s.shape
    s = s.reshape(-1)
    dN = s.new_zeros((s.numel(), 7))

    # 0 <= s < 1/4
    mask = s < 0.25
    s0 = s[mask]
    dN[mask, 0] = -192*s0**2 + 96*s0 - 12
    dN[mask, 1] = 336*s0**2 - 144*s0 + 12
    dN[mask, 2] = -176*s0**2 + 48*s0
    dN[mask, 3] = 32*s0**2

    # 1/4 <= s < 1/2
    mask = (s >= 0.25) & (s < 0.5)
    s1 = s[mask]
    dN[mask, 1] = -48*s1**2 + 48*s1 - 12
    dN[mask, 2] = 112*s1**2 - 96*s1 + 18
    dN[mask, 3] = -96*s1**2 + 64*s1 - 8
    dN[mask, 4] = 32*s1**2 - 16*s1 + 2

    # 1/2 <= s < 3/4
    mask = (s >= 0.5) & (s < 0.75)
    s2 = s[mask]
    dN[mask, 2] = -32*s2**2 + 48*s2 - 18
    dN[mask, 3] = 96*s2**2 - 128*s2 + 40
    dN[mask, 4] = -112*s2**2 + 128*s2 - 34
    dN[mask, 5] = 48*s2**2 - 48*s2 + 12

    # 3/4 <= s <= 1
    mask = s >= 0.75
    s3 = s[mask]
    dN[mask, 3] = -32*s3**2 + 64*s3 - 32
    dN[mask, 4] = 176*s3**2 - 304*s3 + 128
    dN[mask, 5] = -336*s3**2 + 528*s3 - 204
    dN[mask, 6] = 192*s3**2 - 288*s3 + 108

    return dN.reshape(shape + (7,))


def basis_ss(s: float | Tensor, n: int = 7, k: int = 4) -> Tensor:
    """Return ddN[..., i] = d² N_{i,k}(s) / ds²."""
    s = _parameter(s, n, k)
    if k == 5 or n != 7:
        return _table_basis(s, n, derivative=2, k=k)
    shape = s.shape
    s = s.reshape(-1)
    ddN = s.new_zeros((s.numel(), 7))

    # 0 <= s < 1/4
    mask = s < 0.25
    s0 = s[mask]
    ddN[mask, 0] = -384*s0 + 96
    ddN[mask, 1] = 672*s0 - 144
    ddN[mask, 2] = -352*s0 + 48
    ddN[mask, 3] = 64*s0

    # 1/4 <= s < 1/2
    mask = (s >= 0.25) & (s < 0.5)
    s1 = s[mask]
    ddN[mask, 1] = -96*s1 + 48
    ddN[mask, 2] = 224*s1 - 96
    ddN[mask, 3] = -192*s1 + 64
    ddN[mask, 4] = 64*s1 - 16

    # 1/2 <= s < 3/4
    mask = (s >= 0.5) & (s < 0.75)
    s2 = s[mask]
    ddN[mask, 2] = -64*s2 + 48
    ddN[mask, 3] = 192*s2 - 128
    ddN[mask, 4] = -224*s2 + 128
    ddN[mask, 5] = 96*s2 - 48

    # 3/4 <= s <= 1
    mask = s >= 0.75
    s3 = s[mask]
    ddN[mask, 3] = -64*s3 + 64
    ddN[mask, 4] = 352*s3 - 304
    ddN[mask, 5] = -672*s3 + 528
    ddN[mask, 6] = 384*s3 - 288

    return ddN.reshape(shape + (7,))


def basis_sss(s: float | Tensor, n: int = 7, k: int = 4) -> Tensor:
    """Return third derivatives on the selected polynomial span.

    At internal knots these are right-hand values; at 1 they are left-hand
    values. For k=4 the third derivative generally jumps at internal knots;
    for k=5 it is continuous.
    """
    s = _parameter(s, n, k)
    if k == 5 or n != 7:
        return _table_basis(s, n, derivative=3, k=k)
    values = s.new_tensor([
        [-384, 672, -352, 64, 0, 0, 0],
        [0, -96, 224, -192, 64, 0, 0],
        [0, 0, -64, 192, -224, 96, 0],
        [0, 0, 0, -64, 352, -672, 384],
    ])
    interval = torch.bucketize(s.contiguous(), s.new_tensor([.25, .5, .75]), right=True)
    return values[interval]
