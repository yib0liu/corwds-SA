"""The seven cubic B-spline bases in docs/SPATIAL_BSPLINE_FORMULATION_EN.md §4.

Order k_g = 4, with the fixed clamped knot vector KNOTS below.
All derivatives are with respect to s. Interior knots use the right-hand
polynomial; derivatives at 0 and 1 are the limits from within [0, 1].

Each function accepts a scalar or a tensor of shape (...) and returns a
tensor of shape (..., 7). Floating tensors retain their dtype, device, and
autograd connection. Other real inputs are converted to float64; float64
is recommended for evaluating these expanded polynomials.
"""

from __future__ import annotations

import torch
from torch import Tensor


KNOTS = (0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0)


def _parameter(s: float | Tensor) -> Tensor:
    """Convert real inputs and enforce the parameter domain without clamping."""
    if not isinstance(s, Tensor):
        s = torch.as_tensor(s, dtype=torch.float64)
    if s.is_complex():
        raise TypeError("s must be real")
    if not s.is_floating_point():
        s = s.to(dtype=torch.float64)
    if not torch.all(torch.isfinite(s) & (s >= 0) & (s <= 1)):
        raise ValueError("s must contain only finite values in [0, 1]")
    return s


def basis(s: float | Tensor) -> Tensor:
    """Return N[..., i] = N^g_{i,4}(s), for i = 0, ..., 6."""
    s = _parameter(s)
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


def basis_s(s: float | Tensor) -> Tensor:
    """Return dN[..., i] = d N^g_{i,4}(s) / ds."""
    s = _parameter(s)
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


def basis_ss(s: float | Tensor) -> Tensor:
    """Return ddN[..., i] = d² N^g_{i,4}(s) / ds²."""
    s = _parameter(s)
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
