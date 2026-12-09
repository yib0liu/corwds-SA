"""Explicit quartic B-spline bases for 5–15 control points.

Order k=5; clamped endpoints and uniform interior knots. See
docs/BSPLINE_COEFFICIENTS_EN.md for all coefficients and derivatives.
"""

from functools import lru_cache

import torch
from torch import Tensor

from .coefficients import COEFFICIENTS


@lru_cache(maxsize=44)
def _tables(n: int, dtype: torch.dtype, device: torch.device):
    # These depend only on the fixed knots, never on optimized control points.
    coefficients = torch.tensor(COEFFICIENTS[n], dtype=dtype, device=device)
    breaks = torch.arange(1, n-4, dtype=dtype, device=device) / (n-4)
    return coefficients, breaks


def basis(s: Tensor, n: int, derivative: int = 0) -> Tensor:
    """Return N_i(s) or its derivative with respect to s, of order 0..4.

    s: floating tensor of shape (...), with finite entries in [0, 1].
    n: control-point count, 5..15. Result shape: (..., n).
    Floating dtype/device are preserved; float64 is recommended.
    Interior knots use the right polynomial; s=1 uses the last polynomial.
    Fourth derivatives at knots are one-sided values.

    Example: basis(s, n=10, derivative=2) evaluates all ten second derivatives.
    """
    if n not in COEFFICIENTS:
        raise ValueError(f'n must be an integer in 5..15, got {n}')
    if derivative not in (0, 1, 2, 3, 4):
        raise ValueError(f'derivative must be in 0..4, got {derivative}')
    if not s.is_floating_point():
        raise TypeError(f's must be floating point, got {s.dtype}')
    if not torch.all(torch.isfinite(s) & (s >= 0) & (s <= 1)):
        raise ValueError(f's must contain finite values in [0, 1], got {s}')

    coefficients, breaks = _tables(n, s.dtype, s.device)
    m = n - 4
    samples = s.reshape(-1)
    span = torch.bucketize(samples.contiguous(), breaks, right=True)
    u = (m * samples - span).unsqueeze(-1)
    c0, c1, c2, c3, c4 = coefficients[span].unbind(-1)

    if derivative == 0:
        local = (((c4*u + c3)*u + c2)*u + c1)*u + c0
    elif derivative == 1:
        local = m * (((4*c4*u + 3*c3)*u + 2*c2)*u + c1)
    elif derivative == 2:
        local = m**2 * ((12*c4*u + 6*c3)*u + 2*c2)
    elif derivative == 3:
        local = m**3 * (24*c4*u + 6*c3)
    else:
        local = 24*m**4*c4

    indices = span[:, None] + torch.arange(5, device=s.device)
    result = s.new_zeros((samples.numel(), n)).scatter(1, indices, local)
    return result.reshape(*s.shape, n)
