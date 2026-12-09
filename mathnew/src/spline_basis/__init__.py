"""Explicit cubic/quartic bases for 5–15 controls; fixed polynomial tables."""

from functools import lru_cache

import torch
from torch import Tensor

from .coefficients import COEFFICIENTS as QUARTIC
from .cubic_coefficients import COEFFICIENTS as CUBIC


@lru_cache(maxsize=44)
def _tables(n: int, k: int, dtype: torch.dtype, device: torch.device):
    # These depend only on the fixed knots, never on optimized control points.
    coefficients = torch.tensor((CUBIC if k == 4 else QUARTIC)[n], dtype=dtype, device=device)
    breaks = torch.arange(1, n-k+1, dtype=dtype, device=device) / (n-k+1)
    return coefficients, breaks


def basis(s: Tensor, n: int, derivative: int = 0, *, k: int = 5) -> Tensor:
    """Return N_i(s) or its derivative with respect to s, of order 0..k-1.

    s: floating tensor of shape (...), with finite entries in [0, 1].
    n: control-point count, 5..15. Result shape: (..., n).
    Floating dtype/device are preserved; float64 is recommended.
    Interior knots use the right polynomial; s=1 uses the last polynomial.
    Derivatives above continuity order at knots are one-sided values.

    Example: basis(s, n=10, derivative=2) evaluates all ten second derivatives.
    """
    if n not in range(5,16) or k not in (4,5):
        raise ValueError(f'Expected n=5..15, k=4 or 5; got n={n}, k={k}')
    if derivative not in range(k):
        raise ValueError(f'derivative must be in 0..{k-1}, got {derivative}')
    if not s.is_floating_point():
        raise TypeError(f's must be floating point, got {s.dtype}')
    if not torch.all(torch.isfinite(s) & (s >= 0) & (s <= 1)):
        raise ValueError(f's must contain finite values in [0, 1], got {s}')

    coefficients, breaks = _tables(n, k, s.dtype, s.device)
    m = n-k+1
    samples = s.reshape(-1)
    span = torch.bucketize(samples.contiguous(), breaks, right=True)
    u = (m * samples - span).unsqueeze(-1)
    # Reflect the final span so endpoint zeros are evaluated at zero local argument.
    last = (span == m-1).unsqueeze(-1)
    local_coefficients = torch.where(last.unsqueeze(-1), coefficients[0].flip(0), coefficients[span])
    u = torch.where(last, 1-u, u)
    local = torch.zeros_like(u).expand(-1, k)
    for power in range(k-1, derivative-1, -1):
        factor = m**derivative
        for d in range(derivative):
            factor *= power-d
        local = local*u + factor*local_coefficients[..., power]

    if derivative % 2:
        local = torch.where(last, -local, local)

    indices = span[:, None] + torch.arange(k, device=s.device)
    result = s.new_zeros((samples.numel(), n)).scatter(1, indices, local)
    return result.reshape(*s.shape, n)
