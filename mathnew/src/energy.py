"""Explicit (energy, control gradient, control Hessian), matching cpp/energy.cpp.

Inputs: c_g (n_g,2), c_d (n_d,), target (2,), floating tensors with matching dtype/device.
Control order: P0x,P0y,...,P_last_x,P_last_y,d0,...,d_last. Both energies are independent of c_d.
"""

import torch

from .bspline import basis


def length_energy(c_g, c_d, samples, *, k=4):
    """Sum samples-1 spatial chord lengths; samples includes both endpoints."""
    assert c_g.ndim == 2 and c_g.shape[0] > 0 and c_g.shape[1] == 2, f"Expected c_g (n_g,2), got {c_g.shape}"
    assert c_d.ndim == 1, f"Expected c_d (n_d,), got {c_d.shape}"
    if samples < 2:
        raise ValueError(f"Expected samples >= 2, got {samples}")
    s = torch.linspace(0., 1., samples, dtype=c_g.dtype, device=c_g.device)
    N = basis(s, n=c_g.shape[0], k=k)
    # Fixed endpoint samples have exact clamped weights, even with rounded coefficients.
    N[0] = 0.
    N[0, 0] = 1.
    N[-1] = 0.
    N[-1, -1] = 1.
    b = N[1:] - N[:-1]
    # sum b_i = 0 makes a constant curve exactly constant.
    b = torch.cat((-b[:, 1:].sum(-1, keepdim=True), b[:, 1:]), dim=1)
    edges = b[:, 1:] @ (c_g[1:] - c_g[0])
    lengths = torch.linalg.vector_norm(edges, dim=-1)
    if not torch.all(torch.isfinite(lengths) & (lengths > 0)):
        raise ValueError(f"Length derivatives require finite positive segment lengths, got {lengths}")
    directions = edges / lengths[:, None]
    normals = torch.stack((-directions[:, 1], directions[:, 0]), dim=-1)
    curvature = normals[:, :, None] * normals[:, None, :] / lengths[:, None, None]
    spatial_size = c_g.numel()
    dimension = spatial_size + c_d.numel()
    gradient = c_g.new_zeros(dimension)
    hessian = c_g.new_zeros((dimension, dimension))
    gradient[:spatial_size] = (b.T @ directions).reshape(spatial_size)
    hessian[:spatial_size, :spatial_size] = torch.einsum('ji,jh,jac->iahc', b, b, curvature).reshape(spatial_size, spatial_size)
    value = lengths.sum()
    if not torch.isfinite(value) or not torch.all(torch.isfinite(hessian)):
        raise OverflowError("Length energy or Hessian exceeds floating-point range")
    return value, gradient, hessian


def target_energy(c_g, c_d, target):
    """Half squared distance from the final spatial control point to target."""
    assert c_g.ndim == 2 and c_g.shape[0] > 0 and c_g.shape[1] == 2, f"Expected c_g (n_g,2), got {c_g.shape}"
    assert c_d.ndim == 1, f"Expected c_d (n_d,), got {c_d.shape}"
    assert target.shape == (2,), f"Expected target (2,), got {target.shape}"
    difference = c_g[-1] - target
    if not torch.all(torch.isfinite(difference)):
        raise ValueError(f"Expected finite target residual, got {difference}")
    value = .5 * difference.square().sum()
    if not torch.isfinite(value):
        raise OverflowError("Target energy exceeds floating-point range")
    spatial_size = c_g.numel()
    dimension = spatial_size + c_d.numel()
    gradient = c_g.new_zeros(dimension)
    hessian = c_g.new_zeros((dimension, dimension))
    gradient[spatial_size-2:spatial_size] = difference
    hessian[spatial_size-2, spatial_size-2] = hessian[spatial_size-1, spatial_size-1] = 1.
    return value, gradient, hessian
