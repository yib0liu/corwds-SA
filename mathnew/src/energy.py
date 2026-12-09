"""Explicit (energy, control gradient, control Hessian), matching cpp/energy.cpp.

Inputs: c_g (n_g,2), c_d (n_d,), target (2,), floating tensors with matching dtype/device.
Control order: P0x,P0y,...,P_last_x,P_last_y,d0,...,d_last. All energies here are independent of c_d.
"""

import math

import torch

from .bspline import basis


def squared_length_energy(c_g, c_d, samples, *, n_g=7, n_d=7, k=5):
    """Sum squared spatial chord lengths; fixed samples give a constant Hessian."""
    assert c_g.shape == (n_g, 2), f"Expected c_g {(n_g,2)}, got {c_g.shape}"
    assert c_d.shape == (n_d,), f"Expected c_d {(n_d,)}, got {c_d.shape}"
    if samples < 2:
        raise ValueError(f"Expected samples >= 2, got {samples}")
    s = torch.linspace(0., 1., samples, dtype=c_g.dtype, device=c_g.device)
    N = basis(s, n=n_g, k=k)
    N[0] = 0.
    N[0, 0] = 1.
    N[-1] = 0.
    N[-1, -1] = 1.
    b = N[1:] - N[:-1]
    # sum b_i = 0 makes translated constant curves exactly constant.
    b = torch.cat((-b[:, 1:].sum(-1, keepdim=True), b[:, 1:]), dim=1)
    edges = b[:, 1:] @ (c_g[1:] - c_g[0])
    if not torch.all(torch.isfinite(edges)):
        raise ValueError(f"Expected finite chord displacements, got {edges}")
    spatial_size = 2*n_g
    dimension = spatial_size+n_d
    gradient = c_g.new_zeros(dimension)
    hessian = c_g.new_zeros((dimension, dimension))
    value = edges.square().sum()
    gradient[:spatial_size] = (2*b.T @ edges).reshape(spatial_size)
    hessian[:spatial_size, :spatial_size] = torch.kron(
        2*(b.T @ b), torch.eye(2, dtype=c_g.dtype, device=c_g.device))
    if not torch.isfinite(value) or not torch.all(torch.isfinite(gradient)):
        raise OverflowError("Squared length energy or gradient exceeds floating-point range")
    return value, gradient, hessian


def length_energy(c_g, c_d, samples, *, n_g=7, n_d=7, k=5):
    """Sum samples-1 spatial chord lengths; samples includes both endpoints."""
    assert n_g >= 1 and c_g.shape == (n_g, 2), f"Expected c_g {(n_g,2)}, got {c_g.shape}"
    assert c_d.shape == (n_d,), f"Expected c_d {(n_d,)}, got {c_d.shape}"
    if samples < 2:
        raise ValueError(f"Expected samples >= 2, got {samples}")
    s = torch.linspace(0., 1., samples, dtype=c_g.dtype, device=c_g.device)
    N = basis(s, n=n_g, k=k)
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
    spatial_size = 2*n_g
    dimension = spatial_size+n_d
    gradient = c_g.new_zeros(dimension)
    hessian = c_g.new_zeros((dimension, dimension))
    gradient[:spatial_size] = (b.T @ directions).reshape(spatial_size)
    hessian[:spatial_size, :spatial_size] = torch.einsum('ji,jh,jac->iahc', b, b, curvature).reshape(spatial_size, spatial_size)
    value = lengths.sum()
    if not torch.isfinite(value) or not torch.all(torch.isfinite(hessian)):
        raise OverflowError("Length energy or Hessian exceeds floating-point range")
    return value, gradient, hessian


def smooth_length_energy(c_g, c_d, samples, epsilon, *, n_g=7, n_d=7, k=5):
    """Sum sqrt(chord_length**2 + epsilon**2) - epsilon; epsilon > 0.

    epsilon is a fixed spatial length per chord. Zero chords are valid.
    Returns explicit E, gradient[D], Hessian[D,D]; no autograd is used.
    """
    assert c_g.shape == (n_g, 2), f"Expected c_g {(n_g,2)}, got {c_g.shape}"
    assert c_d.shape == (n_d,), f"Expected c_d {(n_d,)}, got {c_d.shape}"
    if samples < 2:
        raise ValueError(f"Expected samples >= 2, got {samples}")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError(f"Expected finite epsilon > 0, got {epsilon}")
    s = torch.linspace(0., 1., samples, dtype=c_g.dtype, device=c_g.device)
    N = basis(s, n=n_g, k=k)
    N[0] = 0.
    N[0, 0] = 1.
    N[-1] = 0.
    N[-1, -1] = 1.
    b = N[1:] - N[:-1]
    b = torch.cat((-b[:, 1:].sum(-1, keepdim=True), b[:, 1:]), dim=1)
    edges = b[:, 1:] @ (c_g[1:] - c_g[0])
    lengths = torch.linalg.vector_norm(edges, dim=-1)
    q = torch.hypot(lengths, lengths.new_tensor(epsilon))
    if not torch.all(torch.isfinite(q)):
        raise ValueError(f"Expected finite smoothed segment lengths, got {q}")
    u = edges / q[:, None]
    normal = torch.stack((-u[:, 1], u[:, 0]), dim=-1)
    # Equivalent to I/q - edge*edge^T/q^3, without diagonal cancellation.
    curvature = (normal[:, :, None]*normal[:, None, :] +
                 (epsilon/q).square()[:, None, None]*torch.eye(2, dtype=c_g.dtype, device=c_g.device)) / q[:, None, None]
    spatial_size = 2*n_g
    dimension = spatial_size+n_d
    gradient = c_g.new_zeros(dimension)
    hessian = c_g.new_zeros((dimension, dimension))
    gradient[:spatial_size] = (b.T @ u).reshape(spatial_size)
    hessian[:spatial_size, :spatial_size] = torch.einsum('ji,jh,jac->iahc', b, b, curvature).reshape(spatial_size, spatial_size)
    # Rationalized q-epsilon remains accurate for chords much smaller than epsilon.
    value = (lengths*(lengths/q)/(1+epsilon/q)).sum()
    if not torch.isfinite(value) or not torch.all(torch.isfinite(hessian)):
        raise OverflowError("Smoothed length energy or Hessian exceeds floating-point range")
    return value, gradient, hessian


def target_energy(c_g, c_d, target, *, n_g=7, n_d=7):
    """Half squared distance from the final spatial control point to target."""
    assert n_g >= 1 and c_g.shape == (n_g, 2), f"Expected c_g {(n_g,2)}, got {c_g.shape}"
    assert c_d.shape == (n_d,), f"Expected c_d {(n_d,)}, got {c_d.shape}"
    assert target.shape == (2,), f"Expected target (2,), got {target.shape}"
    difference = c_g[-1] - target
    if not torch.all(torch.isfinite(difference)):
        raise ValueError(f"Expected finite target residual, got {difference}")
    value = .5 * difference.square().sum()
    if not torch.isfinite(value):
        raise OverflowError("Target energy exceeds floating-point range")
    spatial_size = 2*n_g
    dimension = spatial_size+n_d
    gradient = c_g.new_zeros(dimension)
    hessian = c_g.new_zeros((dimension, dimension))
    gradient[spatial_size-2:spatial_size] = difference
    hessian[spatial_size-2, spatial_size-2] = hessian[spatial_size-1, spatial_size-1] = 1.
    return value, gradient, hessian
