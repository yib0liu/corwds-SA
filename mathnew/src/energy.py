"""Explicit (energy, control gradient, control Hessian), matching cpp/energy.cpp.

Inputs: c_g (n_g,2), c_d (n_d,), target (2,), floating tensors with matching dtype/device.
Control order: P0x,P0y,...,P_last_x,P_last_y,d0,...,d_last.
Length and target depend only on c_g; speed depends on both c_g and c_d.
Backward progress and time range depend only on c_d.
"""

import math

import numpy as np
import torch

from .bspline import basis
from . import reparam_curve
from .spline_basis.cubic_coefficients import COEFFICIENTS



def circle_sdf(points, centers, *, circle_radius, beta):
    """Section 13: equal-radius circles, softmin, explicit spatial derivatives."""
    assert points.ndim == 2 and points.shape[1] == 2, f"Expected points (Q,2), got {points.shape}"
    assert centers.ndim == 2 and centers.shape[1] == 2 and len(centers)>0, f"Expected centers (M,2), M>0, got {centers.shape}"
    if not math.isfinite(circle_radius) or circle_radius<=0 or not math.isfinite(beta) or beta<=0:
        raise ValueError(f"Expected positive finite circle_radius and beta, got {circle_radius}, {beta}")
    delta=points[:,None,:]-centers[None,:,:]
    rho=torch.linalg.vector_norm(delta,dim=-1)
    if not torch.all(torch.isfinite(rho) & (rho>0)):
        raise ValueError("Circle SDF derivatives require finite points away from circle centers")
    distance=rho-circle_radius
    # A log-sum-exp shift prevents underflow without changing the field.
    minimum=distance.min(dim=1).values
    weights=torch.exp(-beta*(distance-minimum[:,None]))
    total=weights.sum(dim=1)
    weights=weights/total[:,None]
    value=minimum-torch.log(total)/beta
    u=delta/rho[:,:,None]
    gradient=(weights[:,:,None]*u).sum(dim=1)
    outer=u[:,:,:,None]*u[:,:,None,:]
    eye=torch.eye(2,dtype=points.dtype,device=points.device)
    hessian=(weights[:,:,None,None]*(eye-outer)/rho[:,:,None,None]).sum(dim=1)
    centered=u-gradient[:,None,:]
    hessian-=beta*(weights[:,:,None,None]*centered[:,:,:,None]*centered[:,:,None,:]).sum(dim=1)
    if not torch.all(torch.isfinite(value)) or not torch.all(torch.isfinite(hessian)):
        raise OverflowError("Circle SDF or derivatives exceed floating-point range")
    return value,gradient,hessian


def wall_energy(c_g, c_d, sdf, *, radius, samples=65, activation_distance=.2,
                n_g=15, n_d=7, k_g=5):
    """Section 13: sampled SDF barrier and explicit control gradient/Hessian.

    sdf(points) returns tensors (F, grad_F, Hess_F); geometry/CCD is separate.
    """
    assert c_g.shape == (n_g,2) and c_d.shape == (n_d,), f"Unexpected controls: {c_g.shape}, {c_d.shape}"
    h=activation_distance
    if samples<2 or not math.isfinite(radius) or radius<0 or not math.isfinite(h) or h<=0:
        raise ValueError(f"Invalid samples, radius or activation distance: {samples}, {radius}, {h}")
    s=torch.linspace(0.,1.,samples,dtype=c_g.dtype,device=c_g.device)
    N=basis(s,n=n_g,k=k_g)
    points=N@c_g
    if not torch.all(torch.isfinite(points)):
        raise ValueError("Nonfinite SDF query position")
    F,F1,F2=sdf(points)
    assert F.shape==(samples,) and F1.shape==(samples,2) and F2.shape==(samples,2,2), \
        f"Unexpected SDF shapes: {F.shape}, {F1.shape}, {F2.shape}"
    gap=F-radius
    if not torch.all(torch.isfinite(gap) & (gap>0)):
        raise ValueError(f"Wall barrier requires positive finite gaps, minimum={gap.min().item()}")
    if not torch.all(torch.isfinite(F1)) or not torch.all(torch.isfinite(F2)):
        raise ValueError("Nonfinite SDF derivatives")
    active=gap<h
    d=gap[active];delta=d-h;log=torch.log(d)-math.log(h)
    b,b1,b2=(torch.zeros_like(gap) for _ in range(3))
    b[active]=-delta.square()*log
    b1[active]=-2*delta*log-delta.square()/d
    b2[active]=-2*log-4*delta/d+(delta/d).square()
    weights=torch.full_like(s,1/(samples-1));weights[[0,-1]]*=.5
    D=2*n_g+n_d
    gradient=c_g.new_zeros(D);hessian=c_g.new_zeros((D,D))
    value=(weights*b).sum()
    gradient[:2*n_g]=torch.einsum('qi,q,qa->ia',N,weights*b1,F1).reshape(-1)
    local=b2[:,None,None]*F1[:,:,None]*F1[:,None,:]+b1[:,None,None]*F2
    hessian[:2*n_g,:2*n_g]=torch.einsum('qi,qj,q,qab->iajb',N,N,weights,local).reshape(2*n_g,2*n_g)
    if not (torch.isfinite(value) and torch.all(torch.isfinite(gradient)) and torch.all(torch.isfinite(hessian))):
        raise OverflowError("SDF wall energy or derivatives exceed floating-point range")
    return value,gradient,hessian


def time_range_energy(c_g, c_d, t1, samples, *, activation_distance=1e-2,
                      n_g=7, n_d=7, time_nodes=None):
    """Fixed sampled IPC range barrier, explicit derivatives, positive endpoint weights."""
    from .time_domain import sampled_time_basis, sampled_time_gaps
    assert c_g.shape == (n_g, 2) and c_d.shape == (n_d,)
    if not math.isfinite(t1) or t1 <= 0 or samples < 2:
        raise ValueError("Expected samples >= 2 and finite t1 > 0")
    h = np.longdouble(activation_distance)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Expected positive finite activation_distance")
    nodes, T = sampled_time_basis(n_d=n_d, samples=samples, time_nodes=time_nodes, t1=t1)
    controls = c_d.detach().cpu().numpy()
    lo, hi = sampled_time_gaps(controls, n_d=n_d, time_nodes=nodes)
    if np.any(lo <= 0) or np.any(hi <= 0):
        raise ValueError("Time-range barrier requires positive gaps at its samples")
    widths = np.diff(nodes.astype(np.longdouble))*t1
    weights = np.zeros(len(nodes), dtype=np.longdouble)
    weights[:-1] += widths/2; weights[1:] += widths/2
    D = 2*n_g+n_d
    value = np.longdouble(0); gradient = np.zeros(D, dtype=np.longdouble)
    hessian = np.zeros((D,D), dtype=np.longdouble)
    for gap, sign in ((lo,1), (hi,-1)):
        active = gap < h
        d = gap[active]; delta = d-h; logarithm = np.log(d/h)
        b = -delta**2*logarithm
        b1 = -2*delta*logarithm-delta**2/d
        b2 = -2*logarithm-4*delta/d+(delta/d)**2
        w, basis = weights[active], T[active]
        value += w @ b
        gradient[2*n_g:] += np.einsum('q,qi->i', sign*w*b1, basis)
        hessian[2*n_g:,2*n_g:] += np.einsum('q,qi,qj->ij', w*b2, basis, basis)
    output = tuple(c_g.new_tensor(np.asarray(a, dtype=np.float64)) for a in (value, gradient, hessian))
    if not all(torch.all(torch.isfinite(a)) for a in output):
        raise OverflowError("Nonfinite sampled time-range energy or derivatives")
    return output


def speed_energy(c_g, c_d, t1, samples, *, v_max=2., n_g=7, n_d=7, k_g=5, k_d=4):
    """Trapezoidal integral of r**3/3 for r=|p_t|**2-v_max**2 > 0.

    Return explicit (E, control gradient, control Hessian). Below the speed
    limit all three are zero. samples includes both physical-time endpoints.
    The C2 guarantee uses k_g=5. Invalid spatial parameters raise without clipping.
    """
    if samples < 2:
        raise ValueError(f"Expected samples >= 2, got {samples}")
    if not math.isfinite(v_max) or v_max <= 0:
        raise ValueError(f"Expected finite v_max > 0, got {v_max}")
    if not math.isfinite(v_max*v_max):
        raise OverflowError("Squared speed limit exceeds floating-point range")
    if not math.isfinite(t1) or t1 <= 0:
        raise ValueError(f"Expected finite t1 > 0, got {t1}")
    config = dict(n_g=n_g, n_d=n_d, k_g=k_g, k_d=k_d)
    t = torch.linspace(0., t1, samples, dtype=c_g.dtype, device=c_g.device)
    v = reparam_curve.evaluate(t, c_g, c_d, t1, **config)[1]
    r = v.square().sum(-1) - v_max*v_max
    if not torch.all(torch.isfinite(r)):
        raise OverflowError("Squared speed residual is nonfinite")
    active = r > 0
    weights = torch.full_like(t, t1/(samples-1))
    weights[0] *= .5
    weights[-1] *= .5
    dimension = 2*n_g+n_d
    if not torch.any(active):
        return c_g.new_zeros(()), c_g.new_zeros(dimension), c_g.new_zeros((dimension, dimension))
    t, v, r, weights = t[active], v[active], r[active], weights[active]
    J = reparam_curve.jacobian(t, c_g, c_d, t1, **config)[1]
    H = reparam_curve.hessian(t, c_g, c_d, t1, **config)[1]
    Jv = torch.einsum('qai,qa->qi', J, v)
    value = (weights*r**3/3).sum()
    gradient = torch.einsum('q,qi->i', 2*weights*r**2, Jv)
    hessian = torch.einsum('q,qi,qj->ij', 8*weights*r, Jv, Jv)
    hessian += torch.einsum('q,qai,qaj->ij', 2*weights*r**2, J, J)
    hessian += torch.einsum('q,qa,qaij->ij', 2*weights*r**2, v, H)
    if not (torch.isfinite(value) and torch.all(torch.isfinite(gradient)) and torch.all(torch.isfinite(hessian))):
        raise OverflowError("Speed energy or derivatives exceed floating-point range")
    return value, gradient, hessian


def reverse_energy(c_g, c_d, t1, *, n_g=7, n_d=7):
    """Integral of -g_dot**3/3 where g_dot < 0; explicit control derivatives.

    Cubic time spans are split at g_dot roots. Gauss-4 integrates the
    degree-six value/gradient/Hessian polynomials, including narrow reversals.
    """
    assert c_g.shape == (n_g, 2) and c_d.shape == (n_d,), f"Unexpected controls: {c_g.shape}, {c_d.shape}"
    if not math.isfinite(t1) or t1 <= 0 or n_d not in COEFFICIENTS:
        raise ValueError(f"Expected finite t1 > 0 and cubic n_d=5..15, got {t1}, {n_d}")
    controls = np.asarray(c_d.detach().cpu().numpy(), dtype=np.longdouble)
    if not np.all(np.isfinite(controls)):
        raise ValueError(f"Expected finite time controls, got {controls}")
    nodes, weights = np.polynomial.legendre.leggauss(4)
    D, spans = 2*n_g+n_d, n_d-3
    value = np.longdouble(0)
    gradient = np.zeros(D, dtype=np.longdouble)
    hessian = np.zeros((D, D), dtype=np.longdouble)
    for span, coefficients in enumerate(COEFFICIENTS[n_d]):
        table = np.asarray(coefficients, dtype=np.longdouble)
        offsets = controls[span:span+4]-controls[span]
        poly = offsets @ table
        a, b, c = 3*poly[3], 2*poly[2], poly[1]
        roots = []
        if a == 0:
            if b != 0:
                roots.append(-c/b)
        elif b*b-4*a*c >= 0:
            q = -.5*(b+np.copysign(np.sqrt(b*b-4*a*c), b))
            roots.append(q/a)
            if q != 0:
                roots.append(c/q)
        cuts = sorted(set([np.longdouble(0), np.longdouble(1)] + [r for r in roots if 0 < r < 1]))
        for left, right in zip(cuts[:-1], cuts[1:]):
            middle = (left+right)/2
            if (a*middle+b)*middle+c >= 0:
                continue
            u = middle+(right-left)/2*nodes
            Tt = (table[:, 1]+2*u[:, None]*table[:, 2]+3*u[:, None]**2*table[:, 3])*(spans/t1)
            Tt[:, 0] = -Tt[:, 1:].sum(axis=1)
            rate = Tt @ offsets
            w = weights*(right-left)/2*(t1/spans)
            value += w @ (-rate**3/3)
            indices = slice(2*n_g+span, 2*n_g+span+4)
            gradient[indices] += (-w*rate**2) @ Tt
            hessian[indices, indices] += Tt.T @ ((-2*w*rate)[:, None]*Tt)
    output = (c_g.new_tensor(float(value)), c_g.new_tensor(np.asarray(gradient, dtype=np.float64)),
              c_g.new_tensor(np.asarray(hessian, dtype=np.float64)))
    if not all(torch.all(torch.isfinite(item)) for item in output):
        raise OverflowError("Reverse energy or derivatives exceed floating-point range")
    return output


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
