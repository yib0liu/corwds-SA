"""Sampled time-map feasibility; polynomial extrema are diagnostic utilities."""

import numpy as np

from .spline_basis.cubic_coefficients import COEFFICIENTS


def time_map_bounds(c_d, *, n_d, return_parameters=False):
    """Return min/max g on [0,1] for NumPy controls shaped (..., n_d).

    Each span uses its endpoints and the real roots of its quadratic derivative.
    No samples, clipping, or changes to the controls are used. With
    return_parameters=True, also return the normalized times of the min/max.
    These locations can supply missing constraints to a step-direction QP.
    """
    assert c_d.shape[-1] == n_d, f"Expected {n_d} time controls, got {c_d.shape}"
    if n_d not in COEFFICIENTS or not np.all(np.isfinite(c_d)):
        raise ValueError(f"Expected finite cubic controls with n_d=5..15, got n_d={n_d}, controls={c_d}")
    table = np.asarray(COEFFICIENTS[n_d], dtype=np.longdouble)
    controls = np.asarray(c_d, dtype=np.longdouble)
    local = np.lib.stride_tricks.sliding_window_view(controls, 4, axis=-1)
    poly = np.einsum('...ji,jip->...jp', local-local[..., :1], table)
    poly[..., 0] += local[..., 0]
    reverse_local = np.lib.stride_tricks.sliding_window_view(controls[..., ::-1], 4, axis=-1)
    reverse = np.einsum('...ji,jip->...jp', reverse_local-reverse_local[..., :1], table)
    reverse[..., 0] += reverse_local[..., 0]
    reverse = reverse[..., ::-1, :]

    a, b, c = 3*poly[..., 3], 2*poly[..., 2], poly[..., 1]
    roots = np.full(a.shape+(2,), np.nan, dtype=np.longdouble)
    linear = (a == 0) & (b != 0)
    roots[..., 0][linear] = -c[linear]/b[linear]
    discriminant = b*b-4*a*c
    quadratic = (a != 0) & (discriminant >= 0)
    # Stable quadratic formula, including the repeated root at zero.
    q = -.5*(b[quadratic] + np.copysign(np.sqrt(discriminant[quadratic]), b[quadratic]))
    roots[..., 0][quadratic] = q/a[quadratic]
    second = np.zeros_like(q)
    np.divide(c[quadratic], q, out=second, where=q != 0)
    roots[..., 1][quadratic] = second
    roots[(roots <= 0) | (roots >= 1)] = np.nan

    # Evaluate near either endpoint from that endpoint to avoid cancellation.
    u = np.where(roots <= .5, roots, 1-roots)
    coeff = np.where((roots <= .5)[..., None], poly[..., None, :], reverse[..., None, :])
    values = ((coeff[..., 3]*u+coeff[..., 2])*u+coeff[..., 1])*u+coeff[..., 0]
    candidates = np.concatenate((poly[..., :1], reverse[..., :1], values), axis=-1)
    lower = np.nanmin(candidates, axis=(-2, -1))
    upper = np.nanmax(candidates, axis=(-2, -1))
    if not return_parameters:
        return lower, upper
    local_times = np.concatenate((np.zeros_like(poly[..., :1]),
                                  np.ones_like(poly[..., :1]), roots), axis=-1)
    times = (np.arange(n_d-3)[:, None]+local_times)/(n_d-3)
    flat_values = candidates.reshape(candidates.shape[:-2]+(-1,))
    flat_times = times.reshape(flat_values.shape)
    def extremum_time(index):
        return np.take_along_axis(flat_times, index[..., None], axis=-1)[..., 0]
    return (lower, upper, extremum_time(np.nanargmin(flat_values, axis=-1)),
            extremum_time(np.nanargmax(flat_values, axis=-1)))


def validate_time_map_continuous(c_d, *, n_d, lower=0., upper=1., strict=False):
    """Check the whole cubic map against closed or strict bounds."""
    if not np.isfinite(lower) or not np.isfinite(upper) or not 0 <= lower < upper <= 1:
        raise ValueError(f"Expected 0 <= lower < upper <= 1, got {lower}, {upper}")
    controls = np.asarray(c_d, dtype=np.longdouble)
    lower_gap, _ = time_map_bounds(controls-np.longdouble(lower), n_d=n_d)
    # Test 1-g directly: adding a tiny overshoot to 1 can round back to 1.
    upper_gap, _ = time_map_bounds(np.longdouble(upper)-controls, n_d=n_d)
    minimum_gap = min(lower_gap.min(), upper_gap.min())
    if minimum_gap < 0 or (strict and minimum_gap == 0):
        raise ValueError(f"Continuous time-map range outside bounds {lower}, {upper} (strict={strict}): "
                         f"min(g-lower)={lower_gap.min()}, min(upper-g)={upper_gap.min()}")


def time_map_step_size_continuous(c_d0, c_d1, *, n_d, lower=0., upper=1., strict=False,
                       fraction=0.99, iterations=60):
    """Feasible step fraction for all times and the entire control update segment.

    g is affine in its controls, so its feasible set is convex. Bisection checks
    each candidate map at all cubic extrema; no time sampling or clipping.
    """
    if not np.isfinite(fraction) or not 0 < fraction < 1 or iterations < 1:
        raise ValueError(f"Expected 0 < fraction < 1 and iterations >= 1, got {fraction}, {iterations}")
    validate_time_map_continuous(c_d0, n_d=n_d, lower=lower, upper=upper, strict=strict)
    assert c_d0.shape == c_d1.shape, f"Control shapes differ: {c_d0.shape}, {c_d1.shape}"
    if not np.all(np.isfinite(c_d1)):
        raise ValueError(f"Expected finite trial time controls, got {c_d1}")
    def feasible(alpha):
        try:
            validate_time_map_continuous((1-alpha)*c_d0+alpha*c_d1, n_d=n_d,
                              lower=lower, upper=upper, strict=strict)
            return True
        except ValueError:
            return False
    if feasible(1.):
        return 1.
    left, right = 0., 1.
    for _ in range(iterations):
        middle = (left+right)/2
        if feasible(middle):
            left = middle
        else:
            right = middle
    return fraction*left


def uniform_time_nodes(samples, t1=1.):
    """Normalized nodes as actually evaluated by physical-time curve calls."""
    if samples < 2 or not np.isfinite(t1) or t1 <= 0:
        raise ValueError("Expected samples >= 2 and finite t1 > 0")
    return (t1*(np.arange(samples, dtype=float)/(samples-1)))/t1


def shared_time_nodes(t1, *sample_counts):
    """Union of enabled evaluators' fixed time grids, including both endpoints."""
    return np.unique(np.concatenate([uniform_time_nodes(n, t1) for n in sample_counts]))


def sampled_time_basis(*, n_d, samples=65, time_nodes=None, t1=1.):
    nodes = uniform_time_nodes(samples, t1) if time_nodes is None else np.asarray(time_nodes, dtype=float)
    if (n_d not in COEFFICIENTS or nodes.ndim != 1 or len(nodes) < 2
            or not np.all(np.isfinite(nodes)) or nodes[0] != 0 or nodes[-1] != 1
            or not np.all(np.diff(nodes) > 0)):
        raise ValueError("Expected n_d=5..15 and strictly increasing time_nodes from 0 to 1")
    spans = n_d-3
    span = np.searchsorted(np.arange(1, spans)/spans, nodes, side='right')
    u = nodes.astype(np.longdouble)*spans-span
    table = np.asarray(COEFFICIENTS[n_d], dtype=np.longdouble)[span]
    local = ((table[:,:,3]*u[:,None]+table[:,:,2])*u[:,None]+table[:,:,1])*u[:,None]+table[:,:,0]
    local[:,0] = 1-local[:,1:].sum(axis=1)
    T = np.zeros((len(nodes), n_d), dtype=np.longdouble)
    T[np.arange(len(nodes))[:,None],span[:,None]+np.arange(4)] = local
    return nodes, T


def sampled_time_gaps(c_d, *, n_d, samples=65, time_nodes=None, t1=1., lower=0., upper=1.):
    """The SAME affine sample values used by the range energy and maxstep."""
    if not np.isfinite(lower) or not np.isfinite(upper) or not 0 <= lower < upper <= 1:
        raise ValueError("Expected 0 <= lower < upper <= 1")
    controls = np.asarray(c_d, dtype=np.longdouble)
    if controls.shape[-1] != n_d or not np.all(np.isfinite(controls)):
        raise ValueError("Expected finite temporal controls with last dimension n_d")
    _, T = sampled_time_basis(n_d=n_d, samples=samples, time_nodes=time_nodes, t1=t1)
    reference = controls[..., :1]
    offset = np.einsum('qi,...i->...q', T, controls-reference)
    return reference-np.longdouble(lower)+offset, np.longdouble(upper)-reference-offset


def validate_time_map(c_d, *, n_d, lower=0., upper=1., strict=False,
                      samples=65, time_nodes=None, t1=1.):
    """Check only the declared energy/evaluation nodes; never clip controls."""
    lo, hi = sampled_time_gaps(c_d, n_d=n_d, lower=lower, upper=upper,
                              samples=samples, time_nodes=time_nodes, t1=t1)
    gap = min(lo.min(), hi.min())
    if gap < 0 or (strict and gap == 0):
        raise ValueError(f"Sampled time-map range outside bounds: lower gap={lo.min()}, upper gap={hi.min()}")


def time_map_step_size(c_d0, c_d1, *, n_d, lower=0., upper=1., strict=False,
                       fraction=.99, samples=65, time_nodes=None, t1=1.):
    """Continuous in update alpha, sampled in time, with analytic affine bounds."""
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("Expected 0 < fraction < 1")
    options = dict(n_d=n_d, lower=lower, upper=upper, strict=strict,
                   samples=samples, time_nodes=time_nodes, t1=t1)
    validate_time_map(c_d0, **options)
    start, end = np.asarray(c_d0), np.asarray(c_d1)
    if start.shape != end.shape or not np.all(np.isfinite(end)):
        raise ValueError("Expected matching finite trial controls")
    lo, hi = sampled_time_gaps(start, **{k:v for k,v in options.items() if k != 'strict'})
    end_lo, end_hi = sampled_time_gaps(end, **{k:v for k,v in options.items() if k != 'strict'})
    if min(end_lo.min(), end_hi.min()) > 0 or (not strict and min(end_lo.min(), end_hi.min()) >= 0):
        return 1.
    _, T = sampled_time_basis(n_d=n_d, samples=samples, time_nodes=time_nodes, t1=t1)
    delta = np.einsum('qi,...i->...q', T, end.astype(np.longdouble)-start.astype(np.longdouble))
    bound = np.longdouble(1)
    if np.any(delta < 0): bound = min(bound, np.min(lo[delta<0]/-delta[delta<0]))
    if np.any(delta > 0): bound = min(bound, np.min(hi[delta>0]/delta[delta>0]))
    alpha = float(fraction*bound)
    # Validate the rounded candidate, using the same nodes. Shorten the UPDATE
    # if rounding reaches a boundary; never modify its control values by clamp.
    while alpha > 0:
        try:
            validate_time_map(start+alpha*(end-start), **options)
            return alpha
        except ValueError:
            alpha *= .5
    return 0.
