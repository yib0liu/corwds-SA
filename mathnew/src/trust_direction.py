"""Compare feasible trial directions using the unchanged quadratic model."""

import numpy as np


def choose_step(gradient, hessian, proposal, radius, make_feasible=None):
    """Choose between a Newton proposal and a Cauchy step in scaled coordinates.

    ``make_feasible`` applies any direction constraints and CCD. Its returned
    segment, including every shorter step, must be feasible. Parameters and the
    objective are never projected or modified here.
    """
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Trust radius must be finite and positive")
    norm = float(np.linalg.norm(gradient))
    candidates = [("newton", np.asarray(proposal))]
    if norm > 0:
        curvature = float(gradient @ (hessian @ gradient))
        length = radius / norm
        if curvature > 0:
            length = min(length, norm * norm / curvature)
        candidates.append(("cauchy", -length * gradient))

    best = dict(step=np.zeros_like(gradient), predicted_reduction=0.0,
                source="none", boundary=False)
    for source, candidate in candidates:
        candidate = candidate.copy()
        size = float(np.linalg.norm(candidate))
        if not np.isfinite(size):
            continue
        if size > radius:
            candidate *= radius / size
        if make_feasible is not None:
            candidate = np.asarray(make_feasible(candidate)).copy()
        size = float(np.linalg.norm(candidate))
        if not np.isfinite(size) or size == 0:
            continue
        if size > radius:
            candidate *= radius / size

        # A direction filter can change both slope and curvature. Minimize the
        # ORIGINAL model on the certified segment, after the filter and CCD.
        slope = float(gradient @ candidate)
        curvature = float(candidate @ (hessian @ candidate))
        if curvature > 0:
            if slope >= 0:
                continue
            candidate *= min(1.0, -slope / curvature)
        reduction = -float(gradient @ candidate
                           + 0.5 * candidate @ (hessian @ candidate))
        if np.isfinite(reduction) and reduction > best["predicted_reduction"]:
            best = dict(step=candidate, predicted_reduction=reduction,
                        source=source,
                        boundary=bool(np.linalg.norm(candidate) >= 0.9 * radius))
    return best
