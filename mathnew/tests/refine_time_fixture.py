"""Insert temporal knots while preserving the initial curve and physical motion."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


def refinement_matrix(old_count=7, new_count=15):
    """Boehm knot insertion for nested, uniform, clamped cubic knot vectors."""
    if not 5 <= old_count <= new_count <= 15:
        raise ValueError('Expected 5 <= old_count <= new_count <= 15')
    old_spans, new_spans = old_count-3, new_count-3
    if new_spans % old_spans:
        raise ValueError('New uniform knot vector must contain every old knot')
    old_inner = {Fraction(i, old_spans) for i in range(1, old_spans)}
    new_inner = [Fraction(i, new_spans) for i in range(1, new_spans)]
    knots = np.array([0.]*4 + [float(x) for x in sorted(old_inner)] + [1.]*4)
    controls = np.eye(old_count)
    for knot in new_inner:
        if knot in old_inner:
            continue
        u = float(knot)
        span = np.searchsorted(knots, u, side='right')-1
        inserted = np.zeros((len(controls)+1, old_count))
        inserted[:span-2] = controls[:span-2]
        inserted[span+1:] = controls[span:]
        for i in range(span-2, span+1):
            alpha = (u-knots[i])/(knots[i+3]-knots[i])
            inserted[i] = alpha*controls[i] + (1-alpha)*controls[i-1]
        controls = inserted
        knots = np.insert(knots, span+1, u)
    return controls


def refine(source, output, *, old_count=7, new_count=15, n_g=15):
    from mathnew._cpp import bspline, reparam_curve

    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite fixture: {output}')
    with np.load(source) as saved:
        data = {name: saved[name] for name in saved.files}
    initial = data['initial']
    if initial.ndim != 2 or initial.shape[1] != 2*n_g+old_count:
        raise ValueError('Fixture does not match the explicit spatial/temporal counts')
    transform = refinement_matrix(old_count, new_count)
    refined = np.c_[initial[:, :2*n_g], initial[:, 2*n_g:]@transform.T]
    np.testing.assert_array_equal(refined[:, :2*n_g], initial[:, :2*n_g])
    np.testing.assert_array_equal(refined[:, 2*n_g], initial[:, 2*n_g])
    np.testing.assert_array_equal(refined[:, -1], initial[:, -1])
    duration = float(data['times'][-1])
    times = np.linspace(0., duration, 4001)
    errors = {}
    for order in range(3):
        before = bspline.basis(times/duration, n=old_count, k=4, derivative=order)@initial[:, 2*n_g:].T/duration**order
        after = bspline.basis(times/duration, n=new_count, k=4, derivative=order)@refined[:, 2*n_g:].T/duration**order
        np.testing.assert_allclose(after, before, rtol=2e-12, atol=2e-12)
        errors[f'g_derivative_{order}_max_absolute_error'] = float(np.max(np.abs(after-before)))
    motion_errors = np.zeros(2)
    for row, new_row in zip(initial, refined):
        cg = row[:2*n_g].reshape(n_g, 2).copy()
        before = reparam_curve.evaluate(times, cg, row[2*n_g:].copy(), duration,
                                        n_g=n_g, n_d=old_count, k_g=5)
        after = reparam_curve.evaluate(times, cg, new_row[2*n_g:].copy(), duration,
                                       n_g=n_g, n_d=new_count, k_g=5)
        for order in range(2):
            np.testing.assert_allclose(after[order], before[order], rtol=2e-10, atol=2e-10)
            motion_errors[order] = max(motion_errors[order], np.max(np.abs(after[order]-before[order])))
    data['initial'] = refined
    data['n_g'], data['n_d'] = n_g, new_count
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **data)
    report = dict(source=str(source.resolve()), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  old_count=old_count, new_count=new_count, agents=len(initial), t1=duration,
                  method='Exact cubic knot insertion; no speed refit or geometry change',
                  checked_times=len(times), spatial_controls_unchanged=True,
                  targets_unchanged=True, temporal_endpoints_unchanged=True,
                  position_max_absolute_error=float(motion_errors[0]),
                  velocity_max_absolute_error=float(motion_errors[1]), **errors)
    output.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--old-count', type=int, default=7)
    parser.add_argument('--new-count', type=int, default=15)
    args = parser.parse_args()
    print(json.dumps(refine(args.source, args.output, old_count=args.old_count,
                            new_count=args.new_count), indent=2))
