"""Experimental joint trust-region Newton solver with explicit feasibility hooks.

The objective supplies the full value, gradient, and sparse Hessian.  A direction
filter may change a proposed update, but accepted parameters always pass the
actual objective and feasibility checks.  The default Newton solver is unchanged.
"""

from time import perf_counter

import numpy as np
from scipy import sparse

from .trust_direction import choose_step


def _quadratic_proposal(gradient, hessian, radius, backend, dense_limit):
    """Isolate SciPy's private quadratic solvers; always create a fresh model."""
    def exact():
        from scipy.optimize._trustregion_exact import IterativeSubproblem

        model = IterativeSubproblem(
            np.zeros(len(gradient)), lambda _: 0., lambda _: gradient,
            lambda _: hessian.toarray(), k_easy=.01, k_hard=.01)
        return model.solve(radius)[0]

    try:
        if backend == 'exact':
            if len(gradient) > dense_limit:
                raise ValueError('Exact subproblem exceeds dense_fallback_limit')
            proposal = exact()
        else:
            from scipy.optimize._trlib import get_trlib_quadratic_subproblem

            factory = get_trlib_quadratic_subproblem(tol_rel_i=1e-8, tol_rel_b=1e-6)
            model = factory(np.zeros(len(gradient)), lambda _: 0., lambda _: gradient,
                            None, lambda _, v: hessian @ v)
            proposal = model.solve(radius)[0]
        if np.all(np.isfinite(proposal)):
            return proposal, False
    except (ImportError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
        pass

    if backend != 'exact' and len(gradient) <= dense_limit:
        try:
            proposal = exact()
            if np.all(np.isfinite(proposal)):
                return proposal, True
        except (ImportError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
            pass
    # choose_step constructs and compares its own Cauchy candidate as well.
    return -radius * gradient / np.linalg.norm(gradient), True


def solve(parameters, objective, free, *, solver_params=None, validate=None,
          step_size=None, derivative_orders=False, record_iterates=False,
          iteration_callback=None, parameter_scale=None, direction_filter=None,
          reference_gradient_norm=None, checkpoint_callback=None, block_sizes=None,
          linear_constraints=None):
    """Minimize a joint objective, stopping only on the original gradient tests.

    ``max_iterations`` limits trial directions, including rejected trials.
    ``iterations`` in the result counts accepted updates.  ``parameter_scale``
    provides physical step scales for the full parameter vector.  The optional
    filter receives ``(x, physical_direction, full_scale)`` and must preserve
    fixed coordinates.  ``step_size(x, x + direction)`` returns a CCD fraction.

    With ``derivative_orders=True``, objective calls include
    ``derivative_order=2``.  Otherwise the objective is called with just ``x``.
    A supplied reference gradient retains the original stopping criterion when
    continuing from a checkpoint.
    """
    options = dict(max_iterations=300, grad_norm_tol=1e-6, rel_grad_norm_tol=1e-10,
                   initial_radius=1., max_radius=100., min_radius=1e-12,
                   subproblem='krylov', dense_fallback_limit=1000)
    if solver_params:
        options.update(solver_params)
    if block_sizes is not None and direction_filter is not None:
        raise ValueError('Block metric does not support the optional direction filter')
    options['metric']=('global-spectral' if block_sizes is not None and len(block_sizes)==1
                       else 'agent-block' if block_sizes is not None else 'diagonal')
    options['linear_direction_constraints']=linear_constraints is not None
    if options['subproblem'] not in ('krylov', 'exact'):
        raise ValueError('subproblem must be krylov or exact')
    if not 0. < options['min_radius'] <= options['initial_radius'] <= options['max_radius']:
        raise ValueError('Expected 0 < min_radius <= initial_radius <= max_radius')

    x = np.asarray(parameters, dtype=float).copy()
    free = np.asarray(free, dtype=int)
    fixed = np.ones(x.size, dtype=bool)
    fixed[free] = False
    units = np.broadcast_to(1. if parameter_scale is None else parameter_scale, x.shape)
    if not np.all(np.isfinite(units) & (units > 0.)):
        raise ValueError('parameter_scale must contain finite positive values')
    started = perf_counter()
    calls = [0, 0, 0]
    evaluation_seconds = 0.

    def evaluate(candidate):
        nonlocal evaluation_seconds
        before = perf_counter()
        calls[2] += 1
        try:
            value, gradient, hessian = (objective(candidate, derivative_order=2)
                if derivative_orders else objective(candidate))
            gradient = np.asarray(gradient, dtype=float)
            hessian = sparse.csc_matrix(hessian)
            if (not np.isfinite(value) or not np.all(np.isfinite(gradient))
                    or not np.all(np.isfinite(hessian.data))):
                raise ValueError('Objective and derivatives must be finite')
            return float(value), gradient, hessian
        finally:
            evaluation_seconds += perf_counter()-before

    if validate:
        validate(x)
    value, gradient, hessian = evaluate(x)
    initial_norm = float(np.linalg.norm(gradient[free]))
    reference = initial_norm if reference_gradient_norm is None else float(reference_gradient_norm)
    if not np.isfinite(reference) or reference < 0.:
        raise ValueError('reference_gradient_norm must be finite and nonnegative')
    if checkpoint_callback:
        checkpoint_callback(x.copy(), reference, 0)

    def gradient_status():
        norm = float(np.linalg.norm(gradient[free]))
        if norm <= options['grad_norm_tol']:
            return 'converged'
        if norm <= options['rel_grad_norm_tol'] * reference:
            return 'relative_gradient_tolerance'
        return None

    radius = float(options['initial_radius'])
    history, trial_history = [], []
    snapshots = [x.copy()] if record_iterates else None
    snapshot_iterations = [-1]
    accepted = rejected = trials = model_fallbacks = 0
    model_seconds = 0.
    status = 'max_iterations'
    for iteration in range(options['max_iterations']):
        stop = gradient_status()
        if stop:
            status = stop
            break
        trials += 1
        before = perf_counter()
        h = hessian[free][:, free]
        if block_sizes is None:
            scale = np.minimum(units[free], 1. / np.sqrt(np.maximum(abs(h.diagonal()), 1e-8)))
            transform=sparse.diags(scale,format='csc')
        else:
            from .trust_metric import agent_block_scale
            transform=agent_block_scale(h,units[free],block_sizes)
            scale=transform.diagonal()
        hs = transform.T @ h @ transform
        gs = transform.T @ gradient[free]
        if linear_constraints is None:
            proposal, fallback = _quadratic_proposal(
                gs, hs, radius, options['subproblem'], options['dense_fallback_limit'])
        else:
            from .trust_constraints import constrained_proposal
            matrix,lower,upper=linear_constraints(x,free)
            proposal,fallback=constrained_proposal(gs,hs,radius,matrix@transform,lower,upper)
        model_fallbacks += int(fallback)
        full_scale = np.array(units, copy=True)
        full_scale[free] = scale
        candidate_fractions=[]

        def make_feasible(scaled_proposal):
            direction = np.zeros_like(x)
            direction[free] = transform @ scaled_proposal
            if direction_filter is not None:
                direction = np.asarray(direction_filter(x.copy(), direction, full_scale.copy()), dtype=float)
                if direction.shape != x.shape or not np.all(np.isfinite(direction)):
                    raise ValueError('Direction filter must return a finite full parameter direction')
                if np.any(direction[fixed] != 0.):
                    raise ValueError('Direction filter changed a fixed coordinate')
            alpha = float(step_size(x, x+direction)) if step_size else 1.
            if not np.isfinite(alpha) or not 0. <= alpha <= 1.:
                raise ValueError('step_size must return a finite fraction in [0,1]')
            if alpha < 1.:
                alpha *= .9
            candidate_fractions.append(alpha)
            return (alpha * direction[free] / scale if block_sizes is None
                    else alpha * scaled_proposal)

        chosen = choose_step(gs, hs, proposal, radius, make_feasible=make_feasible)
        model_seconds += perf_counter()-before
        actual = chosen['step']
        predicted = float(chosen['predicted_reduction'])
        trial = x.copy()
        trial[free] += transform @ actual
        row = dict(iteration=iteration, predicted_reduction=predicted,
                   step_source=chosen['source'], boundary=bool(chosen['boundary']),
                   scaled_step_norm=float(np.linalg.norm(actual)), trust_radius=radius)
        # choose_step evaluates Newton first and Cauchy second. Record both
        # fractions so a small CCD cap can be distinguished from poor model fit.
        row['candidate_ccd_fractions']=candidate_fractions
        if predicted <= 0. or not np.isfinite(predicted) or np.array_equal(trial, x):
            rejected += 1
            radius *= .25
            row.update(accepted=False, reason='no_model_decrease')
            trial_history.append(row)
            if radius < options['min_radius']:
                status = 'step_too_small'
                break
            continue

        reason = 'objective_ratio'
        try:
            if validate:
                validate(trial)
            te, tg, th = evaluate(trial)
            ratio = float((value-te)/predicted)
        except (ValueError, OverflowError) as error:
            ratio = -np.inf
            reason = str(error)
        if not np.isfinite(ratio):
            ratio = -np.inf
        if ratio < .25:
            radius *= .25
        elif ratio > .75 and chosen['boundary']:
            radius = min(options['max_radius'], 2.*radius)
        row.update(reduction_ratio=ratio, accepted=ratio > .1, reason=reason)
        trial_history.append(row)
        if ratio > .1:
            change = float(np.linalg.norm(trial-x))
            x, value, gradient, hessian = trial, te, tg, th
            accepted += 1
            if checkpoint_callback:
                checkpoint_callback(x.copy(), reference, accepted)
            if record_iterates:
                snapshots.append(x.copy())
                snapshot_iterations.append(iteration)
            entry = dict(iteration=iteration, value=value,
                gradient_norm=float(np.linalg.norm(gradient[free])),
                gradient_inf=float(np.max(abs(gradient[free]), initial=0.)),
                accepted_step_norm=change, scaled_step_norm=row['scaled_step_norm'],
                trust_radius=radius, reduction_ratio=ratio, predicted_reduction=predicted,
                step_source=chosen['source'], boundary=bool(chosen['boundary']),
                model_seconds=model_seconds, elapsed_seconds=perf_counter()-started,
                accepted_steps=accepted, rejected_steps=rejected,
                model_fallbacks=model_fallbacks,candidate_ccd_fractions=candidate_fractions)
            history.append(entry)
            if iteration_callback:
                iteration_callback(entry.copy())
        else:
            rejected += 1
        if radius < options['min_radius']:
            status = 'trust_radius_too_small'
            break

    # Check the final accepted update even when it used the last permitted trial.
    status = gradient_status() or status
    norm = float(np.linalg.norm(gradient[free]))
    final = dict(value=value, gradient_norm=norm,
                 gradient_inf=float(np.max(abs(gradient[free]), initial=0.)))
    history.append(final)
    result = dict(parameters=x, value=value, status=status, termination_reason=status,
        initial_gradient_norm=initial_norm, reference_gradient_norm=reference,
        relative_gradient_norm=(norm/reference if reference else (0. if norm == 0. else np.inf)),
        solver_error=None, rejected_steps=rejected, iterations=accepted, trials=trials,
        evaluations=sum(calls), derivative_order_evaluations=calls, history=history,
        trial_history=trial_history, hessian_nnz=hessian.nnz,
        timings=dict(objective_seconds=evaluation_seconds,
                     solver_overhead_seconds=perf_counter()-started-evaluation_seconds,
                     model_seconds=model_seconds),
        solver_params=options,
        linear_solver_params={'solver': 'joint trust-region '+options['subproblem']},
        solver_info={'status': status}, iteration_unit='accepted joint step',
        trial_unit='joint proposal, accepted or rejected')
    if record_iterates:
        result['accepted_iterates'] = dict(parameters=np.stack(snapshots),
            kind=np.array(['initial']+['joint_step']*accepted),
            iteration=np.asarray(snapshot_iterations), solver_status=np.zeros(accepted+1, dtype=int))
    return result
