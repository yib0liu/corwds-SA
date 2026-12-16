"""Joint PolySolve Newton for supplied energies; standalone length/target solver."""

import numpy as np
from scipy import sparse
from time import perf_counter
from pathlib import Path

import polysolve
import yaml

from mathnew._cpp import energy


def assemble_energy(terms, n_parameters):
    """Scatter (global_indices, (value, gradient, Hessian)) terms into one system.

    A term's indices may include parameters of any number of agents. Repeated
    global entries are summed by COO -> CSC conversion, including cross terms.
    """
    value = 0.0
    gradient = np.zeros(n_parameters)
    rows, columns, entries = [], [], []
    for indices, (e, g, h) in terms:
        value += e
        np.add.at(gradient, indices, g)
        r, c = np.nonzero(h)
        rows.append(indices[r])
        columns.append(indices[c])
        entries.append(h[r, c])
    hessian = sparse.coo_matrix(
        (np.concatenate(entries), (np.concatenate(rows), np.concatenate(columns))),
        shape=(n_parameters, n_parameters),
    ).tocsc()
    if not (np.isfinite(value) and np.all(np.isfinite(gradient))
            and np.all(np.isfinite(hessian.data))):
        raise OverflowError("Global energy or derivatives are nonfinite")
    return value, gradient, hessian


class _JointProblem(polysolve.Problem):
    """Expose the assembled global objective through PolySolve's native API."""

    def __init__(self, parameters, objective, free, validate=None, step_size=None, derivative_orders=False,
                 record_iterates=False, iteration_callback=None):
        super().__init__()
        self.parameters = parameters.copy()
        self.objective = objective
        self.free = free
        self.validate = validate
        self.step_size = step_size
        self.derivative_orders = derivative_orders
        self.last_x = parameters[free].copy()
        self.last_info = {}
        self.rejected_steps = 0
        self.cached_x = None
        self.cached_order = -1
        self.evaluations = 0
        self.order_evaluations = [0, 0, 0]
        self.objective_seconds = 0.0
        self.history = []
        self.recorded_iterates = [] if record_iterates else None
        self.iteration_callback = iteration_callback

    def record_iterate(self, x, kind, iteration, solver_status):
        if self.recorded_iterates is not None:
            full = self.parameters.copy()
            full[self.free] = x
            self.recorded_iterates.append((full, kind, int(iteration), int(solver_status)))

    def evaluate(self, x, derivative_order=2):
        # PolySolve requests value, gradient and Hessian separately at the same
        # iterate. Reuse that exact evaluation; never reuse at a changed iterate.
        order = derivative_order if self.derivative_orders else 2
        same_x = self.cached_x is not None and np.array_equal(x, self.cached_x)
        if not same_x or self.cached_order < order:
            full = self.parameters.copy()
            full[self.free] = x
            before = perf_counter()
            self.evaluations += 1
            try:
                if not same_x and self.validate is not None:
                    self.validate(full)
                self.order_evaluations[order] += 1
                result = (self.objective(full, derivative_order=order) if self.derivative_orders
                          else self.objective(full))
            finally:
                self.objective_seconds += perf_counter()-before
            self.cached_x = x.copy()
            self.cached_order = order
            self.cached_result = result
        return self.cached_result

    def value(self, x):
        return self.evaluate(x, 0)[0]

    def gradient(self, x):
        return self.evaluate(x, 1)[1][self.free]

    def hessian(self, x):
        return self.evaluate(x)[2][self.free, :][:, self.free].tocsc()

    def is_step_valid(self, x0, x1):
        # The caller supplies the matching geometry/time validation.
        # An invalid trial is rejected, never projected onto the boundary.
        try:
            self.value(x1)
        except (ValueError, OverflowError):
            self.rejected_steps += 1
            return False
        return True

    def max_step_size(self, x0, x1):
        if self.step_size is None:
            return 1.
        full0, full1 = self.parameters.copy(), self.parameters.copy()
        full0[self.free], full1[self.free] = x0, x1
        alpha = float(self.step_size(full0, full1))
        if not np.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError(f"Expected feasible step fraction in [0,1], got {alpha}")
        return alpha

    def post_step(self, iteration, info, x, gradient):
        step_norm = float(np.linalg.norm(x-self.last_x))
        self.last_x = x.copy()
        self.last_info = dict(info)
        # The binding also calls post_step before initialization (status=-1).
        if info['status'] != -1:
            self.record_iterate(x, 'post_step', iteration, info['status'])
            self.history.append(dict(value=float(info['energy']),
                iteration=int(iteration), accepted_step_norm=step_norm,
                line_search_iterations=int(info['line_search_iterations']),
                rejected_steps=self.rejected_steps,
                gradient_norm=float(np.linalg.norm(gradient)),
                gradient_inf=float(np.max(np.abs(gradient), initial=0.0))))
            if self.iteration_callback is not None:
                self.iteration_callback(self.history[-1].copy())


def optimize_joint(parameters, objective, free, *, solver_params=None, validate=None, step_size=None,
                   derivative_orders=False, record_iterates=False, iteration_callback=None):
    """Use the exact PolySolve Newton/Pardiso setup of optimizer5's full stage.

    Defaults are read from math/config.yml. Optional solver_params override the
    top-level PolySolve options for tests. No gradient-dependent diagonal shift
    is added here. Invalid initial inputs raise; invalid trials are rejected by
    PolySolve's step-validity hook without clamping the parameters.
    Optional validate(full_parameters) runs before any objective evaluation;
    use the same sample nodes as the corresponding enabled energy.
    Optional step_size(full0, full1) supplies PolySolve's max_step_size hook;
    time_domain.time_map_step_size bounds the control update continuously in
    step fraction at those same fixed time nodes.
    Register feasibility checks only for enabled energy terms.
    PolySolve performs its initial invalid-value backtracking before this hook.
    With derivative_orders=True, objective(full, derivative_order=0/1/2) returns
    only the requested E / (E,g) / (E,g,H), as a three-tuple with unused outputs
    set to None or empty arrays. Higher-order results also satisfy lower requests.
    With record_iterates=True, accepted_iterates contains full parameter snapshots
    at the validated initial state, post_step callbacks after initialization, and
    the final state. Callback iteration/status labels are retained independently
    of history energies; no additional objective evaluations are performed.
    Optional iteration_callback receives a copy of each accepted history entry.
    """
    started = perf_counter()
    config = yaml.safe_load((Path(__file__).resolve().parents[2]/'math/config.yml').read_text())
    options = dict(solver='Newton', max_iterations=config['max_iter_full'],
        allow_out_of_iterations=True, grad_norm_tol=float(config['tol_full']),
        newton_decrement_tol=float(config['newton_decrement_tol']),
        rel_grad_norm_tol=1e-10,  # PolySolve's existing default, made explicit.
        Newton=dict(reg_weight_min=float(config['newton_reg_weight_min_full'])))
    if solver_params is not None:
        options.update(solver_params)
    linear_options = dict(solver='Eigen::PardisoLDLT')
    problem = _JointProblem(parameters, objective, free, validate, step_size, derivative_orders,
                            record_iterates, iteration_callback)
    initial_value, initial_gradient, _ = problem.evaluate(parameters[free])
    problem.record_iterate(parameters[free], 'initial', -1, -1)
    solver_error = None
    try:
        x, info = polysolve.minimize(problem, parameters[free], options, linear_options,
                                     log_level=polysolve.LogLevel.off)
    except RuntimeError as error:
        if 'Line search failed on last strategy; stopping' not in str(error):
            raise
        # The native binding throws before returning info; retain the last
        # accepted iterate rather than a cached, possibly invalid trial.
        solver_error = str(error)
        x, info = problem.last_x, dict(problem.last_info)
        info['status'] = 11
    value, gradient, hessian = problem.evaluate(x)
    problem.record_iterate(x, 'final', info['iterations'], info['status'])
    grad_norm = float(np.linalg.norm(gradient[free]))
    final = dict(value=float(value), gradient_norm=grad_norm,
                 gradient_inf=float(np.max(np.abs(gradient[free]), initial=0.0)))
    if not problem.history:
        problem.history.append(dict(value=float(initial_value),
            gradient_norm=float(np.linalg.norm(initial_gradient[free])),
            gradient_inf=float(np.max(np.abs(initial_gradient[free]), initial=0.0))))
    problem.history.append(final)
    termination_reason = {
        -1: 'not_started', 0: 'continue', 1: 'max_iterations',
        2: 'step_tolerance', 3: 'relative_step_tolerance',
        4: 'energy_change_tolerance', 5: 'gradient_tolerance',
        6: 'relative_gradient_tolerance', 7: 'newton_decrement_tolerance',
        8: 'objective_stop', 9: 'nan_encountered', 10: 'not_descent_direction',
        11: 'line_search_failed', 12: 'update_direction_failed',
    }[info['status']]
    if grad_norm <= options['grad_norm_tol']:
        status = 'converged'
    else:
        status = termination_reason
    result = parameters.copy()
    result[free] = x
    initial_grad_norm = float(np.linalg.norm(initial_gradient[free]))
    output = dict(parameters=result, value=float(value), status=status,
        termination_reason=termination_reason, initial_gradient_norm=initial_grad_norm,
        solver_error=solver_error, rejected_steps=problem.rejected_steps,
        relative_gradient_norm=grad_norm/initial_grad_norm if initial_grad_norm else None,
        iterations=int(info['iterations']), evaluations=problem.evaluations,
        derivative_order_evaluations=problem.order_evaluations,
        history=problem.history, hessian_nnz=hessian.nnz,
        timings=dict(objective_seconds=problem.objective_seconds,
                     solver_overhead_seconds=perf_counter()-started-problem.objective_seconds),
        solver_params=options, linear_solver_params=linear_options, solver_info=info)
    if record_iterates:
        snapshots, kinds, iterations, statuses = zip(*problem.recorded_iterates)
        output['accepted_iterates'] = dict(parameters=np.stack(snapshots), kind=np.array(kinds),
            iteration=np.array(iterations, dtype=np.int64),
            solver_status=np.array(statuses, dtype=np.int64))
    return output


def optimize(
    c_g, c_d, target, *, n_g=7, n_d=7, k=5, samples=65,
    length_weight=1.0, target_weight=1.0, fix_start=True,
    max_iterations=100, gradient_tolerance=1e-7, damping=1e-6, objective=None,
):
    """Return optimized controls, value, status, and accepted-iterate history.

    Inputs are contiguous float64 NumPy arrays, as required by the C++ energies.
    Counts are specified explicitly. The initial P0 is fixed by default.
    c_d stays unchanged because both current energies are independent of it.
    Samples are uniform in spatial parameter s, fixed throughout optimization.
    Convergence means the infinity norm of the free gradient is below tolerance.
    Defaults to squared_length_energy + target_energy; zero chords are valid.
    Invalid trials are rejected.
    No controls or segment lengths are clipped or regularized.
    An optional objective(cg) supplies (E, gradient[D], Hessian[D,D]) for
    comparing energy implementations under the same Newton algorithm.
    """
    assert c_g.shape == (n_g, 2), f"Expected c_g shape {(n_g, 2)}, got {c_g.shape}"
    assert c_d.shape == (n_d,), f"Expected c_d shape {(n_d,)}, got {c_d.shape}"
    weights = np.array([length_weight, target_weight])
    if not np.all(np.isfinite(weights) & (weights >= 0)) or not np.any(weights > 0):
        raise ValueError(f"Expected finite nonnegative weights with positive sum, got {weights}")
    if max_iterations < 0 or not np.isfinite(gradient_tolerance) or gradient_tolerance <= 0:
        raise ValueError(f"Expected iterations >= 0 and tolerance > 0, got {max_iterations}, {gradient_tolerance}")
    if not np.isfinite(damping) or damping <= 0:
        raise ValueError(f"Expected finite damping > 0, got {damping}")

    # Used at both accepted iterates and line-search trials: one objective definition.
    def total(cg):
        value = 0.0
        gradient = np.zeros(2*n_g + n_d)
        hessian = np.zeros((2*n_g + n_d, 2*n_g + n_d))
        if length_weight > 0:
            e, g, h = energy.squared_length_energy(cg, c_d, samples, n_g=n_g, n_d=n_d, k=k)
            value += length_weight * e
            gradient += length_weight * g
            hessian += length_weight * h
        if target_weight > 0:
            e, g, h = energy.target_energy(cg, c_d, target, n_g=n_g, n_d=n_d)
            value += target_weight * e
            gradient += target_weight * g
            hessian += target_weight * h
        if not (np.isfinite(value) and np.all(np.isfinite(gradient)) and np.all(np.isfinite(hessian))):
            raise OverflowError("Weighted energy or derivatives are nonfinite")
        return value, gradient, hessian

    if objective is not None:
        total = objective

    cg = c_g.copy()
    # Temporal directions have identically zero gradient/Hessian for these energies.
    free = np.arange(2 if fix_start else 0, 2*n_g)
    value, gradient, hessian = total(cg)
    history = []
    status = "max_iterations"
    step_size = 0.0
    for iteration in range(max_iterations + 1):
        g = gradient[free]
        gradient_norm = float(np.max(np.abs(g), initial=0.0))
        history.append({"value": value, "gradient_norm": gradient_norm, "step_size": step_size})
        if gradient_norm <= gradient_tolerance:
            status = "converged"
            break
        if iteration == max_iterations:
            break

        h = hessian[np.ix_(free, free)]
        h = 0.5 * (h + h.T)
        # Gradient-dependent damping limits motion in nearly flat directions;
        # it decreases toward the specified floor as stationarity is approached.
        shift = max(damping, np.linalg.norm(g), damping - np.linalg.eigvalsh(h)[0])
        direction = np.linalg.solve(h + shift*np.eye(free.size), -g)
        slope = float(g @ direction)
        if not np.all(np.isfinite(direction)) or not np.isfinite(slope) or slope >= 0:
            status = "direction_failed"
            break

        step_size = 1.0
        for _ in range(40):
            trial = cg.copy()
            trial.ravel()[free] += step_size * direction
            try:
                trial_value, trial_gradient, trial_hessian = total(trial)
            except (ValueError, OverflowError):
                # A trial may collapse a chord; reduce the step without changing E.
                step_size *= 0.5
                continue
            if trial_value < value and trial_value <= value + 1e-4*step_size*slope:
                cg = trial
                value, gradient, hessian = trial_value, trial_gradient, trial_hessian
                break
            step_size *= 0.5
        else:
            status = "line_search_failed"
            break

    return {
        "c_g": cg, "c_d": c_d.copy(), "value": value,
        "status": status, "iterations": len(history) - 1, "history": history,
    }
