# Explicit spline and reparameterized curve

## Circle-softmin wall collision

[Energy Section 13](../docs/ENERGY_FORMULATION_EN.md#13-circle-softmin-wall-collision-energy)
is implemented by `energy.circle_sdf(points, centers, circle_radius=..., beta=...)`
and `energy.wall_energy`. Both Python and C++ compute explicit first and second
derivatives; autograd is used only as a test oracle. The SDF returns `(F, grad_F,
Hess_F)` with shapes `(Q,)`, `(Q,2)`, `(Q,2,2)`. Circle centers have shape `(M,2)`.
The Python functions in `src/energy.py` take Torch tensors; C++ takes contiguous
float64 NumPy arrays. Nonpositive gaps raise; no clamp is applied.

```python
from functools import partial
from mathnew._cpp import energy

sdf = partial(energy.circle_sdf, centers=centers, circle_radius=.18, beta=30.)
e, grad, hess = energy.wall_energy(c_g, c_d, sdf, radius=.12,
    samples=65, activation_distance=.25, n_g=15, n_d=7)
e, grad, csc = energy.joint_energy(controls, targets, weights, t1=2.,
    n_g=15, n_d=7, sdf=sdf, radius=.12, wall_weight=1., wall_samples=65)
alpha = energy.circle_wall_step_size(controls, trial_controls, centers,
    circle_radius=.18, beta=30., radius=.12, samples=65, n_g=15, n_d=7)
```

`weights` is `[squared_length, target, speed, time_range]`; `wall_weight` is separate.
Wall energy, validation and maxstep use the same field and fixed spatial samples.
The sampled points move affinely along a control update. Conservative step bounds
combine the 1-Lipschitz field with its directional-curvature lower bound
`F'' >= -beta*|displacement|^2`, allowing departure from tiny positive gaps.
All initial sampled gaps are checked. A sample whose initial gap exceeds its
entire displacement is certified safe by the same Lipschitz bound and omitted
from later advancement iterations. This excludes no possible contact.
Sample locations between these nodes are not
constrained. The scalar field is C-infinity outside circle centers; the wall
energy is C2 on positive sampled gaps. A callback remains accepted for isolated
analytic tests, but the current scene uses circle-softmin.


## Basis and reparameterized curve

`bspline.cpp` evaluates explicit polynomial bases for `k=4` and `k=5`, each with `n=5..15`;
matching `src/bspline.py`. Both C++ coefficient headers are generated at build time
from the Python tables in `src/spline_basis/`. Order `k` means polynomial degree `k-1`.

`reparam_curve.cpp` implements `s(t) = g(t; c_d)` and
`p(t) = gamma(g(t; c_d); c_g)`, including time derivatives and explicit control
Jacobians/Hessians. It uses the new C++ basis implementation.

## Build and test

From `crowds-SA`, using an environment with NumPy, pybind11 and setuptools:

```bash
python mathnew/cpp/setup.py build_ext --inplace --build-temp mathnew/build/temp --build-lib mathnew/build/lib
python -m unittest mathnew.tests.test_cpp_backend mathnew.tests.test_energy_cpp -v
```

The C++ core consists of `bspline.h/.cpp`, `reparam_curve.h/.cpp`, and `energy.h/.cpp`;
these files also work independently of Python. `bindings.cpp` exposes three Python submodules:

```python
import numpy as np
from mathnew._cpp import bspline, reparam_curve, energy

t = np.linspace(0.0, 2.5, 256, dtype=np.float64)
c_g = np.array([[0., 0.], [.7, 1.3], [1.4, -.4], [2.2, 1.8],
                [3.1, .5], [4., -.8], [5., .9]], dtype=np.float64)
c_d = np.array([.03, .11, .28, .43, .65, .84, .96], dtype=np.float64)

N = bspline.basis(t / 2.5, n=7, k=5)
N_s = bspline.basis_s(t / 2.5, n=7, k=5)
p, p_t = reparam_curve.evaluate(t, c_g, c_d, 2.5)
J_p, J_pt = reparam_curve.jacobian(t, c_g, c_d, 2.5)
H_p, H_pt = reparam_curve.hessian(t, c_g, c_d, 2.5)

E_length, grad_length, H_length = energy.squared_length_energy(c_g, c_d, samples=65)
E_target, grad_target, H_target = energy.target_energy(c_g, c_d, np.array([6., 1.]))
```

## Interface

`energy.reverse_energy(c_g,c_d,t1,n_g=7,n_d=7)` returns the backward-progress
integral and explicit control gradient/Hessian. The cubic time map is split at
roots of its derivative; Gauss-4 exactly integrates the active degree-six
polynomials up to floating-point error. Stops contribute zero. The production
implementation uses formulas, not autograd.
`energy.joint_energy(..., reverse_weight=0.)` enables this term with a positive
weight, retaining the existing speed penalty. No backward maxstep/CCD is added.
The four-entry base weight array retains its existing meaning.

Array inputs are C-contiguous NumPy `float64` arrays on CPU. Shape/type checks
occur at the binding boundary. No Torch autograd connection is created.
Scalar arrays (`np.asarray(.5)`) and arbitrary sample batch shapes are accepted;
the basis functions also accept a Python float.

| Function | Output shapes |
|---|---|
| `bspline.basis(s,n=7,k=4,derivative=0)` and named derivatives | `s.shape + (n,)` |
| `reparam_curve.spatial_parameter(t, c_d, t1)` | Two arrays of `t.shape`: `s, s_t` |
| `reparam_curve.evaluate(t, c_g, c_d, t1)` | Two arrays of `t.shape + (2,)` |
| `reparam_curve.jacobian(t, c_g, c_d, t1, **config)` | Two arrays of `t.shape + (2, D)` |
| `reparam_curve.hessian(t, c_g, c_d, t1, **config)` | Two arrays of `t.shape + (2, D, D)` |

All curve functions accept explicit `n_g,n_d,k_g,k_d` (defaults `7,7,5,4`).
Inputs must match `(n_g,2)` and `(n_d,)`. Each `(n,k)` independently supports
`n=5..15` with either `k=4` or `k=5`. Control derivatives use `D=2*n_g+n_d` in the order
`(P0x,P0y,...,P_last_x,P_last_y,d0,...,d_last)` with fixed `t1`.
`spatial_parameter` takes only `n_d,k_d`.
`evaluate(..., s_values=(s,s_t))` accepts supplied parameters, each with
`t.shape`. The control derivative functions always use the default `s=g(t)`.

Finite `t1 > 0`, `t in [0,t1]` and `s in [0,1]` are required. Invalid values
raise exceptions without clipping. Monotonicity remains the caller's constraint;
zero velocity and zero-length geometry are supported.

Interior spatial knots select the right polynomial; at `s=1` the left polynomial
is used. The curve is C2 in time. With the default `k_g=5`, control Hessians of position and velocity are
continuous across simple spatial knots. An explicit `k_g=4` override uses
one-sided velocity Hessians there.

## Energy functions

Each energy returns `(E, gradient, Hessian)` with shapes scalar, `(D,)`, `(D,D)`.
Explicit parameters `n_g,n_d` specify the counts. Inputs must match
`c_g.shape == (n_g,2)` and `c_d.shape == (n_d,)`, with
`D = 2*n_g+n_d`. Control order is interleaved spatial coordinates, then temporal
controls. These two counts are independent; `n_d=0` is also allowed. The C++ functions use explicit
formulas from [Energy Formulation, Sections 5–6](../docs/ENERGY_FORMULATION_EN.md).

- `squared_length_energy(c_g,c_d,samples,*,n_g=7,n_d=7,k=5)` sums **squared chord lengths**,
  matching the native legacy length objective. Its Hessian is constant for fixed samples,
  and zero chords are valid. `src/newton.py:optimize` uses this term by default with
  `target_energy`. Both Python and C++ return explicit value, gradient, and Hessian.
- `length_energy(c_g,c_d,samples,*,n_g=7,n_d=7,k=5)` sums spatial chord lengths at
  `s_j = j / (samples-1)`, including both endpoints. `samples >= 2` is required;
  it is the number of points, so the document's `M = samples-1`.
  Set `n_g,n_d` explicitly; select `k=5` for 5–15 quartic spatial control points.
  The default `k=5` matches the quartic spatial curve.
- `target_energy(c_g,c_d,target,*,n_g=7,n_d=7)` computes `0.5 * ||P_last-target||²`, with
  `target.shape == (2,)`. Exact target arrival has zero gradient and identity
  Hessian on the last spatial control block.

These length and target functions are independent of `c_d`, whose gradient and Hessian blocks are
exactly zero. They return full derivatives; the caller selects free coordinates
when controls are fixed. Weights are applied by the caller to all three outputs.

The original `length_energy` requires positive sampled segment lengths because it also returns
derivatives: a zero segment raises `ValueError`, with its index. There is no
epsilon, clipping, or skipped segment. Small positive lengths retain the exact
formula; nonfinite segment lengths raise `ValueError`, and float64 overflow in
the result raises `OverflowError`. Target energy remains valid at zero residual.

`speed_energy(c_g,c_d,t1,samples,*,v_max=2.,n_g=7,n_d=7,k_g=5,k_d=4)`
implements Section 11's speed penalty in Python and C++. It integrates
`r**3/3` when `r = dot(p_t,p_t)-v_max**2 > 0` and zero otherwise, using
uniform physical-time samples and trapezoidal weights. Both endpoints are included.
It returns explicit derivatives in **both** control sets, including the velocity
component Hessian terms. No autograd, square root, or parameter clipping is used.
The default orders give C2 control derivatives at the speed threshold and spatial knots.
`t1` and `v_max` must be finite and positive; `samples >= 2`. Invalid sampled
`g(t)` values raise errors even when the speed penalty would be inactive.
This is a sampled soft penalty; it does not certify a continuous-time speed bound.

```python
E_speed, grad_speed, H_speed = energy.speed_energy(
    c_g, c_d, t1=2.5, samples=65, v_max=2., n_g=7, n_d=7)
```

The standalone optimizer's default objective remains squared length plus target.
Add the weighted speed result when assembling an objective that optimizes temporal controls.

`time_range_energy(c_g,c_d,t1,samples,*,activation_distance=1e-2,n_g=7,n_d=7,time_nodes=...)`
implements the fixed sampled IPC barrier in Python and C++. Default nodes are
uniform; optional `time_nodes` supplies strictly increasing normalized times
including 0 and 1. Positive trapezoidal weights give each endpoint an explicit
barrier term. Only the temporal gradient/Hessian block is nonzero.

`validate_time_map` and `time_map_step_size` use those SAME nodes. Maxstep solves
the affine inequalities along the control update, with a fraction-to-boundary
margin when necessary. There is no extra between-node extremum restriction.
Nonpositive gaps raise errors; no controls are clamped. `time_map_bounds` remains
an optional diagnostic, not an optimizer constraint.

Use `shared_time_nodes(t1, speed_samples, pair_samples)` to form the union of
enabled evaluators' grids once. Pass that array to the range energy, validation
and maxstep. Historical integrated-barrier outputs require their original code
revision for replay; the current energy is a different, fixed sampled objective.

For a single agent with `theta = np.r_[c_g.ravel(), c_d]`, append the range
term to the objective and pass the matching bounds to both hooks:

```python
from mathnew.src.newton import assemble_energy, optimize_joint
from mathnew.src.time_domain import validate_time_map, time_map_step_size, shared_time_nodes

activation_distance, stiffness = 1e-2, 1.0
nodes = shared_time_nodes(t1, 65)
domain = dict(n_d=n_d, lower=0., upper=1., strict=True, time_nodes=nodes)
indices = np.arange(theta.size)

def objective(theta):
    cg, cd = theta[:2*n_g].reshape(n_g, 2), theta[2*n_g:]
    terms = [
        (1., energy.squared_length_energy(cg, cd, 65, n_g=n_g, n_d=n_d)),
        (10., energy.target_energy(cg, cd, target, n_g=n_g, n_d=n_d)),
        (1., energy.speed_energy(cg, cd, t1, 65, n_g=n_g, n_d=n_d)),
        (stiffness, energy.time_range_energy(cg, cd, t1, 65,
            activation_distance=activation_distance,
            n_g=n_g, n_d=n_d, time_nodes=nodes)),
    ]
    return assemble_energy(
        ((indices, tuple(weight*x for x in term)) for weight, term in terms), theta.size)

result = optimize_joint(theta, objective, free,
    validate=lambda x: validate_time_map(x[2*n_g:], **domain),
    step_size=lambda x0, x1: time_map_step_size(x0[2*n_g:], x1[2*n_g:], **domain))
```

Supply an already feasible initial `c_d`. The shared samples are validated
before optimization; invalid sampled values raise before objective evaluation. Register the range validation
and step-size hooks when the range-barrier weight is nonzero; omit both hooks
when that energy is disabled. The current 40-second benchmark fixes only `d0`
and leaves the last temporal coefficient free. Historical comparison reports
retain their recorded endpoint settings.
For multiple agents, pass the full `(...,n_d)` temporal-control array to the
same hooks; one shared step fraction covers every agent.

### Batched assembly and demand-driven derivatives

`energy.joint_energy(controls, targets, weights, *, t1, length_samples=65,
time_samples=65, v_max=2., activation_distance=1e-2,
n_g=15, n_d=7, k_g=5, derivative_order=2,
time_nodes=...)` evaluates the four terms together.
Inputs are contiguous float64 arrays: `controls.shape=(agents,2*n_g+n_d)`,
`targets.shape=(agents,2)`, and `weights.shape=(4,)` in squared-length, target,
speed, range-barrier order. The time spline uses `k_d=4`.
`time_samples` sets the speed samples and default range samples. `time_nodes`
overrides only the range grid; use the same override in its validation/maxstep hooks.

The call reuses the scalar analytic kernels and returns `(E, gradient, csc)`,
where `csc=(data, indices, indptr)` describes the **full global Hessian**.
It computes the agent loop, weighted sums and sparse assembly in C++, with
the GIL released. PolySolve still solves one global system; the independent
agent terms are diagonal blocks because the objective has no interactions yet.
Additional interaction Hessians can be added to this global CSC matrix.
The speed kernel shares temporal/spatial basis evaluation across its value and
derivatives. It forms only the velocity Jacobian and contracts velocity-component
Hessians directly into the energy Hessian, avoiding dense position-Hessian output.

- `derivative_order=0`: energy only; gradient and CSC arrays are empty.
- `derivative_order=1`: energy and gradient; CSC arrays are empty.
- `derivative_order=2`: energy, gradient and Hessian.

Pass `derivative_orders=True` to `optimize_joint` and use an objective accepting
the keyword `derivative_order`. Return `(E,g,H)` with `H=None` when unrequested:

```python
def objective(x, derivative_order=2):
    e, g, csc = energy.joint_energy(x.reshape(agents, D), targets, weights,
        t1=t1, n_g=n_g, n_d=n_d, derivative_order=derivative_order)
    H = scipy.sparse.csc_matrix(csc, shape=(x.size, x.size)) if derivative_order == 2 else None
    return e, g, H
```

The optimizer caches each point's available derivative order; a value request
can reuse a previous Hessian evaluation. Validity/energy checks request only
the value. Gradient and Hessian requests compute their required order. The
continuous domain validator runs before the first objective evaluation at a
new point. Scalar APIs retain their original full-derivative behavior.

The benchmark uses this batch path by default. `--scalar-assembly` selects
the previous per-agent calls and Python assembly for numerical and timing
comparisons; `--skip-animation` omits rendering. Both paths retain the same
energies, initial controls, feasible-step hooks and Newton settings.

PolySolve first rejects invalid trials through its validity hook and then calls
`max_step_size`; this implementation uses both native hooks. The range checks
are numerical polynomial-extremum checks, not interval-arithmetic certificates.
They enforce range feasibility, independently of monotonicity and speed limits.

For example, with `c_g.shape == (10,2)` and `c_d.shape == (6,)`:

```python
E, grad, H = energy.squared_length_energy(c_g,c_d,samples=65,n_g=10,n_d=6,k=5)
# grad.shape == (26,), H.shape == (26,26)
E, grad, H = energy.target_energy(c_g,c_d,target,n_g=10,n_d=6)
N = bspline.basis(s, n=10, k=5, derivative=0)
```

`target_energy` uses the last spatial point and needs no basis order.
The same configuration is explicit for the curve:

```python
config = dict(n_g=10, n_d=6, k_g=5, k_d=5)
p, v = reparam_curve.evaluate(t,c_g,c_d,t1,**config)
J_p, J_v = reparam_curve.jacobian(t,c_g,c_d,t1,**config)
H_p, H_v = reparam_curve.hessian(t,c_g,c_d,t1,**config)
```

The knot pattern is clamped with uniform interior nodes. Given `(n,k)`, endpoints
repeat `k` times and interior nodes are `j/(n-k+1)`, `j=1,...,n-k`.
Unsupported configurations and mismatched counts raise an error.

The matching explicit Torch implementation is `mathnew.src.energy`, with the
same function names and return shapes, taking tensors instead of NumPy arrays.

## Energy benchmark

From `crowds-SA`:

```bash
python mathnew/tests/bench_energy_four_backends.py --samples 17 65 300 --json /tmp/energy-four-backends.json
```

Each timed call returns the energy, full control gradient, and full control
Hessian together. Results are CPU float64, one thread, with explicit counts/orders;
basis values are recomputed each call. All four backends use analytic derivatives.
SciPy plus test-only autograd independently checks each objective outside timing.

The legacy **native length energy sums squared segment lengths**; the new energy
sums segment lengths. Their native timings measure different objectives. Rows
labeled `old_*_basis_matched` use the unchanged old basis with benchmark-only
assembly of the new norm energy and its derivatives. They are a same-objective
comparison, not an existing legacy length implementation. Legacy target outputs
are multiplied by 0.5 inside the timed adapter to match the new convention.

Old native C++ energy/gradient/Hessian kernels are compiled unchanged with a
benchmark binding exposing them together; old Python calls the three existing
functions. The legacy benchmark build uses `-O3` without `-ffast-math`, matching
the new extension's arithmetic flags. Output allocation and binding overhead
are included; compilation, input conversion, and object construction are excluded.

All benchmark CLIs expose the relevant configuration:

```bash
python mathnew/tests/bench_basis_four_backends.py --n 10 --k 5 --samples 32 --check-only
python mathnew/tests/bench_control_derivatives.py --comparison all --n-g 10 --n-d 6 --k-g 5 --k-d 5 --samples 2
python mathnew/tests/bench_energy_four_backends.py --n-g 10 --n-d 6 --k 5 --samples 65 --json /tmp/energy-variable.json
```

Write benchmark output to a temporary directory. Retain final experiment reports
in `mathnew/results/`; the test directory contains source files only.

## Independent control counts

Choose `n_g,n_d` independently in `5..15`. Production defaults are spatial
`k_g=5` and temporal `k_d=4`; basis evaluation supports both orders for every count.

```python
n_g, n_d = 10, 6
# c_g.shape == (10, 2); c_d.shape == (6,)
p, p_t = reparam_curve.evaluate(t, c_g, c_d, t1, n_g=n_g, n_d=n_d)
J_p, J_pt = reparam_curve.jacobian(t, c_g, c_d, t1, n_g=n_g, n_d=n_d)
H_p, H_pt = reparam_curve.hessian(t, c_g, c_d, t1, n_g=n_g, n_d=n_d)
# Last control axes have size D = 2*n_g+n_d = 26.
```

Python and C++ use the same coefficient tables; `setup.py` generates both C++
headers from the Python tables. Cubic tables and their explicit documentation
are regenerated with `python mathnew/scripts/generate_cubic_coefficients.py`.

## Global Newton benchmark

`mathnew.src.newton.optimize_joint` uses the same PolySolve Newton and
`Eigen::PardisoLDLT` options as the full stage of `math/optimizer5.py`, reading
`max_iter_full`, `tol_full`, `newton_decrement_tol` and
`newton_reg_weight_min_full` directly from `math/config.yml`. Global Hessian
assembly uses COO-to-CSC scatter addition, including cross-agent entries.
The earlier independent-agent `optimize` benchmark retains its custom solver.

Run from `crowds-SA`, using the saved random fixtures from the independent
stress test:

```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python mathnew/tests/stress_newton_cpp.py --mode joint --counts 100 1000
```

The preload selects the system C++ runtime on this machine: the Conda-base
runtime loaded by the energy extension lacks `GLIBCXX_3.4.30`, required by
the installed `polyfem-polysolve` extension. No library files are replaced.
The Python module is `polysolve`; its distribution is `polyfem-polysolve`.

The default length term is now `squared_length_energy` in both comparison scripts
(`compare_newton_cpp.py` and `stress_newton_cpp.py`), matching the legacy objective.
Pass `--epsilon 0.001` to select the separate smooth length alternative.
Default joint results go to `mathnew/results/joint_newton_polysolve_cpp_squared`;
the earlier smooth results remain in `joint_newton_polysolve_cpp`. The earlier
`joint_newton_cpp` measurements used a custom gradient-dependent diagonal
shift and SuperLU, not the original project's optimizer.


## Current scene and consistency checks

`tests/bench_wall_newton.py` fills grid wall cells with equal-radius circles.
It uses circle-softmin for energy, sampled validation, sampled CCD and the drawn
zero contour. Time feasibility and maxstep use the same fixed nodes as the
sampled time-range barrier, including enabled speed/pair nodes and endpoints. No
Bernstein-coefficient energy is present.
Old plane/disk geometry helpers remain isolated test utilities; the current
benchmark does not call them. Historical reports describe their recorded models.

`--range-samples` selects the base time-boundary grid (default 65). Its union
with enabled speed/pair grids is used by both the range energy and maxstep.
For a controlled collision on/off comparison, pass `--range-samples 1601
--pair-samples 1601` to both runs and change only `--pair-weight`.

`--solver trust-region` enables a separate joint solver comparison; the default
remains PolySolve Newton/Pardiso. This alternative uses the full sparse Hessian,
diagonal coordinate scaling, a Krylov trust-region subproblem, and a Cauchy
candidate for model-decrease comparison. Both candidates pass the existing CCD;
accepted updates must also decrease the actual objective with a sufficient
actual/predicted reduction ratio. The CLI applies no direction QP or temporal
filter. It preserves the objective, fixed controls, targets and physical-gradient
stopping thresholds. Reports distinguish accepted updates from proposal counts.

```bash
python -m unittest mathnew.tests.test_circle_sdf mathnew.tests.test_sdf_wall_energy mathnew.tests.test_sdf_wall_sympy
python -m mathnew.tests.bench_wall_newton --t1 40 --agents 100 --initialize-only --output /tmp/circle-softmin-initialization
python -m mathnew.tests.bench_wall_newton --t1 40 --agents 100 --fixture /tmp/circle-softmin-initialization/initialization.npz --output /tmp/circle-softmin-run
```

Verified formulations: squared chord length and endpoint target; cubic positive-part
speed penalty; fixed sampled time-range IPC barrier; circle-softmin sampled wall barrier.
Production derivatives are analytic. Tests compare them with independent SciPy
bases, SymPy differentiation and test-only autograd.

The initializer supports 10 speed regimes: stationary, near-zero,
low, below-limit, threshold minus/at/plus, moderate/severe overspeed, and stop-go.
Peak speeds are specified at the 65 speed-energy samples; the initial plot also
shows 2001 diagnostic time samples. Physical duration is supplied explicitly with `--t1`.
Initialization validates the shared time samples and the wall sampling gaps.
Stored fixture targets are preserved. A fixture is reused unchanged for
optimization. Termination is reported separately from initialization validity.

## 30 x 30 m geometry preview

The current scale proposal is saved in `results/circle_sdf_30x30/scene.npz`:
nominal extent `[0,30] x [0,30]` m, common circle diameter 1 m, center spacing
0.5 m, and beta=30 / m. The actual wall is the softmin zero contour.
Reproduce the figure with `python -m mathnew.tests.plot_circle_sdf`.
This geometry preview is separate from the earlier small-scene agent fixture.

## Same-time inter-agent collision

`energy.pair_collision_energy(controls, t1=40., samples=401,
minimum_distance=.6, activation_distance=.25, n_g=15, n_d=7, k_g=5,
derivative_order=2)` returns value, flattened gradient and global CSC arrays.
It counts each unordered pair once at common physical-time nodes with trapezoid
weights. The explicit Hessian retains cross-agent terms. Exact x-sweep pruning
omits only pairs outside the barrier's compact support; no dense global matrix
is allocated. Autograd is used only for independent tests.
Hessian contributions are accumulated into per-agent diagonal blocks and
interacting-pair cross blocks before CSC conversion. This avoids sorting a
separate duplicate entry for every time sample; the complete coupled Hessian
is retained.

`energy.pair_collision_step_size(controls0, controls1, t1=40., samples=401,
minimum_distance=.6, n_g=15, n_d=7, k_g=5)` bounds the nonlinear control update
using first/second derivative bounds. It checks the same physical-time nodes as
the energy, continuously along the optimizer step. It does not certify the
physical motion between those nodes. Invalid gaps raise; no clamping occurs.
Swept bounds select candidate pairs once for the entire update. Conservative
advancement then evaluates only agents belonging to those pairs at each time
node; agents excluded by the same swept bounds need no repeated evaluation.

Temporal basis values depend only on a time node and the knots. Pair collision,
attraction and pair CCD share these values across agents within each call;
control-dependent positions and derivatives are still evaluated for each agent.
On three frozen 50-agent states, all 96 saved energy/derivative/CCD arrays matched
the previous implementation bit for bit, and 58 backend tests passed. Three-repeat
timings with other solves running showed 1.41–1.49x faster pair value/gradient/
Hessian evaluation, 1.19–1.20x for attraction, and 1.03–1.22x for pair CCD.
These are kernel timings, not complete optimization speedups.

SymPy checks the scalar barrier, its C2 join and both control chain rules.
Tests compare all C++ control gradients/Hessians against PyTorch autograd and
exercise legal endpoints with an illegal step interior, including nonlinear
reparameterization and departure from a tiny positive gap.

The kernel is independently validated by symbolic differentiation and autograd.
`energy.pair_collision_block_energy(c_g, c_d, other_positions, t1=40.,
samples=401, minimum_distance=.6, activation_distance=.25, n_g=15, n_d=7, k_g=5)`
evaluates its exact restriction to one agent while other positions are fixed.
`other_positions` has shape `(other_agents, samples, 2)` at the same uniform
physical-time nodes; exclude the moving agent. Value changes and all derivatives
equal the corresponding block of the full objective. Constant interactions among
the other agents are omitted. Refresh cached positions after each accepted
update and check the full coupled gradient to determine convergence.
`derivative_order=0/1/2` selects value/gradient/Hessian; unrequested arrays are empty.
This kernel accelerates block solvers without changing the pair energy.

`energy.pair_collision_block_step_size(c_g0, c_d0, c_g1, c_d1,
other_positions, t1=40., samples=401, minimum_distance=.6,
n_g=15, n_d=7, k_g=5)` bounds that one-agent update against the cached other
positions. It uses the same swept boxes and first/second derivative bounds as
the full joint CCD. Other agents must remain fixed during this update; refresh
their cached positions whenever they change. Initial fixed-agent interactions
are checked by the full energy, not repeated by this conditional interface.
Tests compare against full joint CCD with a single moving agent, including
nonlinear updates, an interior crossing and departure from a tiny gap.

`src.pair_blocks.PairBlocks` assembles an exact restriction to a moving subset.
`evaluate(agents, controls)` keeps interactions with fixed agents and all
interactions within the subset, including cross-agent Hessians. Its `step_size`
combines fixed-agent CCD with joint CCD within the subset. Call `update` only
after accepting the update, then use the full objective's gradient for stopping.
This is an evaluation/cache interface; it does not change the default optimizer.

The benchmark enables the full pair kernel with `--pair-weight`, and uses the same nodes for its
energy and CCD. Coupled Hessian entries are added to the base global CSC matrix.
A five-agent integration check reached absolute-gradient convergence in 164
steps, with actual pair rejections and a CCD-limited update; all accepted nodes
passed the independent SciPy position audit. Coupled 100-agent validation is
still pending; the earlier wall experiments contain no pair term.

For paired mixed/walking initialization on a circle scene:

```bash
python -m mathnew.tests.build_pair_fixture --scene SCENE.npz --output INPUT --t1 40 --agents 100
python -m mathnew.tests.audit_pair_fixture INPUT --t1 40
python -m mathnew.tests.bench_wall_newton --scene SCENE.npz --fixture INPUT/mixed.npz --output RUN --agents 100 --t1 40 --target-weight 100 --reverse-weight 1000 --pair-weight 1 --record-iterates --max-iterations 4000
python -m mathnew.tests.audit_iteration_energy RUN
```

Use `INPUT/walking.npz` for the matched geometry's walking initialization. The
initializer may repair interior spatial controls before refitting time controls;
its temporary overlap penalty is not part of the trajectory objective. Only
verified feasible initial states enter the log-barrier solve. The independent
fixture audit reports time range, wall gaps, pair gaps, actual physical speeds
and sampling-refinement diagnostics. The accepted-iterate audit also reports
pair activation, coupled gradients and sampled separation.

## Group attraction

Section 16 is implemented by `energy.attraction_energy(controls, pairs, times,
 t1=40., maximum_distance=2., n_g=15, n_d=7, k_g=5)`.
`pairs` contains distinct unordered agent-index pairs; `times` is a strictly
increasing float64 array of physical times inside the chosen fixed window.
The return value is `(energy, control_gradient, global_CSC_hessian)`, including
cross-agent blocks. The scalar penalty is zero for distance <= R and
`(distance-R)**3/3` otherwise. Explicit derivatives are tested against autograd.

`src/attraction.py` sums this C++ evaluator over each group's fixed time window,
including its explicit gradient and sparse Hessian. Supply the configuration with
`bench_wall_newton --attraction-weight 0.01 --attraction-groups FILE`:

```json
{
  "physical_duration": 40,
  "groups": [
    {"agents": [0, 3], "time_window": [6, 10]},
    {"agents": [2, 5, 7], "time_window": [22, 26]}
  ]
}
```

Agent indices start at zero; windows use physical seconds. Each listed group
contributes only within its own window. `--attraction-sample-dt 0.025` sets the
maximum sample spacing, including both endpoints. All nodes join the immutable
range-barrier grid before optimization. Attraction adds no CCD constraint.
The original common-window format remains readable for retained experiments.

`tests/build_attraction_groups.py` prepares JSON from initial trajectories:
small nearby groups receive separate 4-second windows selected by their mean
pair diameter. It leaves some agents ungrouped and never changes the trajectories.
The JSON can be edited directly; membership and windows stay fixed during a solve.
`tests/visualize_curves.py` shows a moving circle enclosing each group's members
only during that window. Its label lists the agent indices and start/end seconds;
the circle radius is a display aid, not an energy threshold.
