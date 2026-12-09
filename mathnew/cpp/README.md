# Explicit spline and reparameterized curve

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

These functions are independent of `c_d`, whose gradient and Hessian blocks are
exactly zero. They return full derivatives; the caller selects free coordinates
when controls are fixed. Weights are applied by the caller to all three outputs.

The original `length_energy` requires positive sampled segment lengths because it also returns
derivatives: a zero segment raises `ValueError`, with its index. There is no
epsilon, clipping, or skipped segment. Small positive lengths retain the exact
formula; nonfinite segment lengths raise `ValueError`, and float64 overflow in
the result raises `OverflowError`. Target energy remains valid at zero residual.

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
python mathnew/tests/bench_energy_four_backends.py --samples 17 65 300 --json mathnew/tests/energy_four_backends_benchmark.json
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

Checked-in benchmark JSON files record their original seven-control configuration
and source fingerprints. They are historical measurements, not timings for other
counts or the current generalized kernels.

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
