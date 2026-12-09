# Explicit spline and reparameterized curve

`bspline.cpp` evaluates explicit polynomial bases for `(n=7,k=4)` and
`(5<=n<=15,k=5)`, matching `src/bspline.py`. The quartic table is generated at
build time from `src/spline_basis/coefficients.py` into `quartic_coefficients.h`;
the Python table is the single source. Order `k` means polynomial degree `k-1`.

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

N = bspline.basis(t / 2.5)
N_s = bspline.basis_s(t / 2.5)
p, p_t = reparam_curve.evaluate(t, c_g, c_d, 2.5)
J_p, J_pt = reparam_curve.jacobian(t, c_g, c_d, 2.5)
H_p, H_pt = reparam_curve.hessian(t, c_g, c_d, 2.5)

E_length, grad_length, H_length = energy.length_energy(c_g, c_d, samples=65)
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
| `reparam_curve.jacobian(t, c_g, c_d, t1)` | Two arrays of `t.shape + (2, 21)` |
| `reparam_curve.hessian(t, c_g, c_d, t1)` | Two arrays of `t.shape + (2, 21, 21)` |

For `reparam_curve`, `c_g` has shape `(7,2)` and `c_d` has shape `(7,)`. Control derivatives use
`(P0x,P0y,...,P6x,P6y,d0,...,d6)` with fixed `t1`.
`evaluate(..., s_values=(s,s_t))` accepts supplied parameters, each with
`t.shape`. The control derivative functions always use the default `s=g(t)`.

Finite `t1 > 0`, `t in [0,t1]` and `s in [0,1]` are required. Invalid values
raise exceptions without clipping. Monotonicity remains the caller's constraint;
zero velocity and zero-length geometry are supported.

Interior spatial knots select the right polynomial; at `s=1` the left polynomial
is used. The curve is C2 in time. Control derivatives involving third spatial
derivatives are polynomial-side values at knots; a classical derivative there
requires matching one-sided limits.

## Energy functions

Each energy returns `(E, gradient, Hessian)` with shapes scalar, `(D,)`, `(D,D)`.
The counts come from `c_g.shape == (n_g,2)` and `c_d.shape == (n_d,)`, with
`D = 2*n_g+n_d`. Control order is interleaved spatial coordinates, then temporal
controls. These two counts are independent; `n_d=0` is also allowed. The C++ functions use explicit
formulas from [Energy Formulation, Sections 5–6](../docs/ENERGY_FORMULATION_EN.md).

- `length_energy(c_g, c_d, samples, *, k=4)` sums spatial chord lengths at
  `s_j = j / (samples-1)`, including both endpoints. `samples >= 2` is required;
  it is the number of points, so the document's `M = samples-1`.
  `n_g` is inferred from `c_g`; select `k=5` for 5–15 quartic control points.
  The default `k=4` retains the seven-control cubic configuration.
- `target_energy(c_g, c_d, target)` computes `0.5 * ||P_last-target||²`, with
  `target.shape == (2,)`. Exact target arrival has zero gradient and identity
  Hessian on the last spatial control block.

Both functions are independent of `c_d`, whose gradient and Hessian blocks are
exactly zero. They return full derivatives; the caller selects free coordinates
when controls are fixed. Weights are applied by the caller to all three outputs.

Length requires positive sampled segment lengths because it also returns
derivatives: a zero segment raises `ValueError`, with its index. There is no
epsilon, clipping, or skipped segment. Small positive lengths retain the exact
formula; nonfinite segment lengths raise `ValueError`, and float64 overflow in
the result raises `OverflowError`. Target energy remains valid at zero residual.

For example, with `c_g.shape == (10,2)` and `c_d.shape == (6,)`:

```python
E, grad, H = energy.length_energy(c_g, c_d, samples=65, k=5)
# grad.shape == (26,), H.shape == (26,26)
E, grad, H = energy.target_energy(c_g, c_d, target)
N = bspline.basis(s, n=10, k=5, derivative=0)
```

`target_energy` uses the last spatial point and needs no basis order.
The `reparam_curve` module still uses its seven-control cubic configuration.

The matching explicit Torch implementation is `mathnew.src.energy`, with the
same function names and return shapes, taking tensors instead of NumPy arrays.

## Energy benchmark

From `crowds-SA`:

```bash
python mathnew/tests/bench_energy_four_backends.py --samples 17 65 300 --json mathnew/tests/energy_four_backends_benchmark.json
```

Each timed call returns the energy, full control gradient, and full control
Hessian together. Results are CPU float64, one thread, seven cubic controls;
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
