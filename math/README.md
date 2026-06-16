# math

Trajectory energies, analytical grad/Hessian (`verify_grad_hess.py`), and spline optimizer (`opt_spline.py`).

## Module layout

| File | Role |
|------|------|
| `bspline.py` | B-spline core: knots, basis evaluation, default sizes (`BSPLINE_ORDER_K`, `N_SPATIAL_CP`, …) |
| `spline_trajectory.py` | `TrajParams`, `SpatialCurve`, `TemporalReparam`, `Trajectory`, polyline resampling, **structure viz** (`run_spline_viz`) |
| `verify_grad_hess.py` | Energy / grad / Hessian vs autograd; `--viz` plots |
| `waypoint_spline_init.py` | A* waypoints → spatial `c_g` init + plot |
| `opt_spline.py` | Newton optimizer; `--init waypoints` uses A* polyline → c_g, then optimizes flat `[c_g, c_d]` |
| `loss.py` | SymPy symbolic reference |

## Autograd vs analytical (timing)

```bash
python math/verify_grad_hess.py --profile
```

Benchmark: **E_vel** grad+Hess, single agent, DOF=20, 40 quadrature nodes, 30 reps.

| Method     | Total | Per call |
|------------|-------|----------|
| autograd   | ~32 s | ~1060 ms |
| analytical | ~3 s  | ~104 ms  |

At this scale **analytical is ~10× faster**. Use either backend in the optimizer:

```bash
python math/opt_spline.py --losses vel --autograd   # torch autograd grad/Hess
python math/opt_spline.py --losses vel              # analytical (default)
python math/opt_spline.py --agents 2                # all losses
python math/opt_spline.py --losses vel coll attr
python math/opt_spline.py --init waypoints --losses coll
```

**Quick smoke test** (uniform init, minimal DOF — 12 total for 2 agents with `k=2`, 1 span):

```bash
cd math
python opt_spline.py --agents 2 --losses coll --k 2 --n-spatial-spans 1 --n-temporal-spans 1 --newton-iters 100 --max-outer 1 --out-dir quick
```

Output: `math/quick/E_coll/trajectories_overlay.png`, `loss_curves.png`.

Each run prints total optimization wall time (`Optimization took …s`).

Default tests (analytical vs autograd match):

```bash
python math/verify_grad_hess.py
```

## Energy formulas (loss.py ↔ verify_grad_hess ↔ opt_spline)

`loss.py` is the symbolic reference (SymPy). **`verify_grad_hess.py` implements** the energies; **`opt_spline.py` sums the selected `--losses` terms** via the same `vh.energy_*` functions.

| Term | Formula | Integration domain | Notes |
|------|---------|-------------------|--------|
| **vel** | ∫ ‖ṗ(t)‖² dt | t ∈ [0, T] | `energy_velocity(traj, t)` |
| **len** | ∫ ‖γ_s(s)‖² ds | s ∈ [0, 1] | arc-length param, not t |
| **tgt** | ‖γ(1) − p*‖² | endpoint | `energy_target(spatial, p_star)` |
| **wall** | ∫ clog(ξ(s); x₀) ds, ξ = SDF(γ(s)) − d_wall | s ∈ [0, 1] | same `clog` as trajopt |
| **coll** | ∫ Σ_{k<l} softplus(β(τ²−d²))/β dt | t ∈ [0, T] | d² = ‖p_k−p_l‖²; τ from config |
| **attr** | ∫ Σ_{k<l∈A} softplus(β(d²−σ²))/β dt | t ∈ [t₀, t₁] | window `t_attr`; agents `[0,1]` |

All three use the same quadrature (`quad_weights`), temporal poly x(t/T), and spatial Bézier γ(s).
