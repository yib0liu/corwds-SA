# 0002 — flat-array glue for value / gradient / hessian

Date: 2026-08-10

## Problem

Every `Problem.value` / `gradient` / `hessian` call did a full numpy → torch → object →
numpy round trip, for data that was already sitting in the flat DOF vector:

1. `_traj_from_flat(flat)` — for each of the **100** agents: `torch.as_tensor(slice)`,
   `reshape(-1,2)`, then `make_trajectory` → `SpatialCurve.__init__` **and**
   `TemporalReparam.__init__`, both of which go through `Bspline.__init__` →
   `make_open_uniform_knots()` (`torch.zeros` + `torch.linspace` + slice assign).
   That is ~400 small torch allocations and 200 Python object constructions per call.
   `k` and `n_cp` are fixed, so **the same 200 knot vectors were recomputed every call**.

2. `_common_args` converted them straight back:

   ```python
   def _cg(tr): return tr.cg.detach().cpu().numpy().reshape(-1).astype(np.float64)
   ```

   `.astype(np.float64)` copies unconditionally → 200 copies per call.

3. C++ `make_ctx` then recomputed `open_uniform_knots` a **third** time.

Measured cost, constant regardless of how many agents are free (it always rebuilt all 100):

| | 13 free | 20 free | 100 free |
|---|---:|---:|---:|
| `_traj_from_flat` | 4.50 ms | 4.52 ms | 4.47 ms |
| `_common_args` | 1.83 ms | 1.84 ms | 1.83 ms |
| **glue total** | **6.33 ms** | **6.36 ms** | **6.31 ms** |

Share of each call: `value` 37% / 35% / 12%, `gradient` 28% / 22% / 5.6%,
`hessian` 15% / 10% / 1.5%.

`logs/opt5_ccd` made42147 + 12751 + 5026 = **59924** such calls, i.e.
59924 × 6.31 ms ≈ **378 s of the 1527 s wall (25%)**. (Note polysolve calls `value`
~16× per Newton iteration inside the line search, far more than once.)

## Changes

### `grad_hess_cpp.py`

- Split `_common_args(trajs, p_stars, kw)` into:
  - `_args(cgs, cds, pxy, k_sp, k_tmp, duration, reparam, kw)` — builds the argument dict
    from **raw flat arrays**, no torch.
  - `p_stars_xy(p_stars)` — flat `[x0,y0,x1,y1,...]`; static per problem, meant to be cached.
  - `_common_args(trajs, p_stars, kw)` — thin adapter kept for the `Trajectory`-based
    callers (`verify_grad_hess`, `check_cpp_full`, other optimizers).
- Collapsed `_call_full` / `_call_free` into one `_invoke(fn, a, free_agents=None)`
  dispatcher, removing a duplicated 12-line positional argument list.
- New flat entry points: `energy_free_flat`, `grad_free_flat`, `hess_free_flat`.
  Same C++ functions, same arguments; they return numpy instead of torch.

### `optimizer5.py`

- `__init__` / `set_agents` cache `self._pxy = ghc.p_stars_xy(self.p_stars)` and
  `self._meta = dict(k_sp=k, k_tmp=k, duration=..., reparam=...)`.
- `value` / `gradient` / `hessian`: the cpp branch now does
  `cgs, cds = self._split_flat(self.unmask(x))` and calls the `*_flat` variants.
  `_traj_from_flat` is only reached by the autograd/ana branches.

`_split_flat` was already added in 0001 for the CCD.

## Verification

`checks/test_flat_glue.py` — old (`Trajectory`) vs new (flat) path for free agents ∈
{1, 3, 13, 20, 100}, random block membership:

**`|ΔE| = 0`, `max|ΔG| = 0`, `max|ΔH| = 0` in all 5 cases — bit-identical.**

End to end (`logs/opt5_flat` vs `logs/opt5_ccd`), identical to the last digit:

```
after solo: E=2.659516e+02
[s0/blk0] done it=71‖∇‖=6.208494854334085e-10
[s0/blk1] done it=202 ‖∇‖=8.813558069821613e-08
[s0/blk2] done it=246 ‖∇‖=2.4943127349878476e-09
```

## Measured effect

Per call (6.4 ms saved, constant):

| free | energy | gradient | hessian |
|-----:|-------:|---------:|--------:|
| 1 | 9.34 → **2.90 ms** (3.22×) | 11.95 → **3.47 ms** (3.44×) | 12.28 → **5.76 ms** (2.13×) |
| 3 | 10.22 → **3.79 ms** (2.70×) | 11.69 → **5.30 ms** (2.21×) | 14.43 → **7.95 ms** (1.82×) |
| 13 | 14.65 → **8.27 ms** (1.77×) | 22.20 → **15.00 ms** (1.48×) | 41.25 → **34.65 ms** (1.19×) |
| 20 | 17.93 → **11.58 ms** (1.55×) | 29.08 → **22.47 ms** (1.29×) | 56.31 → **49.44 ms** (1.14×) |
| 100 | 54.52 → **47.20 ms** (1.16×) | 112.96 → **106.18 ms** (1.06×) | 309.15 → **303.10 ms** (1.02×) |

Round-2 blocks end to end (note: the `opt5_flat` run shared the machine with another job,
so these are lower bounds):

| block | `opt5_ccd` | `opt5_flat` | |
|---|---:|---:|---:|
| blk0 (13 agents) | 20.1 s | **13.9 s** | 1.45× |
| blk1 (20 agents) | 78.1 s | **60.0 s** | 1.30× |
| blk2 (24 agents) | 110s | **88.1 s** | 1.25× |

## Not done here

- C++ `make_ctx` still recomputes `open_uniform_knots` per agent per call. Cheap relative to
  what was removed, but it is the remaining third copy.
- `_args` still re-parses `attraction_constraints` and re-wraps `t` / `t_coll` per call.

## Commit message

```
perf: pass flat arrays to the C++ energy/grad/hess path

Every Problem.value/gradient/hessian call did a numpy -> torch -> object -> numpy
round trip on data already present in the flat DOF vector: _traj_from_flat built
100 Trajectory objects (~400 small torch allocations, and the same 200 open-uniform
knot vectors recomputed every call since k and n_cp are fixed), then _common_args
converted them back with .astype(float64), which copies unconditionally. Measured
at a constant 6.31ms per call regardless of block size, because it always rebuilt
all 100 agents. logs/opt5_ccd made 59924 such calls => ~378s of the 1527s wall (25%).

Split _common_args into _args(cgs, cds, pxy, ...) which takes raw arrays, plus a
p_stars_xy() helper and a thin Trajectory adapter for the verify paths. Collapse
_call_full/_call_free into one _invoke() dispatcher. Add energy_free_flat,
grad_free_flat, hess_free_flat. In optimizer5, cache _pxy and _meta and feed the
cpp branch from _split_flat; the autograd/ana branches keep using _traj_from_flat.

Verified bit-identical: |dE|=0, max|dG|=0, max|dH|=0 for free agents in
{1,3,13,20,100}; end-to-end "after solo: E=2.659516e+02" and blk0/1/2 gradient
norms reproduce to the last digit.

Measured: 6.4ms saved per call; per-call speedups 1.02x-3.44x depending on how much
C++ work the call does; round-2 blocks 1.25-1.45x faster end to end.
```
