# 0005 — collision barrier made identical to the wall barrier, plus a cleanup pass

Date: 2026-08-10

## Part 1 — the barrier

### Problem

`clog(x, x0)` is one function with one meaning: `x` is the signed gap, `x0` is the barrier
width. The wall term used it correctly:

```cpp
e += clog_energy(sdf.distance(gamma) - d_wall, wall_x0);   // gap = d_sdf - 0.4, width 0.06
```

The collision term did not:

```cpp
if (g_coll_clog) return clog_energy(d2, tau * tau);        // gap = d^2, "width" = 0.16
```

So collision had no body-width offset at all — each agent was a *point* to the others while
being a disc of clearance 0.4 to walls — the barrier variable was `d²` instead of `d`, and
the second argument was being used as `τ²` rather than as a width. Consequences:

| | wall | collision (before) |
|---|---|---|
| singularity | d_sdf = 0.4 | **d = 0** |
| support ends | d_sdf = 0.46 | d = 0.4 |
| at `d = 0.376` | 1e9 (infeasible) | **3.0e-4** |
| at `d = 0.002` | 1e9 (infeasible) | 6.7e+04 (finite, and integrable away) |

That is why `logs/opt5_new` ended with 51 pairs under τ and 3 of them essentially
coincident, while the wall term finished with **0/100** violations. It was never a barrier
failure — the collision term simply did not forbid contact.

### Change

`coll_tau = 0.4` is the agent's body half-width, the same quantity as `d_wall`. The wall
subtracts one body; a pair of agents must subtract **two**:

| | gap handed to `clog_energy` | width | contact | support ends |
|---|---|---|---|---|
| wall | `d_sdf - d_wall` = `d_sdf - 0.4` | `wall_x0` = 0.06 | 0.40 | 0.46 |
| coll (now) | `d - 2*coll_tau` = **`d - 0.8`** | `coll_x0` = 0.06 | **0.80** | **0.86** |

**`clog_energy` and `clog_and_derivs` are untouched** — only the two numbers handed to them
changed.

`cpp/grad_hess_core.cpp`

- `coll_gap(d, tau) = d - 2*tau`, used by all three of `h_coll_energy` / `dh_coll` /
  `d2h_coll` so the offset cannot drift between them.
- `h_coll_energy`: `clog_energy(d2, tau*tau)` → `clog_energy(coll_gap(sqrt(d2), tau), g_coll_x0)`.
- `dh_coll` / `d2h_coll` keep their existing structure (one derivative function per order,
  mirroring `dh_attr` / `d2h_attr`). What changed inside them is the chain rule: the pair
  layers differentiate in `q = d²` (they carry `dd2 = 2(pᵢ-pⱼ)`) while the barrier now takes
  `d`, so with `u = d - 2τ`:
  \[
  \frac{\partial h}{\partial q}=\frac{f'(u)}{2d},\qquad
  \frac{\partial^2h}{\partial q^2}=\frac{f''(u)}{4d^2}-\frac{f'(u)}{4d^3}
  \]
  `d = 0` returns 0 (dead branch, exactly as the wall behaves below `d_wall`).
- New `coll_sup2(tau) = (2*tau + g_coll_x0)²`; the three per-sample and three pair-level
  support skips changed from `d² > τ²` to `d² > coll_sup2(τ)`, i.e. `d > 2τ + x0`.
- `g_coll_x0` is a `thread_local` set from a new trailing `coll_x0` parameter on the seven
  entry points, next to the existing `g_coll_clog`. The pair helpers read the global rather
  than carrying one more argument through eight signatures.

`grad_hess.py` (torch reference, needed for `verify_grad_hess` to keep comparing like with
like): `h_coll`, `dh_coll_dd2`, `d2h_coll_dd2` mirror the above, with `_clog_coll_chain`
doing the same chain rule and `_coll_x0()` / `_is_coll_clog()` replacing three copies of the
mode lookup.

`config.yml`: `coll_x0: 0.06`, and `coll_tau` documented as the body half-width that gets
subtracted twice.

### Verification

Analytic derivatives vs central finite differences on the torch implementation:

```
       d           E            h1         h1_FD       rel           h2        h2_FD       rel
  0.9000           0             0             0   0.0e+00            0            0   0.0e+00
  0.8700           0             0             0   0.0e+00            0            0   0.0e+00
  0.8590  2.8487e-07   -0.00050165   -0.00050165   6.6e-08      0.59424      0.59424   3.5e-09
  0.8400   0.0040547      -0.45049      -0.45049   5.8e-10        40.84        40.84   4.9e-10
  0.8200    0.087889       -7.7981       -7.7981   8.3e-10       745.22       745.22   1.2e-09
  0.8050      1.5034       -295.86       -295.86   8.4e-09        86849        86849   1.5e-08
  0.8001      229.52   -1.6633e+06   -1.6634e+06   1.8e-052.2201e+10   2.2202e+10   3.4e-05
  0.7900       1e+09             0             0   0.0e+00            0            0   0.0e+00
  0.0000       1e+09             0             0   0.0e+00            0            0   0.0e+00
```

Structure now matches the wall exactly: 0 above `2τ+x0`, finite bowl on `(2τ, 2τ+x0]`, 1e9
with zero derivatives at and below `2τ`.

The 3.4e-5 at `d = 0.8001` is finite-difference truncation, not a formula error — that point
sits 1e-4 from the pole while the FD step is 4e-7 in `d`. Refining the step converges:

```
  dq=6.4e-07  rel=1.78e-05
  dq=6.4e-08  rel=1.77e-07
  dq=6.4e-09  rel=1.16e-08
```

C++ against the torch reference on real agents, all three quantities:

| | relative difference |
|---|---|
| `energy_full` | **0** |
| `grad_full` | 1.0e-17 |
| `hess_full` | 4.9e-17 |

### Known consequence, not handled here

With contact at `d = 0.8`, the initial configuration is **not** space-time feasible:

```
pairs = 4950
min over t of d, minimum over pairs = 0.0000
pairs with min_t d <= 0.8  (1e9 dead branch, zero gradient) = 144
pairs inside the active band (0.8, 0.86]                    =16
E(x0) = 3.523950e+11
```

The barrier is right; the initialisation is not. Round 1 also sets `w_solo[4] = 0`, so it can
create such pairs even from a feasible start. Tracked as OPEN-ITEMS OPEN-3 — deliberately not
worked around here (no τ continuation, no barrier softening).

## Part 2 — cleanup, measured first

Before removing anything for "performance" reasons, the python glue was measured at
all-free (100 agents, `coll_n_t = 120`):

| | |
|---|---:|
| `_energy_kwargs` | 0.2 µs |
| `unmask` | 11.2 µs |
| `_split_flat` | 27.9 µs |
| the old `_args` dict build | 20.0 µs |
| **the C++ call it feeds** | **53 099 µs** |

The entire python side is **0.14 %**, so no caching layer was added for argument marshalling
— it would be pure complexity. Same verdict on the C++ side: `make_ctx` /
`open_uniform_knots` runs once per pair (~20 k times per assemble), but each is a ~20-double
malloc-and-fill ≈ 1.5 % of the assemble, and eliminating it means turning `Ctx`'s knot
vectors into references or pointers throughout. Not done. The real redundancy there is the
dense `n_cp` basis Jacobian (~28× on the Hessian inner loop), which is a separate change.

What was removed, all of it dead or duplicated:

**Dead raw-SDF call path.** Every entry point carried `vertex, xs, ys, world_size, sdf_mode,
tx, ty, coeffs, kx, ky` so that a `GridSDF` could be rebuilt per call when `sdf_obj` was
`None`. `_sdf_handle` has always returned a handle, so `sdf_obj` is never `None`: 10 dead
arguments per call on 8 entry points, plus the `resolve_sdf` helper and its `GridSDF
sdf_local` temporary. Deleted. `make_grid_sdf` still takes the raw arrays, which is the one
place they belong.

**Seven copies of a 12-line parameter list.** `bindings.cpp` repeated the same lambda
signature and the same forwarding call for `energy/grad/hess_full` and
`energy/grad/hess/hess_coo_free`. Replaced by `ENTRY_PARAMS` / `ENTRY_FORWARD` /
`ENTRY_ARGS`, so each definition is two lines.

**`pack_free` deleted.** `pack` is now variadic in the arguments that follow `coll_groups`
(`tail...`): nothing for `*_full`, `free_agents` for `*_free`. One converter instead of two.

**`to_square` / `to_ivec`.** The n×n memcpy was written out inline in both `hess_full` and
`hess_free`; the triplet arrays had three near-identical memcpy blocks.

`bindings.cpp`: **330 → 185 lines**, the shared arg macro: 38 → 28 arguments.

**`_args` + `_invoke` merged into `_call`.** The old code built a 30-key dict and then
immediately unpacked it positionally. `_call` builds the positional list directly.
`_common_args` became `_call_trajs`, and the six public wrappers lost their duplicated
`_require()` / `torch.as_tensor(...)` boilerplate (now `_as_torch`).

**`_pack_mask` + `_pack_remap` merged into `_packed(free_agents) -> (mask, remap, n)`**, one
cached tuple. `gradient` was rebuilding the mask by concatenating 100 slices (27.5 µs) on
every call; now both `gradient` and `hessian` read the same cache.

### What was *not* removed, on reflection

An earlier pass folded `dh_coll` and `d2h_coll` into a single `h_coll_derivs(...)` that
returned both derivatives from one `clog_and_derivs` call. That was wrong: the
energy / first / second triple is the structural convention of this file
(`h_attr_energy` / `dh_attr` / `d2h_attr`, `hess_velocity`, `hess_wall`, …), not incidental
duplication. Both functions are back. The cost is one extra `clog_and_derivs` + `sqrt` per
sample at the two call sites that need both derivatives; the symmetry is worth more.

## Verification of the cleanup

- `checks/test_flat_glue.py`: all six entry points still bit-identical between the
  Trajectory and flat paths — `E = 0, G = 0, H = 0` for free ∈ {1, 3, 13, 20, 100}.
- `checks/test_hess_coo.py`: identical `indptr` / `indices`, max relative value difference
  1.2e-16, `ALL OK`.
- `max_step_size_wall` (whose binding lost 10 arguments) and `max_step_size` both return 1.0
  for a zero step; `value` / `gradient` / `hessian` run and produce a 4265×4265 csc.
- No linter diagnostics.

Note for comparisons against 0004: moving the support boundary from 0.46 to 0.86 makes more
pairs active, so the Hessian is denser than it was — nnz 78 493 → **91 701** at all-free,
`hess` 310 → **372 ms**, COO speedup 1.72× → **1.65×**. Nothing regressed; the matrix is
simply bigger because the barrier now sees the pairs it should.

## Commit message

```
fix: give the collision term the same clog barrier as the wall

clog(x, x0) takes a signed gap and a barrier width. The wall term passed
clog(d_sdf - d_wall, wall_x0), so its singularity sits at contact and the line
search keeps every agent feasible - measured 0/100 violations. The collision term
passed clog(d^2, tau^2): no body-width offset at all, d^2 as the barrier variable,
and tau^2 standing in for a width. Its singularity was therefore at d=0, not at
contact, so d=0.376 cost 3.0e-4 and d=0.002 cost a finite 6.7e+04. Nothing forbade
contact, which is why logs/opt5_new finished with 51 pairs inside tau.

coll_tau=0.4 is the agent body half-width, the same quantity as d_wall. The wall
subtracts one body, a pair must subtract two, so pass
clog(d - 2*coll_tau, coll_x0) with coll_x0=0.06 matching wall_x0: contact at
d=0.8, active band (0.8, 0.86]. clog_energy and clog_and_derivs are unchanged;
only their arguments are. Because the pair layers differentiate in q = d^2, chain
the barrier derivatives through d = sqrt(q) inside dh_coll and d2h_coll, and move
the support skips from d^2 > tau^2 to d^2 > (2*tau + coll_x0)^2. grad_hess.py
mirrors all of it so verify_grad_hess still compares like with like.

Verified: analytic vs finite-difference derivatives agree to 1e-8..1e-10 across
the active band (the 3.4e-5 at d=0.8001 is FD truncation next to the pole and
converges to 1.2e-8 as the step shrinks), the 0 / bowl / 1e9 structure matches the
wall exactly, and C++ matches the torch reference at rel 0 / 1.0e-17 / 4.9e-17 for
energy / gradient / Hessian.

Note: with contact at 0.8 the initial configuration has 144/4950 pairs in the
zero-gradient 1e9 branch and E(x0)=3.5e+11. The barrier is right; the
initialisation is not space-time feasible. Tracked separately.

refactor: delete the dead raw-SDF call path and the duplicated binding boilerplate

Measured the python marshalling first: 20us to build the argument dict against
53ms for the C++ call it feeds, i.e. 0.14%. So nothing here is cached; this is a
readability change only.

Every entry point carried vertex/xs/ys/world_size/sdf_mode/tx/ty/coeffs/kx/ky so
resolve_sdf could rebuild a GridSDF when sdf_obj was None, but _sdf_handle has
always supplied a handle: 10 dead arguments on 8 entry points plus the helper and
its temporary. Removed. bindings.cpp also repeated the same 12-line lambda
signature and forwarding call seven times; that is now three macros and two lines
per definition, and pack became variadic in the tail argument so pack_free is
gone. Added to_square/to_ivec for the memcpy blocks that were written out inline.
bindings.cpp: 330 -> 185 lines.

On the python side _args built a 30-key dict that was immediately unpacked
positionally by _invoke; the two are now one _call. In optimizer5, _pack_mask and
_pack_remap became a single cached _packed(), which also stops gradient() from
re-concatenating 100 mask slices (27.5us) on every call.

dh_coll and d2h_coll are deliberately kept as separate functions: one derivative
function per order is the structural convention of grad_hess_core.cpp, not
incidental duplication.

Verified bit-identical: test_flat_glue reports E=0 G=0 H=0 for free agents in
{1,3,13,20,100}, test_hess_coo still matches indptr/indices exactly, and
max_step_size_wall / value / gradient / hessian all run unchanged.
```
