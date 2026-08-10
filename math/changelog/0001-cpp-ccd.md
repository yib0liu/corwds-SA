# 0001 — collision CCD into C++, merged with wall CCD

Date: 2026-08-10

## Problem

`Problem.max_step_size` in `optimizer5.py` did the wall CCD in C++ but the pairwise
collision CCD in Python/torch via `grad_hess.max_step_size_coll`. Measured cost: **1.256 s
per call**, *independent of how many agents were free* (1 free agent: 1191 ms; 3: 1220 ms;
15: 1395 ms), and independent of whether the halving search exited at α=1.

Cause: `max_step_size_coll` built

```python
P0 = torch.stack([trajs0[a].p(t) for a in ids])   # ids = every agent in any edge
```

i.e. a torch B-spline `p(t)` evaluation (~12 ms each) for **all 100 agents** on every call.
Plus `optimizer5.max_step_size` built 200 Python `Trajectory` objects per call (`trajs0`
and `trajs1`).

Run `logs/opt5_new` (20 blocks, 1102 s wall) profile:

```
max_step_size  calls=2627  total=914.682s  avg=0.3482s     <-- 83% of wall
valuecalls=23952total=93.745s
gradient       calls=7243  total=45.316s
hessian        calls=2938  total=30.313s
```

Of the 914.7 s, solo accounts for ~23 s (1917 calls, wall-only, C++); the remaining
**891.7 s / 710 joint calls = 1.256 s per call**.

This also explained the otherwise mysterious observation that round-2 time per Newton
iteration was flat at 1.36–1.58 s for blocks ranging from 2 agents / 72 DOF to
10 agents / 352 DOF.

## Changes

### `cpp/grad_hess_core.h` / `cpp/grad_hess_core.cpp`

- New `trajopt::max_step_size_ccd(...)`: wall + pairwise collision in **one** halving
  search over α ∈ {1, 1/2, 1/4, ...}.
  - Only `free_agents` move. Wall is tested on them only. Collision is tested on every
    all-to-all pair touching ≥1 free agent (frozen–frozen pairs can never change distance,
    so they can never fire).
  - `P0 = p(t_coll)` at x0 is computed once for all agents; frozen rows are reused for
    every α, only moving rows are re-evaluated.
  - `do_coll=false` (i.e. `w_coll == 0`, the solo round) skips the collision test entirely.
- New static helper `p_at(ctx, cg, cd, ti)`: evaluates only `x(t)` then `γ(x)`, avoiding the
  three extra basis-derivative evaluations that `eval_temp` performs for `dx`/`dxd`.
- `max_step_size_wall` left untouched (`optimizer.py`, `optimizer4.py` still use it).
- Core assembly (`energy_*`, `grad_*`, `hess_*`) untouched.

### `cpp/bindings.cpp`

- Exposed `max_step_size_ccd`, taking flat `cgs0/cds0/cgs1/cds1` arrays plus the persistent
  `sdf_obj` handle. No `Trajectory`, no SDF copy.

### `grad_hess_cpp.py`

- New `max_step_size_ccd(cgs0, cds0, cgs1, cds1, sdf, *, k_sp, k_tmp, duration, reparam,
  t_coll, free_agents, do_coll, dist_tol, num_checks, num_iters)`.

### `optimizer5.py`

- New `_split_flat(flat)`: flat DOF vector → lists of `cg`/`cd` numpy slices, no
  `Trajectory` construction.
- `max_step_size`: the cpp branch is now a single `ghc.max_step_size_ccd` call and returns
  immediately. The autograd/ana branch keeps the original two-stage Python logic unchanged.

## Semantics — unchanged on purpose

`dist_tol=1e-5`, `num_checks=5`, `num_iters=20` and the hit predicate
`d <= tol and (d0 > tol or d < d0)` are bit-for-bit the same as the Python version. Note
this predicate has nothing to do with `coll_tau`: the CCD only prevents near-coincidence at
a sample node, it never enforced and still does not enforce `d ≥ τ`.

## Verification

`checks/test_ccd_equiv.py` — old path (`ghc.max_step_size_wall` + `gh.max_step_size_coll`) vs
new single call, over 32 cases: free agents ∈ {1, 3, 15, 100} × `w_coll` ∈ {1, 0} ×
perturbation scale ∈ {1e-3, 1e-2, 1e-1, 1}.

**Result: α identical in all 32 cases, 0 mismatches.**

End to end, `logs/opt5_ccd` reproduces `after solo: E=2.659516e+02` bit-for-bit against
`logs/opt5_new`.

## Measured effect

Per call:

| free agents | old (w_coll=1) | old (w_coll=0) | new |
|------------:|---------------:|---------------:|----:|
| 1 | 1191 ms | 11.6 ms | **3.4 ms** |
| 3 | 1220 ms | 15.4 ms | **7.3 ms** |
| 15 | 1395 ms | 37.7 ms | **31 ms** |
| 100 | 2555 ms | 197 ms | **195 ms** |

Round-2 block, before vs after (`logs/opt5_new` blk0, 3 agents vs `logs/opt5_ccd` blk0,
13 agents):

```
                before (3 agents)     after (13 agents)
narrow_phase_ccd  31.0 s   (88%)   ->   2.00 s   (10%)
assembly           0.33 s  ( 1%)   ->   1.81 s
linear_solve       0.14 s  (0.4%)  ->   0.07 s
per iteration      1.40 s/it->   0.28 s/it
```

Whole-run profile after the change (`logs/opt5_ccd`, 7 blocks):

```
max_step_size  calls=4487  total=240.363s  (16% of wall, was 83%)
value          calls=42147 total=586.904s
gradient       calls=12751 total=350.256s
hessian        calls=5026  total=307.464s
```

The bottleneck moved to assembly (`value+gradient+hessian` = 82% of wall), as intended.

## Follow-ups this exposed

- Round 2 uses `CONFIG["max_iterations"]` (2000) instead of `opt2_sub_iters`. With larger
  blocks this bites: `logs/opt5_ccd` blk3 (34 agents) burned 2000 iterations / 1280 s and
  still ended at ‖∇‖=518.
- `linear_solve` is ~0.1–3% of wall at every block size, so "block to make the solve
  cheaper" has no basis; the real cost of a large block is dense-`n²` Hessian assembly.

## Commit message

```
perf(cpp): move collision CCD into C++ and merge it with the wall CCD

Problem.max_step_size did the wall CCD in C++ but the pairwise collision CCD in
Python/torch. That cost a flat 1.256s per call regardless of block size, because
grad_hess.max_step_size_coll evaluated the torch B-spline p(t) for all 100 agents
on every call (~12ms each) even when the halving search exited at alpha=1. In
logs/opt5_new this was 914.7s of the 1102s wall (83%), and it is why round-2 time
per Newton iteration was flat at~1.45s for blocks from 2 to 10 agents.

Add trajopt::max_step_size_ccd: wall + all-to-all pairwise collision in a single
halving search, freeze-aware (only free agents move; frozen p(t_coll) is evaluated
once and reused across the search; frozen-frozen pairs skipped; collision test
skipped entirely when w_coll==0, i.e. the solo round). Add a p_at() helper that
skips the dx/dxd Jacobians eval_temp would also build. Expose it through
bindings.cpp taking flat cg/cd arrays plus the persistent GridSDF handle, so the
cpp path no longer constructs 200 Python Trajectory objects per call.

max_step_size_wall, the core assembly routines and all CCD thresholds
(dist_tol=1e-5, num_checks=5, num_iters=20, hit predicate) are unchanged;
optimizer.py and optimizer4.py are untouched.

Verified bit-identical alpha over 32 cases (free agents in {1,3,15,100} x
w_coll in {1,0} x perturbation scale in {1e-3,1e-2,1e-1,1}), 0 mismatches, and
end-to-end "after solo: E=2.659516e+02" reproduces exactly.

Measured: per call 1191ms -> 3.4ms (1 free), 1395ms -> 31ms (15 free);
round-2 per iteration 1.40s -> 0.28s; max_step_size share of wall 83% -> 16%.
```
