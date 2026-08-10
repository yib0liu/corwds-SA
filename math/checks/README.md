# checks

Equivalence tests, profiling and diagnostics. Nothing here is imported by the
optimizers — these are throwaway-but-kept scripts that back up the numbers quoted in
`../changelog/` and in the run reports.

Run them from `math/` (each script puts `math/` on `sys.path` itself, so the cwd only
matters for `--log_dir`):

```bash
cd math
python checks/<script>.py
```

## Equivalence tests (run these after touching the C++ or the glue)

| script | asserts | last result |
|--------|---------|-------------|
| `test_ccd_equiv.py` | new C++ `max_step_size_ccd` returns the same α as the old (C++ wall + Python coll). 32 cases: free agents ∈ {1,3,15,100} × `w_coll` ∈ {1,0} × perturbation ∈ {1e-3…1} | **0 mismatches**, α identical; 12.6× faster overall |
| `test_flat_glue.py` | `*_free_flat` (numpy in) == `*_free` (Trajectory in) for E / grad / hess, free agents ∈ {1,3,13,20,100} | **\|ΔE\|=0, max\|ΔG\|=0, max\|ΔH\|=0**; 6.4 ms/call saved |

## Profiling

| script | measures | last result |
|--------|----------|-------------|
| `prof_glue.py` | splits `Problem.value/gradient/hessian` into python glue (`_traj_from_flat`, `_common_args`) vs C++ assemble, at several block sizes | glue was a flat 6.31 ms/call regardless of block size; `hessian` at 100 free = 428 ms of which 125 ms is `np.ix_` + dense→csc |

## Collision diagnostics

| script | answers | last result |
|--------|---------|-------------|
| `diag_init.py` | is the initial state feasible? wall penetration + pairwise overlap, optionally after round-1 solo | found agent 94 inside an obstacle at `n_spans_spatial=1` (B-spline corner cutting, min sdf −0.0082); fixed by `n_spans_spatial: 2` → min sdf +1.7067 |
| `diag_coll_sampling.py` | for each pair in `collisions.json`, `d_min` on the loss/CCD grid (`viz_n_t`) vs a 4000-node reference, and the clog penalty at each | the loss saw d=0.2894 / penalty 4.5e-2 where the truth is d=0.0020 / penalty 6.7e+04 |
| `diag_coll_nt.py` | real max \|ṗ\| on the solution, and the Lipschitz bound on how coarse `t_coll` may be | real max speed **1.5237** (config `v_max=2.1` is a soft box and is not reached); blind band = v·Δt; at `n_t=40` the band is 0.391 vs τ=0.4, so almost nothing is guaranteed |
| `diag_coll_nt_sweep.py` | sweeps `n_t` and reports (a) how many of the 51 pairs are *detected* (some node has d<τ) and (b) the ratio penalty@n_t / penalty@8000 | **detection is 51/51 already at n_t=40** — the loss is not blind. The failure is magnitude: even at `n_t=2000` the penalty is only 18.6% of the truth, because the clog spike is nearly a delta in t. Refining the quadrature cannot fix this; the barrier argument has to change |

| `test_hess_coo.py` | equivalence: `hess_free_coo` (triplets) vs `hess_free` (dense) + `np.ix_` + `csc_matrix`, plus density and timing | identical `indptr`/`indices` for free ∈ {1,3,13,20,50,100}; max relative value diff **6.3e-30** (duplicate summation order). Density at all-free **0.44%**; hessian **554.6 ms → 316.1 ms (1.75×)**, peak alloc **166.7 MB → 2.5 MB**. Also shows `|H|max = 3.1e+26` at init — the clog conditioning problem |

## Generated inputs

`opt5_new_bp.json` — `optimizer5` writes `blocks` in `solo_once_summary.json`, but
`check_collisions.py` / `anim_traj.py` read a `bp_groups` key. Regenerate for any run with:

```bash
python -c "import json;from pathlib import Path;s=json.loads(Path('logs/<run>/solo_once_summary.json').read_text());Path('checks/<run>_bp.json').write_text(json.dumps({'bp_groups':s['blocks']}))"
```

then pass `--summary checks/<run>_bp.json` to those two scripts.
