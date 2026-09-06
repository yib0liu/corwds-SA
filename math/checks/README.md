# checks

Equivalence tests, profiling and diagnostics. Nothing here is imported by the optimizers —
these scripts back up the numbers quoted in `../changelog/`. Run from `math/`:

```bash
cd math
python checks/<script>.py
```

## Equivalence (run after touching the C++ or the glue)

| script | asserts | last result |
|--------|---------|-------------|
| `test_free_entrypoints.py` | `*_free_flat` (flat arrays) == `*_free` (Trajectory) bitwise, **and** `hess_free_coo` (triplets) == `csc_matrix(dense[ix_])`, for free agents ∈ {1,3,13,20,50,100} | `\|ΔE\|=\|ΔG\|=\|ΔH\|=0`; identical `indptr`/`indices`, value diff ≤ 1e-16 (duplicate summation order). Density at all-free 0.44%; COO 1.65–1.75× and 167 MB → 2.5 MB per call |
| `test_ccd_equiv.py` | C++ `max_step_size_ccd` is **conservative** w.r.t. the legacy split path (C++ wall + Python coll). Equality is no longer expected: the legacy wall side still tests coincidence and its coll side runs with `contact=0`. 32 cases: free ∈ {1,3,15,100} × `w_coll` ∈ {1,0} × step ∈ {1e-3…1} | 0 violations, 29.9× faster (68.3 s → 2.28 s) |
| `test_ccd_contact.py` | the α CCD returns is feasible for the **barrier**, not just non-coincident. A: every checked pair/node has `gap = dist − contact > 0` or is no worse than at x0, on `pb.t_coll`. B: α ≤ α with `coll_tau = d_wall = 0`. C: α bit-identical with the triangle-inequality prune on/off. D: every `c_d[1:]` strictly inside (0,1) | 32/32: `infeasible=0 not_conservative=0 prune_differs=0 box_dead=0`; mean 5.62 halvings. Dead line-search trials in a real run 13.8% → 0% (changelog 0008) |
| `test_coll_barrier.py` | collision barrier shape vs the wall's, analytic derivatives vs finite differences, cpp vs torch on real agents | `clog(d − 2*coll_tau, coll_x0)` has the wall's structure: 0 above contact+x0, bowl in the band, 1e9 with zero derivatives at/below contact. FD 1e-8…1e-10 in the band (the 3.4e-5 next to the pole is FD truncation, → 1.2e-8 with a smaller step). cpp vs torch: E rel 0, grad 1.0e-17, hess 4.9e-17 |

## Feasibility

| script | answers | last result |
|--------|---------|-------------|
| `diag_init.py` | wall clearance + pairwise space-time distance vs the barrier's contact `2*coll_tau`. Default: the waypoint init; `--solo`: again after round 1; `--run logs/X`: a finished run | `a100_map2_feas.json` (rejection sampling): **0/4950** dead pairs, min over t **0.6346** > contact 0.6, `min(sdf−d_wall)=+1.2851` → FEASIBLE. `logs/opt5_feas3` after the full solve: **0** dead pairs, min 0.6430, wall +0.0183 → FEASIBLE. Historically found agent 94 inside an obstacle at `n_spans_spatial=1` (corner cutting), fixed by `n_spans_spatial: 2` |
| `diag_coll_nt.py` | how coarse may `t_coll` be? Real max \|ṗ\| on a solution, then the Lipschitz bound `blind band = v·Δt` | max \|ṗ\| = 1.9743 (config `v_max=2.1` is a soft box). At `coll_n_t=120`: blind band 0.166, guaranteed to detect any `d_min < 0.434` of contact 0.6. `n_t=40` would only catch violations deeper than 0.506 — that was the old aliasing bug |
| `diag_cp_spacing.py` | DOF vs the two sizing knobs `cp_spacing_cg_m` / `cp_spacing_cd_m`. A* runs once (waypoints depend only on `wp_seg`), then the c_g/c_d counts are rebuilt per spacing. `n_cg`/`n_cd` are **numel**, same as optimizer5's `DOF = n_cg + n_cd` | `a50_map2_rs_attr10.json`, 50 agents: cg 2→5 is the big lever (33.4 → 19.7 DOF/agent, −41%), cg 5→8 buys another −18%. Time is a real lever too: at cg=5, cd 5→20 gives 19.7 → 16.2 (−18%), floor is `n_cd=3`. Cross-checked against a live run: a20 at cg/cd=5/5 logged `DOF(full)=377` = 18.85/agent vs 19.7 predicted here |

## Profiling

| script | measures | last result |
|--------|----------|-------------|
| `prof_glue.py` | splits `Problem.value/gradient/hessian` into python glue vs C++ assemble, at several block sizes | glue was a flat 6.31 ms/call regardless of block size (now gone: flat arrays); `hessian` at 100 free was 428 ms of which 125 ms was `np.ix_` + dense→csc (now gone: COO) |

## Generated inputs

`check_collisions.py` / `anim_traj.py` read a `bp_groups` key, while `optimizer5` writes
`blocks` in `solo_once_summary.json`. Convert for any run with:

```bash
python -c "import json;from pathlib import Path;s=json.loads(Path('logs/<run>/solo_once_summary.json').read_text());Path('checks/<run>_bp.json').write_text(json.dumps({'bp_groups':s['blocks']}))"
```

then pass `--summary checks/<run>_bp.json` to those two scripts.
