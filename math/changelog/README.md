# changelog

One file per change, numbered in apply order: `NNNN-short-slug.md`.

Each entry records: what changed (file by file), why, how it was verified, measured
effect, and the git commit message used. Numbers in these files are measured on this
machine with 100 agents: `agents/a100_map2_sep1_clog.json` up to 0005, `agents/a100_map2_feas.json`
from 0006 on, unless stated otherwise.

| # | date | change | measured effect |
|--:|------|--------|-----------------|
| [0001](0001-cpp-ccd.md) | 2026-08-10 | collision CCD moved from Python/torch into C++, merged with the wall CCD into one halving search | `max_step_size` 83% → 16% of wall; joint CCD 1.256 s → 5–90 ms per call |
| [0002](0002-flat-glue.md) | 2026-08-10 | `value/gradient/hessian` cpp path takes flat numpy arrays instead of rebuilding 100 `Trajectory` objects | 6.4 ms saved per call, ×59924 calls/run → round-2 blocks 1.25–1.45× faster |
| [0003](0003-coll-nt-and-block-iters.md) | 2026-08-10 | `coll_n_t` decoupled from `viz_n_t`; round-2 block Newton cap moved off `max_iterations` | pending re-run |
| [0004](0004-hess-free-coo.md) | 2026-08-10 | `hess_free` emits COO triplets; `np.ix_` replaced by an index remap | hessian 1.75× at all-free, 166.7 MB → 2.5 MB per call |
| [0005](0005-coll-barrier-and-cleanup.md) | 2026-08-10 | collision uses `clog(d - 2*coll_tau, coll_x0)` like the wall (contact at d=0.8); dead raw-SDF path and duplicated binding boilerplate deleted | contact is now actually forbidden; init has 108/4950 infeasible pairs at the current coll_tau=0.3 (OPEN-3); `bindings.cpp` 330 → 185 lines |
| [0006](0006-feasible-init-solo-coll-stateless-problem.md) | 2026-08-10 | initial guess made space-time feasible by rejection sampling in `agent_init`; round 1 keeps `w_coll` and gets every agent with `free_agents=[ai]`; `Problem` built per solve, never mutated; collision reporting fixed to `2*coll_tau` | `E(x0)` 1.97e+11 → 5.536524e+02, 0/4950 infeasible pairs; all 8 blocks converge (`it` ≤ 73 of 1000) instead of hitting the cap; final result 0/4950 collisions in 447.2 s |
| [0007](0007-frozen-agent-position-cache.md) | 2026-08-10 | `PosCache`: the `*_free` collision assembles re-evaluate only the free agents' curves, frozen rows come from a per-Problem cache | wall time 447.2 s → 147.9 s (3.02×), round 1 5.38×, bit-identical results |
| [0008](0008-ccd-barrier-feasible.md) | 2026-09-06 | CCD tests the barrier's feasible set (contact at `2*coll_tau` / `d_wall`) instead of point coincidence at 1e-5; sampling off-by-one fixed; the `c_d` box capped in closed form and used to seed the halving | line-search trials hitting the 1e9 dead branch 13.8% → 0%; `collision_free_step_size` no longer pinned at 1; `test_ccd_equiv` 29.9× faster than the legacy split path |

Open, deliberately not fixed yet: [OPEN-ITEMS.md](OPEN-ITEMS.md).

Verification and diagnostic scripts live in [`../checks/`](../checks/README.md).
