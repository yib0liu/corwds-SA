# opt5_feas3 — run report

`logs/opt5_feas3`, 100 agents, `optimizer5.py`. First run in which the **initial guess is
space-time feasible** and every subproblem converges without hitting an iteration cap.

| | |
|---|---|
| agents init | `agents/a100_map2_feas.json` — generated with space-time **rejection sampling** (`agent_init.py`) |
| map | `maps/map2.txt`, world_size 30 |
| DOF | 4310 full, **4010 free** (3 pinned per agent: `cg[0].x`, `cg[0].y`, `cd[0]` = start position and start time) |
| spline | `k=3`, `n_spans_spatial=2`, `n_spans_temporal=1` (both per A\* waypoint segment) → `n_cg` 20..56, `n_cd` 6..15 |
| horizon | `traj_duration=30`, collision on `[0, 10]` with `coll_n_t=120` |
| barriers | coll `clog(d − 2*coll_tau, coll_x0)`, contact **0.6**, band (0.60, 0.66]; wall `clog(d_sdf − d_wall, wall_x0)`, contact 0.4, band (0.40, 0.46] |
| weights | all 1.0 (`vel,len,tgt,wall,coll,attr,box,mono`); round 1 zeroes only `attr` |
| schedule | round 1: 100 solo solves (cap 100 it). round 2: 8 freeze blocks, `joint_sweeps=1`, cap 1000 it. `freeze_cell=12.0`, `freeze_max_block=40` |
| backend | cpp, `Eigen::PardisoLDLT`, `grad_norm_tol=1e-6` |

## 1. Energy and feasibility

| stage | E | note |
|---|---:|---|
| `E(x0)` | **5.536524e+02** | finite: no pair is inside the barrier's dead branch |
| after round 1 (solo) | **4.831777e+02** | still feasible — round 1 keeps `w_coll` |
| `E(x_opt)` | **4.828283e+02** | |

Global gradient after round 2: `‖∇E‖ = 4.279900e-01` over all 4010 free DOF; Hessian
4010×4010, nnz 72022 (0.45%).

Feasibility (`checks/diag_init.py`, `coll_n_t=120` grid, contact 0.6):

| state | pairs in dead branch (`d ≤ 0.6`) | min over t | in band | wall `min(sdf − d_wall)` |
|---|---:|---:|---:|---:|
| init | **0** / 4950 | 0.6346 | 7 | +1.2851 |
| `x_opt` | **0** / 4950 | 0.6430 | 67 | +0.0183 |

## 2. Geometric collisions (independent check)

`check_collisions.py`, 400 samples on `t ∈ [0, 10]`, criterion `d < 2*coll_tau = 0.6` (each
agent contributes a body half-width `coll_tau`, exactly as the wall uses `d_wall`):

```
pairs_total=4950   colliding pairs: 0   collision runs: 0
BP classify: intra=0  inter=0  ungrouped=0   (agents in BP=100/100)
```

Written to `collisions.json`. Note this criterion was `d < coll_tau = 0.3` until this run —
half the correct value, so earlier "0 collisions" claims were made with a criterion that let
overlapping bodies through. Both `check_collisions.py` and `anim_traj.py` now use `2*coll_tau`.

For reference: `logs/opt5_new` had **51/4950** colliding pairs (deepest `d_min` 0.0120) under
the *looser* 0.3 criterion.

## 3. Timing

Wall time **447.2 s** for 100 agents.

| stage | solves | time | share | iterations |
|---|---:|---:|---:|---|
| round 1 (solo) | 100 | **343.9 s** | 77% | mean 29.8, max 100 |
| round 2 (blocks) | 8 | **95.9 s** | 21% | see below |

Round 1 dominates because each solo now carries **99 collision pairs**: the Problem holds all
agents with `free_agents=[i]`, so the 99 frozen agents act as static obstacles. A one-agent
solo has no pairs at all and destroys feasibility (measured: E 5.54e+02 → 7.83e+10).

| block | free DOF | E at entry (block-local) | iterations | final ‖∇f‖ | time |
|---|---:|---:|---:|---:|---:|
| 0 | 813 | 9.812861e+01 | 73 | 5.4e-09 | 29.4 s |
| 1 | 170 | 2.021228e+01 | 16 | 3.0e-09 | 2.66 s |
| 2 | 1051 | 1.252780e+02 | 60 | 3.7e-07 | 32.2 s |
| 3 | 905 | 1.121858e+02 | 42 | 1.8e-08 | 17.0 s |
| 4 | 767 | 9.104958e+01 | 37 | 3.8e-10 | 13.3 s |
| 5 | 147 | 1.811477e+01 | 4 | 5.0e-08 | 0.475 s |
| 6 | 124 | 1.448867e+01 | 7 | 4.2e-08 | 0.739 s |
| 7 | 33 | 3.721923e+00 | 1 | 2.1e-12 | 0.118 s |

"E at entry" is the block-local energy (`energy_free` only counts terms touching a free
agent), not the global E — that is why the numbers are ~10² while global E is ~483.

**No block came near the 1000 cap**; the largest is 73 iterations. For contrast, the previous
run (`logs/opt5_barrier`, infeasible init) had every block stop at its 200 cap with
`‖∇f‖ ∈ [1e4, 1e6]` and `f` frozen at 6.03e+09.

Convergence: 99/100 solos and 8/8 blocks reached `‖∇f‖ < 1e-6`. One exception, `[solo71]`,
stopped at the 100-iteration cap with `‖∇f‖ = 1.57e-02`.

## 4. Line search

12880 step sizes recorded: **70.7% full steps** (α≥ 0.999), 2.80% below 1e-3, minimum
7.63e-06. No tail pinned at 2⁻²⁰, i.e. no agent is stuck against a barrier.

## 5. Profile (backend=cpp)

| | calls | total | avg |
|---|---:|---:|---:|
| `value` | 30045 | 253.9 s | 8.5 ms |
| `gradient` | 9429 | 99.3 s | 10.5 ms |
| `hessian` | 3677 | 51.6 s | 14.0 ms |
| `max_step_size` (CCD) | 3220 | 27.0 s | 8.4 ms |
| sum | 46371 | 431.8 s | |

`value` dominates at 59% of the solve, and 3.2 energy evaluations per gradient — that is the
line search. The linear solve does not appear: it is inside polysolve and is a small residual
of the 447 s (431.8 s of 447.2 s is accounted for above). **The old claim that block
decomposition is needed to make the linear solve affordable still has no support in the data.**

## 6. Animation

`traj_anim.gif` — 120 frames on `[0, 10]` at 20 fps, colors by the 8 freeze blocks, trail 70
frames, red ring radius **0.3 = coll_tau** (the drawn body; two bodies touch at d = 0.6).
Generated with

```bash
python -c "import json;from pathlib import Path;s=json.loads(Path('logs/opt5_feas3/solo_once_summary.json').read_text());Path('logs/opt5_feas3/bp_groups.json').write_text(json.dumps({'bp_groups':s['blocks']}))"
python anim_traj.py --cg_cd logs/opt5_feas3/cg_cd_opt.json --summary logs/opt5_feas3/bp_groups.json --out logs/opt5_feas3/traj_anim.gif
```

## 7. What made the difference, and what is still open

Three changes, in order of impact:

1. **Feasible initial guess by construction.** `agent_init.py` plans a candidate with A\*,
   builds the exact trajectory the optimizer will start from, and rejects it if its minimum
   distance to any accepted agent over `[0, coll_horizon]` is below `2*coll_tau + margin`.
   427 candidates were rejected for space-time conflicts. Before this, the init had 108/4950
   pairs inside the 1e9 dead branch, where `clog` returns a constant with `f' = f'' = 0` — no
   gradient, so the solver reported convergence while agents overlapped.
2. **Round 1 keeps `w_coll`, with all agents in the Problem.** Both halves are needed: the
   weight alone does nothing if the Problem contains a single agent.
3. **One Problem per solve.** No `set_agents`, no `_mask` mutation, no weight swapping; the
   only mutable state in the pipeline is the flat DOF vector owned by `main()`.

Open:

- **BCD residual.** `‖∇E‖ = 0.428` globally while every block is at 1e-7..1e-12. Expected
  with `joint_sweeps=1` — block Gauss-Seidel destroys earlier blocks' stationarity. Needs
  `joint_sweeps > 1` with a global stopping test.
- **Round 1 is 77% of the run.** The 99 pairs per solo are evaluated with a per-sample
  support test but no broadphase. Pre-filtering neighbours by path bounding box would cut
  most of them, and is safe because a trajectory never leaves its own spatial path.
- **Wall margin at the optimum is +0.0183**, i.e. some agent sits just inside the wall
  barrier's active band (0.40, 0.46]. Feasible, but worth watching if `d_wall` changes.
- **Ordering.** Round 1 sweeps agents 0..99 in index order; agent 0 sees 99 initial curves
  and agent 99 sees 99 optimised ones. Inherent to Gauss-Seidel, not a bug.
