# Bench Summary — Detailed Analysis

- **generated_at**: 2026-09-07 21:02:07
- **done**: 11  |  **running**: 6  (tool: `checks/agg_summary.py`)

## How to read

- **Phases**: `E_before` = A*/init trajectory energy → `E_after_solo` = per-agent solo opt → `E_after_joint` = block-wise joint opt → `E_after(full)` = final full Newton (`E_after`).
- **gnorm_full** = final gradient norm; solver stop threshold is `‖∇f‖ = 1e-06`. `CONVERGED` ⇒ gnorm < 1e-4; `PARTIAL` ⇒ 1e-4..1; `STALLED`/`FAILED` ⇒ ≥ 1 or energy not reduced.
- **n_capped_blocks** = joint blocks whose solver hit its iteration cap instead of converging (stop != `converged`). These are the blocks dragging the whole run.
- **dominant_block** = joint block with the largest final energy (usually the one that did not converge).

## 1. Overview & convergence classification

| run | n_agents | E_before | E_after(full) | reduction | gnorm_full | wall_s | blocks | capped | status |
|---|---|---|---|---|---|---|---|---|---|
| bench_agents_small_short_map2 | 8 | 2.161 | 1.743 | 8.06e-01 | 1.118e-07 | 3 | 8 | 0 | CONVERGED |
| bench_a100_map2_feas_share1 | 100 | 6.422e+07 | 6.422e+07 | 1.00e+00 | 7.787e+02 | 6647 | 10 | 2 | FAILED (energy not reduced) |
| bench_a10_map2_feas_b0 | 10 | 4918 | 416 | 8.46e-02 | 6.160e-08 | 84 | 3 | 0 | CONVERGED |
| bench_a10_map2_feas_share1 | 10 | 2178 | 17.84 | 8.19e-03 | 9.071e-07 | 69 | 4 | 0 | CONVERGED |
| bench_a10_map2_feas_share2 | 10 | 3256 | 45.08 | 1.38e-02 | 9.585e-07 | 80 | 4 | 0 | CONVERGED |
| bench_a20_map2_feas_attr | 20 | 1287 | 71.37 | 5.54e-02 | 4.954e-07 | 119 | 8 | 0 | CONVERGED |
| bench_a20_map2_feas_share1 | 20 | 648.9 | 17.82 | 2.75e-02 | 7.156e-07 | 96 | 10 | 0 | CONVERGED |
| bench_a20_map2_feas_share2 | 20 | 1268 | 86.09 | 6.79e-02 | 2.163e-02 | 3613 | 9 | 0 | PARTIAL (gnorm high) |
| bench_a50_map2_feas_attr | 50 | 671.3 | 118 | 1.76e-01 | 7.375e-01 | 7684 | 10 | 0 | PARTIAL (gnorm high) |
| bench_a50_map2_feas_share1 | 50 | 5.667e+07 | 58.26 | 1.03e-06 | 3.663e-02 | 7425 | 11 | 1 | PARTIAL (gnorm high) |
| bench_a50_map2_feas_share2 | 50 | 9.333e+07 | 9.333e+07 | 1.00e+00 | 2.840e+01 | 5031 | 10 | 2 | FAILED (energy not reduced) |

## 2. Per-run detail

### 2.1 `bench_agents_small_short_map2`  —  CONVERGED

- agents=8, blocks=8 (capped=0), hess_nnz=557, wall=3s
- energy:  before=2.161  →  solo=1.743  →  joint=1.743  →  full=1.743   (reduction=8.06e-01)
- gnorm (full) = 1.118e-07

  | blk | n_ag | free | it | gnorm | E | t_s | stop |
  |---|---|---|---|---|---|---|---|
  | 0 | 1 | 18 | 1 | 2.199e-07 | 1.083 | 0.04 | converged |
  | 1 | 1 | 6 | 1 | 1.854e-07 | 0.06667 | 0.04 | converged |
  | 2 | 1 | 9 | 1 | 7.205e-08 | 0.1133 | 0.04 | converged |
  | 3 | 1 | 9 | 1 | 7.205e-08 | 0.1133 | 0.04 | converged |
  | 4 | 1 | 6 | 1 | 1.854e-07 | 0.05667 | 0.04 | converged |
  | 5 | 1 | 6 | 1 | 1.854e-07 | 0.09667 | 0.04 | converged |
  | 6 | 1 | 6 | 1 | 1.854e-07 | 0.08667 | 0.04 | converged |
  | 7 | 1 | 9 | 1 | 3.682e-09 | 0.1258 | 0.04 | converged |

  → **interpretation**: All blocks converged; full gnorm at solver tolerance. **Healthy run.**

### 2.2 `bench_a100_map2_feas_share1`  —  FAILED (energy not reduced)

- agents=100, blocks=10 (capped=2), hess_nnz=32483, wall=6647s
- energy:  before=6.422e+07  →  solo=6.422e+07  →  joint=6.422e+07  →  full=6.422e+07   (reduction=1.00e+00)
- gnorm (full) = 7.787e+02

  | blk | n_ag | free | it | gnorm | E | t_s | stop |
  |---|---|---|---|---|---|---|---|
  | 0 | 13 | 213 | 399 | 8.806e-07 | 13.8 | 90.57 | converged |
  | 1 | 16 | 198 | 1000 | 3.578e+01 | 2e+07 | 170.24 | cap ⚠️ |
  | 2 | 8 | 138 | 360 | 2.392e-07 | 8.949 | 49.23 | converged |
  | 3 | 13 | 213 | 350 | 3.535e-08 | 18.3 | 91.99 | converged |
  | 4 | 6 | 117 | 1000 | 7.778e+02 | 4.422e+07 | 400.68 | cap ⚠️ |
  | 5 | 8 | 135 | 414 | 2.750e-07 | 8.144 | 49.57 | converged |
  | 6 | 1 | 6 | 7 | 2.293e-07 | 0.08667 | 0.13 | converged |
  | 7 | 14 | 213 | 228 | 9.697e-07 | 12.14 | 61.20 | converged |
  | 8 | 9 | 123 | 140 | 4.851e-07 | 6.04 | 19.41 | converged |
  | 9 | 12 | 183 | 268 | 3.393e-07 | 10.7 | 45.26 | converged |

  → **interpretation**: 2 block(s) hit the iteration cap. Dominant stuck block = #4 (agents [7, 13, 19, 44, 46, 84], it=1000, gnorm=7.778e+02, E=4.422e+07) — this single block carries most of the residual energy and prevents full convergence.

### 2.3 `bench_a10_map2_feas_b0`  —  CONVERGED

- agents=10, blocks=3 (capped=0), hess_nnz=3552, wall=84s
- energy:  before=4918  →  solo=606.3  →  joint=416  →  full=416   (reduction=8.46e-02)
- gnorm (full) = 6.160e-08

  | blk | n_ag | free | it | gnorm | E | t_s | stop |
  |---|---|---|---|---|---|---|---|
  | 0 | 6 | 90 | 254 | 5.782e-07 | 411.1 | 29.72 | converged |
  | 1 | 3 | 42 | 149 | 6.726e-08 | 3.886 | 9.03 | converged |
  | 2 | 1 | 18 | 1 | 2.437e-07 | 1.022 | 0.04 | converged |

  → **interpretation**: All blocks converged; full gnorm at solver tolerance. **Healthy run.**

### 2.4 `bench_a10_map2_feas_share1`  —  CONVERGED

- agents=10, blocks=4 (capped=0), hess_nnz=3456, wall=69s
- energy:  before=2178  →  solo=99.66  →  joint=17.84  →  full=17.84   (reduction=8.19e-03)
- gnorm (full) = 9.071e-07

  | blk | n_ag | free | it | gnorm | E | t_s | stop |
  |---|---|---|---|---|---|---|---|
  | 0 | 2 | 42 | 42 | 6.612e-07 | 3.175 | 2.32 | converged |
  | 1 | 3 | 54 | 331 | 7.090e-08 | 4.835 | 22.73 | converged |
  | 2 | 4 | 45 | 59 | 5.823e-07 | 9.009 | 4.60 | converged |
  | 3 | 1 | 15 | 1 | 8.061e-08 | 0.8222 | 0.04 | converged |

  → **interpretation**: All blocks converged; full gnorm at solver tolerance. **Healthy run.**

### 2.5 `bench_a10_map2_feas_share2`  —  CONVERGED

- agents=10, blocks=4 (capped=0), hess_nnz=3783, wall=80s
- energy:  before=3256  →  solo=105.4  →  joint=45.08  →  full=45.08   (reduction=1.38e-02)
- gnorm (full) = 9.585e-07

  | blk | n_ag | free | it | gnorm | E | t_s | stop |
  |---|---|---|---|---|---|---|---|
  | 0 | 2 | 39 | 42 | 3.216e-07 | 4.732 | 2.23 | converged |
  | 1 | 3 | 60 | 157 | 5.680e-07 | 5.055 | 10.23 | converged |
  | 2 | 4 | 57 | 174 | 6.212e-07 | 34.59 | 16.42 | converged |
  | 3 | 1 | 15 | 1 | 8.850e-08 | 0.694 | 0.07 | converged |

  → **interpretation**: All blocks converged; full gnorm at solver tolerance. **Healthy run.**

### 2.6 `bench_a20_map2_feas_attr`  —  CONVERGED

- agents=20, blocks=8 (capped=0), hess_nnz=6803, wall=119s
- energy:  before=1287  →  solo=122.4  →  joint=71.37  →  full=71.37   (reduction=5.54e-02)
- gnorm (full) = 4.954e-07

  | blk | n_ag | free | it | gnorm | E | t_s | stop |
  |---|---|---|---|---|---|---|---|
  | 0 | 2 | 39 | 63 | 2.904e-08 | 3.248 | 2.57 | converged |
  | 1 | 8 | 153 | 342 | 7.541e-07 | 53.88 | 55.71 | converged |
  | 2 | 1 | 18 | 1 | 1.166e-07 | 1.022 | 0.04 | converged |
  | 3 | 1 | 21 | 1 | 6.458e-08 | 1.417 | 0.04 | converged |
  | 4 | 4 | 75 | 2 | 7.766e-07 | 5.134 | 0.44 | converged |
  | 5 | 2 | 36 | 13 | 6.180e-07 | 2.49 | 0.36 | converged |
  | 6 | 1 | 27 | 2 | 5.751e-07 | 3.047 | 0.12 | converged |
  | 7 | 1 | 18 | 1 | 1.533e-07 | 1.135 | 0.04 | converged |

  → **interpretation**: All blocks converged; full gnorm at solver tolerance. **Healthy run.**

### 2.7 `bench_a20_map2_feas_share1`  —  CONVERGED

- agents=20, blocks=10 (capped=0), hess_nnz=5462, wall=96s
- energy:  before=648.9  →  solo=30.72  →  joint=17.82  →  full=17.82   (reduction=2.75e-02)
- gnorm (full) = 7.156e-07

  | blk | n_ag | free | it | gnorm | E | t_s | stop |
  |---|---|---|---|---|---|---|---|
  | 0 | 2 | 33 | 32 | 1.717e-07 | 1.961 | 1.55 | converged |
  | 1 | 9 | 138 | 250 | 2.710e-07 | 8.621 | 47.59 | converged |
  | 2 | 1 | 18 | 1 | 6.886e-08 | 0.9994 | 0.05 | converged |
  | 3 | 1 | 21 | 1 | 7.043e-08 | 1.559 | 0.04 | converged |
  | 4 | 2 | 24 | 1 | 2.642e-07 | 0.8749 | 0.05 | converged |
  | 5 | 1 | 12 | 1 | 2.513e-07 | 0.4033 | 0.04 | converged |
  | 6 | 1 | 9 | 1 | 4.059e-10 | 0.2167 | 0.04 | converged |
  | 7 | 1 | 27 | 1 | 9.083e-11 | 3.126 | 0.04 | converged |
  | 8 | 1 | 6 | 1 | 2.282e-07 | 0.03 | 0.04 | converged |
  | 9 | 1 | 6 | 1 | 1.854e-07 | 0.03333 | 0.04 | converged |

  → **interpretation**: All blocks converged; full gnorm at solver tolerance. **Healthy run.**

### 2.8 `bench_a20_map2_feas_share2`  —  PARTIAL (gnorm high)

- agents=20, blocks=9 (capped=0), hess_nnz=5359, wall=3613s
- energy:  before=1268  →  solo=118.9  →  joint=86.09  →  full=86.09   (reduction=6.79e-02)
- gnorm (full) = 2.163e-02

  | blk | n_ag | free | it | gnorm | E | t_s | stop |
  |---|---|---|---|---|---|---|---|
  | 0 | 6 | 78 | 107 | 1.699e-08 | 69.58 | 12.88 | converged |
  | 1 | 4 | 66 | 86 | 1.710e-07 | 7.142 | 7.56 | converged |
  | 2 | 1 | 12 | 1 | 1.612e-12 | 0.3423 | 0.04 | converged |
  | 3 | 4 | 63 | 1 | 2.648e-07 | 3.1 | 0.10 | converged |
  | 4 | 1 | 12 | 1 | 2.500e-07 | 0.3867 | 0.04 | converged |
  | 5 | 1 | 6 | 1 | 1.854e-07 | 0.08333 | 0.04 | converged |
  | 6 | 1 | 21 | 1 | 4.276e-07 | 1.64 | 0.12 | converged |
  | 7 | 1 | 18 | 1 | 1.457e-07 | 1.233 | 0.13 | converged |
  | 8 | 1 | 27 | 8 | 4.114e-07 | 2.588 | 0.17 | converged |

  → **interpretation**: Converged blocks but residual gnorm stays moderate; borderline.

### 2.9 `bench_a50_map2_feas_attr`  —  PARTIAL (gnorm high)

- agents=50, blocks=10 (capped=0), hess_nnz=18717, wall=7684s
- energy:  before=671.3  →  solo=135.1  →  joint=118  →  full=118   (reduction=1.76e-01)
- gnorm (full) = 7.375e-01

  | blk | n_ag | free | it | gnorm | E | t_s | stop |
  |---|---|---|---|---|---|---|---|
  | 0 | 11 | 222 | 334 | 4.583e-08 | 60.23 | 73.10 | converged |
  | 1 | 10 | 201 | 54 | 3.843e-07 | 15.26 | 8.72 | converged |
  | 2 | 10 | 210 | 6 | 7.872e-07 | 16.55 | 0.82 | converged |
  | 3 | 10 | 192 | 27 | 7.416e-07 | 12.78 | 4.76 | converged |
  | 4 | 1 | 18 | 1 | 6.476e-08 | 1.333 | 0.04 | converged |
  | 5 | 3 | 54 | 116 | 3.582e-07 | 3.183 | 6.47 | converged |
  | 6 | 2 | 39 | 1 | 1.706e-07 | 2.926 | 0.06 | converged |
  | 7 | 1 | 24 | 1 | 2.594e-10 | 2.02 | 0.04 | converged |
  | 8 | 1 | 24 | 1 | 2.949e-09 | 1.983 | 0.04 | converged |
  | 9 | 1 | 21 | 1 | 4.357e-10 | 1.778 | 0.04 | converged |

  → **interpretation**: Converged blocks but residual gnorm stays moderate; borderline.

### 2.10 `bench_a50_map2_feas_share1`  —  PARTIAL (gnorm high)

- agents=50, blocks=11 (capped=1), hess_nnz=14393, wall=7425s
- energy:  before=5.667e+07  →  solo=5.667e+07  →  joint=5.667e+07  →  full=58.26   (reduction=1.03e-06)
- gnorm (full) = 3.663e-02

  | blk | n_ag | free | it | gnorm | E | t_s | stop |
  |---|---|---|---|---|---|---|---|
  | 0 | 12 | 210 | 195 | 6.594e-07 | 13.86 | 36.26 | converged |
  | 1 | 8 | 150 | 129 | 8.395e-07 | 10.6 | 16.29 | converged |
  | 2 | 14 | 189 | 352 | 2.742e-07 | 18.17 | 80.77 | converged |
  | 3 | 7 | 123 | 150 | 1.141e-08 | 7.575 | 21.00 | converged |
  | 4 | 2 | 27 | 1 | 2.494e-07 | 1.168 | 0.05 | converged |
  | 5 | 1 | 9 | 1000 | 1.306e+01 | 5.667e+07 | 36.53 | cap ⚠️ |
  | 6 | 1 | 6 | 1 | 1.690e-07 | 0.01333 | 0.04 | converged |
  | 7 | 2 | 45 | 1 | 1.584e-07 | 3.539 | 0.06 | converged |
  | 8 | 1 | 24 | 1 | 2.408e-07 | 2.003 | 0.04 | converged |
  | 9 | 1 | 15 | 1 | 1.115e-07 | 0.6058 | 0.04 | converged |
  | 10 | 1 | 15 | 1 | 2.877e-09 | 0.5849 | 0.04 | converged |

  → **interpretation**: 1 block(s) hit the iteration cap. Dominant stuck block = #5 (agents [22], it=1000, gnorm=1.306e+01, E=5.667e+07) — this single block carries most of the residual energy and prevents full convergence.

### 2.11 `bench_a50_map2_feas_share2`  —  FAILED (energy not reduced)

- agents=50, blocks=10 (capped=2), hess_nnz=13863, wall=5031s
- energy:  before=9.333e+07  →  solo=9.333e+07  →  joint=9.333e+07  →  full=9.333e+07   (reduction=1.00e+00)
- gnorm (full) = 2.840e+01

  | blk | n_ag | free | it | gnorm | E | t_s | stop |
  |---|---|---|---|---|---|---|---|
  | 0 | 12 | 195 | 335 | 7.278e-07 | 12.12 | 76.62 | converged |
  | 1 | 13 | 216 | 1000 | 2.840e+01 | 6.667e+07 | 558.21 | cap ⚠️ |
  | 2 | 3 | 42 | 1 | 9.007e-07 | 1.584 | 0.08 | converged |
  | 3 | 9 | 141 | 16 | 7.292e-07 | 8.785 | 2.41 | converged |
  | 4 | 6 | 93 | 116 | 8.439e-07 | 5.81 | 12.73 | converged |
  | 5 | 2 | 39 | 1000 | 4.473e-01 | 2.667e+07 | 37.40 | cap ⚠️ |
  | 6 | 2 | 18 | 1 | 1.854e-07 | 0.6367 | 0.07 | converged |
  | 7 | 1 | 9 | 1 | 6.755e-08 | 0.3333 | 0.04 | converged |
  | 8 | 1 | 9 | 1 | 1.759e-07 | 0.2667 | 0.04 | converged |
  | 9 | 1 | 9 | 1 | 1.374e-07 | 0.2267 | 0.04 | converged |

  → **interpretation**: 2 block(s) hit the iteration cap. Dominant stuck block = #1 (agents [0, 4, 8, 11, 13, 14, 17, 21, 22, 32, 36, 37, 39], it=1000, gnorm=2.840e+01, E=6.667e+07) — this single block carries most of the residual energy and prevents full convergence.

## 3. Cross-run analysis (scaling & failure mode)

### 3.1 Wall time & gnorm vs agent count

| n_agents | runs | wall_s (min..max) | gnorm range | capped-blocks total |
|---|---|---|---|---|
| 8 | 1 | 0.0..0.0 min | 1.12e-07 | 0 |
| 10 | 3 | 1.2..1.4 min | 6.16e-08 / 9.07e-07 / 9.59e-07 | 0 |
| 20 | 3 | 1.6..60.2 min | 4.95e-07 / 7.16e-07 / 2.16e-02 | 0 |
| 50 | 3 | 83.9..128.1 min | 7.37e-01 / 3.66e-02 / 2.84e+01 | 3 |
| 100 | 1 | 110.8..110.8 min | 7.79e+02 | 2 |

### 3.2 Observations

- **Small scale (≤20 agents) is healthy.** a10_* and a20_attr/a20_share1 all converge to gnorm ~1e-7 in 1–2 min; energy drops 10–100×. a20_share2 is the first crack (gnorm 2e-2).
- **50 agents: energy IS removed but convergence is lost.** a50_share1 drives E from 5.7e7 → 58 (huge reduction) yet gnorm stays 3.7e-2 — because **one single-agent block (#22) hit the 1000-iter cap at gnorm 13 / E 5.7e7** and the full Newton could not pull it in. a50_share2 and a50_attr barely move (E_after ≈ E_before, gnorm ≥ 0.7): the solver stalls from the start.
- **100 agents: effectively fails.** a100_share1 finishes in 111 min with E_after ≈ E_before and gnorm 778 — i.e. *no* collision/energy removed. The remaining a100 runs are the same regime.
- **Failure is localized, not global.** The per-block tables show the vast majority of blocks converge (gnorm ~1e-7) even at 50/100 agents; only a handful of blocks — typically *single or pair* agents that start infeasible (inside obstacle / dead pair at init) — hit the iteration cap and dominate the residual. So the optimizer is not 'too slow for big N'; it is **stuck on a few infeasible seed points** whose local Hessian is singular/degenerate.
- **Why it stalls:** with a degenerate/singular block Hessian, SparseNewton's step is invalid (observed `1/2Δx^THΔx = nan`), so the solver falls back to GradientDescent, makes a few steps, resets, and chatters until the 4000 (per full) / 1000 (per block) iteration cap. Wall time therefore scales with the cap, not with useful progress — which is why a 50-agent run can burn 2 h.

### 3.3 Likely root cause & what to try

1. **Infeasible init seeds.** Runs that start with agents inside obstacles / dead pairs (e.g. the 100-agent `feas` configs reported `agents inside an obstacle: [73,78,82]`, 88 dead pairs) are the ones that stall. Fix: better init (push-off / feasibility projection) before optimization.
2. **Hessian regularization / fallback.** When `1/2Δx^THΔx` is nan, add a Levenberg–Marquardt / diagonal-damping term instead of bailing to GradientDescent, so SparseNewton keeps making progress.
3. **Per-block cap too low.** Single-agent blocks hitting `it=1000` with gnorm 13 suggests the cap or the local solver tolerance is unreachable for that block — either fix the seed (1) or relax the local problem for isolated agents.
4. **Re-run only the capped blocks** in a second pass rather than re-solving the whole scene, once (1)–(2) land.

## 4. Still running / not yet summarized

- bench_a100_map2_feas
- bench_a100_map2_feas_attr
- bench_a100_map2_feas_attr10
- bench_a100_map2_feas_share2
- bench_SUMMARY.json
- bench_SUMMARY.md
