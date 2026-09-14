# 0015 — ablation against e3647f2: what actually helps

Date: 2026-09-14. Nothing committed; the reference copy lives in a `git worktree`
(`corwds-SA-base`, detached at `e3647f2`, the 2026-09-09 "wip" commit = current HEAD).

## Method

`git worktree add ../corwds-SA-base e3647f2` gives a clean reference tree without touching the
dirty worktree. Its C++ extension was rebuilt in place and run with its own `config.yml`
(`render` off via a `--config` override; `--no_render` does **not** exist in that revision).

## Reference numbers (10 agents, `a10_map2_feas_b0.json`)

| case | e3647f2 | current worktree |
|---|---:|---:|
| **with** attraction, `weights[5]=1` | 120.6 s, it=31, E=8.6440, DOF 150 | **13.2 s, `converged`, E=8.4225, DOF 180** |
| **without** attraction (`weights[5]=0`) | **3.74 s**, E=8.3436, DOF 150 | 7.10 s, E=8.3405, DOF 180 |

So the attraction work is a **9× speed-up and turns "barely converging" into `converged`**, while
the no-attraction base cost grew **1.9×** (3.74 s → 7.10 s). Those are two separate effects and
must not be confused.

## Ablation of the 1.9× base-cost regression

| what was isolated | result | verdict |
|---|---|---|
| `k` 4 → 3 (DOF 180 → 160) | 7.10 s → 6.55 s | explains only **8 %** |
| collision: IPC → clog (C++ call sites only) | 7.10 s → 7.80 s, **identical** E=8.340466 | IPC is **not** the cause (if anything it is marginally cheaper) |
| residual (k=3: 6.55 s vs reference 3.74 s) | **1.75× unexplained** | points at the 0009-batch `optimizer5.py` / `traj_init.py` work (stage gate, feasibility re-checks, repair, CCD) |

Note: the IPC-vs-clog test was done by temporarily swapping the three C++ call sites
(`ipc_barrier_energy`/`ipc_barrier_derivs` → `clog_energy`/`clog_and_derivs`) and rebuilding; they
were restored afterwards and `test_deriv_terms` re-verified (8/8).

## The attraction change is a package deal (this corrected an earlier reading)

Measured by transplanting pieces onto the **clean** reference tree:

| variant on top of e3647f2 | wall | status |
|---|---:|---|
| reference (softplus, raw sum) | 120.6 s | it=31 |
| **+ pseudo-Huber only** (still a raw sum) | **321.2 s** | **`max_iterations`** (‖∇E‖=1.4e-02) |
| (current tree, mean form only) | 362.8 s | `max_iterations` (‖∇E‖=2.8e-02) |
| **mean form + pseudo-Huber** | **13.2 s** | **`converged`** |

**Neither half works alone — each is ≈2.7–3× *slower* than the untouched reference.** Only the
combination converges. Roughly: the mean form removes ≈8×, pseudo-Huber removes ≈14× more at
distance, so together ≈100×, which is what finally puts attraction on the same scale as collision
and the per-agent terms.

Consequence: **do not adopt one half of this change.** 0013 must be read as a single unit.

## Open

The 1.75× no-attraction regression is still unattributed. The next cheap test is the *forward*
direction: on the clean worktree, add the 0009-batch `optimizer5` / `traj_init` changes alone and
measure. (A *backward* test — dropping those two files into the current tree — is not valid: the
9/9 `optimizer5` is not call-compatible with the current `grad_hess.py`.)
