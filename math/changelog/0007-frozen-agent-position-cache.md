# 0007 — cache the frozen agents' collision-grid positions

Date: 2026-08-10. Not yet committed.

- The three collision assembles re-evaluated **every** agent on `t_coll` per call, but only the freeones move; round 1 wasted 99 curves × ~150 calls per solo.
- `PosCache` (built once per `Problem`) holds `p(t_coll)` per agent; `coll_positions()` copies it and re-evaluates only rows with `free_off[a] >= 0`, falling back to a full pass when the pointer is null or the shape mismatches. Attraction call sites untouched (different grid, `t_attr`).
- Safe only because a `Problem` now fixes its free set and base point at construction (0006): `unmask()` writes free, non-pinned DOF only.
- Verified bit-identical (`==` / `array_equal`) in `checks/test_free_entrypoints.py` for free ∈ {1,3,13,20,50,100}; per call at solo: `value` 12.1×, `gradient` 7.6×, `hessian` 4.1×; all-free 1.00×.
- End-to-end `logs/opt5_cache` vs `opt5_feas3`: **447.2 s → 147.9 s (3.02×)**, round 1 343.9 → 63.9 s, identical energies and even identical profile call counts. `max_step_size` gained nothing and is now 26.7 s = 18 % of the run (OPEN-4).
