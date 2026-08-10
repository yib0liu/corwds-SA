# 0004 — `hess_free` emits COO triplets instead of a dense n_free² matrix

Date: 2026-08-10

## Problem

`Problem.hessian()` on the cpp path did:

1. `hess_free` allocated and zero-filled a **dense** `n_free × n_free` row-major buffer,
   then scattered small local blocks into it;
2. python took `H[np.ix_(m, m)]` — a second full copy;
3. `scipy.sparse.csc_matrix(dense)` — which must **scan every one of the n_free² entries**
   to find the nonzeros.

Measured density of the result: **0.44 %** at all-free (79859 nnz out of 4265²). So steps
1–3 were touching ~230× more memory than the matrix contains.

Cost at all-free (100 agents, `n_free = 4565`):

| | |
|---|---|
| dense buffer | 4565² × 8 B = **166.7 MB per call** |
| `hess_free` (dense) + `np.ix_` + `csc_matrix` | **554.6 ms per call** |
| hessian calls in one run (`logs/opt5_ccd`) | 5026 |

The dense assembly was also superlinear in a way the pair count did not explain
(pairs ×2.8 → time ×5.6), which is the n² zero-fill and scatter, not the physics.

## Change

**`cpp/grad_hess_core.h`** — new `struct CooTriplets { rows, cols, vals, n }` with
`add()` / `reserve()`. Duplicates are allowed: the local blocks overlap and the consumer
sums them (scipy's `coo → csc` does exactly that). New declaration `hess_free_coo(...)`
with the same parameter list as `hess_free`.

**`cpp/grad_hess_core.cpp`**

- The body of `hess_free` became `hess_free_coo` and now emits triplets. **Exact zeros are
  dropped**, so the structural sparsity of the B-spline Jacobians (only `k` of `n_cp`
  basis functions are nonzero) is never materialised — this is where most of the win comes
  from, and it is free.
- The two scatter helpers changed signature from `(std::vector<double>& H, int n_free, …)`
  to `(CooTriplets& T, …)`: `embed_pair_H_free` and `add_local_H`. Both were used only
  inside `hess_free`, so there is no other caller to update.
- The unary diagonal block used `H[…] = Hk[…]` (assignment, valid because it ran before any
  pair contribution); it is now an `add`, which is equivalent since triplets are summed.
- `hess_free` is now a thin wrapper that densifies `hess_free_coo`, so every existing
  caller and the verification path keep the same API and the same values.
- `energy_full` / `grad_full` / **`hess_full` are untouched** — `verify_grad_hess.py`
  compares against the dense `ana_hess_full`, and that path is unchanged, as required.

**`cpp/bindings.cpp`** — new `hess_free_coo` entry point returning
`(rows: int32[], cols: int32[], vals: float64[], n_free: int)`. It reuses the existing
generic `pack_free` lambda (it is templated on the callee via `auto&& fn`).

**`grad_hess_cpp.py`** — new `hess_free_coo_flat(...)`. `hess_free_flat` (dense) is kept as
the reference entry point; it is now only used by `checks/test_hess_coo.py`.

**`optimizer5.py`**

- New `_pack_remap(free_agents) -> (remap, n)`: the pin∩freeze mask turned into an index
  remap where pinned DOF map to `-1`. This replaces `np.ix_` on the sparse path — a COO
  entry is kept iff both remapped indices are `>= 0`. Cached on `free_agents`, since that
  only changes when a block changes (`_remap_key` / `_remap`, reset wherever the packed
  state is rebuilt).
- `hessian()`'s cpp branch builds `coo_matrix((vals, (r, c))).tocsc()` +
  `eliminate_zeros()` (the latter only so the nnz matches the old path exactly; exact
  cancellation is rare). The non-cpp branches keep the dense `np.ix_` path verbatim.

## Semantics

Unchanged, up to floating-point summation order. The dense path accumulates duplicates in
insertion order; `tocsc()` accumulates them grouped by column. The sparsity pattern is
bit-identical.

## Verification

`checks/test_hess_coo.py` — for each free-agent count, compares the assembled csc against
`csc_matrix(dense[np.ix_(m, m)])`:

```
 free  n_free      n  triplets      nnz  density     dense |   t_dense     t_coo      x | check
    1      66     63      1137     1007  25.37%      0.0MB |    10.75ms    10.74ms  1.00 | rel=0.0e+00 pat== OK
    3      98     89      1599     1229  15.52%      0.1MB |    13.11ms    13.09ms  1.00 | rel=0.0e+00 pat== OK
   13     603    564     10833     8464   2.66%      2.9MB |    45.13ms    40.71ms  1.11 | rel=1.3e-18 pat== OK
   20     880    820    1768913004   1.93%      6.2MB |    69.71ms    61.23ms  1.14 | rel=3.9e-31 pat== OK
   50    2290   2140    44841    34876   0.76%     42.0MB |   202.80ms   144.28ms  1.41 | rel=3.9e-31 pat== OK
  100    4565   4265    103122    79859   0.44%    166.7MB |   554.61ms   316.09ms  1.75 | rel=6.3e-30 pat== OK
```

- `indptr` / `indices` arrays are compared elementwise: **identical for every case**.
- Max relative value difference: **6.3e-30** (pure summation order).
- End to end: `logs/opt5_coo` runs, `after solo: E=1.388710e+03`, blk0 `it=25
  ‖∇‖=7.68e-10`, blk1 `it=128 ‖∇‖=3.84e-08`. polysolve accepts the csc unchanged.

## Measured effect

| free agents | dense | COO | |
|---|---:|---:|---:|
| 1 | 10.8 ms | 10.7 ms | 1.00× |
| 13 | 45.1 ms | 40.7 ms | 1.11× |
| 20 | 69.7 ms | 61.2 ms | 1.14× |
| 50 | 202.8 ms | 144.3 ms | 1.41× |
| 100 (all-free) | 554.6 ms | 316.1 ms | **1.75×** |

Peak allocation per call at all-free: **166.7 MB →~2.5 MB** (103122 triplets × 16 B).

The speedup grows with block size because the dense overhead is `O(n_free²)` while the
physics is `O(pairs)`. For small blocks the assemble dominates and this change is neutral —
its real value is that **all-free full Newton is now runnable at all** (554 ms → 316 ms per
hessian, and no 167 MB allocation per call), which is the baseline needed to decide whether
the BCD block split is worth anything.

## Exposed by this work

- `|H|max = 3.11e+26` at the initial configuration. The collision Hessian is enormous
  because `clog(d², τ²)` is singular at `d = 0` and the init has pairs at `d ≈ 0` in
  space-time. This is a conditioning problem that the barrier fix (OPEN-ITEMS OPEN-2) should
  remove: with `clog(d − d_min, x0)` the singularity sits at `d = d_min` and the feasible
  region never approaches it.
- Triplets 103122 vs nnz 79859 → **23 % of the emitted entries are duplicates**. Fine
  (scipy sums them), but it does mean overlapping local blocks; a per-block dedup in C++
  would save a little memory traffic, not worth it now.
- `hess_free` (dense) now has no production caller. Kept deliberately as the reference
  implementation for `checks/test_hess_coo.py`.

## Commit message

```
perf: assemble hess_free as COO triplets instead of a dense n_free^2 matrix

Problem.hessian() built a dense n_free x n_free buffer, copied it again through
H[np.ix_(m, m)], and then handed it to csc_matrix(dense), which has to scan all
n_free^2 entries to find the nonzeros. The result is 0.44% dense (79859 nnz of
4265^2), so all three steps touched ~230x more memory than the matrix contains:
166.7 MB allocated and 554.6 ms spent per call at all-free, times 5026 hessian
calls in a run.

Split the assembly: hess_free_coo emits (row, col, val) triplets and drops exact
zeros, so the structural sparsity of the B-spline Jacobians is never materialised;
duplicates are left for the consumer to sum. hess_free becomes a thin densifying
wrapper, so every existing caller and the verify path are byte-for-byte unchanged,
and energy_full/grad_full/hess_full are not touched at all. The two scatter helpers
(embed_pair_H_free, add_local_H) now push triplets; they had no other callers.

On the python side, _pack_remap turns the pin/freeze mask into an index remap with
-1 for pinned DOF, replacing np.ix_ on the sparse path, and is cached because
free_agents only changes per block. hessian() builds coo_matrix(...).tocsc().

Verified: identical indptr/indices for free agents in {1,3,13,20,50,100}, max
relative value difference 6.3e-30 (duplicate summation order only). End to end
logs/opt5_coo reproduces after solo: E=1.388710e+03 and converges per block.

Measured: 1.75x at all-free (554.6 -> 316.1 ms), 1.41x at 50 agents, 1.11-1.14x
for 13-20 agent blocks, neutral below that; peak allocation 166.7 MB -> 2.5 MB.
```
