"""Can two round-2 blocks actually run at the same time? (OPEN-10 item 4)

Round 2 solves blocks one after another, so its wall time is the SUM of the blocks. Blocks that
are not adjacent in the coupling graph cannot see each other's updates, so a colouring would let
them run concurrently -- turning the sum into "max(block) per colour". That is only worth
implementing if a thread really runs in parallel, and nothing here guarantees it:

  * `polysolve.minimize` is a compiled .so called from Python -- whether it releases the GIL while
    it grinds (and while it calls back into the Python `Problem`) is not visible from the source;
  * `cpp/bindings.cpp` has no `py::call_guard<py::gil_scoped_release>` anywhere;
  * the one mutable C++ global, `g_coll_x0`, is already `static thread_local`
    (`cpp/grad_hess_core.cpp:14`), so the C++ side is prepared -- the question is the GIL.

So: solve N real blocks serially, then solve the same blocks with W threads, and compare wall.
The same blocks solved alone vs. in a pool must also come out BIT-IDENTICAL -- that is the
thread-safety evidence (each block has its own Problem, so concurrency must not leak).

Usage:
    python checks/diag_block_parallel.py                       # 100 agents, 4 blocks, 20 iters
    python checks/diag_block_parallel.py --init agents/a50_map2_feas_attr.json --workers 2,4
    python checks/diag_block_parallel.py --n-blocks 6 --iters 40
"""

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import optimizer5 as o5
import polysolve
from utils import CONFIG


def _block_problem(problem, g, x_full, p_stars, attr, w_full, coll_horizon):
    """The same per-block Problem round 2 builds: everyone frozen but this block."""
    cgs_now, cds_now = o5.unpack_batch(
        torch.as_tensor(x_full, dtype=torch.float64), problem.n_cgs, problem.n_cds)
    blk = o5.Problem(cgs_now, cds_now, p_stars, attr, w_full, coll_horizon, free_agents=g)
    blk.log_steps = False
    return blk


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default=None, help="agents JSON (default: CONFIG agents_init_path)")
    ap.add_argument("--n-blocks", type=int, default=4, help="how many blocks to solve (largest DOF)")
    ap.add_argument("--iters", type=int, default=20, help="max_iterations per block solve")
    ap.add_argument("--workers", default="1,2,4", help="thread-pool sizes to try")
    args = ap.parse_args()
    if args.init:
        CONFIG["agents_init_path"] = args.init

    cgs0, cds0, p_stars, attrs = o5.load_init_agents()
    w = list(CONFIG["weights"])
    coll_horizon = float(CONFIG["coll_horizon"])
    prob = o5.Problem(cgs0, cds0, p_stars, attrs, w, coll_horizon)
    x_full = np.asarray(prob._x_full, dtype=np.float64).copy()
    blocks = o5._spatial_blocks(prob)
    dof = o5._agent_dof(prob)
    order = sorted(range(len(blocks)), key=lambda b: -sum(dof[i] for i in blocks[b]))
    pick = [blocks[b] for b in order[:max(1, args.n_blocks)]]
    lvl = polysolve.LogLevel.error
    print(f"init={CONFIG['agents_init_path']}  {len(blocks)} blocks, solving the "
          f"{len(pick)} largest: {[len(b) for b in pick]} agents / "
          f"{[sum(dof[i] for i in b) for b in pick]} DOF, {args.iters} iters each")

    def solve(g):
        blk = _block_problem(prob, g, x_full, p_stars, attrs, w, coll_horizon)
        x_g = blk.mask(x_full)
        t0 = time.perf_counter()
        x_g, info = o5._solve_block(blk, x_g, lvl)
        return np.asarray(x_g, dtype=np.float64).copy(), info, time.perf_counter() - t0

    # --- serial baseline -------------------------------------------------------
    t0 = time.perf_counter()
    serial = [solve(g) for g in pick]
    wall_serial = time.perf_counter() - t0
    per_block = [s[2] for s in serial]
    print(f"\nserial:   wall {wall_serial:7.2f}s  (blocks: "
          + ", ".join(f"{t:.2f}" for t in per_block) + ")")

    # --- threaded --------------------------------------------------------------
    print(f"\n{'workers':>8s} {'wall':>9s} {'speedup':>8s} {'Σ block cpu':>12s}  identical")
    for wnum in [int(t) for t in args.workers.split(",") if t.strip()]:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=wnum) as ex:
            par = list(ex.map(solve, pick))
        wall = time.perf_counter() - t0
        same = all(np.array_equal(a[0], b[0]) for a, b in zip(serial, par))
        cpu = sum(p[2] for p in par)
        print(f"{wnum:8d} {wall:9.2f}s {wall_serial / wall:7.2f}x {cpu:11.2f}s  "
              f"{'yes' if same else 'NO -- results moved'}")

    print("\nIf speedup ~ 1 for every worker count, the GIL (or polysolve holding it) serialises "
          "the blocks: colouring cannot pay without releasing the GIL in cpp/bindings.cpp first.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
