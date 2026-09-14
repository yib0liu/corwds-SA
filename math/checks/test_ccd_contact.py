"""CCD must return an alpha that is feasible for the *barrier*, not just non-coincident.

The clog barriers put contact at d = 2*coll_tau for a pair and at sdf = d_wall for the
wall; anything at or below that is the 1e9 dead branch with no gradient. CCD is the only
thing standing between the line search and that branch, so this check asserts:

  A (feasibility, the point of the whole fix)
      at the returned alpha every checked pair/node has gap = dist - contact > 0, or is
      no worse than it was at x0 (the "no worse" waiver CCD itself uses).
  B (conservativeness)
      alpha with the real contact distances <= alpha with coll_tau = d_wall = 0, i.e. the
      new test is a refinement of the legacy point-coincidence test.
  C (prune is a no-op)
      the conservative triangle-inequality filter only skips samples that provably cannot
      be hits, so alpha must be bit-identical with it on and off.
  D (the third barrier)
      at the returned alpha every c_d[1:] is strictly inside (0,1). This one is not part
      of the sampled search: c_d is a component of x, so its cap is closed-form and only
      seeds the halving. It is asserted here because leaving it out was exactly what kept
      the line search landing on 1e9 after the wall/pair fix.
  E (OPEN-4: the frozen-row PosCache is a pure optimisation)
      alpha with `pos_cache=pb._pos_cache` must be **bit-identical** to alpha without it:
      a frozen agent's p(t_coll) is the same on every halving trial, so reading it from the
      cache can only save work, never change the answer. Also reported: the per-call time of
      the two, i.e. the speedup CCD gets in a block where most agents are frozen.

Distances are evaluated on pb.t_coll -- the very grid CCD and the barrier use. Do NOT
route this through traj_init.feasibility: that helper builds its own coll_nodes() grid,
which differs from a Problem's whenever coll_horizon does, and a grid mismatch would make
this check silently meaningless.

  python checks/test_ccd_contact.py
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grad_hess as gh
import grad_hess_cpp as ghc
import optimizer5 as o5
from utils import CONFIG, unpack_batch_np

OUT_DIR = Path("/apdcephfs_cq11/share_4502729/yiboliu/result/corwds")


def _pair_gaps(pb, flat, contact):
    """gap = |p_i(t) - p_j(t)| - contact on pb.t_coll, for every all-to-all pair."""
    trajs = pb._traj_from_flat(flat)
    with torch.no_grad():
        P = torch.stack([tr.p(pb.t_coll) for tr in trajs])  # [na, nt, 2]
    d = (P[:, None] - P[None, :]).norm(dim=-1)  # [na, na, nt]
    return d - contact


def _wall_gaps(pb, flat, free_a, d_wall):
    """gap = sdf(gamma(s)) - d_wall on the wall nodes, moving agents only."""
    trajs = pb._traj_from_flat(flat)
    out = {}
    with torch.no_grad():
        for ai in free_a:
            s = gh._wall_nodes(trajs[ai].spatial)
            out[ai] = pb.sdf.distance(trajs[ai].spatial.gamma(s)) - d_wall
    return out


def _check_feasible(pb, x0, x1, alpha, free_a, contact, d_wall):
    """Worst violation at the returned alpha, after applying the "no worse" waiver."""
    p0 = np.asarray(x0, dtype=np.float64).reshape(-1)
    p1 = np.asarray(x1, dtype=np.float64).reshape(-1)
    f0 = pb.unmask(p0)
    fa = pb.unmask(alpha * p1 + (1.0 - alpha) * p0)

    n_ag = len(pb.n_cgs)
    fs = set(int(a) for a in free_a)
    worst_coll = float("inf")
    if float((list(pb.weights) + [0.0] * 8)[4]) > 0.0 and n_ag >= 2:
        g0 = _pair_gaps(pb, f0, contact)
        ga = _pair_gaps(pb, fa, contact)
        # A pair is a violation only if it is non-positive AND worse than at x0. Pairs
        # between two frozen agents cannot move, so CCD never looks at them.
        viol = (ga <= 0.0) & (ga < g0)
        for i in range(n_ag):
            for j in range(i + 1, n_ag):
                if i not in fs and j not in fs:
                    continue
                if bool(viol[i, j].any()):
                    worst_coll = min(worst_coll, float(ga[i, j][viol[i, j]].min()))

    worst_wall = float("inf")
    w0 = _wall_gaps(pb, f0, free_a, d_wall)
    wa = _wall_gaps(pb, fa, free_a, d_wall)
    for ai in free_a:
        viol = (wa[ai] <= 0.0) & (wa[ai] < w0[ai])
        if bool(viol.any()):
            worst_wall = min(worst_wall, float(wa[ai][viol].min()))
    return worst_coll, worst_wall


def _worst_box_gap(pb, x0, x1, alpha, free_a):
    """min over c_d[1:] of min(c, 1-c) at the returned alpha; <= 0 means a 1e9 dead branch.

    Components already outside at x0 are skipped, matching the cap: capping on them would
    veto every step, and it is the barrier's own 1e9 that pushes them back.
    """
    p0 = np.asarray(x0, dtype=np.float64).reshape(-1)
    p1 = np.asarray(x1, dtype=np.float64).reshape(-1)
    f0 = pb.unmask(p0)
    fa = pb.unmask(alpha * p1 + (1.0 - alpha) * p0)
    offs = pb._offs
    worst = float("inf")
    for ai in free_a:
        lo = offs[ai] + pb.n_cgs[ai] + 1   # c_d[0] carries no box term
        hi = offs[ai + 1]
        if hi <= lo:
            continue
        c0, ca = f0[lo:hi], fa[lo:hi]
        ok0 = (c0 > 0.0) & (c0 < 1.0)
        if ok0.any():
            worst = min(worst, float(np.minimum(ca[ok0], 1.0 - ca[ok0]).min()))
    return worst


def _raw_ccd(pb, x0, x1, free_a, *, coll_tau, d_wall, prune, pos_cache=None):
    """Direct C++ call so contact distances, the prune flag and the cache can be overridden."""
    p0 = np.asarray(x0, dtype=np.float64).reshape(-1)
    p1 = np.asarray(x1, dtype=np.float64).reshape(-1)
    cgs0, cds0 = unpack_batch_np(pb.unmask(p0), pb.n_cgs, pb.n_cds)
    cgs1, cds1 = unpack_batch_np(pb.unmask(p1), pb.n_cgs, pb.n_cds)
    w_coll = float((list(pb.weights) + [0.0] * 8)[4])
    return ghc.max_step_size_ccd(
        cgs0, cds0, cgs1, cds1, pb.sdf,
        k_sp=pb.k_sp, k_tmp=pb.k_tmp, duration=pb.duration, reparam=pb.reparam,
        t_coll=pb.t_coll, free_agents=free_a,
        do_coll=(w_coll > 0.0 and len(pb.n_cgs) >= 2),
        coll_tau=coll_tau, d_wall=d_wall,
        dist_tol=float(pb.ccd_margin), num_checks=5, num_iters=20, prune=prune,
        pos_cache=pos_cache,
    )


def main():
    if str(CONFIG["backend"]).lower() != "cpp":
        print(f"backend={CONFIG['backend']!r}: assertions B/C exercise the cpp path only")
    cgs0, cds0, p_stars, attrs = o5.load_init_agents()
    w0 = list(CONFIG["weights"])
    n = len(cgs0)
    contact = 2.0 * float(CONFIG["coll_tau"])
    d_wall = float(CONFIG["d_wall"])
    print(f"agents={n} contact=2*coll_tau={contact} d_wall={d_wall} "
          f"ccd_margin={CONFIG.get('ccd_margin', 1e-5)}")

    rng = np.random.default_rng(0)
    cases = []
    for free_a in ([0, 1, 2], list(range(0, n, 7)), list(range(n)), [5]):
        for w_coll in (1.0, 0.0):
            for scale in (1e-3, 1e-2, 1e-1, 1.0):
                cases.append((free_a, w_coll, scale))

    rows = []
    n_infeasible = n_not_conservative = n_prune_differs = n_box_dead = 0
    n_cache_differs = 0
    t_cache_sum = t_plain_sum = 0.0
    for free_a, w_coll, scale in cases:
        w = list(w0)
        w[4] = w_coll
        pb = o5.Problem(cgs0, cds0, p_stars, attrs, w, float(CONFIG["coll_horizon"]),
                        free_agents=free_a)

        x0 = pb.mask(pb._x_full)
        x1 = x0 + scale * rng.standard_normal(x0.size)

        t = time.perf_counter()
        alpha = pb.max_step_size(x0, x1)
        dt = time.perf_counter() - t

        bad_coll, bad_wall = _check_feasible(pb, x0, x1, alpha, free_a, contact, d_wall)
        box_gap = _worst_box_gap(pb, x0, x1, alpha, free_a)
        box_ok = box_gap > 0.0
        n_box_dead += 0 if box_ok else 1
        feasible = np.isinf(bad_coll) and np.isinf(bad_wall)
        n_infeasible += 0 if feasible else 1

        a_legacy = _raw_ccd(pb, x0, x1, free_a, coll_tau=0.0, d_wall=0.0, prune=True)
        conservative = alpha <= a_legacy
        n_not_conservative += 0 if conservative else 1

        a_prune = _raw_ccd(pb, x0, x1, free_a, coll_tau=float(pb.coll_tau), d_wall=d_wall, prune=True)
        a_plain = _raw_ccd(pb, x0, x1, free_a, coll_tau=float(pb.coll_tau), d_wall=d_wall, prune=False)
        prune_ok = a_prune == a_plain
        n_prune_differs += 0 if prune_ok else 1

        # E: the cache can only save work. Timing it here is the whole point of OPEN-4 --
        # the speedup is (frozen agents)/(all agents), so it is largest in round 1 and in
        # round 2's blocks and zero in round 3 where everyone is free.
        t_c = time.perf_counter()
        a_cache = _raw_ccd(pb, x0, x1, free_a, coll_tau=float(pb.coll_tau), d_wall=d_wall,
                           prune=True, pos_cache=pb._pos_cache)
        dt_cache = time.perf_counter() - t_c
        t_p = time.perf_counter()
        a_plain = _raw_ccd(pb, x0, x1, free_a, coll_tau=float(pb.coll_tau), d_wall=d_wall,
                           prune=True, pos_cache=None)
        dt_plain = time.perf_counter() - t_p
        cache_ok = a_cache == a_plain
        n_cache_differs += 0 if cache_ok else 1
        t_cache_sum += dt_cache
        t_plain_sum += dt_plain

        halvings = int(round(np.log2(1.0 / alpha))) if alpha > 0 else -1
        flags = ("feasible" if feasible else "INFEASIBLE") + \
                ("" if conservative else " NOT-CONSERVATIVE") + \
                ("" if prune_ok else " PRUNE-DIFFERS") + \
                ("" if cache_ok else " CACHE-DIFFERS") + \
                ("" if box_ok else " BOX-DEAD")
        print(f"  free={len(free_a):3d} w_coll={w_coll} scale={scale:<6g} "
              f"alpha={alpha:<12g} (2^-{halvings:<2d}) legacy={a_legacy:<12g} "
              f"box_gap={box_gap:<10.3g} t={dt * 1e3:7.2f}ms  "
              f"ccd {dt_plain * 1e3:6.2f}→{dt_cache * 1e3:6.2f}ms  {flags}")
        rows.append({
            "n_free": len(free_a), "w_coll": w_coll, "scale": scale,
            "alpha": alpha, "alpha_legacy": a_legacy, "halvings": halvings,
            "ms": round(dt * 1e3, 3), "feasible": feasible,
            "worst_coll_gap": None if np.isinf(bad_coll) else bad_coll,
            "worst_wall_gap": None if np.isinf(bad_wall) else bad_wall,
            "box_gap": None if np.isinf(box_gap) else box_gap,
            "conservative": conservative, "prune_identical": prune_ok,
            "cache_identical": cache_ok,
            "ms_ccd_cached": round(dt_cache * 1e3, 3),
            "ms_ccd_plain": round(dt_plain * 1e3, 3),
        })

    print(f"\ncases={len(cases)}  infeasible={n_infeasible}  "
          f"not_conservative={n_not_conservative}  prune_differs={n_prune_differs}  "
          f"box_dead={n_box_dead}  cache_differs={n_cache_differs}")
    if t_cache_sum > 0:
        print(f"CCD per call: plain {t_plain_sum / len(cases) * 1e3:.3f}ms -> "
              f"cached {t_cache_sum / len(cases) * 1e3:.3f}ms "
              f"({t_plain_sum / max(t_cache_sum, 1e-12):.2f}x)")
    print(f"mean halvings={np.mean([r['halvings'] for r in rows]):.2f}  "
          f"total time={sum(r['ms'] for r in rows) / 1e3:.3f}s")

    try:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / "ccd_contact.csv"
        with out.open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print(f"wrote {out}")
    except OSError as exc:
        print(f"(csv not written: {exc})")

    return 1 if (n_infeasible or n_not_conservative or n_prune_differs or n_box_dead
                 or n_cache_differs) else 0


if __name__ == "__main__":
    raise SystemExit(main())
