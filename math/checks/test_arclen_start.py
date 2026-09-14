"""T06 / T07 -- inverse arc length and the strict start.

T06 exercises `traj_init.inv_arclen` directly on synthetic tables (it is deliberately kept
separate from the goal-plateau truncation, so the bracketing can be tested on its own):
the S=[0,1,3] counter-example, non-uniform tables, exact node hits, a repeated entry
(zero-length segment), both endpoints, an over-long d, a negative d and the all-zero table.

T07 checks what the solver actually gets: c_d[0] == 0, c_g[0] == start, and -- the thing that
matters, rather than the first control point -- p(0) == start; plus that the c_d box term
really excludes the pinned c_d[0], and that `_scale_cd` (the repair path) preserves it.

    python checks/test_arclen_start.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grad_hess as gh  # noqa: E402
import optimizer5 as o5  # noqa: E402
import traj_init  # noqa: E402
from trajectory import make_trajectory  # noqa: E402
from utils import CONFIG  # noqa: E402

TOL = 1e-12


def _tbl(S, s):
    return (torch.tensor(S, dtype=torch.float64), torch.tensor(s, dtype=torch.float64))


def check_inv_arclen() -> int:
    print("T06 inv_arclen")
    bad = 0

    def one(tag, S, s, d, want):
        nonlocal bad
        St, st = _tbl(S, s)
        got = float(traj_init.inv_arclen(St, st, torch.tensor(d, dtype=torch.float64)))
        ok = abs(got - want) <= TOL
        bad += 0 if ok else 1
        print(f"   {tag:<46} d={d:<8} -> {got:.12f}  want {want:<10.12f} {'OK' if ok else 'FAIL'}")

    # the counter-example from the spec: the old right=False search read the wrong span
    one("S=[0,1,3] s=[0,.5,1] (spec counter-example)", [0, 1, 3], [0, .5, 1], 0.5, 0.25)
    one("same table, exact node hit d=1", [0, 1, 3], [0, .5, 1], 1.0, 0.5)
    one("same table, d=0", [0, 1, 3], [0, .5, 1], 0.0, 0.0)
    one("same table, d=S[-1]", [0, 1, 3], [0, .5, 1], 3.0, 1.0)
    one("same table, midpoint d=2", [0, 1, 3], [0, .5, 1], 2.0, 0.75)
    # non-uniform
    one("S=[0,.2,5,5.5] s=[0,.25,.75,1] d=.2", [0, .2, 5, 5.5], [0, .25, .75, 1], .2, .25)
    one("S=[0,.2,5,5.5] s=[0,.25,.75,1] d=2.6", [0, .2, 5, 5.5], [0, .25, .75, 1], 2.6,
        .25 + (2.4 / 4.8) * .5)
    # repeated entry = zero-length segment: resolve to the RIGHT end of the run
    one("S=[0,1,1,3] s=[0,1/3,2/3,1] d=1 (degenerate)", [0, 1, 1, 3], [0, 1 / 3, 2 / 3, 1], 1.0, 2 / 3)
    # over-long / negative: clamped, never extrapolated
    one("over-long d=10 on S=[0,1,3] -> plateau", [0, 1, 3], [0, .5, 1], 10.0, 1.0)
    one("negative d=-1 on S=[0,1,3]", [0, 1, 3], [0, .5, 1], -1.0, 0.0)

    # zero-length path
    St, st = _tbl([0, 0, 0], [0, .5, 1])
    got = traj_init.inv_arclen(St, st, torch.tensor([0.0, 1.0], dtype=torch.float64))
    ok = torch.all(got == 0.0)
    bad += 0 if ok else 1
    print(f"   {'zero-length table (S all 0)':<46} -> {got.tolist()}  want [0.0, 0.0] "
          f"{'OK' if ok else 'FAIL'}")

    # monotone over a sweep, and inside [0,1]
    St, st = _tbl([0, .2, 5, 5.5, 9.0], [0, .1, .3, .8, 1.0])
    ds = torch.linspace(0.0, 9.0, 500, dtype=torch.float64)
    vals = traj_init.inv_arclen(St, st, ds)
    mono = bool(torch.all(vals[1:] >= vals[:-1] - 1e-15))
    in_range = bool((vals >= -1e-15).all() and (vals <= 1 + 1e-15).all())
    ok = mono and in_range
    bad += 0 if ok else 1
    print(f"   {'sweep d in [0, S[-1]]: monotone and in [0,1]':<46} monotone={mono} "
          f"in_range={in_range}  {'OK' if ok else 'FAIL'}")
    return bad


def check_start() -> int:
    print("\nT07 strict start: c_d[0] == 0, c_g[0] == start, p(0) == start")
    cgs, cds, p_stars, attr = o5.load_init_agents()
    T, k = float(CONFIG["traj_duration"]), int(CONFIG["k"])
    bad = 0
    worst_p = 0.0
    for i, (cg, cd) in enumerate(zip(cgs, cds)):
        tr = make_trajectory(cg, cd, T, k=k, reparam=CONFIG["reparam"])
        p0 = tr.p(torch.zeros(1, dtype=torch.float64))[0]
        err = float((p0 - cg.reshape(-1, 2)[0]).norm())
        worst_p = max(worst_p, err)
        ok = float(cd.reshape(-1)[0]) == 0.0 and float(cg.reshape(-1, 2)[0][0]) == float(p0[0])
        bad += 0 if (ok and err <= 1e-9) else 1
    print(f"   {len(cgs)} agents: max |p(0) - c_g[0]| = {worst_p:.3e} (tol 1e-9)  "
          f"{'OK' if bad == 0 else 'FAIL'}")

    # the box term must not touch the pinned c_d[0]. Push c_d[1] INTO the active band first,
    # otherwise the energy is 0 either way and the check proves nothing.
    cd = cds[0].detach().clone()
    kw = dict(box_weight=1.0, box_x0=float(CONFIG["cd_box_x0"]),
              box_mode=str(CONFIG["cd_box_mode"]))
    cd[1] = 0.5 * float(CONFIG["cd_box_x0"])
    e0 = float(gh.energy_cd_penalty(cd, **kw))
    assert e0 > 0.0, "cd box did not activate; the c_d[0] check below would be vacuous"
    cd_moved = cd.clone()
    cd_moved[0] = 0.5 if float(cd[0]) < 0.5 else 0.25
    e1 = float(gh.energy_cd_penalty(cd_moved, **kw))
    ok = e0 == e1
    bad += 0 if ok else 1
    print(f"   c_d box ignores the pinned c_d[0] (E_box={e0:.6e} > 0): "
          f"E={e0:.17e} -> {e1:.17e}  {'OK' if ok else 'FAIL'}")

    # _scale_cd (the repair path) must preserve it, and scaling keeps 0 at 0
    scaled = traj_init._scale_cd(cd, 0.5)
    ok = float(scaled.reshape(-1)[0]) == 0.0
    bad += 0 if ok else 1
    print(f"   _scale_cd keeps c_d[0] == 0: {float(scaled.reshape(-1)[0]):.3e}  "
          f"{'OK' if ok else 'FAIL'}")

    # pinned DOF really is 3 per agent (2 spatial + 1 temporal)
    pb = o5.Problem(cgs, cds, p_stars, attr, list(CONFIG["weights"]),
                    float(CONFIG["coll_horizon"]))
    pinned = int(pb._x_full.size) - int(pb._mask.sum())
    ok = pinned == 3 * len(cgs)
    bad += 0 if ok else 1
    print(f"   pinned DOF = {pinned} (expected 3 x {len(cgs)} = {3 * len(cgs)})  "
          f"{'OK' if ok else 'FAIL'}")
    return bad


def main() -> int:
    bad = check_inv_arclen() + check_start()
    print(f"\n{'ALL OK' if bad == 0 else f'{bad} FAILED'}")
    assert bad == 0, f"{bad} arclen/start check(s) failed"
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
