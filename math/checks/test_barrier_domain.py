"""T08 -- the clog barrier's domain, and the stage gate that keeps a Newton solve out of it.

Part 1 is the barrier itself: zero above the active band, a finite bowl inside it, and the
1e9 dead branch with ZERO derivatives at and below contact. That last row is the whole
reason a stage must be gated -- a solver started there sees a constant and cannot descend.

Part 2 is the gate: a state that violates the barriers must be *reported* (agent / pair /
gap), repair must be attempted, and if repair fails the stage is `initial_infeasible` and
its Newton is not started. The unrepairable case here is an agent whose START sits inside an
obstacle: `repair` never moves endpoints, so the gate has to say so rather than optimise
through a constant.

    python checks/test_barrier_domain.py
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
from utils import CONFIG, pack_batch  # noqa: E402


def check_clog_domain() -> int:
    tau = float(CONFIG["coll_tau"])
    x0 = float(CONFIG.get("coll_x0", CONFIG["wall_x0"]))
    contact = 2.0 * tau
    print("T08a clog domain (collision, contact = 2*coll_tau)")
    print(f"   contact={contact:.4f}  active band ({contact:.4f}, {contact + x0:.4f}]  x0={x0:g}")
    print(f"   {'d':>10} {'gap':>11} {'E':>13} {'dE/dq':>13} {'d2E/dq2':>13}  branch")
    bad = 0
    rows = [
        (contact + x0 + 1e-3, "inactive (0)"),
        (contact + x0, "band edge"),
        (contact + 0.5 * x0, "mid band"),
        (contact + 1e-9, "tiny positive gap"),
        (contact, "contact (dead)"),
        (contact - 1e-6, "penetrating (dead)"),
    ]
    for d, branch in rows:
        q = torch.tensor([d * d], dtype=torch.float64)
        e = float(gh.h_coll(q, tau))
        d1 = float(gh.dh_coll_dd2(q, tau))
        d2 = float(gh.d2h_coll_dd2(q, tau))
        dead = branch.endswith("(dead)")
        ok = (e == 1e9 and d1 == 0.0 and d2 == 0.0) if dead else (e < 1e9 and np.isfinite(e))
        bad += 0 if ok else 1
        print(f"   {d:>10.7f} {d - contact:>11.2e} {e:>13.6e} {d1:>13.3e} {d2:>13.3e}  "
              f"{branch}  {'OK' if ok else 'FAIL'}")
    print("   note: the dead branch is a CONSTANT with zero derivatives -- an iterate that")
    print("         lands there is invisible to Newton, which is what ensure_feasible gates.")
    return bad


def _point_inside_a_wall(problem) -> torch.Tensor:
    sdf = problem.sdf
    xs = np.linspace(0.5, float(problem.world_size) - 0.5, 80)
    P = np.stack(np.meshgrid(xs, xs, indexing="ij"), -1).reshape(-1, 2)
    d = sdf.distance(torch.as_tensor(P, dtype=torch.float64)).numpy()
    return torch.as_tensor(P[int(np.argmin(d))], dtype=torch.float64)


def check_stage_gate() -> int:
    print("\nT08b stage gate: infeasible start must be reported, repaired, then refused")
    cgs, cds, p_stars, attr = o5.load_init_agents()
    pb = o5.Problem(cgs, cds, p_stars, attr, list(CONFIG["weights"]),
                    float(CONFIG["coll_horizon"]))
    bad = 0

    # control: the real (already repaired) init passes the gate
    _, rep_ok = o5.ensure_feasible(pb, pb._x_full.copy(), "control", print)
    ok = bool(rep_ok["feasible"])
    bad += 0 if ok else 1
    print(f"   control (repaired init): feasible={ok}  {'OK' if ok else 'FAIL'}")

    # an agent whose START is inside an obstacle: repair never moves endpoints
    wall = _point_inside_a_wall(pb)
    cgs_bad = [c.detach().clone() for c in cgs]
    cgs_bad[0].view(-1, 2)[0] = wall
    print(f"   agent 0 start moved into an obstacle at ({float(wall[0]):.2f}, "
          f"{float(wall[1]):.2f}), sdf={float(pb.sdf.distance(wall.reshape(1, 2))):.3f}")

    rep = traj_init.feasibility(cgs_bad, cds, sdf=pb.sdf)
    ok = (not rep["feasible"]) and bool(rep["dead_walls"])
    bad += 0 if ok else 1
    print(f"   feasibility: feasible={rep['feasible']} dead_walls={rep['dead_walls']} "
          f"min(sdf-d_wall)={rep['min_wall_margin']:+.4f}  {'OK' if ok else 'FAIL'}")

    _, _, rep_r = traj_init.repair(cgs_bad, cds, sdf=pb.sdf, verbose=False)
    ok = not rep_r["feasible"]
    bad += 0 if ok else 1
    print(f"   repair (endpoints are never moved): feasible={rep_r['feasible']}  "
          f"{'OK' if ok else 'FAIL'}")

    x_bad = pack_batch(cgs_bad, cds).detach().cpu().numpy()
    _, rep_gate = o5.ensure_feasible(pb, x_bad, "gate", print)
    ok = not rep_gate["feasible"]
    bad += 0 if ok else 1
    print(f"   ensure_feasible -> stage_status would be "
          f"'{'ok' if rep_gate['feasible'] else 'initial_infeasible'}'  "
          f"{'OK' if ok else 'FAIL'}")
    return bad


def main() -> int:
    bad = check_clog_domain() + check_stage_gate()
    print(f"\n{'ALL OK' if bad == 0 else f'{bad} FAILED'}")
    assert bad == 0, f"{bad} barrier-domain / stage-gate check(s) failed"
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
