"""Check a run's seams (C0/C1) and how agents park on a shared goal.

Reads sim/logs/<run>/plans.json, written by run_world.py: per iteration the cg/cd of the plan
that was actually flown, plus the time_step that was flown before re-planning.

Seam at iteration n: the flown piece is plan[n] on [0, step_n], then plan[n+1] takes over from
its own t=0. So
    C0 error = |p_{n+1}(0)   - p_n(step_n)|
    C1 error = |p'_{n+1}(0)  - p'_n(step_n)|
optimizer5 pins cg[0] and cd[0], which gives C0 by construction. Nothing pins the DERIVATIVE:
p' = gamma'(x) * x_dot, and both gamma'(0) (new A* path) and x_dot(0) (free c_d) are re-chosen,
so C1 is what this script is really measuring.

  python sim/check_seams.py sim/logs/run_20260903_210000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

SIM = Path(__file__).resolve().parent
MATH = SIM.parent / "math"
for p in (str(MATH), str(SIM)):
    if p not in sys.path:
        sys.path.insert(0, p)

from trajectory import make_trajectory  # noqa: E402


def load(run: Path) -> dict:
    return json.loads((run / "plans.json").read_text())


def trajs_of(plan: dict, k: int, duration: float, reparam: str) -> list:
    return [make_trajectory(torch.tensor(cg, dtype=torch.float64),
                            torch.tensor(cd, dtype=torch.float64),
                            duration, k=k, reparam=reparam)
            for cg, cd in zip(plan["cg"], plan["cd"])]


def seam_report(d: dict) -> None:
    k, dur, reparam = int(d["k"]), float(d["duration"]), str(d["reparam"])
    plans, steps = d["plans"], d["steps"]
    # plans[0] is the "init" solve, flown for steps[0]; plans[i+1] takes over at steps[i].
    n_seams = min(len(plans) - 1, len(steps))
    if n_seams <= 0:
        print("no seams (single iteration)")
        return
    print(f"\n=== seams: {n_seams} handoffs, {len(plans[0]['cg'])} agents "
          f"(duration={dur}s per plan) ===")
    print(f"{'seam':>5} {'step(s)':>8} {'max |dp| (C0)':>15} {'max |dp_dot| (C1)':>19} "
          f"{'med |dp_dot|':>13} {'worst agent':>12}")
    c0_all, c1_all = [], []
    for n in range(n_seams):
        step = float(steps[n])
        A = trajs_of(plans[n], k, dur, reparam)
        B = trajs_of(plans[n + 1], k, dur, reparam)
        tA = torch.tensor([step], dtype=torch.float64)
        t0 = torch.tensor([0.0], dtype=torch.float64)
        with torch.no_grad():
            pA = torch.stack([tr.p(tA)[0] for tr in A])
            pB = torch.stack([tr.p(t0)[0] for tr in B])
            vA = torch.stack([tr.p_dot(tA)[0] for tr in A])
            vB = torch.stack([tr.p_dot(t0)[0] for tr in B])
        c0 = (pB - pA).norm(dim=-1)
        c1 = (vB - vA).norm(dim=-1)
        c0_all.append(c0); c1_all.append(c1)
        print(f"{n:>5} {step:>8.3f} {float(c0.max()):>15.3e} {float(c1.max()):>19.3e} "
              f"{float(c1.median()):>13.3e} {int(c1.argmax()):>12}")
    C0 = torch.cat(c0_all); C1 = torch.cat(c1_all)
    print(f"\n  C0: max={float(C0.max()):.3e}  mean={float(C0.mean()):.3e}   "
          f"-> {'CONTINUOUS' if float(C0.max()) < 1e-9 else 'BROKEN'}")
    print(f"  C1: max={float(C1.max()):.3e}  mean={float(C1.mean()):.3e}  "
          f"median={float(C1.median()):.3e}")
    # speed scale for context: a jump of 0.1 m/s means little if agents move at 2 m/s
    with torch.no_grad():
        sp = torch.cat([torch.stack([tr.p_dot(torch.linspace(0, dur, 50, dtype=torch.float64))
                                     .norm(dim=-1) for tr in trajs_of(p, k, dur, reparam)]).ravel()
                        for p in plans])
    print(f"  speed over all plans: mean={float(sp.mean()):.3f} max={float(sp.max()):.3f} m/s")
    rel = float(C1.max()) / max(float(sp.mean()), 1e-12)
    print(f"  worst C1 jump / mean speed = {rel:.2f}x  "
          f"-> {'C1 effectively holds' if rel < 0.05 else 'C1 is NOT enforced'}")


def goal_report(d: dict, run: Path) -> None:
    """Do agents that share a goal park apart, around it?"""
    k, dur, reparam = int(d["k"]), float(d["duration"]), str(d["reparam"])
    tau = float(d["coll_tau"])
    last = d["plans"][-1]
    trajs = trajs_of(last, k, dur, reparam)
    P = np.asarray(last["p_star"], dtype=np.float64)
    t = torch.linspace(0.0, dur, 200, dtype=torch.float64)
    with torch.no_grad():
        pos = torch.stack([tr.p(t) for tr in trajs])          # (na, nt, 2)
    end = pos[:, -1, :].numpy()

    # group agents by the goal they were given (coincident p_star = shared goal)
    groups: dict[tuple, list[int]] = {}
    for i, p in enumerate(P):
        groups.setdefault((round(float(p[0]), 6), round(float(p[1]), 6)), []).append(i)
    shared = {g: ids for g, ids in groups.items() if len(ids) > 1}
    print(f"\n=== shared goals on the last plan: {len(shared)} landmark(s) "
          f"(contact = 2*coll_tau = {2*tau:.2f}) ===")
    if not shared:
        print("  none -- every agent had its own goal")
    for g, ids in sorted(shared.items(), key=lambda kv: -len(kv[1])):
        E = end[ids]
        D = np.linalg.norm(E[:, None] - E[None, :], axis=-1) + np.eye(len(ids)) * 1e9
        r = np.linalg.norm(E - np.asarray(g), axis=-1)
        ok = D.min() > 2 * tau
        print(f"  goal {g}  n={len(ids)}  ids={ids}")
        print(f"    pairwise min dist at t=T: {D.min():.3f}  "
              f"({'SPREAD OK' if ok else 'STACKED'})")
        print(f"    distance to the landmark: min={r.min():.2f} med={np.median(r):.2f} "
              f"max={r.max():.2f}")

    # global collision check over the whole flown horizon
    Q = pos.transpose(0, 1).contiguous()
    with torch.no_grad():
        Dt = torch.cdist(Q, Q).min(dim=0).values
    Dt.fill_diagonal_(float("inf"))
    print(f"\n  all-pairs min distance over [0,{dur}]s on the last plan: "
          f"{float(Dt.min()):.4f}  (contact {2*tau:.2f}) -> "
          f"{'no contact' if float(Dt.min()) > 2*tau else 'CONTACT'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=str, help="sim/logs/<run> directory")
    args = ap.parse_args()
    run = Path(args.run)
    if not run.is_absolute():
        run = (SIM.parent / run).resolve()
    d = load(run)
    print(f"run: {run}")
    seam_report(d)
    goal_report(d, run)


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    main()
