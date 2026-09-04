"""Feasibility + repair at the config's own horizon, after the cummax monotonicity fix.

  python tmp/check_h10.py
"""
import sys; sys.path.insert(0, ".")
import json, time, torch
from utils import CONFIG
import grid_sdf as gsdf
import traj_init as ti

tau, vmax = float(CONFIG["coll_tau"]), float(CONFIG["v_max"])
t = ti.coll_nodes()
dt = float(t[1] - t[0])
print(f"coll_horizon={CONFIG['coll_horizon']}  n_t={t.numel()}  dt={dt:.4f}  "
      f"v_max*dt={vmax*dt:.4f} vs coll_tau={tau} "
      f"({'OK' if vmax*dt <= 0.5*tau else 'thin margin'})")

for f in ('agents/agents_small_short_map2.json', 'agents/a100_map2_feas_attr10.json'):
    d = json.load(open(f)); ag = d["agents"]
    sdf = gsdf.load_sdf(d["map_path"])
    wps, cgs, cds = ti.init_from_start_end([a["start"] for a in ag], [a["end"] for a in ag],
                                           wp_seg=5.0, map_path=d["map_path"])
    S0 = torch.stack([cg[0].clone() for cg in cgs])
    E0 = torch.stack([cg[-1].clone() for cg in cgs])
    print(f"\n=== {f}  ({len(ag)} agents)")
    rep = ti.feasibility(cgs, cds, sdf=sdf)
    ti.print_feasibility(rep, "raw")
    if not rep["feasible"]:
        t0 = time.time()
        cgs, cds, rep = ti.repair(cgs, cds, sdf=sdf)
        print(f"  repair took {time.time()-t0:.1f}s")
    S1 = torch.stack([cg[0] for cg in cgs]); E1 = torch.stack([cg[-1] for cg in cgs])
    worst = min(float(cd.diff().min()) for cd in cds)
    print(f"  start drift={float((S1-S0).norm(dim=-1).max()):.1e} "
          f"goal drift={float((E1-E0).norm(dim=-1).max()):.1e}  "
          f"min diff(cd)={worst:+.1e}  cdmax={max(float(c.max()) for c in cds):.6f}")
