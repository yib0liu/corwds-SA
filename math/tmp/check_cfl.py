"""Sanity-check the CFL-derived collision grid + repair, across horizons.

  python tmp/check_cfl.py
"""
import sys; sys.path.insert(0, ".")
import json, torch
from utils import CONFIG
import grid_sdf as gsdf
import traj_init as ti

d = json.load(open('agents/a100_map2_feas_attr10.json'))
ag = d["agents"]
sdf = gsdf.load_sdf(d["map_path"])
tau, vmax = float(CONFIG["coll_tau"]), float(CONFIG["v_max"])
print(f"coll_tau={tau}  v_max={vmax}  coll_n_t floor={CONFIG.get('coll_n_t')}")
for H in (10.0, 20.0, 30.0):
    CONFIG["coll_horizon"] = H
    t = ti.coll_nodes()
    dt = float(t[1] - t[0]); cfl = vmax * dt
    wps, cgs, cds = ti.init_from_start_end([a["start"] for a in ag], [a["end"] for a in ag],
                                           wp_seg=5.0, map_path=d["map_path"])
    with torch.no_grad():
        xH = torch.stack([tr.x(t)[-1] for tr in ti.make_trajs(cgs, cds)])
    rep = ti.feasibility(cgs, cds, sdf=sdf)
    print(f"\nH={H:.0f}s  n_t={t.numel()}  dt={dt:.4f}  v_max*dt={cfl:.4f} "
          f"{'OK' if cfl < tau else 'COARSE!'}   x(H) med={float(xH.median()):.3f}")
    print(f"   raw : dead={rep['dead_pairs']} min_d={rep['min_clearance']:.4f}")
    if not rep["feasible"]:
        _, _, rep = ti.repair(cgs, cds, sdf=sdf, verbose=False)
        print(f"   fixed: dead={rep['dead_pairs']} min_d={rep['min_clearance']:.4f} "
              f"wall={rep['min_wall_margin']:+.4f}")
