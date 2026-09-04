import sys; sys.path.insert(0, ".")
import io, contextlib, json, torch
from utils import CONFIG
import grid_sdf as gsdf
import traj_init as ti

d = json.load(open('agents/a100_map2_feas_attr10.json'))
ag = d["agents"]
sdf = gsdf.load_sdf(d["map_path"])
T = float(CONFIG["traj_duration"])
o = []
for H in (10.0, 20.0, 30.0):
    CONFIG["coll_horizon"] = H
    wps, cgs, cds = ti.init_from_start_end([a["start"] for a in ag], [a["end"] for a in ag],
                                           wp_seg=5.0, map_path=d["map_path"])
    t = ti.coll_nodes()
    trajs = ti.make_trajs(cgs, cds)
    with torch.no_grad():
        xH = torch.stack([tr.x(t)[-1] for tr in trajs])
    rep = ti.feasibility(cgs, cds, sdf=sdf)
    o.append(f"coll_horizon={H:5.1f}s (n_t={t.numel()}, dt={float(t[1]-t[0]):.4f}s)  "
             f"x(H): med={float(xH.median()):.3f} min={float(xH.min()):.3f} "
             f"arrived={int((xH>=0.999).sum())}/100   dead={rep['dead_pairs']} "
             f"band={rep['band_pairs']} min_d={rep['min_clearance']:.4f}")
    # v_max*dt < coll_tau 判据（否则穿越会藏在节点之间）
    dt = float(t[1] - t[0])
    o.append(f"                 CFL: v_max*dt={float(CONFIG['v_max'])*dt:.4f} vs coll_tau="
             f"{float(CONFIG['coll_tau']):.2f} -> {'OK' if float(CONFIG['v_max'])*dt < float(CONFIG['coll_tau']) else 'TOO COARSE'}")
open('tmp/h.txt','w').write("\n".join(o) + "\n")
