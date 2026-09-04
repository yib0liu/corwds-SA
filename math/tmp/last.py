import sys; sys.path.insert(0, ".")
import json, torch
from utils import CONFIG
import grid_sdf as gsdf
import traj_init as ti

d = json.load(open('agents/a100_map2_feas_attr10.json'))
ag = d["agents"]
sdf = gsdf.load_sdf(d["map_path"])
wps, cgs, cds = ti.init_from_start_end([a["start"] for a in ag], [a["end"] for a in ag],
                                       wp_seg=5.0, map_path=d["map_path"])
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    cgs, cds, rep = ti.repair(cgs, cds, sdf=sdf, verbose=False)
o = [f"leftover dead: {rep['dead_ids']}"]
contact = 2.0 * float(CONFIG["coll_tau"])
s = torch.linspace(0, 1, 400, dtype=torch.float64)
t = ti.coll_nodes()
trajs = ti.make_trajs(cgs, cds)
for i, j, dij in rep["dead_ids"]:
    with torch.no_grad():
        Gi, Gj = trajs[i].spatial.gamma(s), trajs[j].spatial.gamma(s)
        path_d = float(torch.cdist(Gi, Gj).min())      # 忽略时间的路径最近距离
        Pi, Pj = trajs[i].p(t), trajs[j].p(t)
    o.append(f"pair ({i},{j}): spacetime d={dij:.4f}  path-only d={path_d:.4f}  contact={contact}")
    o.append(f"   start_i={cgs[i][0].tolist()} end_i={cgs[i][-1].tolist()}")
    o.append(f"   start_j={cgs[j][0].tolist()} end_j={cgs[j][-1].tolist()}")
    o.append(f"   |start_i-start_j|={float((cgs[i][0]-cgs[j][0]).norm()):.3f}  "
             f"|end_i-end_j|={float((cgs[i][-1]-cgs[j][-1]).norm()):.3f}")
    # 冲突有多持久？
    dt = (Pi - Pj).norm(dim=-1)
    o.append(f"   d(t) min={float(dt.min()):.3f} at t={float(t[int(dt.argmin())]):.2f}s; "
             f"nodes below contact: {int((dt<=contact).sum())}/{t.numel()}")
    o.append(f"   wall margin i={float(sdf.distance(Gi).min())-float(CONFIG['d_wall']):+.3f} "
             f"j={float(sdf.distance(Gj).min())-float(CONFIG['d_wall']):+.3f}")
open('tmp/last.txt','w').write("\n".join(o) + "\n")
